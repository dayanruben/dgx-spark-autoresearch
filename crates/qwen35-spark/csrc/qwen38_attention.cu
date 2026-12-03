#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <math_constants.h>

namespace {

constexpr int D = 256;
constexpr int QH = 24;
constexpr int KVH = 4;
constexpr int GROUP = QH / KVH;
constexpr int PAGE = 16;
constexpr int QW = QH * D;
constexpr int KW = KVH * D;
constexpr int QKV = 2 * (QW + KW);
constexpr int TILE = 64;
constexpr int WARP = 32;
constexpr int THREADS = 128;
constexpr int MAX_ROWS = 16;
constexpr int MAX_CONTEXT = 262144;
constexpr int MAX_SPLITS = 12;
constexpr int L2_BYTES = 24 * 1024 * 1024;
constexpr float LOG2E = 1.4426950408889634f, QK_SCALE = 1.0f / 16.0f;
using BF = __nv_bfloat16;

__device__ __forceinline__ float as_float(BF v) { return __bfloat162float(v); }
__device__ __forceinline__ BF bf(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ uint32_t pair(const BF* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ size_t kv_offset(uint32_t page, int head, int token) {
    return ((static_cast<size_t>(page) * KVH + head) * PAGE + token) * (2 * D);
}

template <int Width>
__device__ __forceinline__ float head_square(const BF* values, int thread) {
    float squares[4]{};
    #pragma unroll
    for (int base = 0; base < D; base += Width * 4) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v = as_float(values[base + thread * 4 + i]);
            squares[i] += __fmul_rn(v, v);
        }
    }
    return ((squares[0] + squares[1]) + squares[2]) + squares[3];
}

__global__ void prepare_kernel(const BF* __restrict__ qkv,
                              const BF* __restrict__ q_weight,
                              const BF* __restrict__ k_weight,
                              const BF* __restrict__ cos_sin,
                              const int32_t* __restrict__ table, int stride,
                              const int32_t* __restrict__ lengths,
                              BF* __restrict__ q,
                              BF* __restrict__ gated,
                              uint8_t* __restrict__ kv,
                              BF* __restrict__ debug_k) {
    const int row = blockIdx.y;
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const int pos = lengths[row] - 1;
    const BF* input = qkv + static_cast<size_t>(row) * QKV;
    const bool is_query = h < QH;
    const int head = is_query ? h : h - QH;
    const BF* values = is_query ? input + head * (2 * D)
                               : input + 2 * QW + head * D;
    const BF* weights = is_query ? q_weight : k_weight;
    const float lo = as_float(values[d]);
    const float hi = as_float(values[d + 128]);
    __shared__ float scales[64];
    __shared__ BF rotary[64];
    // The reference FP32 mean uses four adjacent values per lane.
    // It uses 64 lanes only for the key reduction with fewer than 16 heads.
    const bool wide = !is_query && gridDim.y * KVH < 16;
    float sum = 0.0f;
    if (wide) {
        if (d < 64) scales[d] = head_square<64>(values, d);
        __syncthreads();
        if (d < 32) sum = scales[d] + scales[d + 32];
    } else if (d < 32) {
        sum = head_square<32>(values, d);
    }
    if (d < 32) {
        for (int step = 16; step; step /= 2) {
            sum += __shfl_xor_sync(0xffffffffu, sum, step);
        }
        if (d == 0) scales[0] = rsqrtf(__fmul_rn(sum, 1.0f / D) + 1e-6f);
    }
    __syncthreads();
    const float norm = scales[0];
    BF y0 = bf((lo * norm) * (as_float(weights[d]) + 1.0f));
    BF y1 = bf((hi * norm) * (as_float(weights[d + 128]) + 1.0f));
    if (d < 64) rotary[d] = y0;
    __syncthreads();
    if (d < 64) {
        const int f = d & 31;
        const BF c = cos_sin[static_cast<size_t>(pos) * 64 + f];
        const BF s = cos_sin[static_cast<size_t>(pos) * 64 + 32 + f];
        const BF other = rotary[d ^ 32];
        // Match Triton's BF16 product and fused rotary product/add.
        y0 = d < 32 ? __hfma(y0, c, __hneg(__hmul(other, s)))
                    : __hfma(other, s, __hmul(y0, c));
    }
    if (is_query) {
        const size_t offset = (static_cast<size_t>(row) * QH + head) * D + d;
        q[offset] = y0;
        q[offset + 128] = y1;
        gated[offset] = bf(1.0f / (1.0f + expf(-as_float(values[D + d]))));
        gated[offset + 128] = bf(1.0f / (1.0f + expf(-as_float(values[D + d + 128]))));
    } else {
        const auto page = table[static_cast<size_t>(row) * stride + pos / PAGE];
        auto* dst = kv + kv_offset(page, head, pos % PAGE) + d;
        const BF* v = values + KW;
        dst[0] = __nv_fp8_e4m3(y0).__x;
        dst[128] = __nv_fp8_e4m3(y1).__x;
        dst[D] = __nv_fp8_e4m3(v[d]).__x;
        dst[D + 128] = __nv_fp8_e4m3(v[d + 128]).__x;
        if (debug_k) {
            BF* out = debug_k + (static_cast<size_t>(row) * KVH + head) * D + d;
            out[0] = y0;
            out[128] = y1;
        }
    }
}

__device__ __forceinline__ uint32_t bf16_pair_from_fp8(uint16_t bits) {
    const __half2 half = __nv_cvt_fp8x2_to_halfraw2(bits, __NV_E4M3);
    const float2 value = __half22float2(half);
    uint32_t result;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(result) : "f"(value.x), "f"(value.y));
    return result;
}

__device__ __forceinline__ void mma(float (&a)[4], uint32_t q0, uint32_t q1,
                                    uint32_t k0, uint32_t k1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%8,%5,%8}, {%6,%7}, {%0,%1,%2,%3};"
                 : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3])
                 : "r"(q0), "r"(q1), "r"(k0), "r"(k1), "r"(0u));
}

// Cooperative copies and matrix loads keep packed E4M3 in shared memory
// until each fragment is needed by the BF16 tensor-core instruction.
__device__ __forceinline__ void copy_grain(void* dst, const void* src, int bytes) {
    const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(smem), "l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ uint2 load_matrix_pair(const void* ptr, bool transposed) {
    uint2 r;
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    if (transposed) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                     : "=r"(r.x), "=r"(r.y) : "r"(address));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(r.x), "=r"(r.y) : "r"(address));
    }
    return r;
}

template <int Heads, bool Split, bool Overlap>
__global__ void attention_tile_kernel(const BF* __restrict__ q,
                                     const BF* __restrict__ gate,
                                     const uint8_t* __restrict__ cache,
                                     const int32_t* __restrict__ pages, int page_stride,
                                     const int32_t* __restrict__ lengths,
                                     BF* __restrict__ output,
                                     BF* __restrict__ debug_out,
                                     float* __restrict__ partials) {
    const int row = blockIdx.y;
    const int first_q = blockIdx.x * Heads;
    const int kv_head = first_q / GROUP;
    const int threads = blockDim.x, t = threadIdx.x, warp = t / WARP, lane = t % WARP;
    const int group = lane / 4, p = (lane & 3) * 2;
    const int seq = lengths[row];
    const int chunks = (seq + TILE - 1) / TILE;
    const int nb_splits = gridDim.z;
    const int first_tile = 4 * blockIdx.z;
    const size_t qoff = (static_cast<size_t>(row) * QH + first_q) * D;
    const BF* q_start = q + qoff;
    const BF* gates = gate + qoff;
    const int32_t* table = pages + static_cast<size_t>(row) * page_stride;

    __shared__ float scores[8][TILE];
    __shared__ BF probabilities[8][TILE];
    __shared__ float current_max[8], hints[4][8], alpha[8], beta[8];
    __shared__ uint32_t page_ids[Overlap ? 1 : TILE / PAGE];
    __shared__ __align__(16) uint8_t vals[TILE][D + 16], keys[TILE][D + 16];
    __shared__ __align__(16) BF queries[8][D + 8];
    float pv[8][4]{};
    float total = 0.f;

    constexpr int q_grains = D * sizeof(BF) / sizeof(uint4);
    for (int g = t; g < 8 * q_grains; g += threads) {
        const int head = g / q_grains;
        const int dim = (g % q_grains) * (sizeof(uint4) / sizeof(BF));
        copy_grain(queries[head] + dim, q_start + min(head, Heads - 1) * D + dim,
                   head < Heads ? 16 : 0);
    }
    if (t < 8) current_max[t] = -CUDART_INF_F;
    if (t < 32) hints[t / 8][t % 8] = -CUDART_INF_F;
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    auto prefetch_tile = [&](int tile, bool value, uint8_t (&destination)[TILE][D + 16]) {
        const int begin = tile * TILE;
        const int count = min(TILE, seq - begin);
        constexpr int grains_per_token = D / sizeof(uint4);
        constexpr int grains_per_page = PAGE * grains_per_token;
        const int npages = (count + PAGE - 1) / PAGE;
        for (int i = 0; i < npages; ++i) {
            const auto page = table[begin / PAGE + i];
            #pragma unroll
            for (int g = 0; g < grains_per_page; g += THREADS) {
                const int element = g + t;
                const int pos = element / grains_per_token;
                const int token = i * PAGE + pos;
                const int dim = (element % grains_per_token) * sizeof(uint4);
                const auto* src = cache + kv_offset(page, kv_head, pos) + dim + (value ? D : 0);
                copy_grain(destination[token] + dim, src, token < count ? 16 : 0);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    // Each split consumes four consecutive tiles before moving to the next group.
    // Overlap each key copy with the preceding value contraction and each
    // value copy with its own query-key contraction.
    if constexpr (Overlap) {
        if (first_tile < chunks) prefetch_tile(first_tile, false, keys);
    }
    for (int tile = first_tile; tile < chunks;) {
        const int begin = tile * TILE;
        const int count = min(TILE, seq - begin);
        const int next = tile + (tile % 4 == 3 ? (nb_splits - 1) * 4 + 1 : 1);
        if constexpr (Overlap) {
            prefetch_tile(tile, true, vals);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            if (t < TILE / PAGE) {
                const int pos = begin + t * PAGE;
                page_ids[t] = pos < seq ? table[pos / PAGE] : 0;
            }
            __syncthreads();
            constexpr int grains_per_token = D / sizeof(uint4);
            const int padded = ((count + 15) / 16) * 16;
            for (int i = t; i < padded * grains_per_token; i += threads) {
                const int token = i / grains_per_token;
                const int dim = (i % grains_per_token) * sizeof(uint4);
                const auto* src = cache + kv_offset(page_ids[token / PAGE], kv_head, token % PAGE) + dim;
                copy_grain(keys[token] + dim, src, token < count ? 16 : 0);
                copy_grain(vals[token] + dim, src + D, token < count ? 16 : 0);
            }
            asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        // Each warp computes 16 time positions for the six-query group.
        const int first_token = warp * 16;
        const int token = first_token + group;
        if (first_token < count) {
            float a[4]{}, b[4]{};
            #pragma unroll 4
            for (int d = 0; d < D; d += 16) {
                const uint2 q_pair = load_matrix_pair(queries[lane & 7] + d + (lane & 8), false);
                const auto* k = keys[token] + d + p;
                const auto* k2 = keys[token + 8] + d + p;
                mma(a, q_pair.x, q_pair.y, bf16_pair_from_fp8(*reinterpret_cast<const uint16_t*>(k)),
                    bf16_pair_from_fp8(*reinterpret_cast<const uint16_t*>(k + 8)));
                mma(b, q_pair.x, q_pair.y, bf16_pair_from_fp8(*reinterpret_cast<const uint16_t*>(k2)),
                    bf16_pair_from_fp8(*reinterpret_cast<const uint16_t*>(k2 + 8)));
            }
            if (group < Heads) {
                scores[group][first_token + p] = a[0] * QK_SCALE;
                scores[group][first_token + p + 1] = a[1] * QK_SCALE;
                scores[group][first_token + 8 + p] = b[0] * QK_SCALE;
                scores[group][first_token + 9 + p] = b[1] * QK_SCALE;
            }
        }
        __syncthreads();

        if constexpr (Overlap) {
            if (next < chunks) prefetch_tile(next, false, keys);
        }

        // One 16-lane group handles each softmax. The denominator consumes
        // the same rounded probabilities as the BF16 value contraction.
        const int head = t / 16, c = t % 16;
        if (head < Heads) {
            float local_max = hints[tile % 4][head];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int pos = c + i * 16;
                if (pos < count) local_max = fmaxf(local_max, scores[head][pos]);
            }
            #pragma unroll
            for (int dist = 8; dist; dist /= 2) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffu << (t & 16), local_max, dist));
            const float scaled_max = local_max * LOG2E;
            if (c == 0) {
                const float combined = fmaxf(current_max[head], local_max);
                alpha[head] = __expf(current_max[head] - combined);
                beta[head] = __expf(local_max - combined);
                if (local_max != current_max[head]) hints[tile % 4][head] = combined;
                current_max[head] = combined;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int pos = c + i * 16;
                probabilities[head][pos] = pos < count ?
                    bf(exp2f(fmaf(scores[head][pos], LOG2E, -scaled_max))) : bf(0.f);
            }
        }
        if constexpr (Overlap) {
            if (next < chunks) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
        }
        __syncthreads();

        const float rescale = group < Heads ? alpha[group] : 0.f;
        const float probability_scale = group < Heads ? beta[group] : 1.f;
        const uint32_t sbf = __bfloat16_as_ushort(bf(probability_scale));
        const uint32_t scale_pair = sbf | (sbf << 16);
        float denominator[4]{};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            pv[i][0] *= rescale;
            pv[i][1] *= rescale;
        }
        for (int k = 0; k < count; k += 16) {
            uint32_t a0 = group < Heads ? pair(probabilities[group] + k + p) : 0;
            uint32_t a1 = group < Heads ? pair(probabilities[group] + k + p + 8) : 0;
            mma(denominator, a0, a1, 0x3f803f80u, 0x3f803f80u);
            if (probability_scale != 1.f) {
                asm("mul.bf16x2 %0, %0, %2; mul.bf16x2 %1, %1, %2;"
                    : "+r"(a0), "+r"(a1) : "r"(scale_pair));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d = warp * 64 + i * 16;
                const uint2 v = load_matrix_pair(vals[k + (lane & 15)] + d, true);
                const auto e0 = bf16_pair_from_fp8(static_cast<uint16_t>(__byte_perm(v.x, 0, 0x4420)));
                const auto e1 = bf16_pair_from_fp8(static_cast<uint16_t>(__byte_perm(v.y, 0, 0x4420)));
                const auto o0 = bf16_pair_from_fp8(static_cast<uint16_t>(__byte_perm(v.x, 0, 0x4431)));
                const auto o1 = bf16_pair_from_fp8(static_cast<uint16_t>(__byte_perm(v.y, 0, 0x4431)));
                mma(pv[2 * i], a0, a1, e0, e1);
                mma(pv[2 * i + 1], a0, a1, o0, o1);
            }
        }
        // Within a quad, the reference uses the row sum from lane zero.
        const float tile_sum = __shfl_sync(0xffffffffu, denominator[0], 0, 4);
        total = total * rescale + tile_sum * probability_scale;
        __syncthreads();
        tile = next;
    }
    if (group < Heads) {
        const float sum = total;
        const int qhead = first_q + group;
        float* dst = partials;
        if constexpr (Split) {
            dst += ((static_cast<size_t>(row) * QH + qhead) * nb_splits + blockIdx.z) * (D + 2);
            if (warp == 0 && p == 0) {
                dst[D] = current_max[group];
                dst[D + 1] = sum;
            }
        }
        const float inv = sum > 0.f ? __frcp_rn(sum) : 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = warp * 64 + (i / 2) * 16 + 2 * p + (i % 2);
            if constexpr (Split) {
                dst[d] = as_float(bf(pv[i][0] * inv));
                dst[d + 2] = as_float(bf(pv[i][1] * inv));
            } else {
                const BF y0 = bf(pv[i][0] * inv), y1 = bf(pv[i][1] * inv);
                const int j = group * D + d;
                if (debug_out) {
                    debug_out[qoff + j] = y0;
                    debug_out[qoff + j + 2] = y1;
                }
                output[qoff + j] = __hmul(y0, gates[j]);
                output[qoff + j + 2] = __hmul(y1, gates[j + 2]);
            }
        }
    }
}

__global__ void join_splits(const float* __restrict__ partials, int splits,
                            const BF* __restrict__ gate, BF* __restrict__ output,
                            BF* __restrict__ debug_out) {
    const int q = blockIdx.x;
    const int d = threadIdx.x;
    const float* src = partials + static_cast<size_t>(q) * splits * (D + 2);
    float max_score = -CUDART_INF_F;
    for (int i = 0; i < splits; ++i) max_score = fmaxf(max_score, src[i * (D + 2) + D]);
    float sum = 0.f, value = 0.f;
    for (int i = 0; i < splits; ++i) {
        const float* part = src + i * (D + 2);
        if (part[D + 1] != 0.f) {
            const float w = part[D + 1] * __expf(part[D] - max_score);
            sum += w;
            value = fmaf(w, part[d], value);
        }
    }
    const BF result = bf(value * __frcp_rn(sum));
    const int index = q * D + d;
    if (debug_out) debug_out[index] = result;
    output[index] = __hmul(result, gate[index]);
}

// The pinned Torch FP32 reciprocal of theta^(i/32), for theta=10^7.
__constant__ uint32_t inv_freq_bits[32] = {
    0x3f800000, 0x3f1ab32b, 0x3ebaf81b, 0x3e61f835, 0x3e088d77, 0x3da50956, 0x3d47763f, 0x3cf11177,
    0x3c91ad39, 0x3c301052, 0x3bd4ca15, 0x3b80967d, 0x3b1b690d, 0x3abbd3ed, 0x3a6301e2, 0x3a092e02,
    0x39a5cb60, 0x394860c1, 0x38f22ce2, 0x3892587e, 0x3830df52, 0x37d5c441, 0x37812dab, 0x371c1fc4,
    0x36bcb0c1, 0x36640cc6, 0x3609cf4a, 0x35a68e4c, 0x35494c57, 0x34f3499d, 0x3493048e, 0x3431af44,
};

__global__ void rope_kernel(BF* table, int positions) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= positions * 32) return;
    const int j = i % 32;
    const float angle = __fmul_rn(static_cast<float>(i / 32), __uint_as_float(inv_freq_bits[j]));
    double sin_v, cos_v;
    sincos(static_cast<double>(angle), &sin_v, &cos_v);
    table[2 * i - j] = bf(__double2float_rn(cos_v));
    table[2 * i - j + 32] = bf(__double2float_rn(sin_v));
}

}  // namespace

extern "C" int qwen38_prepare_attention(const void* qkv, const void* q_weight, const void* k_weight,
                                 const void* cos_sin, const int32_t* pages, int page_stride,
                                 const int32_t* lengths, void* q, void* gate, void* kv,
                                 void* debug_k, int rows, void* stream) {
    if (rows <= 0 || rows > MAX_ROWS || page_stride <= 0 || page_stride > MAX_CONTEXT / PAGE) {
        return cudaErrorInvalidValue;
    }
    prepare_kernel<<<dim3(QH + KVH, rows), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const BF*>(qkv), static_cast<const BF*>(q_weight),
        static_cast<const BF*>(k_weight), static_cast<const BF*>(cos_sin),
        pages, page_stride, lengths, static_cast<BF*>(q), static_cast<BF*>(gate),
        static_cast<uint8_t*>(kv), static_cast<BF*>(debug_k));
    return cudaGetLastError();
}

extern "C" int qwen38_paged_attention(const void* q, const void* gate, const void* kv,
                                    const int32_t* pages, int page_stride, const int32_t* lengths,
                                    void* output, void* debug_out, float* partials, int rows,
                                    int splits, int context, void* stream) {
    if (rows <= 0 || rows > MAX_ROWS || splits <= 0 || splits > MAX_SPLITS ||
        context <= 0 || context > MAX_CONTEXT ||
        page_stride <= 0 || page_stride > MAX_CONTEXT / PAGE) {
        return cudaErrorInvalidValue;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    const auto* qq = static_cast<const BF*>(q);
    const auto* gg = static_cast<const BF*>(gate);
    const auto* cc = static_cast<const uint8_t*>(kv);
    auto* oo = static_cast<BF*>(output);
    auto* dbg = static_cast<BF*>(debug_out);
    const bool overlap = rows * context <= L2_BYTES / (KVH * 2 * D);
    if (splits > 1) {
        const dim3 grid(KVH, rows, splits);
        if (overlap) {
            attention_tile_kernel<GROUP, true, true><<<grid, THREADS, 0, st>>>(
                qq, gg, cc, pages, page_stride, lengths, oo, dbg, partials);
        } else {
            attention_tile_kernel<GROUP, true, false><<<grid, THREADS, 0, st>>>(
                qq, gg, cc, pages, page_stride, lengths, oo, dbg, partials);
        }
        const int err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        join_splits<<<rows * QH, D, 0, st>>>(partials, splits, gg, oo, dbg);
    } else if (rows == 1 && context <= 128) {
        attention_tile_kernel<1, false, true><<<dim3(QH, rows), THREADS, 0, st>>>(
            qq, gg, cc, pages, page_stride, lengths, oo, dbg, partials);
    } else if (overlap) {
        attention_tile_kernel<GROUP, false, true><<<dim3(KVH, rows), THREADS, 0, st>>>(
            qq, gg, cc, pages, page_stride, lengths, oo, dbg, partials);
    } else {
        attention_tile_kernel<GROUP, false, false><<<dim3(KVH, rows), THREADS, 0, st>>>(
            qq, gg, cc, pages, page_stride, lengths, oo, dbg, partials);
    }
    return cudaGetLastError();
}

extern "C" int qwen38_attention_rope(void* out, int positions, void* stream) {
    if (positions <= 0 || positions > MAX_CONTEXT) return cudaErrorInvalidValue;
    rope_kernel<<<(positions * 32 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<BF*>(out), positions);
    return cudaGetLastError();
}
