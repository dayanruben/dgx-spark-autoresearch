#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>
#include <math_constants.h>

#include "qwen38_prefill_gemm.cuh"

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

__global__ void branch_page_table(const int32_t* table, const int32_t* lengths, int stride,
                                  int first_shadow, int32_t* shadow) {
    const int page = blockIdx.x * blockDim.x + threadIdx.x;
    if (page >= stride) return;
    const int first_page = (lengths[0] - 1) / PAGE;
    const int offset = page - first_page;
    shadow[page] = offset >= 0 && offset < 2 ? first_shadow + offset : table[page];
}

__global__ void branch_copy_prefix(uint8_t* kv, const int32_t* table, const int32_t* lengths,
                                   int first_shadow) {
    constexpr int vectors = 2 * D / sizeof(uint4);
    const int element = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = element / vectors;
    const int prefix = lengths[0] - 1;
    if (token >= prefix % PAGE) return;
    const int head = blockIdx.y;
    const size_t source = kv_offset(table[prefix / PAGE], head, token);
    const size_t target = kv_offset(first_shadow, head, token);
    reinterpret_cast<uint4*>(kv + target)[element % vectors] =
        reinterpret_cast<const uint4*>(kv + source)[element % vectors];
}

__global__ void branch_commit(uint8_t* kv, const int32_t* table, int prefix, int count, int first_shadow) {
    constexpr int vectors = 2 * D / sizeof(uint4);
    const int element = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = element / vectors;
    if (token >= count) return;
    const int pos = prefix + token;
    const int page = pos / PAGE;
    const int head = blockIdx.y;
    const size_t source = kv_offset(first_shadow + page - prefix / PAGE, head, pos % PAGE);
    const size_t target = kv_offset(table[page], head, pos % PAGE);
    reinterpret_cast<uint4*>(kv + target)[element % vectors] =
        reinterpret_cast<const uint4*>(kv + source)[element % vectors];
}

__global__ void tree_tables(
    const int32_t* live, int32_t* scratch, const int* lengths, int first_page, int stride) {
    const int page = blockIdx.x * blockDim.x + threadIdx.x;
    if (page >= stride) return;
    const int row = blockIdx.y;
    const int relative = page - (lengths[0] - 1) / PAGE;
    scratch[row * stride + page] =
        relative >= 0 && relative < 2 ? first_page + row * 2 + relative : live[page];
}

__global__ void tree_ancestry_kv(
    uint8_t* cache, const int32_t* live, const int32_t* table, const int* lengths, const int* parent, int stride) {
    constexpr int vectors = 2 * D / sizeof(uint4);
    const int row = blockIdx.z;
    const int head = blockIdx.y;
    const int prefix = lengths[0] - 1;
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    const int position = (prefix / PAGE) * PAGE + token / vectors;
    if (position >= lengths[row] - 1) return;
    int source = row;
    if (position >= prefix) {
        // Each producer wrote its own node position. Copies never touch it.
        while (lengths[source] - 1 > position) source = parent[source];
    }

    const int live_page = position / PAGE;
    const int from_page = position < prefix ? live[live_page] : table[source * stride + live_page];
    const size_t from = kv_offset(from_page, head, position % PAGE);
    const size_t into = kv_offset(table[row * stride + live_page], head, position % PAGE);
    reinterpret_cast<uint4*>(cache + into)[token % vectors] =
        reinterpret_cast<const uint4*>(cache + from)[token % vectors];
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

template <bool Prompt, bool Tree = false>
__global__ void prepare_kernel(const BF* __restrict__ qkv,
                              const BF* __restrict__ q_weight,
                              const BF* __restrict__ k_weight,
                              const BF* __restrict__ cos_sin,
                              const int32_t* __restrict__ table, int stride,
                              const int32_t* __restrict__ lengths, int prefix,
                              BF* __restrict__ q,
                              BF* __restrict__ gated,
                              uint8_t* __restrict__ kv,
                              BF* __restrict__ debug_k) {
    const int row = blockIdx.y;
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const int pos = Prompt ? prefix + row : lengths[row] - 1;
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
    // A zero decode stride means chronological queries for one request.
    const bool wide = !is_query && (Tree || gridDim.y * KVH < 16 || (!Prompt && stride == 0));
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
        const size_t page_base = Prompt ? 0 : static_cast<size_t>(row) * stride;
        const auto page = table[page_base + pos / PAGE];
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

__device__ __forceinline__ uint32_t bf16_word(BF lo, BF hi) {
    return static_cast<uint32_t>(__bfloat16_as_ushort(lo))
           | (static_cast<uint32_t>(__bfloat16_as_ushort(hi)) << 16);
}

__device__ __forceinline__ uint32_t as_fp8_word(uint2 packed) {
    const __nv_fp8x2_e4m3 lo(*reinterpret_cast<const __nv_bfloat162*>(&packed.x));
    const __nv_fp8x2_e4m3 hi(*reinterpret_cast<const __nv_bfloat162*>(&packed.y));
    return lo.__x | (static_cast<uint32_t>(hi.__x) << 16);
}

// Each warp prepares one head. The two four-value loads reproduce the
// reference RMS reduction order and allow the RoPE exchange within a warp.
__global__ void prepare_prompt_heads(
    const BF* __restrict__ qkv, const BF* __restrict__ q_weight, const BF* __restrict__ k_weight,
    const BF* __restrict__ cos_sin, const int32_t* __restrict__ table, int prefix,
    BF* __restrict__ q, BF* __restrict__ gated, uint8_t* __restrict__ kv, BF* __restrict__ debug_k) {
    constexpr int HeadWarps = THREADS / WARP;
    const int h = blockIdx.x * HeadWarps + threadIdx.x / WARP;
    const int lane = threadIdx.x % WARP;
    const int d0 = lane * 4;
    const int d1 = d0 + D / 2;
    const int row = blockIdx.y;
    const int pos = prefix + row;
    const bool is_query = h < QH;
    const int head = is_query ? h : h - QH;
    const BF* input = qkv + static_cast<size_t>(row) * QKV;
    const BF* values = is_query ? input + head * (2 * D) : input + 2 * QW + head * D;
    const BF* weights = is_query ? q_weight : k_weight;
    float x0[4], x1[4], squares[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        x0[i] = as_float(values[d0 + i]);
        x1[i] = as_float(values[d1 + i]);
        squares[i] = __fmul_rn(x0[i], x0[i]) + __fmul_rn(x1[i], x1[i]);
    }
    float sum = ((squares[0] + squares[1]) + squares[2]) + squares[3];
    #pragma unroll
    for (int step = 16; step > 0; step /= 2) {
        sum += __shfl_xor_sync(0xffffffffu, sum, step);
    }
    const float norm = rsqrtf(__fmul_rn(sum, 1.0f / D) + 1e-6f);
    BF lo[4], hi[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo[i] = bf((x0[i] * norm) * (as_float(weights[d0 + i]) + 1.0f));
        hi[i] = bf((x1[i] * norm) * (as_float(weights[d1 + i]) + 1.0f));
    }
    const uint2 other = make_uint2(
        __shfl_xor_sync(0xffffffffu, bf16_word(lo[0], lo[1]), 8),
        __shfl_xor_sync(0xffffffffu, bf16_word(lo[2], lo[3]), 8));
    if (d0 < 64) {
        const BF* rotary = cos_sin + static_cast<size_t>(pos) * 64 + (d0 & 31);
        const BF peers[4] = {
            __ushort_as_bfloat16(static_cast<uint16_t>(other.x)),
            __ushort_as_bfloat16(static_cast<uint16_t>(other.x >> 16)),
            __ushort_as_bfloat16(static_cast<uint16_t>(other.y)),
            __ushort_as_bfloat16(static_cast<uint16_t>(other.y >> 16)),
        };
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const BF c = rotary[i], s = rotary[32 + i];
            lo[i] = d0 < 32 ? __hfma(lo[i], c, __hneg(__hmul(peers[i], s)))
                            : __hfma(peers[i], s, __hmul(lo[i], c));
        }
    }
    const uint2 head_lo = make_uint2(bf16_word(lo[0], lo[1]), bf16_word(lo[2], lo[3]));
    const uint2 head_hi = make_uint2(bf16_word(hi[0], hi[1]), bf16_word(hi[2], hi[3]));
    if (is_query) {
        const size_t at = (static_cast<size_t>(row) * QH + head) * D;
        *reinterpret_cast<uint2*>(q + at + d0) = head_lo;
        *reinterpret_cast<uint2*>(q + at + d1) = head_hi;
        BF gate_lo[4], gate_hi[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            gate_lo[i] = bf(1.f / (1.f + expf(-as_float(values[D + d0 + i]))));
            gate_hi[i] = bf(1.f / (1.f + expf(-as_float(values[D + d1 + i]))));
        }
        *reinterpret_cast<uint2*>(gated + at + d0) =
            make_uint2(bf16_word(gate_lo[0], gate_lo[1]), bf16_word(gate_lo[2], gate_lo[3]));
        *reinterpret_cast<uint2*>(gated + at + d1) =
            make_uint2(bf16_word(gate_hi[0], gate_hi[1]), bf16_word(gate_hi[2], gate_hi[3]));
    } else {
        auto* dst = kv + kv_offset(table[pos / PAGE], head, pos % PAGE);
        const BF* v = values + KW;
        *reinterpret_cast<uint32_t*>(dst + d0) = as_fp8_word(head_lo);
        *reinterpret_cast<uint32_t*>(dst + d1) = as_fp8_word(head_hi);
        *reinterpret_cast<uint32_t*>(dst + D + d0) = as_fp8_word(*reinterpret_cast<const uint2*>(v + d0));
        *reinterpret_cast<uint32_t*>(dst + D + d1) = as_fp8_word(*reinterpret_cast<const uint2*>(v + d1));
        if (debug_k) {
            BF* out = debug_k + (static_cast<size_t>(row) * KVH + head) * D;
            *reinterpret_cast<uint2*>(out + d0) = head_lo;
            *reinterpret_cast<uint2*>(out + d1) = head_hi;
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

__device__ __forceinline__ void mma_queries(float (&a)[4], uint2 lo, uint2 hi,
                                          uint32_t k0, uint32_t k1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3])
                 : "r"(lo.x), "r"(hi.x), "r"(lo.y), "r"(hi.y), "r"(k0), "r"(k1));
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

template <int Heads, bool Split, bool Overlap, bool Paired = false,
          bool Tree = false, int RequestRows = 0>
__global__ void attention_tile_kernel(const BF* __restrict__ q,
                                     const BF* __restrict__ gate,
                                     const uint8_t* __restrict__ cache,
                                     const int32_t* __restrict__ pages, int page_stride,
                                     const int32_t* __restrict__ lengths,
                                     BF* __restrict__ output,
                                     BF* __restrict__ debug_out,
                                     float* __restrict__ partials, int rows, uint32_t slot_order) {
    constexpr int QueryRows = Paired ? 2 : 1;
    static_assert(!Paired || (Split && Heads == GROUP));
    constexpr int PackedRows = 9;
    int first_row = blockIdx.y * QueryRows;
    int last = rows - 1;
    int table_row = first_row;
    int packed_offset = 0;
    if constexpr (RequestRows != 0) {
        static_assert(Split && Paired && RequestRows <= PackedRows);
        const int requests = rows / RequestRows;
        const int request = blockIdx.y % requests;
        first_row = request * RequestRows + (blockIdx.y / requests) * QueryRows;
        last = (request + 1) * RequestRows - 1;
        table_row = (slot_order >> (4 * request)) & 15u;
        packed_offset = request * (PackedRows - RequestRows);
    }
    const int final_row = min(first_row + QueryRows - 1, last);
    const int first_q = blockIdx.x * Heads;
    const int kv_head = first_q / GROUP;
    const int threads = blockDim.x, t = threadIdx.x, warp = t / WARP, lane = t % WARP;
    const int group = lane / 4, p = (lane & 3) * 2;
    const int first_length = lengths[first_row + packed_offset];
    const int seq = Paired ? max(first_length, lengths[final_row + packed_offset]) : first_length;
    const int chunks = (seq + TILE - 1) / TILE;
    const int nb_splits = gridDim.z;
    if constexpr (Tree) {
        static_assert(Split);
        const int pair_first = first_row & ~1;
        const int pair_last = min(pair_first + 1, rows - 1);
        const int end = max(lengths[pair_first], lengths[pair_last]);
        const int first_tree_group = (lengths[0] - 1) / (4 * TILE);
        const int last_tree_group = (end - 1) / (4 * TILE);
        // A tree fits within one page height. At most two split groups
        // can contain tokens from the private per-row page tables.
        const bool has_tree = blockIdx.z == first_tree_group % nb_splits
                           || blockIdx.z == last_tree_group % nb_splits;
        if (has_tree == Paired) return;
    }
    const int first_tile = 4 * blockIdx.z;
    const size_t qoff = (static_cast<size_t>(first_row + packed_offset) * QH + first_q) * D;
    const BF* q_start = q + qoff;
    const BF* gates = gate + qoff;
    const int32_t* table = pages + static_cast<size_t>(table_row) * page_stride;

    constexpr int ScoreHeads = Paired ? Heads : 8;
    __shared__ float scores[QueryRows][ScoreHeads][TILE];
    __shared__ BF probabilities[QueryRows][ScoreHeads][TILE];
    __shared__ float current_max[QueryRows][8], hints[QueryRows][4][8];
    __shared__ float alpha[QueryRows][8], beta[QueryRows][8];
    __shared__ uint32_t page_ids[Overlap ? 1 : TILE / PAGE];
    __shared__ __align__(16) uint8_t vals[TILE][D + 16], keys[TILE][D + 16];
    __shared__ __align__(16) BF queries[QueryRows][8][D + 8];
    float pv[8][4]{};
    float total[QueryRows]{};

    constexpr int q_grains = D * sizeof(BF) / sizeof(uint4);
    int query_lengths[QueryRows];
    #pragma unroll
    for (int i = 0; i < QueryRows; ++i) {
        const int token = min(first_row + i, final_row);
        query_lengths[i] = lengths[token + packed_offset];
        const auto* group_query = q_start + (token - first_row) * QH * D;
        for (int g = t; g < 8 * q_grains; g += threads) {
            const int head = g / q_grains;
            const int dim = (g % q_grains) * (sizeof(uint4) / sizeof(BF));
            copy_grain(queries[i][head] + dim, group_query + min(head, Heads - 1) * D + dim,
                       head < Heads ? 16 : 0);
        }
        if (t < 8) current_max[i][t] = -CUDART_INF_F;
        if (t < 32) hints[i][t / 8][t % 8] = -CUDART_INF_F;
    }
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

        // Each warp computes 16 time positions for one or two query rows.
        const int first_token = warp * 16;
        const int token = first_token + group;
        if (first_token < count) {
            float a[4]{}, b[4]{};
            #pragma unroll 4
            for (int d = 0; d < D; d += 16) {
                const uint2 q_pair = load_matrix_pair(queries[0][lane & 7] + d + (lane & 8), false);
                const auto* k = keys[token] + d + p;
                const auto* k2 = keys[token + 8] + d + p;
                const auto k0 = bf16_pair_from_fp8(*reinterpret_cast<const uint16_t*>(k));
                const auto k1 = bf16_pair_from_fp8(*reinterpret_cast<const uint16_t*>(k + 8));
                const auto k2_low = bf16_pair_from_fp8(*reinterpret_cast<const uint16_t*>(k2));
                const auto k2_high = bf16_pair_from_fp8(*reinterpret_cast<const uint16_t*>(k2 + 8));
                if constexpr (Paired) {
                    const uint2 upper = load_matrix_pair(queries[1][lane & 7] + d + (lane & 8), false);
                    mma_queries(a, q_pair, upper, k0, k1);
                    mma_queries(b, q_pair, upper, k2_low, k2_high);
                } else {
                    mma(a, q_pair.x, q_pair.y, k0, k1);
                    mma(b, q_pair.x, q_pair.y, k2_low, k2_high);
                }
            }
            if (group < Heads) {
                #pragma unroll
                for (int i = 0; i < QueryRows; ++i) {
                    scores[i][group][first_token + p] = a[2 * i] * QK_SCALE;
                    scores[i][group][first_token + p + 1] = a[2 * i + 1] * QK_SCALE;
                    scores[i][group][first_token + 8 + p] = b[2 * i] * QK_SCALE;
                    scores[i][group][first_token + 9 + p] = b[2 * i + 1] * QK_SCALE;
                }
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
            #pragma unroll
            for (int s = 0; s < QueryRows; ++s) {
                const int valid = Paired ? max(0, min(count, query_lengths[s] - begin)) : count;
                if (Paired && !valid) {
                    if (c == 0) {
                        alpha[s][head] = 1.f;
                        beta[s][head] = 0.f;
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) probabilities[s][head][c + i * 16] = bf(0.f);
                    continue;
                }
                float local_max = hints[s][tile % 4][head];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int pos = c + i * 16;
                    if (pos < valid) local_max = fmaxf(local_max, scores[s][head][pos]);
                }
                #pragma unroll
                for (int dist = 8; dist; dist /= 2) {
                    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffu << (t & 16), local_max, dist));
                }
                const float scaled_max = local_max * LOG2E;
                if (c == 0) {
                    const float combined = fmaxf(current_max[s][head], local_max);
                    alpha[s][head] = __expf(current_max[s][head] - combined);
                    beta[s][head] = __expf(local_max - combined);
                    if (local_max != current_max[s][head]) hints[s][tile % 4][head] = combined;
                    current_max[s][head] = combined;
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int pos = c + i * 16;
                    probabilities[s][head][pos] = pos < valid ?
                        bf(exp2f(fmaf(scores[s][head][pos], LOG2E, -scaled_max))) : bf(0.f);
                }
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

        float rescale[QueryRows], probability_scale[QueryRows];
        uint32_t scale_pair[QueryRows];
        float denominator[4]{};
        #pragma unroll
        for (int s = 0; s < QueryRows; ++s) {
            rescale[s] = group < Heads ? alpha[s][group] : 0.f;
            probability_scale[s] = group < Heads ? beta[s][group] : 1.f;
            const uint32_t rounded = __bfloat16_as_ushort(bf(probability_scale[s]));
            scale_pair[s] = rounded | (rounded << 16);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                pv[i][2 * s] *= rescale[s];
                pv[i][2 * s + 1] *= rescale[s];
            }
        }
        for (int k = 0; k < count; k += 16) {
            uint2 probs[QueryRows]{};
            #pragma unroll
            for (int s = 0; s < QueryRows; ++s) {
                if (group < Heads) {
                    const auto* probabilities_for_head = probabilities[s][group] + k + p;
                    probs[s] = make_uint2(pair(probabilities_for_head), pair(probabilities_for_head + 8));
                }
            }
            if constexpr (Paired) {
                mma_queries(denominator, probs[0], probs[1], 0x3f803f80u, 0x3f803f80u);
            } else {
                mma(denominator, probs[0].x, probs[0].y, 0x3f803f80u, 0x3f803f80u);
            }
            #pragma unroll
            for (int s = 0; s < QueryRows; ++s) {
                if (probability_scale[s] != 1.f) {
                    asm("mul.bf16x2 %0, %0, %2; mul.bf16x2 %1, %1, %2;"
                        : "+r"(probs[s].x), "+r"(probs[s].y) : "r"(scale_pair[s]));
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d = warp * 64 + i * 16;
                const uint2 v = load_matrix_pair(vals[k + (lane & 15)] + d, true);
                const auto e0 = bf16_pair_from_fp8(static_cast<uint16_t>(__byte_perm(v.x, 0, 0x4420)));
                const auto e1 = bf16_pair_from_fp8(static_cast<uint16_t>(__byte_perm(v.y, 0, 0x4420)));
                const auto o0 = bf16_pair_from_fp8(static_cast<uint16_t>(__byte_perm(v.x, 0, 0x4431)));
                const auto o1 = bf16_pair_from_fp8(static_cast<uint16_t>(__byte_perm(v.y, 0, 0x4431)));
                if constexpr (Paired) {
                    mma_queries(pv[2 * i], probs[0], probs[1], e0, e1);
                    mma_queries(pv[2 * i + 1], probs[0], probs[1], o0, o1);
                } else {
                    mma(pv[2 * i], probs[0].x, probs[0].y, e0, e1);
                    mma(pv[2 * i + 1], probs[0].x, probs[0].y, o0, o1);
                }
            }
        }
        // Within a quad, the reference uses the row sum from lane zero.
        #pragma unroll
        for (int s = 0; s < QueryRows; ++s) {
            const float tile_sum = __shfl_sync(0xffffffffu, denominator[2 * s], 0, 4);
            total[s] = total[s] * rescale[s] + tile_sum * probability_scale[s];
        }
        __syncthreads();
        tile = next;
    }
    if (group < Heads) {
        const int qhead = first_q + group;
        #pragma unroll
        for (int s = 0; s < QueryRows; ++s) {
            const int row = first_row + s;
            if (row > final_row) continue;
            const float sum = total[s];
            float* dst = partials;
            if constexpr (Split) {
                dst += ((static_cast<size_t>(row) * QH + qhead) * nb_splits + blockIdx.z) * (D + 2);
                if (warp == 0 && p == 0) {
                    dst[D] = current_max[s][group];
                    dst[D + 1] = sum;
                }
            }
            const float inv = sum > 0.f ? __frcp_rn(sum) : 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = warp * 64 + (i / 2) * 16 + 2 * p + (i % 2);
                if constexpr (Split) {
                    dst[d] = as_float(bf(pv[i][2 * s] * inv));
                    dst[d + 2] = as_float(bf(pv[i][2 * s + 1] * inv));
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
}

namespace draft {
constexpr int WIDTH = 128;
constexpr int QUERY_HEADS = 32;
constexpr int KV_HEADS = 8;
constexpr int ROWS = 9;
constexpr int MAX_SPLITS = 6;  // One sequence, 48 SMs and eight KV heads.
constexpr int TILE_GROUP = 4;
constexpr int PARTIAL = WIDTH + 2;
constexpr float MASKED = -1.0e5f;

__device__ __forceinline__ int split_count(int sequence) {
    return min(MAX_SPLITS, (sequence + TILE_GROUP * TILE - 1) / (TILE_GROUP * TILE));
}

// The drafter uses full-width heads and a bounded ring. The two 32-token
// value paths round their normalized partials independently, matching XQA.
__global__ void attend(const BF* __restrict__ queries, const uint8_t* __restrict__ cache,
    const int* position, BF* __restrict__ output, float* __restrict__ partials) {
    constexpr int width = WIDTH, heads = QUERY_HEADS / KV_HEADS, ring = 4096, window = 2048;
    constexpr int grains_per_token = width / sizeof(uint4);
    constexpr float scale = 0.08838834764831844f;
    const int row = blockIdx.y, kv_head = blockIdx.x;
    const int t = threadIdx.x, warp = t / WARP, lane = t % WARP;
    const int group = lane / 4, p = (lane & 3) * 2;
    const int prefix = *position;
    const int end = prefix + ROWS;
    const int splits = split_count(end), split = blockIdx.z;
    if (split >= splits) return;
    const int first = max(0, prefix + row - (window - 1));
    // XQA assigns 32 query heads per CTA, covering eight adjacent token rows.
    const int cta_first = max(0, prefix + row / 8 * 8 - (window - 1));
    const int tile_start = (cta_first / (TILE_GROUP * TILE) + split) * TILE_GROUP;
    const int q_index = row * QUERY_HEADS + kv_head * heads;
    const size_t qoff = static_cast<size_t>(q_index) * width;
    __shared__ __align__(16) uint8_t keys[TILE][width + 16], values[TILE][width + 16];
    __shared__ __align__(16) BF q[8][width + 8];
    __shared__ float scores[heads][TILE];
    __shared__ BF probability[heads][TILE];
    __shared__ float running_max[heads], hints[4][heads], alpha[heads], beta[heads];
    const auto* qrow = queries + qoff;
    for (int unit = t; unit < 8 * 2 * grains_per_token; unit += THREADS) {
        const int head = unit / (2 * grains_per_token);
        const int dim = (unit % (2 * grains_per_token)) * 8;
        copy_grain(q[head] + dim, qrow + min(head, heads - 1) * width + dim, head < heads ? 16 : 0);
    }
    if (t < heads) running_max[t] = MASKED;
    if (t < 4 * heads) hints[t / heads][t % heads] = MASKED;
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    float accum[2][4][4]{};
    float total = 0.0f;
    for (int tile = tile_start; tile * TILE < end;
         tile += tile % TILE_GROUP == TILE_GROUP - 1 ? (splits - 1) * TILE_GROUP + 1 : 1) {
        const int begin = tile * TILE;
        const int valid_from = max(0, first - begin);
        const int count = min(TILE, end - begin);
        if (valid_from >= count) continue;
        const int padded = (count + 15) & ~15;
        for (int unit = t; unit < padded * grains_per_token; unit += THREADS) {
            const int token = unit / grains_per_token;
            const int dim = (unit % grains_per_token) * sizeof(uint4);
            const int pos = (begin + token) & (ring - 1);
            const auto* src = cache + (kv_head * ring + pos) * (2 * width) + dim;
            const int bytes = token >= valid_from && token < count ? 16 : 0;
            copy_grain(keys[token] + dim, src, bytes);
            copy_grain(values[token] + dim, src + width, bytes);
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        const int first_token = warp * 16;
        if (first_token < count) {
            const int token = first_token + group;
            float a[4]{}, b[4]{};
#pragma unroll 4
            for (int d = 0; d < width; d += 16) {
                const auto qr = load_matrix_pair(q[lane & 7] + d + (lane & 8), false);
                const auto* k0 = reinterpret_cast<const uint16_t*>(keys[token] + d + p);
                const auto* k1 = reinterpret_cast<const uint16_t*>(keys[token + 8] + d + p);
                mma(a, qr.x, qr.y, bf16_pair_from_fp8(k0[0]), bf16_pair_from_fp8(k0[4]));
                mma(b, qr.x, qr.y, bf16_pair_from_fp8(k1[0]), bf16_pair_from_fp8(k1[4]));
            }
            if (group < heads) {
                scores[group][first_token + p] = a[0] * scale;
                scores[group][first_token + p + 1] = a[1] * scale;
                scores[group][first_token + p + 8] = b[0] * scale;
                scores[group][first_token + p + 9] = b[1] * scale;
            }
        }
        __syncthreads();

        const int head = t / 16, c = t % 16;
        if (head < heads) {
            float peak = hints[tile % 4][head];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int token = c + i * 16;
                if (token >= valid_from && token < count) peak = fmaxf(peak, scores[head][token]);
            }
#pragma unroll
            for (int d = 8; d > 0; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffu << (t & 16), peak, d));
            if (c == 0) {
                const float combined = fmaxf(running_max[head], peak);
                alpha[head] = __expf(running_max[head] - combined);
                beta[head] = __expf(peak - combined);
                if (peak != running_max[head]) hints[tile % 4][head] = combined;
                running_max[head] = combined;
            }
            const float scaled_peak = peak * LOG2E;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int token = c + i * 16;
                probability[head][token] = token >= valid_from && token < count
                    ? bf(exp2f(fmaf(scores[head][token], LOG2E, -scaled_peak))) : bf(0.0f);
            }
        }
        __syncthreads();

        const float rescale = group < heads ? alpha[group] : 0.0f;
        const float weight = group < heads ? beta[group] : 1.0f;
        const uint32_t w = __bfloat16_as_ushort(bf(weight));
        const uint32_t weight_pair = w | (w << 16);
        float denominator[4]{};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                accum[half][i][0] *= rescale;
                accum[half][i][1] *= rescale;
            }
        }
#pragma unroll
        for (int k = 0; k < TILE; k += 16) {
            uint32_t a0 = group < heads ? pair(probability[group] + k + p) : 0;
            uint32_t a1 = group < heads ? pair(probability[group] + k + p + 8) : 0;
            mma(denominator, a0, a1, 0x3f803f80u, 0x3f803f80u);
            if (k >= count) continue;
            if (weight != 1.0f) {
                asm("mul.bf16x2 %0, %0, %2; mul.bf16x2 %1, %1, %2;"
                    : "+r"(a0), "+r"(a1) : "r"(weight_pair));
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int d = warp * 32 + i * 16;
                const auto v = load_matrix_pair(values[k + (lane & 15)] + d, true);
                const auto e0 = bf16_pair_from_fp8(static_cast<uint16_t>(__byte_perm(v.x, 0, 0x4420)));
                const auto e1 = bf16_pair_from_fp8(static_cast<uint16_t>(__byte_perm(v.y, 0, 0x4420)));
                const auto o0 = bf16_pair_from_fp8(static_cast<uint16_t>(__byte_perm(v.x, 0, 0x4431)));
                const auto o1 = bf16_pair_from_fp8(static_cast<uint16_t>(__byte_perm(v.y, 0, 0x4431)));
                mma(accum[k / 32][2 * i], a0, a1, e0, e1);
                mma(accum[k / 32][2 * i + 1], a0, a1, o0, o1);
            }
        }
        const float tile_sum = __shfl_sync(0xffffffffu, denominator[0], 0, 4);
        total = total * rescale + tile_sum * weight;
        __syncthreads();
    }

    if (group < heads) {
        const float inv = total > 0.0f ? __frcp_rn(total) : 0.0f;
        auto* out = output + qoff + group * width;
        auto* partial = partials + ((q_index + group) * MAX_SPLITS + split) * PARTIAL;
        if (splits > 1 && warp == 0 && p == 0) {
            partial[width] = running_max[group];
            partial[width + 1] = total;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = warp * 32 + (i / 2) * 16 + 2 * p + (i % 2);
            const BF lo = __hadd(bf(accum[0][i][0] * inv), bf(accum[1][i][0] * inv));
            const BF hi = __hadd(bf(accum[0][i][1] * inv), bf(accum[1][i][1] * inv));
            if (splits > 1) {
                partial[d] = as_float(lo);
                partial[d + 2] = as_float(hi);
            } else {
                out[d] = lo;
                out[d + 2] = hi;
            }
        }
    }
}

__global__ void combine(const float* __restrict__ partials, const int* position,
    BF* __restrict__ output) {
    const int splits = split_count(*position + ROWS);
    if (splits <= 1) return;
    const int d = threadIdx.x;
    const auto* parts = partials + blockIdx.x * MAX_SPLITS * PARTIAL;
    float max_score = MASKED;
    for (int i = 0; i < splits; ++i) max_score = fmaxf(max_score, parts[i * PARTIAL + WIDTH]);
    float total[2]{}, sums[2]{};
    for (int i = 0; i < splits; ++i) {
        const auto* part = parts + i * PARTIAL;
        const float weight = part[WIDTH + 1] * __expf(part[WIDTH] - max_score);
        total[i % 2] += weight;
        sums[i % 2] = __fadd_rn(sums[i % 2], __fmul_rn(part[d], weight));
    }
    const float inv = __frcp_rn(total[0] + total[1]);
    output[blockIdx.x * WIDTH + d] = __hadd(bf(sums[0] * inv), bf(sums[1] * inv));
}
}  // namespace draft

template<int RequestRows = 0>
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
    int output_head = q;
    if constexpr (RequestRows != 0) {
        constexpr int PackedRows = 9;
        const int request = q / (QH * RequestRows);
        output_head += request * (PackedRows - RequestRows) * QH;
    }
    const int index = output_head * D + d;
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

struct RopeRounding {
    int position;
    uint16_t lane;
    uint16_t bits;
};

// The pinned Torch CPU trigonometric path crosses a BF16 rounding boundary
// at these entries for the fixed 64-wide text table and theta of 10^7.
constexpr int FIRST_ROPE_ROUNDING_POSITION = 3269;
__constant__ RopeRounding reference_rope_rounding[] = {
    {FIRST_ROPE_ROUNDING_POSITION, 47, 0x3f7d},
    {35114, 42, 0x3f78},
    {70308, 5, 0xbe17},
    {74273, 47, 0x3f6c},
    {100102, 24, 0x3f58},
    {108237, 51, 0x3f75},
    {138286, 15, 0xbf7e},
    {152915, 40, 0xbf7b},
    {161716, 1, 0xbeda},
    {180182, 34, 0x3e92},
    {181137, 1, 0x3ef8},
    {183292, 9, 0xbf7e},
    {185267, 7, 0xbea7},
    {193259, 2, 0x3f67},
    {195643, 12, 0x3f08},
    {211556, 58, 0x3ed8},
    {224219, 23, 0xbefd},
    {228838, 16, 0xbf7e},
    {238793, 35, 0xbf79},
    {239002, 29, 0x3f7e},
    {242314, 21, 0x3f7e},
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

__global__ void match_reference_rope_rounding(BF* table, int positions) {
    const auto adjustment = reference_rope_rounding[threadIdx.x];
    if (adjustment.position < positions) {
        table[adjustment.position * 64 + adjustment.lane] =
            __ushort_as_bfloat16(adjustment.bits);
    }
}

}  // namespace

extern "C" int qwen38_branch_page_table(const int32_t* table, const int32_t* lengths,
    int stride, int first_shadow, int32_t* shadow, void* stream) {
    branch_page_table<<<(stride + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        table, lengths, stride, first_shadow, shadow);
    return cudaGetLastError();
}

extern "C" int qwen38_branch_copy_prefix(void* kv, const int32_t* table, const int32_t* lengths,
    int first_shadow, void* stream) {
    constexpr int blocks = PAGE * (2 * D / sizeof(uint4)) / THREADS;
    branch_copy_prefix<<<dim3(blocks, KVH), THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint8_t*>(kv), table, lengths, first_shadow);
    return cudaGetLastError();
}

extern "C" int qwen38_branch_commit(void* kv, const int32_t* table, int prefix,
    int count, int first_shadow, void* stream) {
    const int blocks = (count * static_cast<int>(2 * D / sizeof(uint4)) + THREADS - 1) / THREADS;
    branch_commit<<<dim3(blocks, KVH), THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint8_t*>(kv), table, prefix, count, first_shadow);
    return cudaGetLastError();
}

extern "C" int qwen38_dflash2_attend(const void* query, const uint8_t* cache, const int* position,
    void* output, float* partials, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    draft::attend<<<dim3(draft::KV_HEADS, draft::ROWS, draft::MAX_SPLITS), THREADS, 0, s>>>(
        static_cast<const BF*>(query), cache, position, static_cast<BF*>(output), partials);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    draft::combine<<<draft::ROWS * draft::QUERY_HEADS, draft::WIDTH, 0, s>>>(
        partials, position, static_cast<BF*>(output));
    return cudaGetLastError();
}

extern "C" int qwen38_prepare_attention(const void* qkv, const void* q_weight, const void* k_weight,
                                 const void* cos_sin, const int32_t* pages, int page_stride,
                                 const int32_t* lengths, void* q, void* gate, void* kv,
                                 void* debug_k, int rows, void* stream) {
    if (rows <= 0 || rows > MAX_ROWS || page_stride < 0 || page_stride > MAX_CONTEXT / PAGE) {
        return cudaErrorInvalidValue;
    }
    prepare_kernel<false><<<dim3(QH + KVH, rows), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const BF*>(qkv), static_cast<const BF*>(q_weight),
        static_cast<const BF*>(k_weight), static_cast<const BF*>(cos_sin),
        pages, page_stride, lengths, 0, static_cast<BF*>(q), static_cast<BF*>(gate),
        static_cast<uint8_t*>(kv), static_cast<BF*>(debug_k));
    return cudaGetLastError();
}

extern "C" int qwen38_prepare_attention_prefill(
    const void* qkv, const void* q_weight, const void* k_weight, const void* cos_sin,
    const int32_t* pages, int prefix, void* q, void* gate, void* kv, void* debug_k,
    int rows, void* stream) {
    if (rows < 1 || rows > qwen38_prefill::MAX_ROWS || prefix < 0 || prefix > MAX_CONTEXT - rows) {
        return cudaErrorInvalidValue;
    }
    const auto s = static_cast<cudaStream_t>(stream);
    if (rows * KVH < 16) {
        prepare_kernel<true><<<dim3(QH + KVH, rows), THREADS, 0, s>>>(
            static_cast<const BF*>(qkv), static_cast<const BF*>(q_weight),
            static_cast<const BF*>(k_weight), static_cast<const BF*>(cos_sin),
            pages, 0, nullptr, prefix, static_cast<BF*>(q), static_cast<BF*>(gate),
            static_cast<uint8_t*>(kv), static_cast<BF*>(debug_k));
    } else {
        prepare_prompt_heads<<<dim3((QH + KVH) / (THREADS / WARP), rows), THREADS, 0, s>>>(
            static_cast<const BF*>(qkv), static_cast<const BF*>(q_weight),
            static_cast<const BF*>(k_weight), static_cast<const BF*>(cos_sin),
            pages, prefix, static_cast<BF*>(q), static_cast<BF*>(gate),
            static_cast<uint8_t*>(kv), static_cast<BF*>(debug_k));
    }
    return cudaGetLastError();
}

extern "C" int qwen38_paged_attention(const void* q, const void* gate, const void* kv,
                                    const int32_t* pages, int page_stride, const int32_t* lengths,
                                    void* output, void* debug_out, float* partials, int rows,
                                    int splits, int context, void* stream) {
    if (rows <= 0 || rows > MAX_ROWS || splits <= 0 || splits > MAX_SPLITS ||
        context <= 0 || context > MAX_CONTEXT ||
        page_stride < 0 || page_stride > MAX_CONTEXT / PAGE) {
        return cudaErrorInvalidValue;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    const auto* qq = static_cast<const BF*>(q);
    const auto* gg = static_cast<const BF*>(gate);
    const auto* cc = static_cast<const uint8_t*>(kv);
    auto* oo = static_cast<BF*>(output);
    auto* dbg = static_cast<BF*>(debug_out);
    const int sequences = page_stride == 0 ? 1 : rows;
    const bool overlap = sequences * context <= L2_BYTES / (KVH * 2 * D);
    if (splits > 1) {
        const dim3 grid(KVH, rows, splits);
        if (page_stride == 0 && rows > 1) {
            // Chronological rows with stride zero use the same page table.
            // The paired kernel applies each row's own causal length.
            const dim3 paired_grid(KVH, (rows + 1) / 2, splits);
            // Seven verification rows give the copy pipeline enough work
            // to hide tile loads even when the active KV exceeds L2.
            if (overlap || rows >= 7) {
                attention_tile_kernel<GROUP, true, true, true><<<paired_grid, THREADS, 0, st>>>(
                    qq, gg, cc, pages, page_stride, lengths, oo, dbg, partials, rows, 0);
            } else {
                attention_tile_kernel<GROUP, true, false, true><<<paired_grid, THREADS, 0, st>>>(
                    qq, gg, cc, pages, page_stride, lengths, oo, dbg, partials, rows, 0);
            }
        } else if (overlap) {
            attention_tile_kernel<GROUP, true, true><<<grid, THREADS, 0, st>>>(
                qq, gg, cc, pages, page_stride, lengths, oo, dbg, partials, rows, 0);
        } else {
            attention_tile_kernel<GROUP, true, false><<<grid, THREADS, 0, st>>>(
                qq, gg, cc, pages, page_stride, lengths, oo, dbg, partials, rows, 0);
        }
        const int err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        join_splits<><<<rows * QH, D, 0, st>>>(partials, splits, gg, oo, dbg);
    } else if (sequences == 1 && context <= 128) {
        attention_tile_kernel<1, false, true><<<dim3(QH, rows), THREADS, 0, st>>>(
            qq, gg, cc, pages, page_stride, lengths, oo, dbg, partials, rows, 0);
    } else if (overlap) {
        attention_tile_kernel<GROUP, false, true><<<dim3(KVH, rows), THREADS, 0, st>>>(
            qq, gg, cc, pages, page_stride, lengths, oo, dbg, partials, rows, 0);
    } else {
        attention_tile_kernel<GROUP, false, false><<<dim3(KVH, rows), THREADS, 0, st>>>(
            qq, gg, cc, pages, page_stride, lengths, oo, dbg, partials, rows, 0);
    }
    return cudaGetLastError();
}

extern "C" int qwen38_grouped_verifier_attention(
    const void* q, const void* gate, const void* kv, const int32_t* tables, int stride,
    const int32_t* lengths, void* output, float* partials, int requests, int width,
    int context, uint32_t slot_order, void* stream) {
    if ((width != 7 && width != 2) || requests < 2 || requests > 6 ||
        stride < 1 || stride > MAX_CONTEXT / PAGE ||
        context < 1 || context > MAX_CONTEXT) return cudaErrorInvalidValue;

    const int rows = requests * width;
    const int splits = min(MAX_SPLITS, (context + 255) / 256);
    if (splits <= 1) return cudaErrorInvalidValue;
    const auto st = static_cast<cudaStream_t>(stream);
    const auto* qq = static_cast<const BF*>(q);
    const auto* gg = static_cast<const BF*>(gate);
    const auto* cc = static_cast<const uint8_t*>(kv);
    auto* out = static_cast<BF*>(output);
    const dim3 grid(KVH, requests * ((width + 1) / 2), splits);
    if (width == 7) {
        attention_tile_kernel<GROUP, true, true, true, false, 7><<<grid, THREADS, 0, st>>>(
            qq, gg, cc, tables, stride, lengths, out, nullptr, partials, rows, slot_order);
        const auto launched = cudaGetLastError();
        if (launched != cudaSuccess) return launched;
        join_splits<7><<<rows * QH, D, 0, st>>>(partials, splits, gg, out, nullptr);
    } else {
        if (context <= L2_BYTES / (KVH * 2 * D)) {
            attention_tile_kernel<GROUP, true, true, true, false, 2><<<grid, THREADS, 0, st>>>(
                qq, gg, cc, tables, stride, lengths, out, nullptr, partials, rows, slot_order);
        } else {
            attention_tile_kernel<GROUP, true, false, true, false, 2><<<grid, THREADS, 0, st>>>(
                qq, gg, cc, tables, stride, lengths, out, nullptr, partials, rows, slot_order);
        }
        const auto launched = cudaGetLastError();
        if (launched != cudaSuccess) return launched;
        join_splits<2><<<rows * QH, D, 0, st>>>(partials, splits, gg, out, nullptr);
    }
    return cudaGetLastError();
}

extern "C" int qwen38_attention_rope(void* out, int positions, void* stream) {
    if (positions <= 0 || positions > MAX_CONTEXT) return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(stream);
    auto* table = static_cast<BF*>(out);
    rope_kernel<<<(positions * 32 + 255) / 256, 256, 0, s>>>(table, positions);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess || positions <= FIRST_ROPE_ROUNDING_POSITION) return status;
    constexpr auto count = sizeof(reference_rope_rounding) / sizeof(RopeRounding);
    match_reference_rope_rounding<<<1, count, 0, s>>>(table, positions);
    return cudaGetLastError();
}

namespace {

constexpr float PREFILL_SCALE = QK_SCALE * LOG2E;
constexpr uint32_t ONE_PAIR = 0x3f803f80u;

__device__ __forceinline__ float soft_exp(float x) {
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float soft_log(float x) {
    float out;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float soft_rcp(float x) {
    float out;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ void prompt_mma(float (&acc)[4], uint4 a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ void probability_sum(float (&denom)[2], uint4 p) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,_,%1,_}, {%2,%3,%4,%5}, {%6,%6}, {%0,0f00000000,%1,0f00000000};"
                 : "+f"(denom[0]), "+f"(denom[1])
                 : "r"(p.x), "r"(p.y), "r"(p.z), "r"(p.w), "r"(ONE_PAIR));
}

__device__ __forceinline__ uint32_t prob_pack(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

// Each byte occupies the low bits of a BF16 lane before exponent rebias.
// Multiplication retains E4M3 subnormals without a branch.
__device__ __forceinline__ uint32_t expand_pair(uint16_t bits) {
    const uint32_t lanes = __byte_perm(bits, 0, 0x4140);
    uint32_t out = ((lanes & 0x00800080u) << 8) | ((lanes & 0x007f007fu) << 4);
    asm("mul.bf16x2 %0, %0, %1;" : "+r"(out) : "r"(0x7b807b80u));
    return out;
}

template <typename T>
__device__ __forceinline__ T* tile_ptr(T* ptr, int row, int col) {
    constexpr int Grain = sizeof(uint4) / sizeof(T);
    const int swizzled_col = col ^ ((row & 7) * Grain);
    return ptr + (row * D + swizzled_col);
}

template <bool Transposed = false>
__device__ __forceinline__ uint4 load_bf16_fragment(BF* tile, int warp_row, int kd, int lane) {
    const auto* p = tile_ptr(tile, warp_row + (lane & 15), kd + (lane >> 4) * 8);
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    uint4 r;
    if constexpr (Transposed) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(addr));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(addr));
    }
    return r;
}

template <int Threads>
__device__ __forceinline__ void expand_tile(BF* dst, uint8_t* src) {
    constexpr int Grains = D / sizeof(uint4);
    const int col = (threadIdx.x % Grains) * sizeof(uint4);
    #pragma unroll
    for (int r = threadIdx.x / Grains; r < TILE; r += Threads / Grains) {
        const uint4 bytes = *reinterpret_cast<const uint4*>(tile_ptr(src, r, col));
        const uint4 lo = make_uint4(expand_pair(bytes.x), expand_pair(bytes.x >> 16),
                                   expand_pair(bytes.y), expand_pair(bytes.y >> 16));
        const uint4 hi = make_uint4(expand_pair(bytes.z), expand_pair(bytes.z >> 16),
                                   expand_pair(bytes.w), expand_pair(bytes.w >> 16));
        *reinterpret_cast<uint4*>(tile_ptr(dst, r, col)) = lo;
        *reinterpret_cast<uint4*>(tile_ptr(dst, r, col + 8)) = hi;
    }
}

template <int Threads>
__device__ __forceinline__ void copy_kv_tile(
    uint8_t* smem, const uint8_t* cache, const int32_t* pages, int head,
    int start, int end, int offset) {
    constexpr int Grains = D / sizeof(uint4);
    const int col = (threadIdx.x % Grains) * sizeof(uint4);
    #pragma unroll
    for (int row = threadIdx.x / Grains; row < TILE; row += Threads / Grains) {
        const int pos = start + row;
        const int page = pos < end ? pages[pos / PAGE] : 0;
        const uint8_t* src = cache + kv_offset(page, head, pos % PAGE) + offset + col;
        copy_grain(tile_ptr(smem, row, col), src, pos < end ? 16 : 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ size_t packed_q_offset(int packed, int kv_head) {
    return (static_cast<size_t>(packed / GROUP) * QH + kv_head * GROUP + packed % GROUP) * D;
}

struct PrefillInput {
    const BF* q;
    const BF* gate;
    const uint8_t* cache;
    const int32_t* pages;
    int prefix;
    BF* output;
    BF* raw;
    BF* partial;
    float* lse;
    int rows;
    int chunk;
    int splits;
};

__device__ __forceinline__ size_t partial_index(int packed, int kv_head, int split, int splits) {
    return (static_cast<size_t>(packed / GROUP) * splits + split) * QH
           + kv_head * GROUP + packed % GROUP;
}

__device__ __forceinline__ void write_result(
    const PrefillInput& args, int packed, int kv_head, int split, int dim, float lo, float hi) {
    const auto value = __floats2bfloat162_rn(lo, hi);
    if (args.splits > 1) {
        const size_t at = partial_index(packed, kv_head, split, args.splits) * D + dim;
        *reinterpret_cast<__nv_bfloat162*>(args.partial + at) = value;
    } else {
        const size_t at = packed_q_offset(packed, kv_head) + dim;
        const auto gain = *reinterpret_cast<const __nv_bfloat162*>(args.gate + at);
        *reinterpret_cast<__nv_bfloat162*>(args.output + at) = __hmul2(value, gain);
        if (args.raw) *reinterpret_cast<__nv_bfloat162*>(args.raw + at) = value;
    }
}

template <bool Short>
constexpr size_t prompt_shared_bytes() {
    // Four short-query warps merge their output in the same memory used for
    // the input tiles. The regular kernel expands K and V into a shared BF16 tile.
    constexpr size_t reduction = (4 * 16 * D + 4 * 16 * 2) * sizeof(float);
    constexpr size_t staged = 64 * D * sizeof(BF) + 2 * TILE * D + TILE * D * sizeof(BF);
    return Short ? reduction : staged;
}

template <bool Short>
__global__ void prompt_attention(const __grid_constant__ PrefillInput args) {
    constexpr int QTile = Short ? 16 : 64;
    constexpr int Threads = THREADS;
    constexpr bool Repack = !Short;
    constexpr int KFragments = Short ? 1 : TILE / 16;
    const int warp = threadIdx.x / WARP;
    const int lane = threadIdx.x % WARP;
    const int pair_dim = (lane & 3) * 2;
    const int first_q = blockIdx.x * QTile;
    const int kv_head = blockIdx.y;
    const int split = blockIdx.z;
    const int prefix = args.prefix;
    const int packed_end = min(first_q + QTile, args.rows * GROUP);
    const int tile_end = prefix + (packed_end - 1) / GROUP + 1;
    const int begin = split * args.chunk;
    const int end = min(tile_end, begin + args.chunk);
    const int warp_row = Short ? 0 : warp * 16;
    const int first_k = Short ? warp * 16 : 0;
    const int my_q = first_q + warp_row + lane / 4;
    const int my_q1 = my_q + 8;
    const int q_until[2] = {prefix + my_q / GROUP, prefix + my_q1 / GROUP};
    const int full_until = prefix + first_q / GROUP + 1;
    extern __shared__ __align__(16) uint8_t work[];
    BF* qtile = reinterpret_cast<BF*>(work);
    uint8_t* keys = work + QTile * D * sizeof(BF);
    uint8_t* values = keys + TILE * D;
    [[maybe_unused]] BF* expanded = reinterpret_cast<BF*>(values + TILE * D);

    // A sub-tile of cached-prefix queries can be fully masked in a later split.
    // Publish an empty state without issuing page loads for it.
    if (begin >= end) {
        for (int i = threadIdx.x; i < (packed_end - first_q) * D; i += Threads) {
            const int packed = first_q + i / D;
            const size_t at = partial_index(packed, kv_head, split, args.splits);
            args.partial[at * D + i % D] = bf(0.f);
            if (i % D == 0) args.lse[at] = -CUDART_INF_F;
        }
        return;
    }
    for (int r = warp; r < QTile; r += Threads / WARP) {
        const int packed = first_q + r;
        const int dim = lane * (sizeof(uint4) / sizeof(BF));
        const size_t at = packed_q_offset(min(packed, packed_end - 1), kv_head);
        copy_grain(tile_ptr(qtile, r, dim), args.q + at + dim, packed < packed_end ? 16 : 0);
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    float output[D / 16][2][4]{};
    float max_score[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float denom[2] = {1.f, 1.f};

    copy_kv_tile<Threads>(keys, args.cache, args.pages, kv_head, begin, end, 0);
    for (int base = begin; base < end; base += TILE) {
        const bool next = base + TILE < end;
        copy_kv_tile<Threads>(values, args.cache, args.pages, kv_head, base, end, D);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if constexpr (Repack) {
            expand_tile<Threads>(expanded, keys);
            __syncthreads();
            if (next) copy_kv_tile<Threads>(keys, args.cache, args.pages, kv_head, base + TILE, end, 0);
        }

        float scores[KFragments][2][4]{};
        #pragma unroll
        for (int kd = 0; kd < D / 16; ++kd) {
            const uint4 a = load_bf16_fragment(qtile, warp_row, kd * 16, lane);
            #pragma unroll
            for (int k = 0; k < KFragments; ++k) {
                if constexpr (Repack) {
                    const uint4 b = load_bf16_fragment(expanded, first_k + k * 16, kd * 16, lane);
                    prompt_mma(scores[k][0], a, make_uint2(b.x, b.z));
                    prompt_mma(scores[k][1], a, make_uint2(b.y, b.w));
                } else {
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const int r = first_k + k * 16 + n * 8 + lane / 4;
                        const auto* ptr = tile_ptr(keys, r, kd * 16 + pair_dim);
                        const uint2 b = make_uint2(expand_pair(*reinterpret_cast<const uint16_t*>(ptr)),
                                                   expand_pair(*reinterpret_cast<const uint16_t*>(ptr + 8)));
                        prompt_mma(scores[k][n], a, b);
                    }
                }
            }
        }
        __syncthreads();
        if constexpr (!Repack) {
            if (next) copy_kv_tile<Threads>(keys, args.cache, args.pages, kv_head, base + TILE, end, 0);
        }
        const bool mask = base + TILE > min(full_until, end);
        uint4 weights[KFragments];
        float scale[2];
        #pragma unroll
        for (int row = 0; row < 2; ++row) {
            const float prev = max_score[row];
            #pragma unroll
            for (int k = 0; k < KFragments; ++k) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int col = base + first_k + k * 16 + n * 8 + pair_dim;
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        if (mask && col + j > min(q_until[row], end - 1)) {
                            scores[k][n][row * 2 + j] = -CUDART_INF_F;
                        }
                        max_score[row] = fmaxf(max_score[row], scores[k][n][row * 2 + j]);
                    }
                }
            }
            max_score[row] = fmaxf(max_score[row], __shfl_xor_sync(0xffffffffu, max_score[row], 2));
            max_score[row] = fmaxf(max_score[row], __shfl_xor_sync(0xffffffffu, max_score[row], 1));
            const float scaled = fmaxf(max_score[row] * PREFILL_SCALE, -FLT_MAX);
            scale[row] = soft_exp(fmaf(prev, PREFILL_SCALE, -scaled));
            denom[row] *= scale[row];
            #pragma unroll
            for (int k = 0; k < KFragments; ++k) {
                const uint32_t p0 = prob_pack(
                    soft_exp(fmaf(scores[k][0][row * 2], PREFILL_SCALE, -scaled)),
                    soft_exp(fmaf(scores[k][0][row * 2 + 1], PREFILL_SCALE, -scaled)));
                const uint32_t p1 = prob_pack(
                    soft_exp(fmaf(scores[k][1][row * 2], PREFILL_SCALE, -scaled)),
                    soft_exp(fmaf(scores[k][1][row * 2 + 1], PREFILL_SCALE, -scaled)));
                if (row == 0) {
                    weights[k].x = p0;
                    weights[k].z = p1;
                } else {
                    weights[k].y = p0;
                    weights[k].w = p1;
                }
            }
        }
        #pragma unroll
        for (int d = 0; d < D / 16; ++d) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                output[d][i][0] *= scale[0];
                output[d][i][1] *= scale[0];
                output[d][i][2] *= scale[1];
                output[d][i][3] *= scale[1];
            }
        }
        if (next) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        if constexpr (Repack) {
            expand_tile<Threads>(expanded, values);
            __syncthreads();
        }
        #pragma unroll
        for (int k = 0; k < KFragments; ++k) {
            probability_sum(denom, weights[k]);
            if (base + first_k + k * 16 < end) {
                #pragma unroll
                for (int d = 0; d < D / 16; ++d) {
                    if constexpr (Repack) {
                        const uint4 b = load_bf16_fragment<true>(expanded, first_k + k * 16, d * 16, lane);
                        prompt_mma(output[d][0], weights[k], make_uint2(b.x, b.y));
                        prompt_mma(output[d][1], weights[k], make_uint2(b.z, b.w));
                    } else {
                        const auto* ptr = tile_ptr(values, first_k + k * 16 + (lane & 15), d * 16);
                        const uint2 operands = load_matrix_pair(ptr, true);
                        const uint2 even = make_uint2(
                            expand_pair(static_cast<uint16_t>(__byte_perm(operands.x, 0, 0x4420))),
                            expand_pair(static_cast<uint16_t>(__byte_perm(operands.y, 0, 0x4420))));
                        const uint2 odd = make_uint2(
                            expand_pair(static_cast<uint16_t>(__byte_perm(operands.x, 0, 0x4431))),
                            expand_pair(static_cast<uint16_t>(__byte_perm(operands.y, 0, 0x4431))));
                        prompt_mma(output[d][0], weights[k], even);
                        prompt_mma(output[d][1], weights[k], odd);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Small-query FA2 tiles distribute keys across four warps. Merge their
    // unnormalized FP32 accumulators before the BF16 output conversion.
    if constexpr (Short) {
        __syncthreads();
        float* partial = reinterpret_cast<float*>(work);
        auto* md = reinterpret_cast<float2*>(partial + 4 * 16 * D);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = lane / 4 + j * 8;
            if (pair_dim == 0) md[warp * 16 + r] = make_float2(max_score[j] * PREFILL_SCALE, denom[j]);
            #pragma unroll
            for (int d = 0; d < D / 16; ++d) {
                float* dst = partial + (warp * 16 + r) * D + d * 16 + 2 * pair_dim;
                dst[0] = output[d][0][2 * j];
                dst[1] = output[d][1][2 * j];
                dst[2] = output[d][0][2 * j + 1];
                dst[3] = output[d][1][2 * j + 1];
            }
        }
        __syncthreads();
        for (int i = threadIdx.x * 2; i < (packed_end - first_q) * D; i += Threads * 2) {
            const int r = i / D;
            float m = -CUDART_INF_F, d = 1.f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 state = md[k * 16 + r];
                const float prev = m;
                m = fmaxf(m, state.x);
                d = d * soft_exp(fmaxf(prev - m, -CUDART_INF_F)) +
                    state.y * soft_exp(fmaxf(state.x - m, -CUDART_INF_F));
            }
            float lo = 0.f, hi = 0.f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float factor = soft_exp(fmaxf(md[k * 16 + r].x - m, -CUDART_INF_F));
                lo = fmaf(partial[k * 16 * D + i], factor, lo);
                hi = fmaf(partial[k * 16 * D + i + 1], factor, hi);
            }
            const float rcp = m != -CUDART_INF_F ? soft_rcp(d) : 0.f;
            write_result(args, first_q + r, kv_head, split, i % D, lo * rcp, hi * rcp);
            if (args.splits > 1 && i % D == 0) {
                args.lse[partial_index(first_q + r, kv_head, split, args.splits)] = m + soft_log(d);
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int packed = r ? my_q1 : my_q;
            if (packed >= packed_end) continue;
            const float rcp = max_score[r] != -CUDART_INF_F ? soft_rcp(denom[r]) : 0.f;
            if (args.splits > 1 && pair_dim == 0) {
                const size_t idx = partial_index(packed, kv_head, split, args.splits);
                args.lse[idx] = soft_log(denom[r]) + max_score[r] * PREFILL_SCALE;
            }
            #pragma unroll
            for (int d = 0; d < D / 16; ++d) {
                if constexpr (Repack) {
                    const int dim = d * 16 + pair_dim;
                    write_result(args, packed, kv_head, split, dim,
                                 output[d][0][2 * r] * rcp, output[d][0][2 * r + 1] * rcp);
                    write_result(args, packed, kv_head, split, dim + 8,
                                 output[d][1][2 * r] * rcp, output[d][1][2 * r + 1] * rcp);
                } else {
                    const int dim = d * 16 + 2 * pair_dim;
                    write_result(args, packed, kv_head, split, dim,
                                 output[d][0][2 * r] * rcp, output[d][1][2 * r] * rcp);
                    write_result(args, packed, kv_head, split, dim + 2,
                                 output[d][0][2 * r + 1] * rcp, output[d][1][2 * r + 1] * rcp);
                }
            }
        }
    }
}

struct MergeState {
    float lo, hi, m, d;

    __device__ __forceinline__ void merge(float2 v, float weight) {
        const float prev = m;
        m = fmaxf(m, weight);
        const float a = soft_exp(fmaxf(prev - m, -CUDART_INF_F));
        const float b = soft_exp(fmaxf(weight - m, -CUDART_INF_F));
        d = d * a + b;
        lo = lo * a + v.x * b;
        hi = hi * a + v.y * b;
    }

    __device__ __forceinline__ float2 value() const {
        const float rcp = d > 0.f ? __fdividef(1.f, d) : 0.f;
        return make_float2(lo * rcp, hi * rcp);
    }
};

__global__ void merge_prompt_splits(const __grid_constant__ PrefillInput args) {
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int dim = threadIdx.x * 2;
    const size_t first = static_cast<size_t>(row) * args.splits * QH + head;
    MergeState final{0.f, 0.f, -CUDART_INF_F, 1.f};
    #pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        if (args.splits <= 4) {
            if (lane < args.splits) {
                const size_t idx = first + lane * QH;
                const auto* value = reinterpret_cast<const __nv_bfloat162*>(args.partial + idx * D + dim);
                final.merge(__bfloat1622float2(*value), args.lse[idx]);
            }
            continue;
        }
        MergeState block{0.f, 0.f, -CUDART_INF_F, 1.f};
        for (int k = lane; k < args.splits; k += 4) {
            const size_t idx = first + k * QH;
            const auto* value = reinterpret_cast<const __nv_bfloat162*>(args.partial + idx * D + dim);
            block.merge(__bfloat1622float2(*value), args.lse[idx]);
        }
        const auto out = block.value();
        const auto round = __floats2bfloat162_rn(out.x, out.y);
        final.merge(__bfloat1622float2(round), block.m + soft_log(block.d));
    }
    const float2 out = final.value();
    const auto result = __floats2bfloat162_rn(out.x, out.y);
    const size_t idx = (row * QH + head) * D + dim;
    const auto gain = *reinterpret_cast<const __nv_bfloat162*>(args.gate + idx);
    *reinterpret_cast<__nv_bfloat162*>(args.output + idx) = __hmul2(result, gain);
    if (args.raw) *reinterpret_cast<__nv_bfloat162*>(args.raw + idx) = result;
}

template <bool Short>
cudaError_t configure_prompt() {
    return cudaFuncSetAttribute(prompt_attention<Short>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               prompt_shared_bytes<Short>());
}

template <bool Short>
void run_prompt(const PrefillInput& args, cudaStream_t stream) {
    const int group_rows = args.rows * GROUP;
    constexpr int QTile = Short ? 16 : 64;
    const dim3 grid((group_rows + QTile - 1) / QTile, KVH, args.splits);
    prompt_attention<Short>
        <<<grid, THREADS, prompt_shared_bytes<Short>(), stream>>>(args);
}

}  // namespace

extern "C" int qwen38_configure_paged_prefill() {
    if (auto status = configure_prompt<true>(); status != cudaSuccess) return static_cast<int>(status);
    return static_cast<int>(configure_prompt<false>());
}

extern "C" int qwen38_paged_prefill(
    const void* q, const void* gate, const void* cache, const int32_t* pages,
    void* output, void* raw, void* partial, float* lse,
    int rows, int prefix, int chunk, int splits, void* stream) {
    constexpr int MaxSplits = 2 * MAX_SPLITS;
    if (rows < 1 || rows > qwen38_prefill::MAX_ROWS || prefix < 0 || prefix > MAX_CONTEXT - rows
        || chunk < PAGE || chunk > MAX_CONTEXT || chunk % PAGE
        || splits < 1 || splits > MaxSplits || splits != (prefix + rows - 1) / chunk + 1
        || (splits > 1 && (!partial || !lse))) {
        return cudaErrorInvalidValue;
    }
    const PrefillInput args{static_cast<const BF*>(q), static_cast<const BF*>(gate),
                            static_cast<const uint8_t*>(cache), pages, prefix, static_cast<BF*>(output),
                            static_cast<BF*>(raw), static_cast<BF*>(partial), lse, rows,
                            splits == 1 ? prefix + rows : chunk, splits};
    const auto s = static_cast<cudaStream_t>(stream);
    if (rows <= 2) run_prompt<true>(args, s);
    else run_prompt<false>(args, s);
    if (auto status = cudaGetLastError(); status != cudaSuccess) return static_cast<int>(status);
    if (splits > 1) merge_prompt_splits<<<dim3(rows, QH), D / 2, 0, s>>>(args);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int qwen38_tree_page_table(
    const int32_t* live, int32_t* scratch, const int* lengths,
    int first_page, int stride, int rows, void* stream) {
    if (stride <= 0 || stride > MAX_CONTEXT / PAGE || rows < 1 || rows > 32) {
        return cudaErrorInvalidValue;
    }
    tree_tables<<<dim3((stride + 255) / 256, rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        live, scratch, lengths, first_page, stride);
    return cudaGetLastError();
}

extern "C" int qwen38_tree_attention(
    const BF* qkv, const BF* q_weight, const BF* k_weight, const BF* rope,
    const int32_t* live_table, const int32_t* tree_table, int stride,
    const int32_t* lengths, const int32_t* parents,
    BF* q, BF* gate, uint8_t* cache, BF* output, float* partials,
    int rows, int splits, void* stream) {
    if (rows < 1 || rows > 32 || stride < 1 || stride > MAX_CONTEXT / PAGE ||
        splits < 1 || splits > MAX_SPLITS) return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    prepare_kernel<false, true><<<dim3(QH + KVH, rows), THREADS, 0, s>>>(
        qkv, q_weight, k_weight, rope, tree_table, stride, lengths, 0, q, gate, cache, nullptr);
    const auto prepared = cudaGetLastError();
    if (prepared != cudaSuccess) return prepared;

    constexpr int blocks = 2 * PAGE * (2 * D / sizeof(uint4)) / THREADS;
    tree_ancestry_kv<<<dim3(blocks, KVH, rows), THREADS, 0, s>>>(
        cache, live_table, tree_table, lengths, parents, stride);
    const auto assembled = cudaGetLastError();
    if (assembled != cudaSuccess) return assembled;

    attention_tile_kernel<GROUP, true, true, true, true>
        <<<dim3(KVH, (rows + 1) / 2, splits), THREADS, 0, s>>>(
            q, gate, cache, tree_table, stride, lengths, output, nullptr, partials, rows, 0);
    const auto shared = cudaGetLastError();
    if (shared != cudaSuccess) return shared;
    attention_tile_kernel<GROUP, true, false, false, true>
        <<<dim3(KVH, rows, splits), THREADS, 0, s>>>(
            q, gate, cache, tree_table, stride, lengths, output, nullptr, partials, rows, 0);
    const auto private_tail = cudaGetLastError();
    if (private_tail != cudaSuccess) return private_tail;
    join_splits<><<<rows * QH, D, 0, s>>>(partials, splits, gate, output, nullptr);
    return cudaGetLastError();
}

namespace {

struct TreeCachePath {
    int rows[MAX_ROWS];
};

__global__ void commit_tree_cache(
    uint8_t* cache, const int32_t* live, int first_page, int prefix, int accepted,
    const __grid_constant__ TreeCachePath path) {
    constexpr int vectors = 2 * D / sizeof(uint4);
    const int element = blockIdx.x * blockDim.x + threadIdx.x;
    const int index = element / vectors;
    if (index >= accepted) return;
    const int head = blockIdx.y;
    const int position = prefix + index;
    const int page = position / PAGE;
    const int source = first_page + 2 * path.rows[index] + page - prefix / PAGE;
    const size_t from = kv_offset(source, head, position % PAGE);
    const size_t into = kv_offset(live[page], head, position % PAGE);
    reinterpret_cast<uint4*>(cache + into)[element % vectors] =
        reinterpret_cast<const uint4*>(cache + from)[element % vectors];
}

}  // namespace

extern "C" int qwen38_tree_cache_commit(
    uint8_t* cache, const int32_t* live, int first_page, int prefix, int accepted,
    const int* nodes, void* stream) {
    if (accepted < 1 || accepted > MAX_ROWS || prefix < 0 || prefix > MAX_CONTEXT - accepted) {
        return cudaErrorInvalidValue;
    }
    TreeCachePath path{};
    for (int i = 0; i < accepted; ++i) path.rows[i] = nodes[i];
    constexpr int vectors = 2 * D / sizeof(uint4);
    const dim3 blocks((accepted * vectors + THREADS - 1) / THREADS, KVH);
    commit_tree_cache<<<blocks, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        cache, live, first_page, prefix, accepted, path);
    return cudaGetLastError();
}
