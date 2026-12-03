#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "qwen38_prefill_gemm.cuh"

namespace {
constexpr int TileRows = 64;
constexpr int HeadWidth = 128;
constexpr int QHeads = 16;
constexpr int VHeads = 48;
constexpr int Threads = 256;
constexpr float Scale = 0.08838834764831844f;

using BF = __nv_bfloat16;
using HF = __half;
// Four FP32 accumulator elements from one lane of m16n8.
struct Fragment { float x, y, z, w; };

struct alignas(16) Shared {
    BF q[TileRows * HeadWidth], k[TileRows * HeadWidth], qk[TileRows * TileRows];
    HF inverse[TileRows * TileRows];
    float log_alpha[TileRows], alpha[TileRows], out_scale[TileRows], beta[TileRows];
};

template<int Width, class S>
__device__ __forceinline__ S* tile_address(S* base, int row, int col) {
    // Give each row of an 8x8 ldmatrix transaction a separate bank group.
    return base + row * Width + (col ^ ((row & 7) * 8));
}
using qwen38_prefill::shared_address;
using qwen38_prefill::stage_16;

template<int Width, class S>
__device__ __forceinline__ uint4 load_a(S* base, int row, int col, int lane) {
    uint4 x;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                 : "r"(shared_address(tile_address<Width>(base, row + (lane & 15), col + (lane >> 4) * 8))));
    return x;
}
template<int Width, class S>
__device__ __forceinline__ uint2 load_bt(S* base, int row, int col, int lane) {
    uint2 x;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(x.x), "=r"(x.y)
                 : "r"(shared_address(tile_address<Width>(base, row + (lane & 15), col))));
    return x;
}

template<int Width, bool Transpose = false, class S>
__device__ __forceinline__ uint4 load_b_pair(S* base, int row, int col, int lane) {
    uint4 x;
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                     : "r"(shared_address(tile_address<Width>(base,row+(lane&15),col+(lane>>4)*8))));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                     : "r"(shared_address(tile_address<Width>(base,row+(lane&7)+(lane>>4)*8,col+((lane>>3)&1)*8))));
    }
    return x;
}

template<bool Half = false>
__device__ __forceinline__ void mma(Fragment& o, uint4 a, uint2 b) {
    if constexpr (Half) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(o.x), "+f"(o.y), "+f"(o.z), "+f"(o.w)
                     : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(o.x), "+f"(o.y), "+f"(o.z), "+f"(o.w)
                     : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    }
}

__device__ __forceinline__ void mma_pair(Fragment& x, Fragment& y, uint4 a, uint4 b) {
    mma(x,a,{b.x,b.y});
    mma(y,a,{b.z,b.w});
}

__device__ __forceinline__ void mma8(Fragment& o, uint2 a, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(o.x), "+f"(o.y), "+f"(o.z), "+f"(o.w)
                 : "r"(a.x), "r"(a.y), "r"(b));
}

__device__ __forceinline__ unsigned half2(float a, float b) {
    const __half2_raw x = __floats2half2_rn(a,b);
    return static_cast<unsigned>(x.x) | (static_cast<unsigned>(x.y) << 16);
}
__device__ __forceinline__ unsigned bf2(float a, float b) {
    const __nv_bfloat162_raw x = __floats2bfloat162_rn(a,b);
    return static_cast<unsigned>(x.x) | (static_cast<unsigned>(x.y) << 16);
}
__device__ __forceinline__ uint4 operand(Fragment lo, Fragment hi) {
    return {bf2(lo.x,lo.y),bf2(lo.z,lo.w),bf2(hi.x,hi.y),bf2(hi.z,hi.w)};
}
__device__ __forceinline__ uint4 negative_operand(Fragment lo, Fragment hi) {
    return {half2(-lo.x,-lo.y),half2(-lo.z,-lo.w),half2(-hi.x,-hi.y),half2(-hi.z,-hi.w)};
}

__device__ __forceinline__ float exponent(float x) {
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}
__device__ __forceinline__ float logarithm(float x) {
    float out;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ void scan_alpha(
    Shared& s, const float* a, const float* b, int base, int valid, int head, int lane) {
    const float al = lane < valid ? a[(base + lane) * VHeads + head] : 1.f;
    const float ah = lane + 32 < valid ? a[(base + lane + 32) * VHeads + head] : 1.f;
    float lo = logarithm(al + 1e-10f);
    float hi = logarithm(ah + 1e-10f);
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const float dl = __shfl_up_sync(0xffffffff, lo, delta);
        const float dh = __shfl_up_sync(0xffffffff, hi, delta);
        if (lane >= delta) {
            lo += dl;
            hi += dh;
        }
    }
    hi += __shfl_sync(0xffffffff, lo, 31);
    s.log_alpha[lane] = lo;
    s.log_alpha[lane + 32] = hi;
    s.alpha[lane] = exponent(lo);
    s.alpha[lane + 32] = exponent(hi);
    s.out_scale[lane] = s.alpha[lane] * Scale;
    s.out_scale[lane + 32] = s.alpha[lane + 32] * Scale;
    s.beta[lane] = lane < valid ? b[(base + lane) * VHeads + head] : 0.f;
    s.beta[lane + 32] = lane + 32 < valid ? b[(base + lane + 32) * VHeads + head] : 0.f;
}

template<bool IsInverse>
__device__ __forceinline__ void make_coefficients(Shared& s, BF* q, BF* k, int valid, int warp, int lane) {
    BF* lhs = IsInverse ? k : q;
    Fragment products[8]{};
    if (warp * 16 < valid && (!IsInverse || valid > 1)) {
#pragma unroll
        for (int p = 0; p < HeadWidth; p += 16) {
            const uint4 a = load_a<HeadWidth>(lhs, warp * 16, p, lane);
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                if (n/2 <= warp)
                    mma_pair(products[n],products[n+1],a,load_b_pair<HeadWidth>(k,n*8,p,lane));
            }
        }
    }
    const int row = warp * 16 + lane / 4;
    const int column = (lane & 3) * 2;
    const auto rescale = [&](int r, int c, float val) {
        if (c > r || r >= valid) return 0.f;
        val *= exponent(s.log_alpha[r] - s.log_alpha[c]);
        return val * (IsInverse ? s.beta[r] : Scale);
    };
    const auto store = [&](int r, int c, float a, float b) {
        a = rescale(r,c,a);
        b = rescale(r,c+1,b);
        if constexpr (IsInverse) *reinterpret_cast<unsigned*>(tile_address<TileRows>(s.inverse,r,c)) = half2(a,b);
        else *reinterpret_cast<unsigned*>(tile_address<TileRows>(s.qk,r,c)) = bf2(a,b);
    };
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int c = n * 8 + column;
        const Fragment f = products[n];
        store(row, c, f.x,f.y);
        store(row+8, c, f.z,f.w);
    }
}

__device__ __forceinline__ void invert8(HF* block, int tid) {
    const int first = (tid / 8) * 8;
    const int r = tid & 7;
    float x[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        x[c] = r == c ? 1.f : (r < c ? 0.f : __half2float(*tile_address<TileRows>(block, first + r, first + c)));
    }
#pragma unroll
    for (int k = 0; k < 7; ++k) {
        const float scalar = -x[k];
#pragma unroll
        for (int c = 0; c < k; ++c) {
            const float src = __shfl_sync(0xffffffff, x[c], k, 8);
            if (r > k) x[c] = fmaf(scalar, src, x[c]);
        }
        if (r > k) x[k] = scalar;
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) *tile_address<TileRows>(block, first + r, first + c) = __float2half_rn(x[c]);
}

__device__ __forceinline__ unsigned transpose8(HF* block, int row, int col, int lane) {
    unsigned x;
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];"
                 : "=r"(x) : "r"(shared_address(tile_address<TileRows>(block, row + (lane & 7), col))));
    return x;
}

__device__ __forceinline__ void merge8(HF* block, int warp, int lane) {
    const int r0 = warp * 16 + 8;
    unsigned d;
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];"
                 : "=r"(d) : "r"(shared_address(tile_address<TileRows>(block, r0 + (lane & 7), r0))));
    Fragment dc{};
    mma8(dc, {d,d}, transpose8(block,r0,r0-8,lane));
    Fragment o{};
    mma8(o, {half2(-dc.x,-dc.y),half2(-dc.z,-dc.w)}, transpose8(block,r0-8,r0-8,lane));
    *reinterpret_cast<unsigned*>(tile_address<TileRows>(block,r0+lane/4,r0-8+(lane&3)*2)) = half2(o.x,o.y);
}

template<int KBlocks>
__device__ __forceinline__ uint4 merge_left(HF* inv, int r, int k, int c, int lane) {
    Fragment tmp[2]{};
#pragma unroll
    for (int i = 0; i < KBlocks; ++i) {
        const uint4 a = load_a<TileRows>(inv, r, k + i * 16, lane);
        mma<true>(tmp[0], a, load_bt<TileRows>(inv, k + i * 16, c, lane));
        mma<true>(tmp[1], a, load_bt<TileRows>(inv, k + i * 16, c + 8, lane));
    }
    return negative_operand(tmp[0], tmp[1]);
}

__device__ __forceinline__ void store_half_pair(HF* inv, int row, int col, Fragment vals, bool add) {
    if (add) {
        vals.x += __half2float(*tile_address<TileRows>(inv, row, col));
        vals.y += __half2float(*tile_address<TileRows>(inv, row, col+1));
        vals.z += __half2float(*tile_address<TileRows>(inv, row+8, col));
        vals.w += __half2float(*tile_address<TileRows>(inv, row+8, col+1));
    }
    *reinterpret_cast<unsigned*>(tile_address<TileRows>(inv, row, col)) = half2(vals.x, vals.y);
    *reinterpret_cast<unsigned*>(tile_address<TileRows>(inv, row+8, col)) = half2(vals.z, vals.w);
}

__device__ __forceinline__ void merge16(HF* block, int warp, int lane) {
    const int origin = warp * 32;
    const int r = origin + 16;
    const uint4 a = merge_left<1>(block, r, r, origin, lane);
    Fragment out0{}, out1{};
    mma<true>(out0, a, load_bt<TileRows>(block, origin, origin, lane));
    mma<true>(out1, a, load_bt<TileRows>(block, origin, origin+8, lane));
    const int col = origin + (lane&3)*2;
    store_half_pair(block, r+lane/4, col, out0, false);
    store_half_pair(block, r+lane/4, col+8, out1, false);
}

__device__ __forceinline__ void invert(Shared& s, int valid, int tid, int warp, int lane) {
    if (valid == 1) {
        // The single live entry of the triangular inverse is one. The other
        // entries were zeroed when building the masked coefficients.
        if (tid == 0) *reinterpret_cast<BF*>(s.inverse) = __float2bfloat16_rn(s.beta[0]);
        return;
    }
    // The reference inverts in FP16 panels. At width 64 it rounds both
    // halves before summing them. Keep those conversions in this order.
    if (tid < ((valid + 31) & ~31)) invert8(s.inverse, tid);
    __syncthreads();
    if (valid > 8) {
        if (warp < 4 && warp*16+8 < valid) merge8(s.inverse, warp, lane);
        __syncthreads();
    }
    if (valid > 16) {
        if (warp < 2 && warp*32+16 < valid) merge16(s.inverse, warp, lane);
        __syncthreads();
    }
    if (valid > 32) {
        // The lower-left block of the inverse is -inv(D) * C * inv(A),
        // with A and D the two diagonal blocks of the original matrix.
        Fragment values[4]{};
        const int part = warp / 2;
        const int dest = 32 + (warp & 1) * 16;
        if (warp < 4) {
            const uint4 a = merge_left<2>(s.inverse, dest, 32, part * 16, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                mma<true>(values[i], a, load_bt<TileRows>(s.inverse, part * 16, i * 8, lane));
                values[i].x = __half2float(__float2half_rn(values[i].x));
                values[i].y = __half2float(__float2half_rn(values[i].y));
                values[i].z = __half2float(__float2half_rn(values[i].z));
                values[i].w = __half2float(__float2half_rn(values[i].w));
            }
        }
        __syncthreads();
        if (warp < 2) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                store_half_pair(s.inverse, dest+lane/4, i*8+(lane&3)*2, values[i], false);
        }
        __syncthreads();
        if (warp >= 2 && warp < 4) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                store_half_pair(s.inverse, dest+lane/4, i*8+(lane&3)*2, values[i], true);
        }
        __syncthreads();
    }
    auto* coeff = reinterpret_cast<BF*>(s.inverse);
    for (int i = tid; i < TileRows*TileRows/2; i += Threads) {
        const int r = i / (TileRows/2);
        const int c = (i % (TileRows/2))*2;
        const auto* a = reinterpret_cast<const __half2*>(tile_address<TileRows>(s.inverse,r,c));
        const float2 h = __half22float2(*a);
        *reinterpret_cast<unsigned*>(tile_address<TileRows>(coeff,r,c)) = bf2(h.x*s.beta[c],h.y*s.beta[c+1]);
    }
}

__device__ __forceinline__ void mult(Fragment& f, float a, float b) {
    f.x *= a; f.y *= b; f.z *= a; f.w *= b;
}

__device__ __forceinline__ uint2 transposed_value(BF* base, int token, int row, int lane) {
    uint2 x;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(x.x), "=r"(x.y)
                 : "r"(shared_address(tile_address<HeadWidth>(base, token + (lane & 7), row + ((lane >> 3) & 1) * 8))));
    return x;
}

__device__ __forceinline__ float from_word(unsigned x) {
    return __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(x)));
}

__device__ __forceinline__ void store_transposed(BF* base, int token, int row, int lane, Fragment vals) {
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1,%2};"
                 :: "r"(shared_address(tile_address<HeadWidth>(base, token + (lane & 7), row + ((lane >> 3) & 1) * 8))),
                    "r"(bf2(vals.x,vals.y)), "r"(bf2(vals.z,vals.w)) : "memory");
}

template<bool TrimTail, bool Capture = false>
__global__ __launch_bounds__(Threads)
void chunk_prefill(const BF* __restrict__ query, const BF* __restrict__ key,
                   const BF* __restrict__ value, const float* __restrict__ alpha,
                   const float* __restrict__ beta,
                   const float* start_state, float* end_state, BF* __restrict__ output, int m,
                   float* saved_state, int capture_rows) {
    extern __shared__ __align__(16) uint8_t storage[];
    auto& s = *reinterpret_cast<Shared*>(storage);
    auto* alternate_q = reinterpret_cast<BF*>(storage + sizeof(Shared));
    auto* alternate_k = alternate_q + TileRows*HeadWidth;
    auto* values = alternate_k + TileRows*HeadWidth;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
    const int head = blockIdx.x, qhead = head / (VHeads / QHeads);
    const int col = (lane & 3)*2, row = warp*16 + lane/4;
    const size_t state_row = (head * HeadWidth + row) * HeadWidth;
    Fragment state[HeadWidth / 8]{};
    if (start_state) {
#pragma unroll
        for (int x = 0; x < HeadWidth / 8; ++x) {
            const float* s0 = start_state + state_row + x * 8 + col;
            const float2 a = *reinterpret_cast<const float2*>(s0);
            const float2 b = *reinterpret_cast<const float2*>(s0 + 8*HeadWidth);
            state[x] = {a.x,a.y,b.x,b.y};
        }
    }

    const auto stage = [&](int base, BF* qtile, BF* ktile, bool with_qk, bool with_value) {
        const int valid = TrimTail ? min(m - base, TileRows) : TileRows;
#pragma unroll
        for (int i = tid; i < TileRows*HeadWidth/8; i += Threads) {
            const int tok = i / (HeadWidth / 8);
            const int dim = (i % (HeadWidth / 8)) * 8;
            if (with_qk) {
                const size_t off = (static_cast<size_t>(base+tok) * QHeads + qhead)*HeadWidth + dim;
                stage_16(tile_address<HeadWidth>(qtile,tok,dim), tok < valid ? query+off : query, tok < valid ? 16 : 0);
                stage_16(tile_address<HeadWidth>(ktile,tok,dim), tok < valid ? key+off : key, tok < valid ? 16 : 0);
            }
            if (with_value) {
                const size_t offset = (static_cast<size_t>(base+tok) * VHeads + head)*HeadWidth + dim;
                stage_16(tile_address<HeadWidth>(values,tok,dim),tok < valid ? value+offset : value,tok < valid ? 16 : 0);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // One block retains a value head's FP32 state across 64-token tiles.
    // Preload the next Q/K while computing on the current buffers.
    stage(0,s.q,s.k,true,true);

    const auto store_state = [&](float* destination) {
#pragma unroll
        for (int x = 0; x < HeadWidth / 8; ++x) {
            float* s0 = destination + state_row + x * 8 + col;
            *reinterpret_cast<float2*>(s0) = {state[x].x, state[x].y};
            *reinterpret_cast<float2*>(s0 + 8 * HeadWidth) = {state[x].z, state[x].w};
        }
    };
    for (int base = 0; base < m; base += TileRows) {
        const int valid = TrimTail ? min(m - base, TileRows) : TileRows;
        const bool alternate = (base / TileRows) & 1;
        BF* qtile = alternate ? alternate_q : s.q;
        BF* ktile = alternate ? alternate_k : s.k;
        if (warp == 0) scan_alpha(s,alpha,beta,base,valid,head,lane);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        if (base+TileRows < m) {
            stage(base+TileRows,alternate ? s.q : alternate_q,alternate ? s.k : alternate_k,true,false);
        }
        __syncthreads();
        if (warp < 4) make_coefficients<true>(s,qtile,ktile,valid,warp,lane);
        else make_coefficients<false>(s,qtile,ktile,valid,warp-4,lane);
        __syncthreads();

        invert(s, valid, tid, warp, lane);
        __syncthreads();

        // Prior state is rounded to BF16 only for the query/key products.
        // The state update continues from the unrounded FP32 accumulator.
        Fragment o[TileRows/8]{}, sk[TileRows/8]{}, vv[TileRows/8]{};
        const bool have_state = base > 0 || start_state;
        if (have_state) {
#pragma unroll
            for (int i = 0; i < HeadWidth/16; ++i) {
                const uint4 a = operand(state[i*2],state[i*2+1]);
#pragma unroll
                for (int j = 0; j < TileRows/8; j+=2) {
                    if (j*8 >= valid) break;
                    mma_pair(o[j],o[j+1],a,load_b_pair<HeadWidth>(qtile,j*8,i*16,lane));
                    mma_pair(sk[j],sk[j+1],a,load_b_pair<HeadWidth>(ktile,j*8,i*16,lane));
                }
            }
        }
#pragma unroll
        for (int n = 0; n < TileRows/8; ++n) {
            if (n*8 >= valid) break;
            const uint2 v = transposed_value(values, n*8, warp*16, lane);
            vv[n] = {from_word(v.x),from_word(v.x>>16),from_word(v.y),from_word(v.y>>16)};
            if (have_state) {
                const int token = n * 8 + col;
                mult(o[n], s.out_scale[token], s.out_scale[token+1]);
                mult(sk[n], s.alpha[token], s.alpha[token+1]);
                vv[n].x -= __bfloat162float(__float2bfloat16_rn(sk[n].x));
                vv[n].y -= __bfloat162float(__float2bfloat16_rn(sk[n].y));
                vv[n].z -= __bfloat162float(__float2bfloat16_rn(sk[n].z));
                vv[n].w -= __bfloat162float(__float2bfloat16_rn(sk[n].w));
            }
        }
        // Solve the in-tile updates, then add their causal query products.
        auto* inverse = reinterpret_cast<BF*>(s.inverse);
        Fragment newv[TileRows/8]{};
#pragma unroll
        for (int j = 0; j < TileRows/16; ++j) {
            if (j*16 >= valid) break;
            const uint4 a = operand(vv[j*2], vv[j*2+1]);
#pragma unroll
            for (int i = j*2; i < TileRows/8; i+=2) {
                if (i*8 >= valid) break;
                mma_pair(newv[i],newv[i+1],a,load_b_pair<TileRows>(inverse,i*8,j*16,lane));
            }
        }
#pragma unroll
        for (int j = 0; j < TileRows/16; ++j) {
            if (j*16 >= valid) break;
            const uint4 a = operand(newv[j*2],newv[j*2+1]);
#pragma unroll
            for (int i = j*2; i < TileRows/8; i+=2) {
                if (i*8 >= valid) break;
                mma_pair(o[i],o[i+1],a,load_b_pair<TileRows>(s.qk,i*8,j*16,lane));
            }
        }
#pragma unroll
        for (int i = 0; i < TileRows/8; ++i) {
            if (i*8 >= valid) break;
            store_transposed(values, i*8, warp*16, lane, o[i]);
        }
        __syncthreads();
#pragma unroll
        for (int i = tid; i < TileRows*HeadWidth/8; i += Threads) {
            const int tok = i/(HeadWidth/8), dim=(i%(HeadWidth/8))*8;
            if (tok < valid) {
                auto* out = output + (static_cast<size_t>(base+tok) * VHeads + head)*HeadWidth+dim;
                *reinterpret_cast<uint4*>(out) = *reinterpret_cast<const uint4*>(tile_address<HeadWidth>(values,tok,dim));
            }
        }

        const float coeff = s.alpha[valid-1], last = s.log_alpha[valid-1];
#pragma unroll
        for (int i = 0; i < HeadWidth/8; ++i) mult(state[i], coeff, coeff);
#pragma unroll
        for (int i = 0; i < TileRows/8; ++i) {
            const int tok = i*8+col;
            Fragment& f = newv[i];
            f = {__bfloat162float(__float2bfloat16_rn(f.x)),__bfloat162float(__float2bfloat16_rn(f.y)),
                 __bfloat162float(__float2bfloat16_rn(f.z)),__bfloat162float(__float2bfloat16_rn(f.w))};
            mult(f, tok < valid ? exponent(last-s.log_alpha[tok]) : 0.f,
                    tok+1 < valid ? exponent(last-s.log_alpha[tok+1]) : 0.f);
        }
#pragma unroll
        for (int j = 0; j < TileRows/16; ++j) {
            if (j*16 >= valid) break;
            const uint4 a = operand(newv[j*2],newv[j*2+1]);
#pragma unroll
            for (int i = 0; i < HeadWidth/8; i+=2) mma_pair(state[i],state[i+1],a,load_b_pair<HeadWidth,true>(ktile,j*16,i*8,lane));
        }
        __syncthreads();
        if constexpr (Capture) {
            if (base + valid == capture_rows) store_state(saved_state);
        }
        if (base+TileRows<m) stage(base+TileRows,nullptr,nullptr,false,true);
    }
    store_state(end_state);
}


constexpr size_t SharedBytes = sizeof(Shared) + 3 * TileRows * HeadWidth * sizeof(BF);
static_assert(SharedBytes <= 99 * 1024);

}  // namespace

extern "C" int qwen38_configure_gdn_prefill() {
    auto code = cudaFuncSetAttribute(chunk_prefill<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SharedBytes);
    if (code != cudaSuccess) return code;
    code = cudaFuncSetAttribute(chunk_prefill<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SharedBytes);
    if (code != cudaSuccess) return code;
    code = cudaFuncSetAttribute(chunk_prefill<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                SharedBytes);
    if (code != cudaSuccess) return code;
    return cudaFuncSetAttribute(chunk_prefill<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                SharedBytes);
}

extern "C" int qwen38_gdn_prefill_chunk(
    const BF* q, const BF* k, const BF* v, const float* alpha, const float* beta,
    const float* initial_state, float* final_state, BF* output, int rows, void* stream) {
    if (rows <= 0 || rows > qwen38_prefill::MAX_ROWS) return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(stream);
    if (rows % TileRows == 0) {
        chunk_prefill<false><<<VHeads, Threads, SharedBytes, s>>>(
            q, k, v, alpha, beta, initial_state, final_state, output, rows, nullptr, 0);
    } else {
        chunk_prefill<true><<<VHeads, Threads, SharedBytes, s>>>(
            q, k, v, alpha, beta, initial_state, final_state, output, rows, nullptr, 0);
    }
    return cudaGetLastError();
}

extern "C" int qwen38_gdn_prefill_checkpoint(
    const BF* q, const BF* k, const BF* v, const float* alpha, const float* beta,
    const float* initial_state, float* final_state, BF* output, int rows,
    float* checkpoint, int capture_rows, void* stream) {
    if (!checkpoint && capture_rows == 0) {
        return qwen38_gdn_prefill_chunk(q, k, v, alpha, beta, initial_state, final_state, output,
                                       rows, stream);
    }
    if (rows < 1 || rows > qwen38_prefill::MAX_ROWS || !checkpoint ||
        capture_rows < TileRows || capture_rows > rows || capture_rows % TileRows != 0) {
        return cudaErrorInvalidValue;
    }
    auto s = static_cast<cudaStream_t>(stream);
    if (rows % TileRows == 0) {
        chunk_prefill<false, true><<<VHeads, Threads, SharedBytes, s>>>(
            q, k, v, alpha, beta, initial_state, final_state, output, rows, checkpoint, capture_rows);
    } else {
        chunk_prefill<true, true><<<VHeads, Threads, SharedBytes, s>>>(
            q, k, v, alpha, beta, initial_state, final_state, output, rows, checkpoint, capture_rows);
    }
    return cudaGetLastError();
}
