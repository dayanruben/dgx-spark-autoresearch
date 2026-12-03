#include "qwen35_kernels.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <unordered_map>

namespace {

// ---------------------------------------------------------------------------
// Hardware constants for NVIDIA DGX Spark GB10 (SM 12.1 / sm_121a)
// ---------------------------------------------------------------------------

// Verified 16-byte UUID for Spark GB10: GPU-f4c3257e-b15b-b324-7428-e1c4ef99c225
static constexpr uint8_t GB10_UUID_BYTES[16] = {
    0xf4, 0xc3, 0x25, 0x7e, 0xb1, 0x5b, 0xb3, 0x24,
    0x74, 0x28, 0xe1, 0xc4, 0xef, 0x99, 0xc2, 0x25,
};

static constexpr int QK_K = 256;
static constexpr int K_SCALE_SIZE = 12;
static constexpr int QK8_1 = 32;
static constexpr int ARGMAX_BLOCKS = 48;
static constexpr int SAMPLE_MAX_K = 64;

// Exact GGML block_q5_K (176 bytes per 256 elements, 16-byte aligned size)
struct block_q5_K {
    half2 dm;                     // 4B: d (scale), dmin (min scale)
    uint8_t scales[K_SCALE_SIZE]; // 12B: packed 6-bit scales & mins
    uint8_t qh[QK_K / 8];         // 32B: high bit of 5-bit quants
    uint8_t qs[QK_K / 2];         // 128B: low 4 bits of 5-bit quants
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K must be exactly 176 bytes");

// Exact GGML block_q6_K (210 bytes per 256 elements, 2-byte aligned size!)
struct __align__(2) block_q6_K {
    uint8_t ql[QK_K / 2];     // 128B: lower 4 bits
    uint8_t qh[QK_K / 4];     // 64B:  upper 2 bits
    int8_t scales[QK_K / 16]; // 16B:  8-bit signed sub-block scales
    half d;                   // 2B:   super-block FP16 scale
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be exactly 210 bytes");

// Internal high-precision Q8_1 activation block (40 bytes per 32 elements, FP32 d & s)
struct __align__(8) block_q8_1_f32 {
    float d;             // 4B: max(|x|) / 127
    float s;             // 4B: exact FP32 sum(x) over the 32 elements
    int8_t qs[QK8_1];    // 32B: quantized int8 activations
};
static_assert(sizeof(block_q8_1_f32) == 40, "block_q8_1_f32 must be 40 bytes");

// ---------------------------------------------------------------------------
// Global cuBLASLt & sampling scratch context (initialized once in cuda_init)
// ---------------------------------------------------------------------------

struct LtPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA = nullptr;
    cublasLtMatrixLayout_t lB = nullptr;
    cublasLtMatrixLayout_t lC = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
};

struct Q35RuntimeCtx {
    cublasLtHandle_t lt_handle = nullptr;
    void* lt_workspace = nullptr;
    size_t lt_ws_bytes = 32ull * 1024 * 1024;
    std::unordered_map<uint64_t, LtPlan> lt_plans;

    float* argmax_vals = nullptr;
    int32_t* argmax_idxs = nullptr;
    float* sample_vals = nullptr;
    int32_t* sample_idxs = nullptr;

    // Double-buffered 2x32 MiB pinned host staging for >30 GB/s weight uploads from mmap
    static constexpr size_t STAGE_CHUNK = 32ull * 1024 * 1024;
    void* stage_buf[2] = {nullptr, nullptr};
    cudaEvent_t stage_ev[2] = {nullptr, nullptr};

    cudaError_t ensure_staging() {
        for (int i = 0; i < 2; ++i) {
            if (!stage_buf[i]) {
                cudaError_t err = cudaHostAlloc(&stage_buf[i], STAGE_CHUNK, cudaHostAllocDefault);
                if (err != cudaSuccess) return err;
            }
            if (!stage_ev[i]) {
                cudaError_t err = cudaEventCreateWithFlags(&stage_ev[i], cudaEventDisableTiming);
                if (err != cudaSuccess) return err;
            }
        }
        return cudaSuccess;
    }

    void release_staging() {
        for (int i = 0; i < 2; ++i) {
            if (stage_ev[i]) {
                cudaEventDestroy(stage_ev[i]);
                stage_ev[i] = nullptr;
            }
            if (stage_buf[i]) {
                cudaFreeHost(stage_buf[i]);
                stage_buf[i] = nullptr;
            }
        }
    }

    cudaError_t ensure_init() {
        if (!lt_handle) {
            cublasStatus_t st = cublasLtCreate(&lt_handle);
            if (st != CUBLAS_STATUS_SUCCESS) {
                return cudaErrorInitializationError;
            }
        }
        if (!lt_workspace) {
            cudaError_t err = cudaMalloc(&lt_workspace, lt_ws_bytes);
            if (err != cudaSuccess) return err;
        }
        if (!argmax_vals) {
            cudaError_t err = cudaMalloc(&argmax_vals, ARGMAX_BLOCKS * sizeof(float));
            if (err != cudaSuccess) return err;
            err = cudaMalloc(&argmax_idxs, ARGMAX_BLOCKS * sizeof(int32_t));
            if (err != cudaSuccess) return err;
            err = cudaMalloc(&sample_vals, ARGMAX_BLOCKS * SAMPLE_MAX_K * sizeof(float));
            if (err != cudaSuccess) return err;
            err = cudaMalloc(&sample_idxs, ARGMAX_BLOCKS * SAMPLE_MAX_K * sizeof(int32_t));
            if (err != cudaSuccess) return err;
        }
        return cudaSuccess;
    }
};

Q35RuntimeCtx& rt_ctx() {
    static Q35RuntimeCtx ctx;
    return ctx;
}

uint64_t make_lt_key(int m, int n, int k, int ldc) {
    uint64_t h = 14695981039346656037ull;
    h = (h ^ static_cast<uint64_t>(m)) * 1099511628211ull;
    h = (h ^ static_cast<uint64_t>(n)) * 1099511628211ull;
    h = (h ^ static_cast<uint64_t>(k)) * 1099511628211ull;
    h = (h ^ static_cast<uint64_t>(ldc)) * 1099511628211ull;
    return h;
}

bool pick_lt_algo(
    cublasLtHandle_t handle,
    cublasLtMatmulDesc_t desc,
    cublasLtMatrixLayout_t lA,
    cublasLtMatrixLayout_t lB,
    cublasLtMatrixLayout_t lC,
    size_t ws_bytes,
    cublasLtMatmulAlgo_t* out_algo) {
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    cublasLtMatmulHeuristicResult_t res[1];
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        handle, desc, lA, lB, lC, lC, pref, 1, res, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) {
        return false;
    }
    *out_algo = res[0].algo;
    return true;
}

// ---------------------------------------------------------------------------
// SM 12.1 PTX streaming load helpers & warp reductions (NO redux.sync.f32)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint4 ld_l2_u4(const void* ptr) {
    uint4 val;
    asm volatile(
        "ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ uint32_t ld_l2_u32(const void* ptr) {
    uint32_t val;
    asm volatile(
        "ld.global.nc.L2::256B.u32 %0, [%1];"
        : "=r"(val)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ uint16_t ld_l2_u16(const void* ptr) {
    uint16_t val;
    asm volatile(
        "ld.global.nc.L2::256B.u16 %0, [%1];"
        : "=h"(val)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ uint32_t ld_l2_u32_b2(const uint8_t* ptr) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
    uint32_t lo = ld_l2_u16(p16);
    uint32_t hi = ld_l2_u16(p16 + 1);
    return lo | (hi << 16);
}

__device__ __forceinline__ uint4 ld_stream_u4(const void* ptr) {
    uint4 val;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ uint32_t ld_stream_u32(const void* ptr) {
    uint32_t val;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
        : "=r"(val)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ uint16_t ld_stream_u16(const void* ptr) {
    uint16_t val;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.u16 %0, [%1];"
        : "=h"(val)
        : "l"(ptr));
    return val;
}

// 2-byte-aligned branchless streaming 32-bit load (required for 210-byte block_q6_K)
__device__ __forceinline__ uint32_t ld_stream_u32_b2(const uint8_t* ptr) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
    uint32_t lo = ld_stream_u16(p16);
    uint32_t hi = ld_stream_u16(p16 + 1);
    return lo | (hi << 16);
}

template <int WIDTH = 32>
__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = WIDTH >> 1; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset, WIDTH);
    }
    return v;
}

template <int WIDTH = 32>
__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = WIDTH >> 1; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset, WIDTH));
    }
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// Decode (sc0, m0) for sub-block 2*pair and (sc1, m1) for 2*pair+1 from packed scales[12]
__device__ __forceinline__ void decode_q5k_pair_scales(
    uint32_t s0_3,
    uint32_t s4_7,
    uint32_t s8_11,
    int pair,
    int& sc0,
    int& m0,
    int& sc1,
    int& m1) {
    if (pair < 2) {
        const int shift0 = pair * 16;
        const int shift1 = shift0 + 8;
        sc0 = static_cast<int>((s0_3 >> shift0) & 63u);
        m0  = static_cast<int>((s4_7 >> shift0) & 63u);
        sc1 = static_cast<int>((s0_3 >> shift1) & 63u);
        m1  = static_cast<int>((s4_7 >> shift1) & 63u);
    } else {
        const int shift0 = (pair - 2) * 16;
        const int shift1 = shift0 + 8;
        const uint32_t b8_0 = (s8_11 >> shift0) & 0xFFu;
        const uint32_t b0_0 = (s0_3  >> shift0) & 0xFFu;
        const uint32_t b4_0 = (s4_7  >> shift0) & 0xFFu;
        sc0 = static_cast<int>((b8_0 & 0xFu) | ((b0_0 >> 6) << 4));
        m0  = static_cast<int>((b8_0 >> 4)   | ((b4_0 >> 6) << 4));

        const uint32_t b8_1 = (s8_11 >> shift1) & 0xFFu;
        const uint32_t b0_1 = (s0_3  >> shift1) & 0xFFu;
        const uint32_t b4_1 = (s4_7  >> shift1) & 0xFFu;
        sc1 = static_cast<int>((b8_1 & 0xFu) | ((b0_1 >> 6) << 4));
        m1  = static_cast<int>((b8_1 >> 4)   | ((b4_1 >> 6) << 4));
    }
}

// ---------------------------------------------------------------------------
// 1. On-the-fly Q8_1_F32 activation quantization (1 warp per 32-element block)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4)
quantize_q8_1_kernel(
    const float* __restrict__ x,
    block_q8_1_f32* __restrict__ out,
    int m,
    int k) {
    const int nb_per_row = k >> 5; // k / 32
    const int total_blocks = m * nb_per_row;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= total_blocks) return;

    const float xi = x[static_cast<size_t>(warp_global) * 32 + lane];
    const float amax = warp_reduce_max<32>(fabsf(xi));
    const float sum  = warp_reduce_sum<32>(xi);

    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q_int = __float2int_rn(xi * inv_d);
    const int8_t q = static_cast<int8_t>(max(-127, min(127, q_int)));

    out[warp_global].qs[lane] = q;
    if (lane == 0) {
        out[warp_global].d = d;
        out[warp_global].s = sum;
    }
}

// ---------------------------------------------------------------------------
// 2. High-bandwidth SM121 Q5_K GEMV (M = 1..4)
//    4 warps/row, 1 row/CTA + hybrid cache hints (L2::256B for shared hdr/qh,
//    L1::no_allocate.L2::256B for streaming qs) -> 215+ GB/s cold LPDDR5X on GB10!
// ---------------------------------------------------------------------------

template <int M_BATCH>
__global__ void __launch_bounds__(128, 4)
gemv_q5k_q8_1_4w_kernel(
    const block_q5_K* __restrict__ w,
    const block_q8_1_f32* __restrict__ x_q8,
    float* __restrict__ y,
    int n,
    int k) {
    const int row = blockIdx.x;
    if (row >= n) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = k >> 8;
    const int nb_q8 = k >> 5;
    const int pair = lane >> 3;
    const int g = lane & 7;
    const int sh0 = 2 * pair;
    const int sh1 = sh0 + 1;

    const block_q5_K* w_row = w + static_cast<size_t>(row) * nb;

    float acc[M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int ib = warp_id; ib < nb; ib += 4) {
        const block_q5_K* blk = w_row + ib;
        const uint4 hdr = ld_l2_u4(blk);
        const uint32_t qh4 = ld_l2_u32(blk->qh + 4 * g);
        const uint32_t ql4 = ld_stream_u32(blk->qs + 32 * pair + 4 * g);

        half2 dm_h2;
        memcpy(&dm_h2, &hdr.x, sizeof(half2));
        const float2 dm = __half22float2(dm_h2);

        int sc0, m0, sc1, m1;
        decode_q5k_pair_scales(hdr.y, hdr.z, hdr.w, pair, sc0, m0, sc1, m1);

        const int v0 = static_cast<int>((ql4 & 0x0F0F0F0Fu) | (((qh4 >> sh0) << 4) & 0x10101010u));
        const int v1 = static_cast<int>(((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> sh1) << 4) & 0x10101010u));

        const float d_sc0 = dm.x * static_cast<float>(sc0);
        const float d_sc1 = dm.x * static_cast<float>(sc1);
        const float dm_m0 = dm.y * static_cast<float>(m0);
        const float dm_m1 = dm.y * static_cast<float>(m1);

        const int q8_base = ib * 8 + 2 * pair;
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const block_q8_1_f32* q8_0 = x_q8 + static_cast<size_t>(m) * nb_q8 + q8_base;
            const block_q8_1_f32* q8_1 = q8_0 + 1;
            const int u0 = __ldg(reinterpret_cast<const int*>(q8_0->qs) + g);
            const int u1 = __ldg(reinterpret_cast<const int*>(q8_1->qs) + g);
            const int dot0 = __dp4a(v0, u0, 0);
            const int dot1 = __dp4a(v1, u1, 0);

            float partial = d_sc0 * __ldg(&q8_0->d) * static_cast<float>(dot0)
                          + d_sc1 * __ldg(&q8_1->d) * static_cast<float>(dot1);
            if (g == 0) {
                partial -= dm_m0 * __ldg(&q8_0->s) + dm_m1 * __ldg(&q8_1->s);
            }
            acc[m] += partial;
        }
    }

    __shared__ float smem[4][M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        const float sum = warp_reduce_sum<32>(acc[m]);
        if (lane == 0) smem[warp_id][m] = sum;
    }
    __syncthreads();
    if (warp_id == 0 && lane < M_BATCH) {
        y[static_cast<size_t>(lane) * n + row] =
            smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
    }
}

__global__ void __launch_bounds__(128, 4)
gemv_q5k_q8_1_tile8_kernel(
    const block_q5_K* __restrict__ w,
    const block_q8_1_f32* __restrict__ x_q8,
    float* __restrict__ y,
    int m_actual,
    int n,
    int k) {
    constexpr int M_TILE = 8;
    const int m_tiles = (m_actual + M_TILE - 1) / M_TILE;
    const int row = blockIdx.x / m_tiles;
    const int m_start = (blockIdx.x % m_tiles) * M_TILE;
    if (row >= n || m_start >= m_actual) return;
    const int m_count = min(M_TILE, m_actual - m_start);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = k >> 8;
    const int nb_q8 = k >> 5;
    const int pair = lane >> 3;
    const int g = lane & 7;
    const int sh0 = 2 * pair;
    const int sh1 = sh0 + 1;

    const block_q5_K* w_row = w + static_cast<size_t>(row) * nb;
    const block_q8_1_f32* x_tile = x_q8 + static_cast<size_t>(m_start) * nb_q8;

    float acc[M_TILE];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    for (int ib = warp_id; ib < nb; ib += 4) {
        const block_q5_K* blk = w_row + ib;
        const uint4 hdr = ld_l2_u4(blk);
        const uint32_t qh4 = ld_l2_u32(blk->qh + 4 * g);
        const uint32_t ql4 = ld_stream_u32(blk->qs + 32 * pair + 4 * g);

        half2 dm_h2;
        memcpy(&dm_h2, &hdr.x, sizeof(half2));
        const float2 dm = __half22float2(dm_h2);

        int sc0, m0, sc1, m1;
        decode_q5k_pair_scales(hdr.y, hdr.z, hdr.w, pair, sc0, m0, sc1, m1);

        const int v0 = static_cast<int>((ql4 & 0x0F0F0F0Fu) | (((qh4 >> sh0) << 4) & 0x10101010u));
        const int v1 = static_cast<int>(((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> sh1) << 4) & 0x10101010u));

        const float d_sc0 = dm.x * static_cast<float>(sc0);
        const float d_sc1 = dm.x * static_cast<float>(sc1);
        const float dm_m0 = dm.y * static_cast<float>(m0);
        const float dm_m1 = dm.y * static_cast<float>(m1);

        const int q8_base = ib * 8 + 2 * pair;
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (m < m_count) {
                const block_q8_1_f32* q8_0 = x_tile + static_cast<size_t>(m) * nb_q8 + q8_base;
                const block_q8_1_f32* q8_1 = q8_0 + 1;
                const int u0 = __ldg(reinterpret_cast<const int*>(q8_0->qs) + g);
                const int u1 = __ldg(reinterpret_cast<const int*>(q8_1->qs) + g);
                const int dot0 = __dp4a(v0, u0, 0);
                const int dot1 = __dp4a(v1, u1, 0);

                float partial = d_sc0 * __ldg(&q8_0->d) * static_cast<float>(dot0)
                              + d_sc1 * __ldg(&q8_1->d) * static_cast<float>(dot1);
                if (g == 0) {
                    partial -= dm_m0 * __ldg(&q8_0->s) + dm_m1 * __ldg(&q8_1->s);
                }
                acc[m] += partial;
            }
        }
    }

    __shared__ float smem[4][M_TILE];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (m < m_count) {
            const float sum = warp_reduce_sum<32>(acc[m]);
            if (lane == 0) smem[warp_id][m] = sum;
        }
    }
    __syncthreads();
    if (warp_id == 0 && lane < m_count) {
        y[static_cast<size_t>(m_start + lane) * n + row] =
            smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
    }
}

// ---------------------------------------------------------------------------
// 3. High-bandwidth SM121 Q6_K GEMV (M = 1..4, 4 warps/row, 2-byte aligned safe loads!)
// ---------------------------------------------------------------------------

template <int M_BATCH>
__global__ void __launch_bounds__(128, 4)
gemv_q6k_q8_1_4w_kernel(
    const block_q6_K* __restrict__ w,
    const block_q8_1_f32* __restrict__ x_q8,
    float* __restrict__ y,
    int n,
    int k) {
    const int row = blockIdx.x;
    if (row >= n) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = k >> 8;
    const int nb_q8 = k >> 5;
    const int half_idx = lane >> 4;
    const int hl = lane & 15;
    const int qpair = hl >> 3;
    const int g = hl & 7;
    const int is = g >> 2;
    const int shift_lo = qpair * 2;
    const int shift_hi = shift_lo + 4;
    const int ql_off = half_idx * 64 + qpair * 32 + 4 * g;
    const int qh_off = half_idx * 32 + 4 * g;
    const int sc_lo_idx = half_idx * 8 + qpair * 2 + is;
    const int sc_hi_idx = sc_lo_idx + 4;
    const int q8_lo_off = half_idx * 4 + qpair;
    const int q8_hi_off = q8_lo_off + 2;

    const block_q6_K* w_row = w + static_cast<size_t>(row) * nb;

    float acc[M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int ib = warp_id; ib < nb; ib += 4) {
        const block_q6_K* blk = w_row + ib;
        const uint16_t d_bits = ld_l2_u16(&blk->d);
        half d_h;
        memcpy(&d_h, &d_bits, sizeof(half));
        const float d_blk = __half2float(d_h);

        const uint32_t ql4 = ld_stream_u32_b2(blk->ql + ql_off);
        const uint32_t qh4 = ld_l2_u32_b2(blk->qh + qh_off);

        const int8_t sc_lo = blk->scales[sc_lo_idx];
        const int8_t sc_hi = blk->scales[sc_hi_idx];

        const int v_lo = static_cast<int>((ql4 & 0x0F0F0F0Fu) | (((qh4 >> shift_lo) << 4) & 0x30303030u));
        const int v_hi = static_cast<int>(((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> shift_hi) << 4) & 0x30303030u));

        const float d_sc_lo = d_blk * static_cast<float>(sc_lo);
        const float d_sc_hi = d_blk * static_cast<float>(sc_hi);

        const int q8_base = ib * 8;
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const block_q8_1_f32* q8_row = x_q8 + static_cast<size_t>(m) * nb_q8 + q8_base;
            const block_q8_1_f32* q8_lo = q8_row + q8_lo_off;
            const block_q8_1_f32* q8_hi = q8_row + q8_hi_off;
            const int u_lo = __ldg(reinterpret_cast<const int*>(q8_lo->qs) + g);
            const int u_hi = __ldg(reinterpret_cast<const int*>(q8_hi->qs) + g);

            const int dot_lo = __dp4a(v_lo, u_lo, __dp4a(static_cast<int>(0xE0E0E0E0u), u_lo, 0));
            const int dot_hi = __dp4a(v_hi, u_hi, __dp4a(static_cast<int>(0xE0E0E0E0u), u_hi, 0));

            acc[m] += d_sc_lo * __ldg(&q8_lo->d) * static_cast<float>(dot_lo)
                    + d_sc_hi * __ldg(&q8_hi->d) * static_cast<float>(dot_hi);
        }
    }

    __shared__ float smem[4][M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        const float sum = warp_reduce_sum<32>(acc[m]);
        if (lane == 0) smem[warp_id][m] = sum;
    }
    __syncthreads();
    if (warp_id == 0 && lane < M_BATCH) {
        y[static_cast<size_t>(lane) * n + row] =
            smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
    }
}

__global__ void __launch_bounds__(128, 4)
gemv_q6k_q8_1_tile8_kernel(
    const block_q6_K* __restrict__ w,
    const block_q8_1_f32* __restrict__ x_q8,
    float* __restrict__ y,
    int m_actual,
    int n,
    int k) {
    constexpr int M_TILE = 8;
    const int m_tiles = (m_actual + M_TILE - 1) / M_TILE;
    const int row = blockIdx.x / m_tiles;
    const int m_start = (blockIdx.x % m_tiles) * M_TILE;
    if (row >= n || m_start >= m_actual) return;
    const int m_count = min(M_TILE, m_actual - m_start);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = k >> 8;
    const int nb_q8 = k >> 5;
    const int half_idx = lane >> 4;
    const int hl = lane & 15;
    const int qpair = hl >> 3;
    const int g = hl & 7;
    const int is = g >> 2;
    const int shift_lo = qpair * 2;
    const int shift_hi = shift_lo + 4;
    const int ql_off = half_idx * 64 + qpair * 32 + 4 * g;
    const int qh_off = half_idx * 32 + 4 * g;
    const int sc_lo_idx = half_idx * 8 + qpair * 2 + is;
    const int sc_hi_idx = sc_lo_idx + 4;
    const int q8_lo_off = half_idx * 4 + qpair;
    const int q8_hi_off = q8_lo_off + 2;

    const block_q6_K* w_row = w + static_cast<size_t>(row) * nb;
    const block_q8_1_f32* x_tile = x_q8 + static_cast<size_t>(m_start) * nb_q8;

    float acc[M_TILE];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    for (int ib = warp_id; ib < nb; ib += 4) {
        const block_q6_K* blk = w_row + ib;
        const uint16_t d_bits = ld_l2_u16(&blk->d);
        half d_h;
        memcpy(&d_h, &d_bits, sizeof(half));
        const float d_blk = __half2float(d_h);

        const uint32_t ql4 = ld_stream_u32_b2(blk->ql + ql_off);
        const uint32_t qh4 = ld_l2_u32_b2(blk->qh + qh_off);

        const int8_t sc_lo = blk->scales[sc_lo_idx];
        const int8_t sc_hi = blk->scales[sc_hi_idx];

        const int v_lo = static_cast<int>((ql4 & 0x0F0F0F0Fu) | (((qh4 >> shift_lo) << 4) & 0x30303030u));
        const int v_hi = static_cast<int>(((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> shift_hi) << 4) & 0x30303030u));

        const float d_sc_lo = d_blk * static_cast<float>(sc_lo);
        const float d_sc_hi = d_blk * static_cast<float>(sc_hi);

        const int q8_base = ib * 8;
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (m < m_count) {
                const block_q8_1_f32* q8_row = x_tile + static_cast<size_t>(m) * nb_q8 + q8_base;
                const block_q8_1_f32* q8_lo = q8_row + q8_lo_off;
                const block_q8_1_f32* q8_hi = q8_row + q8_hi_off;
                const int u_lo = __ldg(reinterpret_cast<const int*>(q8_lo->qs) + g);
                const int u_hi = __ldg(reinterpret_cast<const int*>(q8_hi->qs) + g);

                const int dot_lo = __dp4a(v_lo, u_lo, __dp4a(static_cast<int>(0xE0E0E0E0u), u_lo, 0));
                const int dot_hi = __dp4a(v_hi, u_hi, __dp4a(static_cast<int>(0xE0E0E0E0u), u_hi, 0));

                acc[m] += d_sc_lo * __ldg(&q8_lo->d) * static_cast<float>(dot_lo)
                        + d_sc_hi * __ldg(&q8_hi->d) * static_cast<float>(dot_hi);
            }
        }
    }

    __shared__ float smem[4][M_TILE];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (m < m_count) {
            const float sum = warp_reduce_sum<32>(acc[m]);
            if (lane == 0) smem[warp_id][m] = sum;
        }
    }
    __syncthreads();
    if (warp_id == 0 && lane < m_count) {
        y[static_cast<size_t>(m_start + lane) * n + row] =
            smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
    }
}

// ---------------------------------------------------------------------------
// 4. Fused dual-projection Q5_K Gate+Up+SwiGLU decode GEMV (4 warps/row, reads x ONCE)
// ---------------------------------------------------------------------------

template <int M_BATCH>
__global__ void __launch_bounds__(128, 4)
gemv_q5k_gate_up_swiglu_kernel(
    const block_q5_K* __restrict__ w_gate,
    const block_q5_K* __restrict__ w_up,
    const block_q8_1_f32* __restrict__ x_q8,
    float* __restrict__ out,
    int n,
    int k) {
    const int row = blockIdx.x;
    if (row >= n) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = k >> 8;
    const int nb_q8 = k >> 5;
    const int pair = lane >> 3;
    const int g = lane & 7;
    const int sh0 = 2 * pair;
    const int sh1 = sh0 + 1;

    const block_q5_K* wg_row = w_gate + static_cast<size_t>(row) * nb;
    const block_q5_K* wu_row = w_up   + static_cast<size_t>(row) * nb;

    float acc_g[M_BATCH];
    float acc_u[M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc_g[m] = 0.0f;
        acc_u[m] = 0.0f;
    }

    for (int ib = warp_id; ib < nb; ib += 4) {
        const block_q5_K* bg = wg_row + ib;
        const uint4 hdr_g = ld_l2_u4(bg);
        const uint32_t qhg = ld_l2_u32(bg->qh + 4 * g);
        const uint32_t qlg = ld_stream_u32(bg->qs + 32 * pair + 4 * g);

        const block_q5_K* bu = wu_row + ib;
        const uint4 hdr_u = ld_l2_u4(bu);
        const uint32_t qhu = ld_l2_u32(bu->qh + 4 * g);
        const uint32_t qlu = ld_stream_u32(bu->qs + 32 * pair + 4 * g);

        half2 dmg_h2;
        memcpy(&dmg_h2, &hdr_g.x, sizeof(half2));
        const float2 dmg = __half22float2(dmg_h2);
        int scg0, mg0, scg1, mg1;
        decode_q5k_pair_scales(hdr_g.y, hdr_g.z, hdr_g.w, pair, scg0, mg0, scg1, mg1);
        const int vg0 = static_cast<int>((qlg & 0x0F0F0F0Fu) | (((qhg >> sh0) << 4) & 0x10101010u));
        const int vg1 = static_cast<int>(((qlg >> 4) & 0x0F0F0F0Fu) | (((qhg >> sh1) << 4) & 0x10101010u));

        half2 dmu_h2;
        memcpy(&dmu_h2, &hdr_u.x, sizeof(half2));
        const float2 dmu = __half22float2(dmu_h2);
        int scu0, mu0, scu1, mu1;
        decode_q5k_pair_scales(hdr_u.y, hdr_u.z, hdr_u.w, pair, scu0, mu0, scu1, mu1);
        const int vu0 = static_cast<int>((qlu & 0x0F0F0F0Fu) | (((qhu >> sh0) << 4) & 0x10101010u));
        const int vu1 = static_cast<int>(((qlu >> 4) & 0x0F0F0F0Fu) | (((qhu >> sh1) << 4) & 0x10101010u));

        const int q8_base = ib * 8 + 2 * pair;
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const block_q8_1_f32* q8_0 = x_q8 + static_cast<size_t>(m) * nb_q8 + q8_base;
            const block_q8_1_f32* q8_1 = q8_0 + 1;
            const int u0 = __ldg(reinterpret_cast<const int*>(q8_0->qs) + g);
            const int u1 = __ldg(reinterpret_cast<const int*>(q8_1->qs) + g);
            const float d8_0 = __ldg(&q8_0->d);
            const float d8_1 = __ldg(&q8_1->d);

            float pg = dmg.x * (static_cast<float>(scg0) * d8_0 * static_cast<float>(__dp4a(vg0, u0, 0))
                              + static_cast<float>(scg1) * d8_1 * static_cast<float>(__dp4a(vg1, u1, 0)));
            float pu = dmu.x * (static_cast<float>(scu0) * d8_0 * static_cast<float>(__dp4a(vu0, u0, 0))
                              + static_cast<float>(scu1) * d8_1 * static_cast<float>(__dp4a(vu1, u1, 0)));
            if (g == 0) {
                const float s8_0 = __ldg(&q8_0->s);
                const float s8_1 = __ldg(&q8_1->s);
                pg -= dmg.y * (static_cast<float>(mg0) * s8_0 + static_cast<float>(mg1) * s8_1);
                pu -= dmu.y * (static_cast<float>(mu0) * s8_0 + static_cast<float>(mu1) * s8_1);
            }
            acc_g[m] += pg;
            acc_u[m] += pu;
        }
    }

    __shared__ float smem_g[4][M_BATCH];
    __shared__ float smem_u[4][M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        const float gv = warp_reduce_sum<32>(acc_g[m]);
        const float uv = warp_reduce_sum<32>(acc_u[m]);
        if (lane == 0) {
            smem_g[warp_id][m] = gv;
            smem_u[warp_id][m] = uv;
        }
    }
    __syncthreads();
    if (warp_id == 0 && lane < M_BATCH) {
        const float gv = smem_g[0][lane] + smem_g[1][lane] + smem_g[2][lane] + smem_g[3][lane];
        const float uv = smem_u[0][lane] + smem_u[1][lane] + smem_u[2][lane] + smem_u[3][lane];
        out[static_cast<size_t>(lane) * n + row] = silu_f32(gv) * uv;
    }
}

// ---------------------------------------------------------------------------
// 5. Q5_K Embedding Lookup -> FP32 (1 warp per 256-elem block)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128, 4)
embed_q5k_f32_kernel(
    const block_q5_K* __restrict__ embed,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out,
    int m,
    int d) {
    const int nb = d >> 8;
    const int tok = blockIdx.y;
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ib = blockIdx.x * 4 + warp_in_blk;
    if (tok >= m || ib >= nb) return;

    const int32_t tid = token_ids[tok];
    const block_q5_K* blk = embed + (static_cast<size_t>(tid) * nb + ib);

    const uint4 hdr = ld_stream_u4(blk);
    half2 dm_h2;
    memcpy(&dm_h2, &hdr.x, sizeof(half2));
    const float2 dm = __half22float2(dm_h2);

    const int pair = lane >> 3;
    const int g = lane & 7;
    const int sh0 = 2 * pair;
    const int sh1 = sh0 + 1;

    int sc0, m0, sc1, m1;
    decode_q5k_pair_scales(hdr.y, hdr.z, hdr.w, pair, sc0, m0, sc1, m1);

    const uint32_t qh4 = ld_stream_u32(blk->qh + 4 * g);
    const uint32_t ql4 = ld_stream_u32(blk->qs + 32 * pair + 4 * g);

    const float d0 = dm.x * static_cast<float>(sc0);
    const float min0 = dm.y * static_cast<float>(m0);
    const float d1 = dm.x * static_cast<float>(sc1);
    const float min1 = dm.y * static_cast<float>(m1);

    float4 o0, o1;
    {
        const uint32_t b0 = (ql4 >>  0) & 0xFu; const uint32_t h0 = ((qh4 >> ( 0 + sh0)) & 1u) << 4;
        const uint32_t b1 = (ql4 >>  8) & 0xFu; const uint32_t h1 = ((qh4 >> ( 8 + sh0)) & 1u) << 4;
        const uint32_t b2 = (ql4 >> 16) & 0xFu; const uint32_t h2 = ((qh4 >> (16 + sh0)) & 1u) << 4;
        const uint32_t b3 = (ql4 >> 24) & 0xFu; const uint32_t h3 = ((qh4 >> (24 + sh0)) & 1u) << 4;
        o0.x = d0 * static_cast<float>(b0 | h0) - min0;
        o0.y = d0 * static_cast<float>(b1 | h1) - min0;
        o0.z = d0 * static_cast<float>(b2 | h2) - min0;
        o0.w = d0 * static_cast<float>(b3 | h3) - min0;
    }
    {
        const uint32_t b0 = (ql4 >>  4) & 0xFu; const uint32_t h0 = ((qh4 >> ( 0 + sh1)) & 1u) << 4;
        const uint32_t b1 = (ql4 >> 12) & 0xFu; const uint32_t h1 = ((qh4 >> ( 8 + sh1)) & 1u) << 4;
        const uint32_t b2 = (ql4 >> 20) & 0xFu; const uint32_t h2 = ((qh4 >> (16 + sh1)) & 1u) << 4;
        const uint32_t b3 = (ql4 >> 28) & 0xFu; const uint32_t h3 = ((qh4 >> (24 + sh1)) & 1u) << 4;
        o1.x = d1 * static_cast<float>(b0 | h0) - min1;
        o1.y = d1 * static_cast<float>(b1 | h1) - min1;
        o1.z = d1 * static_cast<float>(b2 | h2) - min1;
        o1.w = d1 * static_cast<float>(b3 | h3) - min1;
    }

    float* dst = out + static_cast<size_t>(tok) * d + ib * 256 + pair * 64 + g * 4;
    *reinterpret_cast<float4*>(dst)      = o0;
    *reinterpret_cast<float4*>(dst + 32) = o1;
}

// ---------------------------------------------------------------------------
// 6. Fast Dequant to BF16 (for cuBLASLt Tensor Core Prefill GEMM)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4)
dequant_q5k_to_bf16_kernel(
    const block_q5_K* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t total_blocks) {
    const size_t warp_global = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= total_blocks) return;

    const block_q5_K* blk = src + warp_global;
    const uint4 hdr = ld_l2_u4(blk);
    half2 dm_h2;
    memcpy(&dm_h2, &hdr.x, sizeof(half2));
    const float2 dm = __half22float2(dm_h2);

    const int pair = lane >> 3;
    const int g = lane & 7;
    const int sh0 = 2 * pair;
    const int sh1 = sh0 + 1;

    int sc0, m0, sc1, m1;
    decode_q5k_pair_scales(hdr.y, hdr.z, hdr.w, pair, sc0, m0, sc1, m1);

    const uint32_t qh4 = ld_l2_u32(blk->qh + 4 * g);
    const uint32_t ql4 = ld_stream_u32(blk->qs + 32 * pair + 4 * g);

    const float d0 = dm.x * static_cast<float>(sc0);
    const float min0 = dm.y * static_cast<float>(m0);
    const float d1 = dm.x * static_cast<float>(sc1);
    const float min1 = dm.y * static_cast<float>(m1);

    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
        dst + warp_global * 256 + pair * 64 + g * 4);

    {
        const float f0 = d0 * static_cast<float>(((ql4 >>  0) & 0xFu) | (((qh4 >> ( 0 + sh0)) & 1u) << 4)) - min0;
        const float f1 = d0 * static_cast<float>(((ql4 >>  8) & 0xFu) | (((qh4 >> ( 8 + sh0)) & 1u) << 4)) - min0;
        const float f2 = d0 * static_cast<float>(((ql4 >> 16) & 0xFu) | (((qh4 >> (16 + sh0)) & 1u) << 4)) - min0;
        const float f3 = d0 * static_cast<float>(((ql4 >> 24) & 0xFu) | (((qh4 >> (24 + sh0)) & 1u) << 4)) - min0;
        dst2[0] = __floats2bfloat162_rn(f0, f1);
        dst2[1] = __floats2bfloat162_rn(f2, f3);
    }
    {
        const float f0 = d1 * static_cast<float>(((ql4 >>  4) & 0xFu) | (((qh4 >> ( 0 + sh1)) & 1u) << 4)) - min1;
        const float f1 = d1 * static_cast<float>(((ql4 >> 12) & 0xFu) | (((qh4 >> ( 8 + sh1)) & 1u) << 4)) - min1;
        const float f2 = d1 * static_cast<float>(((ql4 >> 20) & 0xFu) | (((qh4 >> (16 + sh1)) & 1u) << 4)) - min1;
        const float f3 = d1 * static_cast<float>(((ql4 >> 28) & 0xFu) | (((qh4 >> (24 + sh1)) & 1u) << 4)) - min1;
        dst2[16] = __floats2bfloat162_rn(f0, f1);
        dst2[17] = __floats2bfloat162_rn(f2, f3);
    }
}

__global__ void __launch_bounds__(256, 4)
dequant_q6k_to_bf16_kernel(
    const block_q6_K* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t total_blocks) {
    const size_t warp_global = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= total_blocks) return;

    const block_q6_K* blk = src + warp_global;
    const uint16_t d_bits = ld_l2_u16(&blk->d);
    half d_h;
    memcpy(&d_h, &d_bits, sizeof(half));
    const float d_blk = __half2float(d_h);

    const int half_idx = lane >> 4;
    const int hl = lane & 15;
    const int qpair = hl >> 3;
    const int g = hl & 7;
    const int is = g >> 2;
    const int shift_lo = qpair * 2;
    const int shift_hi = shift_lo + 4;

    const uint32_t ql4 = ld_stream_u32_b2(blk->ql + half_idx * 64 + qpair * 32 + 4 * g);
    const uint32_t qh4 = ld_l2_u32_b2(blk->qh + half_idx * 32 + 4 * g);

    const float s_lo = d_blk * static_cast<float>(blk->scales[half_idx * 8 + qpair * 2 + is]);
    const float s_hi = d_blk * static_cast<float>(blk->scales[half_idx * 8 + qpair * 2 + 4 + is]);

    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
        dst + warp_global * 256 + half_idx * 128 + qpair * 32 + 4 * g);

    {
        const int q0 = static_cast<int>(((ql4 >>  0) & 0xFu) | (((qh4 >> ( 0 + shift_lo)) & 3u) << 4)) - 32;
        const int q1 = static_cast<int>(((ql4 >>  8) & 0xFu) | (((qh4 >> ( 8 + shift_lo)) & 3u) << 4)) - 32;
        const int q2 = static_cast<int>(((ql4 >> 16) & 0xFu) | (((qh4 >> (16 + shift_lo)) & 3u) << 4)) - 32;
        const int q3 = static_cast<int>(((ql4 >> 24) & 0xFu) | (((qh4 >> (24 + shift_lo)) & 3u) << 4)) - 32;
        dst2[0] = __floats2bfloat162_rn(s_lo * static_cast<float>(q0), s_lo * static_cast<float>(q1));
        dst2[1] = __floats2bfloat162_rn(s_lo * static_cast<float>(q2), s_lo * static_cast<float>(q3));
    }
    {
        const int q0 = static_cast<int>(((ql4 >>  4) & 0xFu) | (((qh4 >> ( 0 + shift_hi)) & 3u) << 4)) - 32;
        const int q1 = static_cast<int>(((ql4 >> 12) & 0xFu) | (((qh4 >> ( 8 + shift_hi)) & 3u) << 4)) - 32;
        const int q2 = static_cast<int>(((ql4 >> 20) & 0xFu) | (((qh4 >> (16 + shift_hi)) & 3u) << 4)) - 32;
        const int q3 = static_cast<int>(((ql4 >> 28) & 0xFu) | (((qh4 >> (24 + shift_hi)) & 3u) << 4)) - 32;
        dst2[32] = __floats2bfloat162_rn(s_hi * static_cast<float>(q0), s_hi * static_cast<float>(q1));
        dst2[33] = __floats2bfloat162_rn(s_hi * static_cast<float>(q2), s_hi * static_cast<float>(q3));
    }
}

__global__ void __launch_bounds__(256, 4)
f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int n_elems) {
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n_elems) {
        const float4 v = *reinterpret_cast<const float4*>(src + idx);
        __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(dst + idx);
        d2[0] = __floats2bfloat162_rn(v.x, v.y);
        d2[1] = __floats2bfloat162_rn(v.z, v.w);
    } else {
        for (int i = idx; i < n_elems; ++i) {
            dst[i] = __float2bfloat16(src[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. RMSNorm (raw GGUF weight, eps=1e-6, vectorized float4)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4)
residual_add_rmsnorm_q8_1_f32_kernel(
    float* __restrict__ x_inout,
    const float* __restrict__ residual,
    const float* __restrict__ w,
    block_q8_1_f32* __restrict__ out_q8,
    int d,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float* xr = x_inout + static_cast<size_t>(row) * d;
    const float* rr = residual + static_cast<size_t>(row) * d;
    float sum_sq = 0.0f;
    const int vec_d = d >> 2;
    float4* xv = reinterpret_cast<float4*>(xr);
    const float4* rv = reinterpret_cast<const float4*>(rr);
    for (int i = tid; i < vec_d; i += 256) {
        const float4 a = xv[i];
        const float4 b = rv[i];
        const float4 s = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        xv[i] = s;
        sum_sq += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
    }

    sum_sq = warp_reduce_sum<32>(sum_sq);
    __shared__ float smem[8];
    if (lane == 0) smem[warp_id] = sum_sq;
    __syncthreads();

    if (warp_id == 0) {
        float total = (lane < 8) ? smem[lane] : 0.0f;
        total = warp_reduce_sum<8>(total);
        if (lane == 0) smem[0] = rsqrtf(total / static_cast<float>(d) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    const int nb_q8 = d >> 5;
    block_q8_1_f32* row_out = out_q8 + static_cast<size_t>(row) * nb_q8;
    for (int b = warp_id; b < nb_q8; b += 8) {
        const int idx = b * 32 + lane;
        const float val = xr[idx] * inv_rms * w[idx];
        const float amax = warp_reduce_max<32>(fabsf(val));
        const float sum = warp_reduce_sum<32>(val);
        const float d8 = amax * (1.0f / 127.0f);
        const float inv_d8 = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q_int = __float2int_rn(val * inv_d8);
        row_out[b].qs[lane] = static_cast<int8_t>(max(-127, min(127, q_int)));
        if (lane == 0) {
            row_out[b].d = d8;
            row_out[b].s = sum;
        }
    }
}

__global__ void __launch_bounds__(256, 4)
rmsnorm_q8_1_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    block_q8_1_f32* __restrict__ out_q8,
    int d,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float* xr = x + static_cast<size_t>(row) * d;
    float sum_sq = 0.0f;
    const int vec_d = d >> 2;
    const float4* xv = reinterpret_cast<const float4*>(xr);
    for (int i = tid; i < vec_d; i += 256) {
        const float4 v = xv[i];
        sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    sum_sq = warp_reduce_sum<32>(sum_sq);
    __shared__ float smem[8];
    if (lane == 0) smem[warp_id] = sum_sq;
    __syncthreads();

    if (warp_id == 0) {
        float total = (lane < 8) ? smem[lane] : 0.0f;
        total = warp_reduce_sum<8>(total);
        if (lane == 0) smem[0] = rsqrtf(total / static_cast<float>(d) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    const int nb_q8 = d >> 5;
    block_q8_1_f32* row_out = out_q8 + static_cast<size_t>(row) * nb_q8;
    for (int b = warp_id; b < nb_q8; b += 8) {
        const int idx = b * 32 + lane;
        const float val = xr[idx] * inv_rms * w[idx];
        const float amax = warp_reduce_max<32>(fabsf(val));
        const float sum = warp_reduce_sum<32>(val);
        const float d8 = amax * (1.0f / 127.0f);
        const float inv_d8 = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q_int = __float2int_rn(val * inv_d8);
        row_out[b].qs[lane] = static_cast<int8_t>(max(-127, min(127, q_int)));
        if (lane == 0) {
            row_out[b].d = d8;
            row_out[b].s = sum;
        }
    }
}

__device__ __forceinline__ void rmsnorm_row_device(
    const float* __restrict__ xr,
    const float* __restrict__ w,
    float* __restrict__ yr,
    int d,
    float eps) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float sum_sq = 0.0f;
    if ((d & 3) == 0) {
        const int vec_d = d >> 2;
        const float4* xv = reinterpret_cast<const float4*>(xr);
        for (int i = tid; i < vec_d; i += blockDim.x) {
            const float4 v = xv[i];
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = tid; i < d; i += blockDim.x) {
            const float v = xr[i];
            sum_sq += v * v;
        }
    }

    sum_sq = warp_reduce_sum<32>(sum_sq);
    __shared__ float smem[8];
    if (lane == 0) smem[warp_id] = sum_sq;
    __syncthreads();

    float total_sq = (tid < 8) ? smem[tid] : 0.0f;
    if (warp_id == 0) {
        total_sq = warp_reduce_sum<8>(total_sq);
        if (lane == 0) smem[0] = rsqrtf(total_sq / static_cast<float>(d) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    if ((d & 3) == 0) {
        const int vec_d = d >> 2;
        const float4* xv = reinterpret_cast<const float4*>(xr);
        const float4* wv = reinterpret_cast<const float4*>(w);
        float4* yv = reinterpret_cast<float4*>(yr);
        for (int i = tid; i < vec_d; i += blockDim.x) {
            const float4 v = xv[i];
            const float4 wt = wv[i];
            yv[i] = make_float4(
                v.x * inv_rms * wt.x,
                v.y * inv_rms * wt.y,
                v.z * inv_rms * wt.z,
                v.w * inv_rms * wt.w);
        }
    } else {
        for (int i = tid; i < d; i += blockDim.x) {
            yr[i] = xr[i] * inv_rms * w[i];
        }
    }
}

__global__ void __launch_bounds__(256, 4)
rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int d,
    float eps) {
    const int row = blockIdx.x;
    const float* xr = x + static_cast<size_t>(row) * d;
    float* yr = out + static_cast<size_t>(row) * d;
    rmsnorm_row_device(xr, w, yr, d, eps);
}

__global__ void __launch_bounds__(256, 4)
mtp_concat_norm_f32_kernel(
    const float* __restrict__ e_f32,
    const float* __restrict__ h_f32,
    const float* __restrict__ enorm_w,
    const float* __restrict__ hnorm_w,
    float* __restrict__ out_2d,
    int d,
    float eps) {
    const int row = blockIdx.x;
    const int branch = blockIdx.y;
    const float* xr = (branch == 0 ? e_f32 : h_f32) + static_cast<size_t>(row) * d;
    const float* w = (branch == 0) ? enorm_w : hnorm_w;
    float* yr = out_2d + static_cast<size_t>(row) * (2 * static_cast<size_t>(d)) +
                static_cast<size_t>(branch) * d;
    rmsnorm_row_device(xr, w, yr, d, eps);
}

// ---------------------------------------------------------------------------
// 8. Causal 4-tap Depthwise Conv1D + SiLU + Rolling State Update
//    weight:     [c, 4] (GGUF dims (4, c): tap 0=t-3, 1=t-2, 2=t-1, 3=t)
//    conv_state: [3, c] row-major (row 0=t-3, row 1=t-2, row 2=t-1)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4)
causal_conv1d_silu_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ conv_state,
    float* __restrict__ out,
    int m,
    int c) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= c) return;

    const float4 wt = reinterpret_cast<const float4*>(weight)[ch];
    float s0 = conv_state[0 * c + ch];
    float s1 = conv_state[1 * c + ch];
    float s2 = conv_state[2 * c + ch];

    for (int t = 0; t < m; ++t) {
        const float xt = x[static_cast<size_t>(t) * c + ch];
        const float acc = fmaf(s0, wt.x, fmaf(s1, wt.y, fmaf(s2, wt.z, xt * wt.w)));
        out[static_cast<size_t>(t) * c + ch] = silu_f32(acc);
        s0 = s1;
        s1 = s2;
        s2 = xt;
    }

    conv_state[0 * c + ch] = s0;
    conv_state[1 * c + ch] = s1;
    conv_state[2 * c + ch] = s2;
}

// ---------------------------------------------------------------------------
// 9. GDN Prep: L2-norm Q & K + softplus(alpha + dt_bias)*ssm_a + sigmoid(beta)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128, 4)
gdn_prep_f32_kernel(
    float* __restrict__ q_inout,
    float* __restrict__ k_inout,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ gate_out,
    float* __restrict__ beta_out,
    int m,
    int n_k_heads,
    int n_v_heads,
    int head_dim,
    int qk_tok_stride,
    float eps) {
    // Grid.x = 2 * n_k_heads + 1 (0..n_k_heads-1: Q heads, n_k_heads..2*n_k_heads-1: K heads, last: gate/beta)
    // Grid.y = m (tokens)
    const int task = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;

    if (task < 2 * n_k_heads) {
        const bool is_k = (task >= n_k_heads);
        const int kh = is_k ? (task - n_k_heads) : task;
        float* vec = (is_k ? k_inout : q_inout) + static_cast<size_t>(t) * qk_tok_stride + kh * head_dim;

        // head_dim == 128 -> 128 threads, 1 element per thread (or loop for general head_dim)
        float sum_sq = 0.0f;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            const float v = vec[d];
            sum_sq += v * v;
        }
        sum_sq = warp_reduce_sum<32>(sum_sq);
        __shared__ float smem[4];
        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) smem[warp_id] = sum_sq;
        __syncthreads();
        if (warp_id == 0) {
            float total = (lane < 4) ? smem[lane] : 0.0f;
            total = warp_reduce_sum<4>(total);
            if (lane == 0) smem[0] = rsqrtf(total + eps);
        }
        __syncthreads();
        const float inv_norm = smem[0];
        for (int d = tid; d < head_dim; d += blockDim.x) {
            vec[d] *= inv_norm;
        }
    } else {
        for (int vh = tid; vh < n_v_heads; vh += blockDim.x) {
            const size_t idx = static_cast<size_t>(t) * n_v_heads + vh;
            const float a = alpha_raw[idx] + dt_bias[vh];
            gate_out[idx] = softplus_f32(a) * ssm_a[vh];
            beta_out[idx] = sigmoid_f32(beta_raw[idx]);
        }
    }
}

// ---------------------------------------------------------------------------
// 10. Gated DeltaNet Recurrence (S_v = 128, cyclic k_head = v_head % n_k_heads)
//     Matches llama.cpp gated_delta_net.cu: 4 cols/warp, 8 lanes/col, 16 rows/lane
//     State stored transposed: state[(v_head * 128 + col) * 128 + row] = S[row][col]
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128, 4)
gated_delta_net_s128_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ state,
    float* __restrict__ out,
    int m,
    int n_k_heads,
    int n_v_heads,
    int q_tok_stride,
    int k_tok_stride,
    int v_tok_stride) {
    constexpr int S_V = 128;
    constexpr int COLS_PER_WARP = 4;
    constexpr int LANES_PER_COL = 8;
    constexpr int ROWS_PER_LANE = S_V / LANES_PER_COL; // 16
    constexpr float SCALE = 0.08838834764831844f;      // 1 / sqrt(128)

    const int v_head = blockIdx.x;
    const int k_head = v_head % n_k_heads;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_in_warp = lane >> 3;  // 0..3
    const int lane_in_col = lane & 7;   // 0..7
    const int col = (blockIdx.y * 4 + warp_id) * COLS_PER_WARP + col_in_warp;

    float* state_col = state + (static_cast<size_t>(v_head) * S_V + col) * S_V;

    float s_shard[ROWS_PER_LANE];
#pragma unroll
    for (int r = 0; r < ROWS_PER_LANE; ++r) {
        s_shard[r] = state_col[r * LANES_PER_COL + lane_in_col];
    }

    for (int t = 0; t < m; ++t) {
        const float* q_t = q + static_cast<size_t>(t) * q_tok_stride + k_head * S_V;
        const float* k_t = k + static_cast<size_t>(t) * k_tok_stride + k_head * S_V;
        const float* v_t = v + static_cast<size_t>(t) * v_tok_stride + v_head * S_V;

        const size_t gb_idx = static_cast<size_t>(t) * n_v_heads + v_head;
        const float g_val = expf(gate[gb_idx]);
        const float beta_val = beta[gb_idx];

        float k_reg[ROWS_PER_LANE];
        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) {
            const int row = r * LANES_PER_COL + lane_in_col;
            k_reg[r] = k_t[row];
            kv_shard = fmaf(s_shard[r], k_reg[r], kv_shard);
        }
        const float kv_col = warp_reduce_sum<LANES_PER_COL>(kv_shard);
        const float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS_PER_LANE; ++r) {
            const int row = r * LANES_PER_COL + lane_in_col;
            s_shard[r] = fmaf(k_reg[r], delta_col, g_val * s_shard[r]);
            attn_partial = fmaf(s_shard[r], q_t[row], attn_partial);
        }
        const float attn_col = warp_reduce_sum<LANES_PER_COL>(attn_partial);

        if (lane_in_col == 0) {
            out[(static_cast<size_t>(t) * n_v_heads + v_head) * S_V + col] = attn_col * SCALE;
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS_PER_LANE; ++r) {
        state_col[r * LANES_PER_COL + lane_in_col] = s_shard[r];
    }
}

// ---------------------------------------------------------------------------
// 11. Per-head Gated RMSNorm * SiLU(z) (1 warp per head for head_dim=128)
// ---------------------------------------------------------------------------

// Fused per-head gated RMSNorm * silu(z) -> Q8_1_F32 (head_dim == 128 -> 4 Q8_1 blocks per head)
// 1 warp per head; 4 consecutive 32-element blocks quantized directly without FP32 round-trip!
__global__ void __launch_bounds__(128, 4)
gated_rmsnorm_silu_q8_1_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ z,
    block_q8_1_f32* __restrict__ out_q8,
    int total_heads,
    float eps) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= total_heads) return;

    const float* xh = x + static_cast<size_t>(warp_global) * 128;
    const float* zh = z + static_cast<size_t>(warp_global) * 128;
    block_q8_1_f32* dst = out_q8 + static_cast<size_t>(warp_global) * 4;

    // Load all 4 x 32-element sub-blocks into registers (each lane holds lane, lane+32, lane+64, lane+96)
    const float x0 = xh[lane +  0];
    const float x1 = xh[lane + 32];
    const float x2 = xh[lane + 64];
    const float x3 = xh[lane + 96];

    const float sq = warp_reduce_sum<32>(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    const float v[4] = {
        x0 * inv_rms * weight[lane +  0] * silu_f32(zh[lane +  0]),
        x1 * inv_rms * weight[lane + 32] * silu_f32(zh[lane + 32]),
        x2 * inv_rms * weight[lane + 64] * silu_f32(zh[lane + 64]),
        x3 * inv_rms * weight[lane + 96] * silu_f32(zh[lane + 96]),
    };

#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float val = v[b];
        const float amax = warp_reduce_max<32>(fabsf(val));
        const float sum = warp_reduce_sum<32>(val);
        const float d8 = amax * (1.0f / 127.0f);
        const float inv_d8 = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q_int = __float2int_rn(val * inv_d8);
        dst[b].qs[lane] = static_cast<int8_t>(max(-127, min(127, q_int)));
        if (lane == 0) {
            dst[b].d = d8;
            dst[b].s = sum;
        }
    }
}

__global__ void __launch_bounds__(128, 4)
gated_rmsnorm_silu_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ z,
    float* __restrict__ out,
    int total_heads,
    int head_dim,
    float eps) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= total_heads) return;

    const float* xh = x + static_cast<size_t>(warp_global) * head_dim;
    const float* zh = z + static_cast<size_t>(warp_global) * head_dim;
    float* yh = out + static_cast<size_t>(warp_global) * head_dim;

    if (head_dim == 128) {
        const float4 xv = reinterpret_cast<const float4*>(xh)[lane];
        const float4 wv = reinterpret_cast<const float4*>(weight)[lane];
        const float4 zv = reinterpret_cast<const float4*>(zh)[lane];
        const float sq = warp_reduce_sum<32>(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w);
        const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
        reinterpret_cast<float4*>(yh)[lane] = make_float4(
            xv.x * inv_rms * wv.x * silu_f32(zv.x),
            xv.y * inv_rms * wv.y * silu_f32(zv.y),
            xv.z * inv_rms * wv.z * silu_f32(zv.z),
            xv.w * inv_rms * wv.w * silu_f32(zv.w));
    } else {
        float sq = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            const float v = xh[d];
            sq += v * v;
        }
        sq = warp_reduce_sum<32>(sq);
        const float inv_rms = rsqrtf(sq / static_cast<float>(head_dim) + eps);
        for (int d = lane; d < head_dim; d += 32) {
            yh[d] = xh[d] * inv_rms * weight[d] * silu_f32(zh[d]);
        }
    }
}

// ---------------------------------------------------------------------------
// 12. Full Attention: Split Q/Gate + Q/K RMSNorm + Partial NeoX RoPE + KV Write
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4)
split_q_gate_norm_rope_f32_kernel(
    const float* __restrict__ q_gate_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int32_t* __restrict__ d_start_pos,
    int32_t start_pos_host,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int n_rot,
    int max_ctx,
    float eps,
    float freq_base) {
    // blockIdx.x: 0..n_q_heads-1 (Q + gate), n_q_heads..n_q_heads+n_kv_heads-1 (K + V -> KV cache)
    // blockIdx.y: token t in 0..m-1
    const int head_slot = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x; // 0..255 (head_dim == 256)
    if (d >= head_dim) return;

    const int32_t base_pos = (d_start_pos != nullptr) ? d_start_pos[0] : start_pos_host;
    const int32_t pos = base_pos + t;

    const bool is_q = (head_slot < n_q_heads);
    const int h = is_q ? head_slot : (head_slot - n_q_heads);

    float val;
    if (is_q) {
        const size_t in_base = (static_cast<size_t>(t) * n_q_heads + h) * (2 * head_dim);
        val = q_gate_in[in_base + d];
        const float g_val = q_gate_in[in_base + head_dim + d];
        gate_out[(static_cast<size_t>(t) * n_q_heads + h) * head_dim + d] = g_val;
    } else {
        const size_t kv_in_idx = (static_cast<size_t>(t) * n_kv_heads + h) * head_dim + d;
        val = k_in[kv_in_idx];
        const float v_val = v_in[kv_in_idx];
        const size_t cache_idx = (static_cast<size_t>(h) * max_ctx + pos) * head_dim + d;
        v_cache[cache_idx] = __float2half(v_val);
    }

    // Per-head RMSNorm across 256 threads
    const int warp_id = d >> 5;
    const int lane = d & 31;
    float sq = warp_reduce_sum<32>(val * val);
    __shared__ float smem_red[8];
    __shared__ float smem_vec[256];
    if (lane == 0) smem_red[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float total = (lane < 8) ? smem_red[lane] : 0.0f;
        total = warp_reduce_sum<8>(total);
        if (lane == 0) smem_red[0] = rsqrtf(total / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    const float inv_rms = smem_red[0];
    const float w_norm = is_q ? q_norm_w[d] : k_norm_w[d];
    const float normed = val * inv_rms * w_norm;
    smem_vec[d] = normed;
    __syncthreads();

    // Partial NeoX RoPE on dims 0..n_rot-1 (split-half (i, i + half_rot)), dims >= n_rot unchanged.
    // Use FP64 angle math so --use_fast_math never loses phase precision at 262K context.
    float out_val = normed;
    const int half_rot = n_rot >> 1;
    if (d < n_rot) {
        const int i = (d < half_rot) ? d : (d - half_rot);
        const double inv_freq = pow(static_cast<double>(freq_base), -2.0 * static_cast<double>(i) / static_cast<double>(n_rot));
        const double angle = static_cast<double>(pos) * inv_freq;
        double s_d, c_d;
        sincos(angle, &s_d, &c_d);
        const float c = static_cast<float>(c_d);
        const float s = static_cast<float>(s_d);
        const float x0 = smem_vec[i];
        const float x1 = smem_vec[i + half_rot];
        out_val = (d < half_rot) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        q_out[(static_cast<size_t>(t) * n_q_heads + h) * head_dim + d] = out_val;
    } else {
        const size_t cache_idx = (static_cast<size_t>(h) * max_ctx + pos) * head_dim + d;
        k_cache[cache_idx] = __float2half(out_val);
    }
}

// ---------------------------------------------------------------------------
// 13. Full GQA Decode & Prefill Attention (head_dim=256, FP16 KV, fused *= sigmoid(gate))
//     Vectorized uint4 (8 FP16s/lane x 32 lanes = 256 dims coalesced) + online softmax
// ---------------------------------------------------------------------------

template <int NUM_WARPS>
__device__ __forceinline__ void gqa_attn_head_impl(
    const float* __restrict__ q_head,
    const float* __restrict__ gate_head,
    const __half* __restrict__ k_kv,
    const __half* __restrict__ v_kv,
    float* __restrict__ out_head,
    int seq_len,
    float scale) {
    constexpr int DIMS_PER_LANE = 8; // 32 lanes * 8 = 256
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d_base = lane * DIMS_PER_LANE;

    // Load Q[256] into registers (8 floats/lane via two float4s)
    const float4 q0 = *reinterpret_cast<const float4*>(q_head + d_base);
    const float4 q1 = *reinterpret_cast<const float4*>(q_head + d_base + 4);

    float acc[DIMS_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const uint4 k_pack = *reinterpret_cast<const uint4*>(k_kv + static_cast<size_t>(t) * 256 + d_base);
        const half2* kh2 = reinterpret_cast<const half2*>(&k_pack);
        const float2 k0 = __half22float2(kh2[0]);
        const float2 k1 = __half22float2(kh2[1]);
        const float2 k2 = __half22float2(kh2[2]);
        const float2 k3 = __half22float2(kh2[3]);

        float dot = q0.x * k0.x + q0.y * k0.y + q0.z * k1.x + q0.w * k1.y
                  + q1.x * k2.x + q1.y * k2.y + q1.z * k3.x + q1.w * k3.y;
        const float score = warp_reduce_sum<32>(dot) * scale;

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
        const float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        const uint4 v_pack = *reinterpret_cast<const uint4*>(v_kv + static_cast<size_t>(t) * 256 + d_base);
        const half2* vh2 = reinterpret_cast<const half2*>(&v_pack);
        const float2 v0 = __half22float2(vh2[0]);
        const float2 v1 = __half22float2(vh2[1]);
        const float2 v2 = __half22float2(vh2[2]);
        const float2 v3 = __half22float2(vh2[3]);

        acc[0] = fmaf(p, v0.x, acc[0] * alpha);
        acc[1] = fmaf(p, v0.y, acc[1] * alpha);
        acc[2] = fmaf(p, v1.x, acc[2] * alpha);
        acc[3] = fmaf(p, v1.y, acc[3] * alpha);
        acc[4] = fmaf(p, v2.x, acc[4] * alpha);
        acc[5] = fmaf(p, v2.y, acc[5] * alpha);
        acc[6] = fmaf(p, v3.x, acc[6] * alpha);
        acc[7] = fmaf(p, v3.y, acc[7] * alpha);
    }

    // Cross-warp online softmax merge in SMEM
    __shared__ float smem_m[NUM_WARPS];
    __shared__ float smem_l[NUM_WARPS];
    __shared__ float smem_acc[NUM_WARPS][256];

    if (lane == 0) {
        smem_m[warp_id] = m_max;
        smem_l[warp_id] = l_sum;
    }
    *reinterpret_cast<float4*>(&smem_acc[warp_id][d_base])     = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(&smem_acc[warp_id][d_base + 4]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    __syncthreads();

    if (warp_id == 0) {
        float global_m = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            global_m = fmaxf(global_m, smem_m[w]);
        }

        float global_l = 0.0f;
        float out_v[DIMS_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (smem_l[w] > 0.0f) {
                const float scale_w = expf(smem_m[w] - global_m);
                global_l += smem_l[w] * scale_w;
                const float4 a0 = *reinterpret_cast<const float4*>(&smem_acc[w][d_base]);
                const float4 a1 = *reinterpret_cast<const float4*>(&smem_acc[w][d_base + 4]);
                out_v[0] = fmaf(scale_w, a0.x, out_v[0]);
                out_v[1] = fmaf(scale_w, a0.y, out_v[1]);
                out_v[2] = fmaf(scale_w, a0.z, out_v[2]);
                out_v[3] = fmaf(scale_w, a0.w, out_v[3]);
                out_v[4] = fmaf(scale_w, a1.x, out_v[4]);
                out_v[5] = fmaf(scale_w, a1.y, out_v[5]);
                out_v[6] = fmaf(scale_w, a1.z, out_v[6]);
                out_v[7] = fmaf(scale_w, a1.w, out_v[7]);
            }
        }

        const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
        const float4 g0 = *reinterpret_cast<const float4*>(gate_head + d_base);
        const float4 g1 = *reinterpret_cast<const float4*>(gate_head + d_base + 4);
        *reinterpret_cast<float4*>(out_head + d_base) = make_float4(
            out_v[0] * inv_l * sigmoid_f32(g0.x),
            out_v[1] * inv_l * sigmoid_f32(g0.y),
            out_v[2] * inv_l * sigmoid_f32(g0.z),
            out_v[3] * inv_l * sigmoid_f32(g0.w));
        *reinterpret_cast<float4*>(out_head + d_base + 4) = make_float4(
            out_v[4] * inv_l * sigmoid_f32(g1.x),
            out_v[5] * inv_l * sigmoid_f32(g1.y),
            out_v[6] * inv_l * sigmoid_f32(g1.z),
            out_v[7] * inv_l * sigmoid_f32(g1.w));
    }
}

__global__ void __launch_bounds__(256, 2)
gqa_attn_decode_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,
    const int32_t* __restrict__ d_seq_len,
    int32_t seq_len_host,
    int n_q_heads,
    int n_kv_heads,
    int max_ctx,
    float scale) {
    const int qh = blockIdx.x;
    if (qh >= n_q_heads) return;
    const int group = n_q_heads / n_kv_heads;
    const int kvh = qh / group;
    const int seq_len = (d_seq_len != nullptr) ? d_seq_len[0] : seq_len_host;

    const size_t kv_off = static_cast<size_t>(kvh) * max_ctx * 256;
    gqa_attn_head_impl<8>(
        q + static_cast<size_t>(qh) * 256,
        gate + static_cast<size_t>(qh) * 256,
        k_cache + kv_off,
        v_cache + kv_off,
        out + static_cast<size_t>(qh) * 256,
        seq_len,
        scale);
}

__global__ void __launch_bounds__(256, 2)
gqa_attn_decode_multi_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,
    int m,
    const int32_t* __restrict__ d_start_pos,
    int32_t start_pos_host,
    int n_q_heads,
    int n_kv_heads,
    int max_ctx,
    float scale) {
    const int qh = blockIdx.x;
    const int row = blockIdx.y;
    if (qh >= n_q_heads || row >= m) return;
    const int group = n_q_heads / n_kv_heads;
    const int kvh = qh / group;
    const int start_pos = (d_start_pos != nullptr) ? d_start_pos[0] : start_pos_host;
    const int seq_len = start_pos + row + 1;

    const size_t row_off = (static_cast<size_t>(row) * n_q_heads + qh) * 256;
    const size_t kv_off = static_cast<size_t>(kvh) * max_ctx * 256;
    gqa_attn_head_impl<8>(
        q + row_off,
        gate + row_off,
        k_cache + kv_off,
        v_cache + kv_off,
        out + row_off,
        seq_len,
        scale);
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1,
    float c0,
    float c1,
    float c2,
    float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ uint32_t half2_to_u32(__half2 h) {
    uint32_t out;
    memcpy(&out, &h, sizeof(uint32_t));
    return out;
}

__global__ void __launch_bounds__(128, 2)
gqa_attn_prefill_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,
    int m,
    int start_pos,
    int n_q_heads,
    int n_kv_heads,
    int max_ctx,
    float scale) {
    constexpr int BQ = 64;
    constexpr int BKV = 16;
    constexpr int HEAD_DIM = 256;
    constexpr int STRIDE = 264; // +8 halfs avoids SMEM bank conflicts while preserving 16B alignment

    const int group = n_q_heads / n_kv_heads;
    const int local_qh = blockIdx.x;
    const int kvh = blockIdx.y;
    const int q_tile = blockIdx.z;
    const int qh = kvh * group + local_qh;

    const int warp_id = threadIdx.x >> 5; // 0..3 (16 query rows/warp)
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;       // 0..7
    const int t_in_g = lane & 3;          // 0..3

    const int tile_q_start = q_tile * BQ;
    const int tile_q_end = min(tile_q_start + BQ, m);
    if (tile_q_start >= m) return;
    const int cta_kv_end = start_pos + tile_q_end;

    const size_t kv_off = static_cast<size_t>(kvh) * max_ctx * HEAD_DIM;
    const __half* k_kv = k_cache + kv_off;
    const __half* v_kv = v_cache + kv_off;

    __shared__ alignas(16) __half smem_q[BQ][STRIDE];
    __shared__ alignas(16) __half smem_kv[BKV][STRIDE];

    // Stage Q[BQ, 256] FP32 -> FP16 into shared memory cleanly across all 4 warps.
    for (int r = warp_id; r < BQ; r += 4) {
        const int tok = tile_q_start + r;
        uint4 q_pack = make_uint4(0u, 0u, 0u, 0u);
        if (tok < m) {
            const size_t q_base = (static_cast<size_t>(tok) * n_q_heads + qh) * HEAD_DIM + lane * 8;
            const float4 q0 = *reinterpret_cast<const float4*>(q + q_base);
            const float4 q1 = *reinterpret_cast<const float4*>(q + q_base + 4);
            const __half2 h0 = __floats2half2_rn(q0.x, q0.y);
            const __half2 h1 = __floats2half2_rn(q0.z, q0.w);
            const __half2 h2 = __floats2half2_rn(q1.x, q1.y);
            const __half2 h3 = __floats2half2_rn(q1.z, q1.w);
            q_pack = make_uint4(
                half2_to_u32(h0), half2_to_u32(h1), half2_to_u32(h2), half2_to_u32(h3));
        }
        *reinterpret_cast<uint4*>(&smem_q[r][lane * 8]) = q_pack;
    }
    __syncthreads();

    const int row0_local = warp_id * 16 + group_id;
    const int row1_local = row0_local + 8;
    const int tok0 = tile_q_start + row0_local;
    const int tok1 = tile_q_start + row1_local;
    const int my_kv_end0 = (tok0 < m) ? (start_pos + tok0 + 1) : 0;
    const int my_kv_end1 = (tok1 < m) ? (start_pos + tok1 + 1) : 0;

    float o[32][4];
#pragma unroll
    for (int d_tile = 0; d_tile < 32; ++d_tile) {
        o[d_tile][0] = 0.0f;
        o[d_tile][1] = 0.0f;
        o[d_tile][2] = 0.0f;
        o[d_tile][3] = 0.0f;
    }
    float m0 = -FLT_MAX;
    float l0 = 0.0f;
    float m1 = -FLT_MAX;
    float l1 = 0.0f;

    for (int kv_base = 0; kv_base < cta_kv_end; kv_base += BKV) {
        const int tile_len = min(BKV, cta_kv_end - kv_base);

        // 1. Load K[BKV, 256] FP16 tile
        for (int r = warp_id; r < BKV; r += 4) {
            uint4 kv_pack = make_uint4(0u, 0u, 0u, 0u);
            if (r < tile_len) {
                const size_t row_off = static_cast<size_t>(kv_base + r) * HEAD_DIM + lane * 8;
                kv_pack = *reinterpret_cast<const uint4*>(k_kv + row_off);
            }
            *reinterpret_cast<uint4*>(&smem_kv[r][lane * 8]) = kv_pack;
        }
        __syncthreads();

        // 2. S[16, 16] = Q[16, 256] @ K[16, 256]^T using SM121 HMMA Tensor Cores
        float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int kd = 0; kd < 16; ++kd) {
            const int k_lo = kd * 16 + t_in_g * 2;
            const int k_hi = k_lo + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_q[row0_local][k_lo]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_q[row1_local][k_lo]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_q[row0_local][k_hi]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_q[row1_local][k_hi]);

#pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                const int kv_r = wn * 8 + group_id;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_kv[kv_r][k_lo]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_kv[kv_r][k_hi]);
                mma_m16n8k16_f16_f32(
                    s[wn][0], s[wn][1], s[wn][2], s[wn][3],
                    a0, a1, a2, a3, b0, b1,
                    s[wn][0], s[wn][1], s[wn][2], s[wn][3]);
            }
        }

        // 3. Causal mask + register-only tile online softmax + P[16, 16] HMMA fragment pack
        const int kv00 = kv_base + t_in_g * 2;
        const int kv01 = kv00 + 1;
        const int kv10 = kv_base + 8 + t_in_g * 2;
        const int kv11 = kv10 + 1;

        const float s00 = (kv00 < my_kv_end0) ? (s[0][0] * scale) : -FLT_MAX;
        const float s01 = (kv01 < my_kv_end0) ? (s[0][1] * scale) : -FLT_MAX;
        const float s10 = (kv10 < my_kv_end0) ? (s[1][0] * scale) : -FLT_MAX;
        const float s11 = (kv11 < my_kv_end0) ? (s[1][1] * scale) : -FLT_MAX;
        const float tile_m0 = warp_reduce_max<4>(fmaxf(fmaxf(s00, s01), fmaxf(s10, s11)));
        const bool valid0 = (kv_base < my_kv_end0);
        const float m_new0 = valid0 ? fmaxf(m0, tile_m0) : m0;
        const float alpha0 = valid0 ? ((m0 == -FLT_MAX) ? 0.0f : expf(m0 - m_new0)) : 1.0f;
        const float p00 = (kv00 < my_kv_end0) ? expf(s00 - m_new0) : 0.0f;
        const float p01 = (kv01 < my_kv_end0) ? expf(s01 - m_new0) : 0.0f;
        const float p10 = (kv10 < my_kv_end0) ? expf(s10 - m_new0) : 0.0f;
        const float p11 = (kv11 < my_kv_end0) ? expf(s11 - m_new0) : 0.0f;
        const float tile_l0 = warp_reduce_sum<4>(p00 + p01 + p10 + p11);
        if (valid0) {
            l0 = l0 * alpha0 + tile_l0;
            m0 = m_new0;
        }

        const float s20 = (kv00 < my_kv_end1) ? (s[0][2] * scale) : -FLT_MAX;
        const float s21 = (kv01 < my_kv_end1) ? (s[0][3] * scale) : -FLT_MAX;
        const float s30 = (kv10 < my_kv_end1) ? (s[1][2] * scale) : -FLT_MAX;
        const float s31 = (kv11 < my_kv_end1) ? (s[1][3] * scale) : -FLT_MAX;
        const float tile_m1 = warp_reduce_max<4>(fmaxf(fmaxf(s20, s21), fmaxf(s30, s31)));
        const bool valid1 = (kv_base < my_kv_end1);
        const float m_new1 = valid1 ? fmaxf(m1, tile_m1) : m1;
        const float alpha1 = valid1 ? ((m1 == -FLT_MAX) ? 0.0f : expf(m1 - m_new1)) : 1.0f;
        const float p20 = (kv00 < my_kv_end1) ? expf(s20 - m_new1) : 0.0f;
        const float p21 = (kv01 < my_kv_end1) ? expf(s21 - m_new1) : 0.0f;
        const float p30 = (kv10 < my_kv_end1) ? expf(s30 - m_new1) : 0.0f;
        const float p31 = (kv11 < my_kv_end1) ? expf(s31 - m_new1) : 0.0f;
        const float tile_l1 = warp_reduce_sum<4>(p20 + p21 + p30 + p31);
        if (valid1) {
            l1 = l1 * alpha1 + tile_l1;
            m1 = m_new1;
        }

#pragma unroll
        for (int d_tile = 0; d_tile < 32; ++d_tile) {
            o[d_tile][0] *= alpha0;
            o[d_tile][1] *= alpha0;
            o[d_tile][2] *= alpha1;
            o[d_tile][3] *= alpha1;
        }

        const uint32_t p_a0 = half2_to_u32(__floats2half2_rn(p00, p01));
        const uint32_t p_a1 = half2_to_u32(__floats2half2_rn(p20, p21));
        const uint32_t p_a2 = half2_to_u32(__floats2half2_rn(p10, p11));
        const uint32_t p_a3 = half2_to_u32(__floats2half2_rn(p30, p31));

        // 4. Load V[BKV, 256] FP16 tile
        __syncthreads();
        for (int r = warp_id; r < BKV; r += 4) {
            uint4 kv_pack = make_uint4(0u, 0u, 0u, 0u);
            if (r < tile_len) {
                const size_t row_off = static_cast<size_t>(kv_base + r) * HEAD_DIM + lane * 8;
                kv_pack = *reinterpret_cast<const uint4*>(v_kv + row_off);
            }
            *reinterpret_cast<uint4*>(&smem_kv[r][lane * 8]) = kv_pack;
        }
        __syncthreads();

        // 5. O[16, 256] += P[16, 16] @ V[16, 256]
        const int kv_i0 = t_in_g * 2;
        const int kv_i1 = kv_i0 + 1;
        const int kv_i2 = 8 + kv_i0;
        const int kv_i3 = kv_i2 + 1;
#pragma unroll
        for (int d_tile = 0; d_tile < 32; ++d_tile) {
            const int d_col = d_tile * 8 + group_id;
            const uint32_t b0 = half2_to_u32(
                __halves2half2(smem_kv[kv_i0][d_col], smem_kv[kv_i1][d_col]));
            const uint32_t b1 = half2_to_u32(
                __halves2half2(smem_kv[kv_i2][d_col], smem_kv[kv_i3][d_col]));
            mma_m16n8k16_f16_f32(
                o[d_tile][0], o[d_tile][1], o[d_tile][2], o[d_tile][3],
                p_a0, p_a1, p_a2, p_a3, b0, b1,
                o[d_tile][0], o[d_tile][1], o[d_tile][2], o[d_tile][3]);
        }
        __syncthreads();
    }

    if (tok0 < m) {
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const size_t off0 = (static_cast<size_t>(tok0) * n_q_heads + qh) * HEAD_DIM + t_in_g * 2;
#pragma unroll
        for (int d_tile = 0; d_tile < 32; ++d_tile) {
            const size_t idx = off0 + d_tile * 8;
            const float2 g = *reinterpret_cast<const float2*>(gate + idx);
            *reinterpret_cast<float2*>(out + idx) = make_float2(
                o[d_tile][0] * inv_l0 * sigmoid_f32(g.x),
                o[d_tile][1] * inv_l0 * sigmoid_f32(g.y));
        }
    }
    if (tok1 < m) {
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const size_t off1 = (static_cast<size_t>(tok1) * n_q_heads + qh) * HEAD_DIM + t_in_g * 2;
#pragma unroll
        for (int d_tile = 0; d_tile < 32; ++d_tile) {
            const size_t idx = off1 + d_tile * 8;
            const float2 g = *reinterpret_cast<const float2*>(gate + idx);
            *reinterpret_cast<float2*>(out + idx) = make_float2(
                o[d_tile][2] * inv_l1 * sigmoid_f32(g.x),
                o[d_tile][3] * inv_l1 * sigmoid_f32(g.y));
        }
    }
}

// ---------------------------------------------------------------------------
// 14. SwiGLU & Residual Add
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4)
swiglu_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n_elems) {
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n_elems) {
        const float4 g = *reinterpret_cast<const float4*>(gate + idx);
        const float4 u = *reinterpret_cast<const float4*>(up + idx);
        *reinterpret_cast<float4*>(out + idx) = make_float4(
            silu_f32(g.x) * u.x,
            silu_f32(g.y) * u.y,
            silu_f32(g.z) * u.z,
            silu_f32(g.w) * u.w);
    } else {
        for (int i = idx; i < n_elems; ++i) {
            out[i] = silu_f32(gate[i]) * up[i];
        }
    }
}

__global__ void __launch_bounds__(256, 4)
swiglu_to_bf16_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __nv_bfloat16* __restrict__ out_bf16,
    int n_elems) {
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n_elems) {
        const float4 g = *reinterpret_cast<const float4*>(gate + idx);
        const float4 u = *reinterpret_cast<const float4*>(up + idx);
        __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(out_bf16 + idx);
        dst2[0] = __floats2bfloat162_rn(silu_f32(g.x) * u.x, silu_f32(g.y) * u.y);
        dst2[1] = __floats2bfloat162_rn(silu_f32(g.z) * u.z, silu_f32(g.w) * u.w);
    } else {
        for (int i = idx; i < n_elems; ++i) {
            out_bf16[i] = __float2bfloat16(silu_f32(gate[i]) * up[i]);
        }
    }
}

__global__ void __launch_bounds__(256, 4)
residual_add_f32_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n_elems) {
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n_elems) {
        const float4 av = *reinterpret_cast<const float4*>(a + idx);
        const float4 bv = *reinterpret_cast<const float4*>(b + idx);
        *reinterpret_cast<float4*>(out + idx) = make_float4(
            av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
    } else {
        for (int i = idx; i < n_elems; ++i) {
            out[i] = a[i] + b[i];
        }
    }
}

// ---------------------------------------------------------------------------
// 15. Fast 2-stage Argmax & Top-K / Top-P Sampling (48 SMs, CUDA-graph safe)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float sample_logit(float x) { return x; }
__device__ __forceinline__ float sample_logit(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T, bool Batched = false>
__global__ void __launch_bounds__(256, 4)
argmax_stage1_kernel(
    const T* __restrict__ logits,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int vocab_size) {
    if constexpr (Batched) {
        const size_t row = blockIdx.y;
        logits += row * vocab_size;
        block_vals += row * gridDim.x;
        block_idxs += row * gridDim.x;
    }
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;

    for (int i = blockIdx.x * blockDim.x + tid; i < vocab_size; i += stride) {
        const float v = sample_logit(logits[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    // Warp reduce (max with lowest index tie-break)
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float smem_v[8];
    __shared__ int32_t smem_i[8];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        smem_v[warp_id] = best_v;
        smem_i[warp_id] = best_i;
    }
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane < 8) ? smem_v[lane] : -FLT_MAX;
        int32_t idx = (lane < 8) ? smem_i[lane] : INT32_MAX;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, offset);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            block_vals[blockIdx.x] = v;
            block_idxs[blockIdx.x] = idx;
        }
    }
}

template <bool Batched = false>
__global__ void __launch_bounds__(64, 1)
argmax_stage2_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    int32_t* __restrict__ out_token,
    int n_blocks) {
    if constexpr (Batched) {
        const size_t row = blockIdx.x;
        block_vals += row * n_blocks;
        block_idxs += row * n_blocks;
        out_token += row;
    }
    const int tid = threadIdx.x;
    float v = (tid < n_blocks) ? block_vals[tid] : -FLT_MAX;
    int32_t idx = (tid < n_blocks) ? block_idxs[tid] : INT32_MAX;

    // Reduce across two warps (64 threads)
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, offset);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, offset);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
    __shared__ float sm_v[2];
    __shared__ int32_t sm_i[2];
    if ((tid & 31) == 0) {
        sm_v[tid >> 5] = v;
        sm_i[tid >> 5] = idx;
    }
    __syncthreads();
    if (tid == 0) {
        const bool pick1 = (sm_v[1] > sm_v[0]) || (sm_v[1] == sm_v[0] && sm_i[1] < sm_i[0]);
        out_token[0] = pick1 ? sm_i[1] : sm_i[0];
    }
}

// Top-K stage 1: each of 48 blocks extracts exact top-K (K <= 64) from its vocab stripe
// using a 2-pass SMEM filter (thread-max lower bound + shared candidate array) to avoid
// 64 full passes over global memory.
template <typename T, bool Batched = false>
__global__ void __launch_bounds__(256, 4)
topk_stage1_kernel(
    const T* __restrict__ logits,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_idxs,
    int vocab_size,
    int k_cand) {
    constexpr int KEPT_CAP = 1024;
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if constexpr (Batched) {
        const size_t row = blockIdx.y;
        logits += row * vocab_size;
        out_vals += row * gridDim.x * k_cand;
        out_idxs += row * gridDim.x * k_cand;
    }

    __shared__ float thread_max_v[256];
    __shared__ float kept_v[KEPT_CAP];
    __shared__ int32_t kept_i[KEPT_CAP];
    __shared__ int32_t kept_count;
    __shared__ float smem_v[8];
    __shared__ int32_t smem_i[8];
    __shared__ float chosen_v[SAMPLE_MAX_K];
    __shared__ int32_t chosen_i[SAMPLE_MAX_K];
    __shared__ float prev_cutoff;
    __shared__ int32_t prev_idx;

    float t_max_v = -FLT_MAX;
    for (int i = bid * blockDim.x + tid; i < vocab_size; i += stride) {
        const float v = sample_logit(logits[i]);
        if (v > t_max_v) t_max_v = v;
    }
    thread_max_v[tid] = t_max_v;
    __syncthreads();

    // Bitonic sort thread_max_v[0..255] descending so thread_max_v[k_cand - 1]
    // is a guaranteed lower bound on this block's k_cand-th largest element.
    for (int size = 2; size <= 256; size <<= 1) {
        for (int step = size >> 1; step > 0; step >>= 1) {
            const int ixj = tid ^ step;
            if (ixj > tid) {
                const bool desc = ((tid & size) == 0);
                const float a = thread_max_v[tid];
                const float b = thread_max_v[ixj];
                if (desc ? (a < b) : (a > b)) {
                    thread_max_v[tid] = b;
                    thread_max_v[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
    const float lb = thread_max_v[k_cand - 1];

    if (tid == 0) {
        kept_count = 0;
        prev_cutoff = FLT_MAX;
        prev_idx = -1;
    }
    __syncthreads();

    for (int i = bid * blockDim.x + tid; i < vocab_size; i += stride) {
        const float v = sample_logit(logits[i]);
        if (v >= lb) {
            const int slot = atomicAdd(&kept_count, 1);
            if (slot < KEPT_CAP) {
                kept_v[slot] = v;
                kept_i[slot] = i;
            }
        }
    }
    __syncthreads();

    const int n_kept = kept_count;
    const bool use_smem = (n_kept <= KEPT_CAP);

    for (int r = 0; r < k_cand; ++r) {
        float best_v = -FLT_MAX;
        int32_t best_i = INT32_MAX;
        const float cut_v = prev_cutoff;
        const int32_t cut_i = prev_idx;

        if (use_smem) {
            for (int j = tid; j < n_kept; j += blockDim.x) {
                const float v = kept_v[j];
                const int32_t i = kept_i[j];
                if (v > best_v || (v == best_v && i < best_i)) {
                    if (v < cut_v || (v == cut_v && i > cut_i)) {
                        best_v = v;
                        best_i = i;
                    }
                }
            }
        } else {
            for (int i = bid * blockDim.x + tid; i < vocab_size; i += stride) {
                const float v = sample_logit(logits[i]);
                if (v > best_v || (v == best_v && i < best_i)) {
                    if (v < cut_v || (v == cut_v && i > cut_i)) {
                        best_v = v;
                        best_i = i;
                    }
                }
            }
        }

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            smem_v[warp_id] = best_v;
            smem_i[warp_id] = best_i;
        }
        __syncthreads();
        if (warp_id == 0) {
            float v = (lane < 8) ? smem_v[lane] : -FLT_MAX;
            int32_t idx = (lane < 8) ? smem_i[lane] : INT32_MAX;
#pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, v, offset);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, offset);
                if (ov > v || (ov == v && oi < idx)) {
                    v = ov;
                    idx = oi;
                }
            }
            if (lane == 0) {
                chosen_v[r] = v;
                chosen_i[r] = idx;
                prev_cutoff = v;
                prev_idx = idx;
            }
        }
        __syncthreads();
    }

    if (tid < k_cand) {
        out_vals[bid * k_cand + tid] = chosen_v[tid];
        out_idxs[bid * k_cand + tid] = chosen_i[tid];
    }
}

__device__ __forceinline__ void topk_stage2_select(
    const float* __restrict__ cand_vals,
    const int32_t* __restrict__ cand_idxs,
    int n_cands,
    int k_eff,
    float* top_v,
    int32_t* top_i) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float smem_v[8];
    __shared__ int32_t smem_i[8];
    __shared__ float prev_cutoff;
    __shared__ int32_t prev_idx;

    if (tid == 0) {
        prev_cutoff = FLT_MAX;
        prev_idx = -1;
    }
    __syncthreads();

    for (int r = 0; r < k_eff; ++r) {
        float best_v = -FLT_MAX;
        int32_t best_i = INT32_MAX;
        const float cut_v = prev_cutoff;
        const int32_t cut_i = prev_idx;

        for (int c = tid; c < n_cands; c += blockDim.x) {
            const float v = cand_vals[c];
            const int32_t idx = cand_idxs[c];
            if (idx == INT32_MAX) continue;
            if (v > best_v || (v == best_v && idx < best_i)) {
                if (v < cut_v || (v == cut_v && idx > cut_i)) {
                    best_v = v;
                    best_i = idx;
                }
            }
        }

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            smem_v[warp_id] = best_v;
            smem_i[warp_id] = best_i;
        }
        __syncthreads();
        if (warp_id == 0) {
            float v = (lane < 8) ? smem_v[lane] : -FLT_MAX;
            int32_t idx = (lane < 8) ? smem_i[lane] : INT32_MAX;
#pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, v, offset);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, offset);
                if (ov > v || (ov == v && oi < idx)) {
                    v = ov;
                    idx = oi;
                }
            }
            if (lane == 0) {
                top_v[r] = v;
                top_i[r] = idx;
                prev_cutoff = v;
                prev_idx = idx;
            }
        }
        __syncthreads();
    }
}

template <bool Batched = false>
__global__ void __launch_bounds__(256, 1)
topk_extract_stage2_kernel(
    const float* __restrict__ cand_vals,
    const int32_t* __restrict__ cand_idxs,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_idxs,
    int n_cands,
    int k_eff) {
    if constexpr (Batched) {
        const size_t row = blockIdx.y;
        cand_vals += row * n_cands;
        cand_idxs += row * n_cands;
        out_vals += row * k_eff;
        out_idxs += row * k_eff;
    }
    __shared__ float top_v[SAMPLE_MAX_K];
    __shared__ int32_t top_i[SAMPLE_MAX_K];
    topk_stage2_select(cand_vals, cand_idxs, n_cands, k_eff, top_v, top_i);
    if (threadIdx.x < k_eff) {
        out_vals[threadIdx.x] = top_v[threadIdx.x];
        out_idxs[threadIdx.x] = top_i[threadIdx.x];
    }
}

__global__ void __launch_bounds__(256, 1)
topk_topp_stage2_kernel(
    const float* __restrict__ cand_vals,
    const int32_t* __restrict__ cand_idxs,
    int32_t* __restrict__ out_token,
    int n_cands,
    int k_eff,
    float inv_temp,
    float top_p,
    uint64_t seed) {
    __shared__ float top_v[SAMPLE_MAX_K];
    __shared__ int32_t top_i[SAMPLE_MAX_K];
    topk_stage2_select(cand_vals, cand_idxs, n_cands, k_eff, top_v, top_i);

    if (threadIdx.x == 0) {
        const float max_v = top_v[0];
        float probs[SAMPLE_MAX_K];
        float sum_p = 0.0f;
        int valid_k = 0;
        for (int r = 0; r < k_eff; ++r) {
            if (top_i[r] == INT32_MAX) break;
            const float p = expf((top_v[r] - max_v) * inv_temp);
            probs[r] = p;
            sum_p += p;
            valid_k = r + 1;
        }

        // Nucleus top-p truncation (always keep at least 1 token)
        const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
        float cum = 0.0f;
        int keep = valid_k;
        const float p_thresh = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
        for (int r = 0; r < valid_k; ++r) {
            probs[r] *= inv_sum;
            cum += probs[r];
            if (cum >= p_thresh) {
                keep = r + 1;
                break;
            }
        }

        // SplitMix64 uniform u in [0, 1)
        uint64_t z = seed + 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z = z ^ (z >> 31);
        const float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f) * cum;

        float run = 0.0f;
        int32_t picked = top_i[0];
        for (int r = 0; r < keep; ++r) {
            run += probs[r];
            if (u < run || r == keep - 1) {
                picked = top_i[r];
                break;
            }
        }
        out_token[0] = picked;
    }
}

// Internal helper: strided cuBLASLt BF16 -> FP32 GEMM (C[m, n] with row stride ldc)
int cublaslt_bf16_gemm_f32_strided(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    int ldc,
    qwen35_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    cudaError_t init_err = rt_ctx().ensure_init();
    if (init_err != cudaSuccess) return static_cast<int>(init_err);

    auto st = static_cast<cudaStream_t>(stream);
    const uint64_t key = make_lt_key(m, n, k, ldc);
    auto& plan = rt_ctx().lt_plans[key];
    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T;
        cublasOperation_t opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_16BF, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.lB, CUDA_R_16BF, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.lC, CUDA_R_32F, n, m, ldc);
        if (!pick_lt_algo(
                rt_ctx().lt_handle, plan.desc, plan.lA, plan.lB, plan.lC,
                rt_ctx().lt_ws_bytes, &plan.algo)) {
            return -102;
        }
        plan.valid = true;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    return static_cast<int>(cublasLtMatmul(
        rt_ctx().lt_handle, plan.desc, &alpha,
        b_bf16, plan.lA, a_bf16, plan.lB, &beta,
        c_f32, plan.lC, c_f32, plan.lC,
        &plan.algo, rt_ctx().lt_workspace, rt_ctx().lt_ws_bytes, st));
}

// Wide BF16 weight tiles (up to 180 MiB) let even 170 MiB FFN projections run in
// 1 dequant + 1 cuBLASLt launch when x_bf16 is pre-converted in its own buffer.
constexpr size_t L2_WEIGHT_TILE_BYTES = 180ULL * 1024 * 1024;

template <typename BlockT, typename DequantFn>
int gemm_quant_bf16_in_tiled(
    const void* w_quant,
    const uint16_t* x_bf16,
    float* y_f32,
    void* w_scratch,
    size_t w_scratch_bytes,
    int m,
    int n,
    int k,
    qwen35_stream_t stream,
    DequantFn dequant_fn) {
    const size_t row_bf16_bytes = static_cast<size_t>(k) * sizeof(uint16_t);
    if (w_scratch_bytes < row_bf16_bytes) return -4;

    uint16_t* w_bf16 = static_cast<uint16_t*>(w_scratch);
    const size_t avail_w_bytes =
        (w_scratch_bytes < L2_WEIGHT_TILE_BYTES) ? w_scratch_bytes : L2_WEIGHT_TILE_BYTES;
    int max_rows = static_cast<int>(avail_w_bytes / row_bf16_bytes);
    if (max_rows < 1) max_rows = 1;
    if (max_rows > n) max_rows = n;
    // Align chunk size to 64 rows for Tensor Core efficiency when tiling
    if (max_rows < n && max_rows >= 64) {
        max_rows &= ~63;
    }

    const auto* w_base = static_cast<const BlockT*>(w_quant);
    const size_t nb = static_cast<size_t>(k >> 8);
    for (int n0 = 0; n0 < n; n0 += max_rows) {
        const int nc = (n0 + max_rows <= n) ? max_rows : (n - n0);
        int rc = dequant_fn(w_base + static_cast<size_t>(n0) * nb, w_bf16, nc, k, stream);
        if (rc != 0) return rc;
        rc = cublaslt_bf16_gemm_f32_strided(x_bf16, w_bf16, y_f32 + n0, m, nc, k, n, stream);
        if (rc != 0) return rc;
    }
    return 0;
}

template <typename BlockT, typename DequantFn>
int gemm_quant_f32_tiled(
    const void* w_quant,
    const float* x_f32,
    float* y_f32,
    void* scratch,
    size_t scratch_bytes,
    int m,
    int n,
    int k,
    qwen35_stream_t stream,
    DequantFn dequant_fn) {
    // Prefill (m > 16): scratch holds x_bf16[m, k] + w_bf16[n_chunk, k]
    const size_t x_bytes =
        ((static_cast<size_t>(m) * k * sizeof(uint16_t)) + 255) & ~static_cast<size_t>(255);
    const size_t row_bf16_bytes = static_cast<size_t>(k) * sizeof(uint16_t);
    if (scratch_bytes < x_bytes + row_bf16_bytes) return -4;

    uint16_t* x_bf16 = static_cast<uint16_t*>(scratch);
    void* w_scratch = static_cast<uint8_t*>(scratch) + x_bytes;
    const int rc = qwen35_f32_to_bf16(x_f32, x_bf16, m * k, stream);
    if (rc != 0) return rc;

    return gemm_quant_bf16_in_tiled<BlockT>(
        w_quant, x_bf16, y_f32, w_scratch, scratch_bytes - x_bytes, m, n, k, stream, dequant_fn);
}

template <typename T>
int launch_argmax(const T* logits, int32_t* out_token, int vocab_size, qwen35_stream_t stream) {
    if (vocab_size <= 0) return -3;
    const auto init = rt_ctx().ensure_init();
    if (init != cudaSuccess) return static_cast<int>(init);
    const auto st = static_cast<cudaStream_t>(stream);
    const int blocks = min(ARGMAX_BLOCKS, (vocab_size + 255) / 256);
    argmax_stage1_kernel<<<blocks, 256, 0, st>>>(
        logits, rt_ctx().argmax_vals, rt_ctx().argmax_idxs, vocab_size);
    argmax_stage2_kernel<><<<1, 64, 0, st>>>(
        rt_ctx().argmax_vals, rt_ctx().argmax_idxs, out_token, blocks);
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
int launch_sample(const T* logits, int32_t* out_token, int vocab_size, float temperature,
                  int top_k, float top_p, uint64_t seed, qwen35_stream_t stream) {
    if (vocab_size <= 0) return -3;
    if (temperature <= 0.0f || top_k == 1) {
        return launch_argmax(logits, out_token, vocab_size, stream);
    }
    const auto init = rt_ctx().ensure_init();
    if (init != cudaSuccess) return static_cast<int>(init);
    const int k_eff = min(vocab_size, (top_k > 0 && top_k <= SAMPLE_MAX_K) ? top_k : SAMPLE_MAX_K);
    const int blocks = min(ARGMAX_BLOCKS, (vocab_size + 255) / 256);
    const auto st = static_cast<cudaStream_t>(stream);
    topk_stage1_kernel<<<blocks, 256, 0, st>>>(
        logits, rt_ctx().sample_vals, rt_ctx().sample_idxs, vocab_size, k_eff);
    topk_topp_stage2_kernel<<<1, 256, 0, st>>>(
        rt_ctx().sample_vals, rt_ctx().sample_idxs, out_token,
        blocks * k_eff, k_eff, 1.0f / temperature, top_p, seed);
    return static_cast<int>(cudaGetLastError());
}

} // namespace

// ===========================================================================
// C API Exports
// ===========================================================================

extern "C" {

int qwen35_cuda_init(
    int* out_device_id,
    size_t* out_free_bytes,
    size_t* out_total_bytes) {
    const char* visible_devices = getenv("CUDA_VISIBLE_DEVICES");
    if ((visible_devices && strcmp(visible_devices, "GPU-f4c3257e-b15b-b324-7428-e1c4ef99c225") != 0)
        || getenv("CUDA_DEVICE_MODALITY")) {
        return -103;
    }
    if (!visible_devices && setenv("CUDA_VISIBLE_DEVICES", "GPU-f4c3257e-b15b-b324-7428-e1c4ef99c225", 0) != 0) {
        return -103;
    }
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) return static_cast<int>(err);

    int chosen = -1;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) continue;
        const bool uuid_match = (memcmp(prop.uuid.bytes, GB10_UUID_BYTES, 16) == 0);
        const bool sm121_match = (prop.major == 12 && prop.minor == 1);
        if (uuid_match && sm121_match) {
            chosen = i;
            break;
        }
    }
    if (chosen < 0) return -2;

    err = cudaSetDevice(chosen);
    if (err != cudaSuccess) return static_cast<int>(err);

    err = rt_ctx().ensure_init();
    if (err != cudaSuccess) return static_cast<int>(err);

    size_t free_b = 0;
    size_t total_b = 0;
    err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) return static_cast<int>(err);

    if (out_device_id) *out_device_id = chosen;
    if (out_free_bytes) *out_free_bytes = free_b;
    if (out_total_bytes) *out_total_bytes = total_b;
    return 0;
}

int qwen35_cuda_mem_info(size_t* out_free_bytes, size_t* out_total_bytes) {
    size_t free_b = 0;
    size_t total_b = 0;
    cudaError_t err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (out_free_bytes) *out_free_bytes = free_b;
    if (out_total_bytes) *out_total_bytes = total_b;
    return 0;
}

int qwen35_cuda_malloc(void** out_ptr, size_t bytes) {
    if (!out_ptr) return -1;
    return static_cast<int>(cudaMalloc(out_ptr, bytes));
}

int qwen35_cuda_free(void* ptr) {
    if (!ptr) return 0;
    return static_cast<int>(cudaFree(ptr));
}

int qwen35_cuda_memset(void* ptr, int value, size_t bytes, qwen35_stream_t stream) {
    if (bytes == 0) return 0;
    return static_cast<int>(cudaMemsetAsync(ptr, value, bytes, static_cast<cudaStream_t>(stream)));
}

int qwen35_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, qwen35_stream_t stream) {
    if (bytes == 0) return 0;
    return static_cast<int>(cudaMemcpyAsync(
        dst, src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

int qwen35_cuda_memcpy_h2d_staged(void* dst, const void* src, size_t bytes, qwen35_stream_t stream) {
    if (bytes == 0) return 0;
    auto& ctx = rt_ctx();
    cudaError_t err = ctx.ensure_staging();
    if (err != cudaSuccess) return static_cast<int>(err);
    auto st = static_cast<cudaStream_t>(stream);
    const auto* src_b = static_cast<const uint8_t*>(src);
    auto* dst_b = static_cast<uint8_t*>(dst);

    size_t offset = 0;
    int slot = 0;
    while (offset < bytes) {
        const size_t chunk = (bytes - offset > Q35RuntimeCtx::STAGE_CHUNK)
            ? Q35RuntimeCtx::STAGE_CHUNK
            : (bytes - offset);
        // Wait only for this staging slot's previous DMA before overwriting it
        err = cudaEventSynchronize(ctx.stage_ev[slot]);
        if (err != cudaSuccess) return static_cast<int>(err);
        memcpy(ctx.stage_buf[slot], src_b + offset, chunk);
        err = cudaMemcpyAsync(dst_b + offset, ctx.stage_buf[slot], chunk, cudaMemcpyHostToDevice, st);
        if (err != cudaSuccess) return static_cast<int>(err);
        err = cudaEventRecord(ctx.stage_ev[slot], st);
        if (err != cudaSuccess) return static_cast<int>(err);
        offset += chunk;
        slot ^= 1;
    }
    return 0;
}

int qwen35_cuda_release_upload_staging(void) {
    rt_ctx().release_staging();
    return 0;
}

int qwen35_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, qwen35_stream_t stream) {
    if (bytes == 0) return 0;
    return static_cast<int>(cudaMemcpyAsync(
        dst, src, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)));
}

int qwen35_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes, qwen35_stream_t stream) {
    if (bytes == 0) return 0;
    return static_cast<int>(cudaMemcpyAsync(
        dst, src, bytes, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
}

int qwen35_cuda_stream_create(qwen35_stream_t* out_stream) {
    if (!out_stream) return -1;
    cudaStream_t st = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    if (err != cudaSuccess) return static_cast<int>(err);
    *out_stream = static_cast<qwen35_stream_t>(st);
    return 0;
}

int qwen35_cuda_stream_destroy(qwen35_stream_t stream) {
    if (!stream) return 0;
    return static_cast<int>(cudaStreamDestroy(static_cast<cudaStream_t>(stream)));
}

int qwen35_cuda_stream_sync(qwen35_stream_t stream) {
    return static_cast<int>(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}

int qwen35_cuda_event_create(void** out_event) {
    if (!out_event) return -1;
    cudaEvent_t event = nullptr;
    const auto status = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    if (status == cudaSuccess) *out_event = event;
    return static_cast<int>(status);
}

int qwen35_cuda_event_destroy(void* event) {
    return static_cast<int>(cudaEventDestroy(static_cast<cudaEvent_t>(event)));
}

int qwen35_cuda_event_record(void* event, qwen35_stream_t stream) {
    return static_cast<int>(cudaEventRecord(static_cast<cudaEvent_t>(event),
                                            static_cast<cudaStream_t>(stream)));
}

int qwen35_cuda_stream_wait(qwen35_stream_t stream, void* event) {
    return static_cast<int>(cudaStreamWaitEvent(static_cast<cudaStream_t>(stream),
                                                static_cast<cudaEvent_t>(event)));
}

const char* qwen35_cuda_last_error_str(void) {
    return cudaGetErrorString(cudaGetLastError());
}

int qwen35_graph_begin_capture(qwen35_stream_t stream) {
    return static_cast<int>(cudaStreamBeginCapture(
        static_cast<cudaStream_t>(stream), cudaStreamCaptureModeThreadLocal));
}

int qwen35_graph_end_capture(qwen35_stream_t stream, qwen35_graph_exec_t* out_exec) {
    if (!out_exec) return -1;
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &graph);
    if (err != cudaSuccess) return static_cast<int>(err);
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) return static_cast<int>(err);
    *out_exec = static_cast<qwen35_graph_exec_t>(exec);
    return 0;
}

int qwen35_graph_launch(qwen35_graph_exec_t exec, qwen35_stream_t stream) {
    if (!exec) return -1;
    return static_cast<int>(cudaGraphLaunch(
        static_cast<cudaGraphExec_t>(exec), static_cast<cudaStream_t>(stream)));
}

int qwen35_graph_destroy(qwen35_graph_exec_t exec) {
    if (!exec) return 0;
    return static_cast<int>(cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec)));
}

size_t qwen35_q8_1_bytes(int m, int k) {
    if (m <= 0 || k <= 0) return 0;
    return static_cast<size_t>(m) * static_cast<size_t>(k / QK8_1) * sizeof(block_q8_1_f32);
}

int qwen35_quantize_q8_1(
    const float* x_f32,
    void* out_q8_1,
    int m,
    int k,
    qwen35_stream_t stream) {
    if (m <= 0 || k <= 0) return 0;
    if ((k & 31) != 0) return -3;
    const int total_blocks = m * (k >> 5);
    const int warps_per_cta = 8; // 256 threads
    const int grid = (total_blocks + warps_per_cta - 1) / warps_per_cta;
    quantize_q8_1_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_f32, static_cast<block_q8_1_f32*>(out_q8_1), m, k);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_gemv_q5k_q8_1(
    const void* w_q5k,
    const void* x_q8_1,
    float* y_f32,
    int m,
    int n,
    int k,
    qwen35_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    if (m > 64 || (k & 255) != 0) return -3;
    auto st = static_cast<cudaStream_t>(stream);
    auto w = static_cast<const block_q5_K*>(w_q5k);
    auto x = static_cast<const block_q8_1_f32*>(x_q8_1);

    if (m <= 4) {
        switch (m) {
            case 1: gemv_q5k_q8_1_4w_kernel<1><<<n, 128, 0, st>>>(w, x, y_f32, n, k); break;
            case 2: gemv_q5k_q8_1_4w_kernel<2><<<n, 128, 0, st>>>(w, x, y_f32, n, k); break;
            case 3: gemv_q5k_q8_1_4w_kernel<3><<<n, 128, 0, st>>>(w, x, y_f32, n, k); break;
            case 4: gemv_q5k_q8_1_4w_kernel<4><<<n, 128, 0, st>>>(w, x, y_f32, n, k); break;
        }
    } else {
        const int m_tiles = (m + 7) / 8;
        gemv_q5k_q8_1_tile8_kernel<<<n * m_tiles, 128, 0, st>>>(w, x, y_f32, m, n, k);
    }
    return static_cast<int>(cudaGetLastError());
}

int qwen35_gemv_q6k_q8_1(
    const void* w_q6k,
    const void* x_q8_1,
    float* y_f32,
    int m,
    int n,
    int k,
    qwen35_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    if (m > 64 || (k & 255) != 0) return -3;
    auto st = static_cast<cudaStream_t>(stream);
    auto w = static_cast<const block_q6_K*>(w_q6k);
    auto x = static_cast<const block_q8_1_f32*>(x_q8_1);

    if (m <= 4) {
        switch (m) {
            case 1: gemv_q6k_q8_1_4w_kernel<1><<<n, 128, 0, st>>>(w, x, y_f32, n, k); break;
            case 2: gemv_q6k_q8_1_4w_kernel<2><<<n, 128, 0, st>>>(w, x, y_f32, n, k); break;
            case 3: gemv_q6k_q8_1_4w_kernel<3><<<n, 128, 0, st>>>(w, x, y_f32, n, k); break;
            case 4: gemv_q6k_q8_1_4w_kernel<4><<<n, 128, 0, st>>>(w, x, y_f32, n, k); break;
        }
    } else {
        const int m_tiles = (m + 7) / 8;
        gemv_q6k_q8_1_tile8_kernel<<<n * m_tiles, 128, 0, st>>>(w, x, y_f32, m, n, k);
    }
    return static_cast<int>(cudaGetLastError());
}

int qwen35_gemv_q5k_gate_up_swiglu(
    const void* w_gate_q5k,
    const void* w_up_q5k,
    const void* x_q8_1,
    float* out_f32,
    int m,
    int n,
    int k,
    qwen35_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    if (m > 4 || (k & 255) != 0) return -3;
    auto st = static_cast<cudaStream_t>(stream);
    auto wg = static_cast<const block_q5_K*>(w_gate_q5k);
    auto wu = static_cast<const block_q5_K*>(w_up_q5k);
    auto x = static_cast<const block_q8_1_f32*>(x_q8_1);

    switch (m) {
        case 1: gemv_q5k_gate_up_swiglu_kernel<1><<<n, 128, 0, st>>>(wg, wu, x, out_f32, n, k); break;
        case 2: gemv_q5k_gate_up_swiglu_kernel<2><<<n, 128, 0, st>>>(wg, wu, x, out_f32, n, k); break;
        case 3: gemv_q5k_gate_up_swiglu_kernel<3><<<n, 128, 0, st>>>(wg, wu, x, out_f32, n, k); break;
        case 4: gemv_q5k_gate_up_swiglu_kernel<4><<<n, 128, 0, st>>>(wg, wu, x, out_f32, n, k); break;
    }
    return static_cast<int>(cudaGetLastError());
}

int qwen35_embed_q5k_f32(
    const void* embed_q5k,
    const int32_t* token_ids,
    float* out_f32,
    int m,
    int d,
    qwen35_stream_t stream) {
    if (m <= 0 || d <= 0) return 0;
    if ((d & 255) != 0) return -3;
    const int nb = d >> 8;
    const dim3 grid((nb + 3) / 4, m);
    embed_q5k_f32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const block_q5_K*>(embed_q5k), token_ids, out_f32, m, d);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_dequant_q5k_to_bf16(
    const void* src_q5k,
    uint16_t* dst_bf16,
    int n_rows,
    int k,
    qwen35_stream_t stream) {
    if (n_rows <= 0 || k <= 0) return 0;
    if ((k & 255) != 0) return -3;
    const size_t total_blocks = static_cast<size_t>(n_rows) * static_cast<size_t>(k >> 8);
    const size_t grid = (total_blocks + 7) / 8; // 8 warps = 256 threads
    dequant_q5k_to_bf16_kernel<<<static_cast<unsigned int>(grid), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const block_q5_K*>(src_q5k),
        reinterpret_cast<__nv_bfloat16*>(dst_bf16),
        total_blocks);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_dequant_q6k_to_bf16(
    const void* src_q6k,
    uint16_t* dst_bf16,
    int n_rows,
    int k,
    qwen35_stream_t stream) {
    if (n_rows <= 0 || k <= 0) return 0;
    if ((k & 255) != 0) return -3;
    const size_t total_blocks = static_cast<size_t>(n_rows) * static_cast<size_t>(k >> 8);
    const size_t grid = (total_blocks + 7) / 8;
    dequant_q6k_to_bf16_kernel<<<static_cast<unsigned int>(grid), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const block_q6_K*>(src_q6k),
        reinterpret_cast<__nv_bfloat16*>(dst_bf16),
        total_blocks);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_f32_to_bf16(
    const float* src_f32,
    uint16_t* dst_bf16,
    int n_elems,
    qwen35_stream_t stream) {
    if (n_elems <= 0) return 0;
    const int n_vec = (n_elems + 3) / 4;
    const int grid = (n_vec + 255) / 256;
    f32_to_bf16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_f32, reinterpret_cast<__nv_bfloat16*>(dst_bf16), n_elems);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_cublaslt_bf16_gemm_f32(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    qwen35_stream_t stream) {
    return cublaslt_bf16_gemm_f32_strided(a_bf16, b_bf16, c_f32, m, n, k, n, stream);
}

int qwen35_gemm_q5k_bf16_in(
    const void* w_q5k,
    const uint16_t* x_bf16,
    float* y_f32,
    void* w_scratch,
    size_t w_scratch_bytes,
    int m,
    int n,
    int k,
    qwen35_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    if ((k & 255) != 0) return -3;
    return gemm_quant_bf16_in_tiled<block_q5_K>(
        w_q5k, x_bf16, y_f32, w_scratch, w_scratch_bytes, m, n, k, stream, qwen35_dequant_q5k_to_bf16);
}

int qwen35_gemm_q6k_bf16_in(
    const void* w_q6k,
    const uint16_t* x_bf16,
    float* y_f32,
    void* w_scratch,
    size_t w_scratch_bytes,
    int m,
    int n,
    int k,
    qwen35_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    if ((k & 255) != 0) return -3;
    return gemm_quant_bf16_in_tiled<block_q6_K>(
        w_q6k, x_bf16, y_f32, w_scratch, w_scratch_bytes, m, n, k, stream, qwen35_dequant_q6k_to_bf16);
}

int qwen35_gemm_q5k_f32(
    const void* w_q5k,
    const float* x_f32,
    float* y_f32,
    void* scratch,
    size_t scratch_bytes,
    int m,
    int n,
    int k,
    qwen35_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    if ((k & 255) != 0) return -3;

    if (m <= 64) {
        const size_t q8_need = qwen35_q8_1_bytes(m, k);
        if (scratch_bytes < q8_need) return -4;
        int rc = qwen35_quantize_q8_1(x_f32, scratch, m, k, stream);
        if (rc != 0) return rc;
        return qwen35_gemv_q5k_q8_1(w_q5k, scratch, y_f32, m, n, k, stream);
    }

    return gemm_quant_f32_tiled<block_q5_K>(
        w_q5k, x_f32, y_f32, scratch, scratch_bytes, m, n, k, stream, qwen35_dequant_q5k_to_bf16);
}

int qwen35_gemm_q6k_f32(
    const void* w_q6k,
    const float* x_f32,
    float* y_f32,
    void* scratch,
    size_t scratch_bytes,
    int m,
    int n,
    int k,
    qwen35_stream_t stream) {
    if (m <= 0 || n <= 0) return 0;
    if ((k & 255) != 0) return -3;

    if (m <= 64) {
        const size_t q8_need = qwen35_q8_1_bytes(m, k);
        if (scratch_bytes < q8_need) return -4;
        int rc = qwen35_quantize_q8_1(x_f32, scratch, m, k, stream);
        if (rc != 0) return rc;
        return qwen35_gemv_q6k_q8_1(w_q6k, scratch, y_f32, m, n, k, stream);
    }

    return gemm_quant_f32_tiled<block_q6_K>(
        w_q6k, x_f32, y_f32, scratch, scratch_bytes, m, n, k, stream, qwen35_dequant_q6k_to_bf16);
}

int qwen35_rmsnorm_f32(
    const float* x,
    const float* weight,
    float* out,
    int m,
    int d,
    float eps,
    qwen35_stream_t stream) {
    if (m <= 0 || d <= 0) return 0;
    rmsnorm_f32_kernel<<<m, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, weight, out, d, eps);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_mtp_concat_norm_f32(
    const float* e_f32,
    const float* h_f32,
    const float* enorm_w,
    const float* hnorm_w,
    float* out_2d,
    int m,
    int d,
    float eps,
    qwen35_stream_t stream) {
    if (m <= 0 || d <= 0) return 0;
    const dim3 grid(static_cast<unsigned int>(m), 2U, 1U);
    mtp_concat_norm_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        e_f32, h_f32, enorm_w, hnorm_w, out_2d, d, eps);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_rmsnorm_q8_1_f32(
    const float* x,
    const float* weight,
    void* out_q8_1,
    int m,
    int d,
    float eps,
    qwen35_stream_t stream) {
    if (m <= 0 || d <= 0) return 0;
    if ((d & 31) != 0) return -3;
    rmsnorm_q8_1_f32_kernel<<<m, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, weight, static_cast<block_q8_1_f32*>(out_q8_1), d, eps);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_residual_add_rmsnorm_q8_1_f32(
    float* x_inout,
    const float* residual,
    const float* weight,
    void* out_q8_1,
    int m,
    int d,
    float eps,
    qwen35_stream_t stream) {
    if (m <= 0 || d <= 0) return 0;
    if ((d & 31) != 0) return -3;
    residual_add_rmsnorm_q8_1_f32_kernel<<<m, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_inout, residual, weight, static_cast<block_q8_1_f32*>(out_q8_1), d, eps);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_causal_conv1d_silu_f32(
    const float* x,
    const float* weight,
    float* conv_state,
    float* out,
    int m,
    int c,
    qwen35_stream_t stream) {
    if (m <= 0 || c <= 0) return 0;
    const int grid = (c + 255) / 256;
    causal_conv1d_silu_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, weight, conv_state, out, m, c);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_gdn_prep_f32(
    float* q_inout,
    float* k_inout,
    const float* alpha_raw,
    const float* beta_raw,
    const float* dt_bias,
    const float* ssm_a,
    float* gate_out,
    float* beta_out,
    int m,
    int n_k_heads,
    int n_v_heads,
    int head_dim,
    int qk_tok_stride,
    float eps,
    qwen35_stream_t stream) {
    if (m <= 0) return 0;
    const dim3 grid(2 * n_k_heads + 1, m);
    gdn_prep_f32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        q_inout, k_inout, alpha_raw, beta_raw, dt_bias, ssm_a,
        gate_out, beta_out, m, n_k_heads, n_v_heads, head_dim, qk_tok_stride, eps);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_gated_delta_net_f32(
    const float* q,
    const float* k,
    const float* v,
    const float* gate,
    const float* beta,
    float* state,
    float* out,
    int m,
    int n_k_heads,
    int n_v_heads,
    int head_dim,
    int q_tok_stride,
    int k_tok_stride,
    int v_tok_stride,
    qwen35_stream_t stream) {
    if (m <= 0) return 0;
    if (head_dim != 128) return -3;
    // 4 warps * 4 cols/warp = 16 cols/block -> 128 / 16 = 8 y-blocks per v_head
    const dim3 grid(n_v_heads, 8);
    gated_delta_net_s128_f32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        q, k, v, gate, beta, state, out,
        m, n_k_heads, n_v_heads, q_tok_stride, k_tok_stride, v_tok_stride);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_gated_rmsnorm_silu_f32(
    const float* x,
    const float* weight,
    const float* z,
    float* out,
    int m,
    int n_heads,
    int head_dim,
    float eps,
    qwen35_stream_t stream) {
    if (m <= 0 || n_heads <= 0) return 0;
    const int total_heads = m * n_heads;
    const int grid = (total_heads + 3) / 4; // 4 warps/CTA
    gated_rmsnorm_silu_f32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        x, weight, z, out, total_heads, head_dim, eps);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_gated_rmsnorm_silu_q8_1_f32(
    const float* x,
    const float* weight,
    const float* z,
    void* out_q8_1,
    int m,
    int n_heads,
    int head_dim,
    float eps,
    qwen35_stream_t stream) {
    if (m <= 0 || n_heads <= 0) return 0;
    if (head_dim != 128) return -3;
    const int total_heads = m * n_heads;
    const int grid = (total_heads + 3) / 4;
    gated_rmsnorm_silu_q8_1_f32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        x, weight, z, static_cast<block_q8_1_f32*>(out_q8_1), total_heads, eps);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_split_q_gate_norm_rope_f32(
    const float* q_gate_in,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_out,
    float* gate_out,
    uint16_t* k_cache_f16,
    uint16_t* v_cache_f16,
    const int32_t* d_start_pos,
    int32_t start_pos_host,
    int m,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int n_rot,
    int max_ctx,
    float eps,
    float freq_base,
    qwen35_stream_t stream) {
    if (m <= 0) return 0;
    if (head_dim != 256 || (n_rot & 1) != 0 || n_rot > head_dim) return -3;
    const dim3 grid(n_q_heads + n_kv_heads, m);
    split_q_gate_norm_rope_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        q_gate_in, k_in, v_in, q_norm_w, k_norm_w,
        q_out, gate_out,
        reinterpret_cast<__half*>(k_cache_f16),
        reinterpret_cast<__half*>(v_cache_f16),
        d_start_pos, start_pos_host,
        n_q_heads, n_kv_heads, head_dim, n_rot, max_ctx, eps, freq_base);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_gqa_attn_decode_f32(
    const float* q,
    const float* gate,
    const uint16_t* k_cache_f16,
    const uint16_t* v_cache_f16,
    float* out,
    const int32_t* d_seq_len,
    int32_t seq_len_host,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int max_ctx,
    float scale,
    qwen35_stream_t stream) {
    if (n_q_heads <= 0) return 0;
    if (head_dim != 256 || n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0) return -3;
    gqa_attn_decode_f32_kernel<<<n_q_heads, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        q, gate,
        reinterpret_cast<const __half*>(k_cache_f16),
        reinterpret_cast<const __half*>(v_cache_f16),
        out, d_seq_len, seq_len_host, n_q_heads, n_kv_heads, max_ctx, scale);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_gqa_attn_decode_multi_f32(
    const float* q,
    const float* gate,
    const uint16_t* k_cache_f16,
    const uint16_t* v_cache_f16,
    float* out,
    int m,
    const int32_t* d_start_pos,
    int32_t start_pos_host,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int max_ctx,
    float scale,
    qwen35_stream_t stream) {
    if (m <= 0 || n_q_heads <= 0) return 0;
    if (m > 4 || head_dim != 256 || n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0) return -3;
    const dim3 grid(static_cast<unsigned int>(n_q_heads), static_cast<unsigned int>(m), 1U);
    gqa_attn_decode_multi_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        q, gate,
        reinterpret_cast<const __half*>(k_cache_f16),
        reinterpret_cast<const __half*>(v_cache_f16),
        out, m, d_start_pos, start_pos_host, n_q_heads, n_kv_heads, max_ctx, scale);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_gqa_attn_prefill_f32(
    const float* q,
    const float* gate,
    const uint16_t* k_cache_f16,
    const uint16_t* v_cache_f16,
    float* out,
    int m,
    int start_pos,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int max_ctx,
    float scale,
    qwen35_stream_t stream) {
    if (m <= 0 || n_q_heads <= 0) return 0;
    if (head_dim != 256 || n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0) return -3;
    if (m <= 4) {
        return qwen35_gqa_attn_decode_multi_f32(
            q, gate, k_cache_f16, v_cache_f16, out,
            m, nullptr, start_pos, n_q_heads, n_kv_heads, head_dim, max_ctx, scale, stream);
    }
    const int group = n_q_heads / n_kv_heads;
    const int n_q_tiles = (m + 63) / 64;
    const dim3 grid(group, n_kv_heads, n_q_tiles);
    gqa_attn_prefill_f32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        q, gate,
        reinterpret_cast<const __half*>(k_cache_f16),
        reinterpret_cast<const __half*>(v_cache_f16),
        out, m, start_pos, n_q_heads, n_kv_heads, max_ctx, scale);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_swiglu_f32(
    const float* gate,
    const float* up,
    float* out,
    int n_elems,
    qwen35_stream_t stream) {
    if (n_elems <= 0) return 0;
    const int n_vec = (n_elems + 3) / 4;
    const int grid = (n_vec + 255) / 256;
    swiglu_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gate, up, out, n_elems);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_swiglu_to_bf16(
    const float* gate,
    const float* up,
    uint16_t* out_bf16,
    int n_elems,
    qwen35_stream_t stream) {
    if (n_elems <= 0) return 0;
    const int n_vec = (n_elems + 3) / 4;
    const int grid = (n_vec + 255) / 256;
    swiglu_to_bf16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gate, up, reinterpret_cast<__nv_bfloat16*>(out_bf16), n_elems);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_residual_add_f32(
    const float* a,
    const float* b,
    float* out,
    int n_elems,
    qwen35_stream_t stream) {
    if (n_elems <= 0) return 0;
    const int n_vec = (n_elems + 3) / 4;
    const int grid = (n_vec + 255) / 256;
    residual_add_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        a, b, out, n_elems);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_argmax_f32(
    const float* logits,
    int32_t* out_token,
    int vocab_size,
    qwen35_stream_t stream) {
    return launch_argmax(logits, out_token, vocab_size, stream);
}

int qwen35_sample_top_k_p_f32(
    const float* logits,
    int32_t* out_token,
    int vocab_size,
    float temperature,
    int top_k,
    float top_p,
    uint64_t seed,
    qwen35_stream_t stream) {
    return launch_sample(logits, out_token, vocab_size, temperature, top_k, top_p, seed, stream);
}

int qwen38_sample_top_k_p_bf16(
    const uint16_t* logits, int32_t* out_token, int vocab_size, float temperature,
    int top_k, float top_p, uint64_t seed, qwen35_stream_t stream) {
    return launch_sample(reinterpret_cast<const __nv_bfloat16*>(logits),
        out_token, vocab_size, temperature, top_k, top_p, seed, stream);
}

int qwen38_argmax_bf16_rows(
    const uint16_t* logits, float* stripe_values, int32_t* stripe_ids, int32_t* output,
    int vocabulary, int rows, qwen35_stream_t stream) {
    if (rows <= 0 || vocabulary <= 0) return -3;
    const int blocks = min(ARGMAX_BLOCKS, (vocabulary + 255) / 256);
    const auto s = static_cast<cudaStream_t>(stream);
    argmax_stage1_kernel<__nv_bfloat16, true><<<dim3(blocks, rows), 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits), stripe_values, stripe_ids, vocabulary);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    argmax_stage2_kernel<true><<<rows, 64, 0, s>>>(stripe_values, stripe_ids, output, blocks);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_extract_topk_f32(
    const float* logits,
    float* out_vals,
    int32_t* out_idxs,
    int vocab_size,
    int k_eff,
    qwen35_stream_t stream) {
    if (vocab_size <= 0 || k_eff <= 0 || k_eff > SAMPLE_MAX_K || k_eff > vocab_size) return -3;
    cudaError_t init_err = rt_ctx().ensure_init();
    if (init_err != cudaSuccess) return static_cast<int>(init_err);

    const int blocks = (vocab_size < ARGMAX_BLOCKS * 256)
        ? max(1, (vocab_size + 255) / 256)
        : ARGMAX_BLOCKS;
    auto st = static_cast<cudaStream_t>(stream);

    topk_stage1_kernel<<<blocks, 256, 0, st>>>(
        logits, rt_ctx().sample_vals, rt_ctx().sample_idxs, vocab_size, k_eff);
    topk_extract_stage2_kernel<><<<1, 256, 0, st>>>(
        rt_ctx().sample_vals, rt_ctx().sample_idxs, out_vals, out_idxs, blocks * k_eff, k_eff);
    return static_cast<int>(cudaGetLastError());
}

int qwen38_extract_topk_bf16_batch(
    const uint16_t* logits, float* stripe_values, int32_t* stripe_ids,
    float* values, int32_t* ids, int vocabulary, int k, int rows, qwen35_stream_t stream) {
    if (rows <= 0 || vocabulary <= 0 || k <= 0 || k > SAMPLE_MAX_K || k > vocabulary) return -3;
    const int blocks = min(ARGMAX_BLOCKS, (vocabulary + 255) / 256);
    auto s = static_cast<cudaStream_t>(stream);
    topk_stage1_kernel<__nv_bfloat16, true><<<dim3(blocks, rows), 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits), stripe_values, stripe_ids, vocabulary, k);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    topk_extract_stage2_kernel<true><<<dim3(1, rows), 256, 0, s>>>(
        stripe_values, stripe_ids, values, ids, blocks * k, k);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
