#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int K_TILE = 64;
constexpr int OUTPUT_TILE = 16;
constexpr int TOKEN_TILE = 8;
constexpr int SCALE_GROUP = 16;
constexpr int WARPS = 1;

// One K tile of sixteen output rows followed by their four UE4M3 scales.
struct alignas(16) WeightTile {
    uint32_t values[OUTPUT_TILE][K_TILE / 8];
    uint32_t scales[OUTPUT_TILE];
};
static_assert(sizeof(WeightTile) == OUTPUT_TILE * (K_TILE / 2 + K_TILE / SCALE_GROUP));

__device__ __forceinline__ float reciprocal_ftz(float value) {
    float inverse;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inverse) : "f"(value));
    return inverse;
}

__global__ void pack_nvfp4_decode_weights(
    const uint4* __restrict__ weight,
    const uint32_t* __restrict__ scales,
    WeightTile* __restrict__ packed,
    int k_tiles) {
    const int output_tile = blockIdx.x;
    const int k_tile = blockIdx.y;
    const int lane = threadIdx.x;
    const int row = output_tile * OUTPUT_TILE + lane / 2;
    const size_t offset = static_cast<size_t>(row) * k_tiles + k_tile;
    WeightTile& tile = packed[static_cast<size_t>(output_tile) * k_tiles + k_tile];
    reinterpret_cast<uint4*>(tile.values)[lane] = weight[offset * 2 + (lane & 1)];
    if ((lane & 1) == 0) tile.scales[lane / 2] = scales[offset];
}

__device__ __forceinline__ void quantize_nvfp4_pairs(
    const float2 (&pairs)[4],
    float local_max,
    size_t tid,
    uint32_t* values,
    uint8_t* scales,
    float input_scale_inverse) {
    const float amax = fmaxf(local_max, __shfl_xor_sync(__activemask(), local_max, 1));
    const __nv_fp8_e4m3 scale((amax * reciprocal_ftz(6.0f)) * input_scale_inverse);
    const float rounded_scale = static_cast<float>(scale);
    if ((tid & 1) == 0) scales[tid / 2] = scale.__x;

    // Match ModelOpt's CUDA quantizer at E2M1 rounding boundaries.
    const float multiplier = rounded_scale > 0.0f
        ? reciprocal_ftz(rounded_scale * reciprocal_ftz(input_scale_inverse)) : 0.0f;
    uint32_t data = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_fp4x2_e2m1 quantized(
            make_float2(pairs[i].x * multiplier, pairs[i].y * multiplier));
        data |= static_cast<uint32_t>(quantized.__x) << (8 * i);
    }
    values[tid] = data;
}

__global__ void quantize_nvfp4_bf16(
    const __nv_bfloat162* __restrict__ input,
    uint32_t* __restrict__ values,
    uint8_t* __restrict__ scales,
    size_t input_elements,
    float input_scale_inverse) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid * 8 >= input_elements) return;

    float2 pairs[4];
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        pairs[i] = __bfloat1622float2(input[tid * 4 + i]);
        local_max = fmaxf(local_max, fmaxf(fabsf(pairs[i].x), fabsf(pairs[i].y)));
    }
    quantize_nvfp4_pairs(pairs, local_max, tid, values, scales, input_scale_inverse);
}

__device__ __forceinline__ float swiglu_bf16(float gate, float up) {
    // Preserve the configured vLLM path's BF16 boundaries at SiLU and multiply.
    const float silu = __bfloat162float(__float2bfloat16_rn(__fdividef(gate, 1.0f + __expf(-gate))));
    return __bfloat162float(__float2bfloat16_rn(silu * up));
}

__global__ void quantize_nvfp4_swiglu(
    const __nv_bfloat162* __restrict__ gate_up,
    uint32_t* __restrict__ values,
    uint8_t* __restrict__ scales,
    int width,
    float input_scale_inverse) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width / 8) return;
    const size_t tid = static_cast<size_t>(blockIdx.y) * (width / 8) + col;
    const auto* gate = gate_up + static_cast<size_t>(blockIdx.y) * width + col * 4;
    const auto* up = gate + width / 2;
    float2 pairs[4];
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 g = __bfloat1622float2(gate[i]);
        const float2 u = __bfloat1622float2(up[i]);
        pairs[i] = make_float2(swiglu_bf16(g.x, u.x), swiglu_bf16(g.y, u.y));
        local_max = fmaxf(local_max, fmaxf(fabsf(pairs[i].x), fabsf(pairs[i].y)));
    }
    quantize_nvfp4_pairs(pairs, local_max, tid, values, scales, input_scale_inverse);
}

__device__ __forceinline__ void nvfp4_mma(
    float (&acc)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t scale_a, uint32_t scale_b) {
    // The first two lanes of each four-lane group supply A's scale rows.
    // The first lane supplies B's scale row. Each scale word contains four
    // consecutive 16-element groups, ordered from the low byte.
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale."
        "scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3}, %10, {%12, %12}, %11, {%12, %12};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(scale_a), "r"(scale_b), "h"(static_cast<uint16_t>(0)));
}

template<int TOKEN_TILES>
__global__ void __launch_bounds__(WARPS * 32)
project_nvfp4_decode(
    const WeightTile* __restrict__ weight,
    const uint32_t* __restrict__ activation,
    const uint32_t* __restrict__ activation_scales,
    __nv_bfloat16* __restrict__ output,
    int m,
    int n,
    int k_tiles,
    float alpha) {
    const int output_tile = blockIdx.x * WARPS + threadIdx.x / 32;
    if (output_tile >= n / OUTPUT_TILE) return;

    const int group = (threadIdx.x & 31) / 4;
    const int quad_lane = threadIdx.x & 3;
    const int first_token = blockIdx.y * TOKEN_TILES * TOKEN_TILE;
    const int scale_row = group + (quad_lane & 1) * 8;
    const WeightTile* row_tiles = weight + static_cast<size_t>(output_tile) * k_tiles;
    float accum[TOKEN_TILES][4] = {};

    // Weights occupy A, so one warp reuses each packed weight load for all
    // participating tokens. Keeping scales beside each tile avoids a second
    // walk through a separately swizzled scale matrix at decode time.
#pragma unroll 4
    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        const WeightTile& tile = row_tiles[k_tile];
        const uint32_t a0 = tile.values[group][quad_lane];
        const uint32_t a1 = tile.values[group + 8][quad_lane];
        const uint32_t a2 = tile.values[group][quad_lane + 4];
        const uint32_t a3 = tile.values[group + 8][quad_lane + 4];
        const uint32_t sa = tile.scales[scale_row];
#pragma unroll
        for (int j = 0; j < TOKEN_TILES; ++j) {
            const int token = first_token + j * TOKEN_TILE + group;
            uint32_t b0 = 0;
            uint32_t b1 = 0;
            uint32_t sb = 0;
            if (token < m) {
                const size_t offset = static_cast<size_t>(token) * k_tiles + k_tile;
                b0 = activation[offset * 8 + quad_lane];
                b1 = activation[offset * 8 + quad_lane + 4];
                sb = activation_scales[offset];
            }
            nvfp4_mma(accum[j], a0, a1, a2, a3, b0, b1, sa, sb);
        }
    }

    const int col = output_tile * OUTPUT_TILE + group;
#pragma unroll
    for (int j = 0; j < TOKEN_TILES; ++j) {
        const int token = first_token + j * TOKEN_TILE + quad_lane * 2;
        if (token < m) {
            const size_t offset = static_cast<size_t>(token) * n + col;
            output[offset] = __float2bfloat16_rn(accum[j][0] * alpha);
            output[offset + 8] = __float2bfloat16_rn(accum[j][2] * alpha);
        }
        if (token + 1 < m) {
            const size_t offset = static_cast<size_t>(token + 1) * n + col;
            output[offset] = __float2bfloat16_rn(accum[j][1] * alpha);
            output[offset + 8] = __float2bfloat16_rn(accum[j][3] * alpha);
        }
    }
}

}  // namespace

extern "C" int qwen38_nvfp4_pack(
    const uint8_t* weight, const uint8_t* scales, uint8_t* packed,
    int n, int k, void* stream) {
    if (n <= 0 || n % OUTPUT_TILE != 0 || k <= 0 || k % K_TILE != 0) return -3;
    const int k_tiles = k / K_TILE;
    const dim3 grid(n / OUTPUT_TILE, k_tiles);
    pack_nvfp4_decode_weights<<<grid, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint4*>(weight), reinterpret_cast<const uint32_t*>(scales),
        reinterpret_cast<WeightTile*>(packed), k_tiles);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int qwen38_nvfp4_quantize(
    const uint16_t* input, uint8_t* activation, uint8_t* scales,
    int m, int k, float input_scale_inverse, void* stream) {
    if (m <= 0 || k <= 0 || k % K_TILE != 0) return -3;
    const size_t n = static_cast<size_t>(m) * k;
    constexpr int threads = 128;
    const auto blocks = static_cast<unsigned int>((n / 8 + threads - 1) / threads);
    quantize_nvfp4_bf16<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat162*>(input), reinterpret_cast<uint32_t*>(activation),
        scales, n, input_scale_inverse);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int qwen38_nvfp4_swiglu_quant(
    const uint16_t* gate_up, uint8_t* activation, uint8_t* scales,
    int m, int k, float input_scale_inverse, void* stream) {
    if (m <= 0 || m > 16 || k <= 0 || k % K_TILE != 0) return -3;
    constexpr int threads = 128;
    const dim3 grid((k / 8 + threads - 1) / threads, m);
    quantize_nvfp4_swiglu<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat162*>(gate_up),
        reinterpret_cast<uint32_t*>(activation), scales, k, input_scale_inverse);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int qwen38_nvfp4_gemm(
    const uint8_t* weight, const uint8_t* activation, const uint8_t* scales,
    uint16_t* output, int m, int n, int k, float alpha, void* stream) {
    if (m <= 0 || m > 16 || n <= 0 || n % OUTPUT_TILE != 0 || k <= 0 || k % K_TILE != 0) return -3;
    const int blocks = (n / OUTPUT_TILE + WARPS - 1) / WARPS;
    const auto* w = reinterpret_cast<const WeightTile*>(weight);
    const auto* a = reinterpret_cast<const uint32_t*>(activation);
    const auto* s = reinterpret_cast<const uint32_t*>(scales);
    auto* out = reinterpret_cast<__nv_bfloat16*>(output);
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (m <= TOKEN_TILE) {
        project_nvfp4_decode<1><<<blocks, WARPS * 32, 0, cuda_stream>>>(w, a, s, out, m, n, k / K_TILE, alpha);
    } else {
        project_nvfp4_decode<2><<<blocks, WARPS * 32, 0, cuda_stream>>>(w, a, s, out, m, n, k / K_TILE, alpha);
    }
    return static_cast<int>(cudaGetLastError());
}
