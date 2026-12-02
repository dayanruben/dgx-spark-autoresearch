#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int K_TILE = 32;
constexpr int OUTPUT_TILE = 16;
constexpr int TOKEN_TILE = 8;
constexpr int WARPS = 1;

// Packed E4M3 weights, sixteen output rows by thirty-two input elements.
struct alignas(16) WeightTile {
    uint32_t values[OUTPUT_TILE][K_TILE / 4];
};
static_assert(sizeof(WeightTile) == OUTPUT_TILE * K_TILE);

__device__ __forceinline__ uint32_t rescale_fp8_word(
    uint32_t word, float half_weight_scale, float inverse_target_scale) {
    uint32_t output = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8_e4m3 previous;
        previous.__x = static_cast<uint8_t>(word >> (8 * i));
        const __half decoded = __float2half_rn(static_cast<float>(previous) * half_weight_scale);
        const __nv_fp8_e4m3 updated(__half2float(decoded) * inverse_target_scale);
        output |= static_cast<uint32_t>(updated.__x) << (8 * i);
    }
    return output;
}

template<bool NORMALIZE_WEIGHTS>
__global__ void pack_fp8_decode_weights(
    const uint4* __restrict__ weight,
    WeightTile* __restrict__ packed,
    int k_tiles,
    float weight_scale,
    float inverse_target_scale) {
    const int output_tile = blockIdx.x;
    const int k_tile = blockIdx.y;
    const int lane = threadIdx.x;
    const int row = output_tile * OUTPUT_TILE + lane / 2;
    const size_t offset = static_cast<size_t>(row) * k_tiles + k_tile;
    WeightTile& tile = packed[static_cast<size_t>(output_tile) * k_tiles + k_tile];
    uint4 value = weight[offset * 2 + (lane & 1)];
    if constexpr (NORMALIZE_WEIGHTS) {
        // The pinned ModelOpt loader multiplies the FP16 tensor by a scalar
        // cast to FP16, rounds the product to FP16, and requantizes to E4M3.
        const float scale = __half2float(__float2half_rn(weight_scale));
        value.x = rescale_fp8_word(value.x, scale, inverse_target_scale);
        value.y = rescale_fp8_word(value.y, scale, inverse_target_scale);
        value.z = rescale_fp8_word(value.z, scale, inverse_target_scale);
        value.w = rescale_fp8_word(value.w, scale, inverse_target_scale);
    }
    reinterpret_cast<uint4*>(tile.values)[lane] = value;
}

__global__ void quantize_fp8_bf16(
    const __nv_bfloat162* __restrict__ input,
    uint16_t* __restrict__ activation,
    size_t pair_count,
    float scale_inverse) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= pair_count) return;
    const float2 pair = __bfloat1622float2(input[index]);
    const __nv_fp8x2_e4m3 converted(make_float2(pair.x * scale_inverse, pair.y * scale_inverse));
    activation[index] = converted.__x;
}

__device__ __forceinline__ void fp8_mma(
    float (&acc)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template<int TOKEN_TILES>
__global__ void __launch_bounds__(WARPS * 32)
project_fp8_decode(
    const WeightTile* __restrict__ weight,
    const uint32_t* __restrict__ activation,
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
    const WeightTile* row_tiles = weight + static_cast<size_t>(output_tile) * k_tiles;
    float accum[TOKEN_TILES][4] = {};
    float partial[TOKEN_TILES][4] = {};

    // Weights occupy A, so one warp reuses each packed weight load for all
    // participating tokens.
#pragma unroll 4
    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        const WeightTile& tile = row_tiles[k_tile];
        const uint32_t a0 = tile.values[group][quad_lane];
        const uint32_t a1 = tile.values[group + 8][quad_lane];
        const uint32_t a2 = tile.values[group][quad_lane + 4];
        const uint32_t a3 = tile.values[group + 8][quad_lane + 4];
#pragma unroll
        for (int j = 0; j < TOKEN_TILES; ++j) {
            const int token = first_token + j * TOKEN_TILE + group;
            uint32_t b0 = 0;
            uint32_t b1 = 0;
            if (token < m) {
                const size_t offset = static_cast<size_t>(token) * k_tiles + k_tile;
                b0 = activation[offset * 8 + quad_lane];
                b1 = activation[offset * 8 + quad_lane + 4];
            }
            fp8_mma(partial[j], a0, a1, a2, a3, b0, b1);
        }

        // Limit each tensor-core accumulation chain to 128 products before
        // adding its result with the scalar FP32 rounding rule.
        if ((k_tile + 1) % 4 == 0 || k_tile + 1 == k_tiles) {
#pragma unroll
            for (int j = 0; j < TOKEN_TILES; ++j) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    accum[j][c] = __fadd_rn(accum[j][c], partial[j][c]);
                    partial[j][c] = 0.0f;
                }
            }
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

extern "C" int qwen38_fp8_pack(
    const uint8_t* weight, uint8_t* packed,
    int n, int k, void* stream) {
    if (n <= 0 || n % OUTPUT_TILE != 0 || k <= 0 || k % K_TILE != 0) return -3;
    const int k_tiles = k / K_TILE;
    const dim3 grid(n / OUTPUT_TILE, k_tiles);
    pack_fp8_decode_weights<false><<<grid, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint4*>(weight),
        reinterpret_cast<WeightTile*>(packed), k_tiles, 1.0f, 1.0f);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int qwen38_fp8_pack_normalized(
    const uint8_t* weight, uint8_t* packed, int n, int k,
    float weight_scale, float inverse_target_scale, void* stream) {
    if (n <= 0 || n % OUTPUT_TILE != 0 || k <= 0 || k % K_TILE != 0) return -3;
    const int k_tiles = k / K_TILE;
    const dim3 grid(n / OUTPUT_TILE, k_tiles);
    pack_fp8_decode_weights<true><<<grid, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint4*>(weight), reinterpret_cast<WeightTile*>(packed),
        k_tiles, weight_scale, inverse_target_scale);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int qwen38_fp8_quantize(
    const uint16_t* input, uint8_t* activation,
    int m, int k, float input_scale_inverse, void* stream) {
    if (m <= 0 || k <= 0 || k % K_TILE != 0) return -3;
    const size_t pairs = static_cast<size_t>(m) * k / 2;
    constexpr int threads = 128;
    const auto blocks = static_cast<unsigned int>((pairs + threads - 1) / threads);
    quantize_fp8_bf16<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat162*>(input), reinterpret_cast<uint16_t*>(activation),
        pairs, input_scale_inverse);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int qwen38_fp8_gemm(
    const uint8_t* weight, const uint8_t* activation,
    uint16_t* output, int m, int n, int k, float alpha, void* stream) {
    if (m <= 0 || m > 16 || n <= 0 || n % OUTPUT_TILE != 0 || k <= 0 || k % K_TILE != 0) return -3;
    const int blocks = (n / OUTPUT_TILE + WARPS - 1) / WARPS;
    const auto* w = reinterpret_cast<const WeightTile*>(weight);
    const auto* a = reinterpret_cast<const uint32_t*>(activation);
    auto* out = reinterpret_cast<__nv_bfloat16*>(output);
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (m <= TOKEN_TILE) {
        project_fp8_decode<1><<<blocks, WARPS * 32, 0, cuda_stream>>>(w, a, out, m, n, k / K_TILE, alpha);
    } else {
        project_fp8_decode<2><<<blocks, WARPS * 32, 0, cuda_stream>>>(w, a, out, m, n, k / K_TILE, alpha);
    }
    return static_cast<int>(cudaGetLastError());
}
