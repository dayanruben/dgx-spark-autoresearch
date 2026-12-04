#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "qwen38_prefill_gemm.cuh"

namespace {

constexpr int K_TILE = 64;
constexpr int OUTPUT_TILE = 16;
constexpr int TOKEN_TILE = 8;
constexpr int SCALE_K = 128;
constexpr int K_STEPS = SCALE_K / K_TILE;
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
    int k_tiles,
    int output_tiles,
    int first_tile) {
    const int output_tile = blockIdx.x;
    const int k_tile = blockIdx.y;
    const int lane = threadIdx.x;
    const int row = output_tile * OUTPUT_TILE + lane / 2;
    const size_t offset = static_cast<size_t>(row) * k_tiles + k_tile;
    const size_t index = qwen38_prefill::packed_weight_index<K_STEPS>(
        first_tile + output_tile, k_tile, output_tiles, k_tiles);
    WeightTile& tile = packed[index];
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
    const int output_tiles = n / OUTPUT_TILE;
    float accum[TOKEN_TILES][4] = {};

    // Weights occupy A, so one warp reuses each packed weight load for all
    // participating tokens. Keeping scales beside each tile avoids a second
    // walk through a separately swizzled scale matrix at decode time.
#pragma unroll 4
    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        const size_t index = qwen38_prefill::packed_weight_index<K_STEPS>(
            output_tile, k_tile, output_tiles, k_tiles);
        const WeightTile& tile = weight[index];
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

template<int Columns, int Rows, int Threads, int NFragments, int MFragments>
__device__ __forceinline__ void quantize_gate_up_tile(
    const float (&accum)[NFragments][MFragments][4], uint32_t* output,
    uint8_t* scales, void* shared, int m, int width, int row_base, int col_base,
    int weight_fragment, int token_fragment, float alpha, float inverse) {
    constexpr int Pitch = Columns + 8;
    constexpr int Half = Columns / 2;
    constexpr int Groups = Half / 8;
    const int lane = threadIdx.x & 31;
    auto* tile = static_cast<__nv_bfloat16*>(shared);
#pragma unroll
    for (int i = 0; i < NFragments; ++i) {
        const int col = (weight_fragment + i) * qwen38_prefill::WEIGHT_ROWS + lane / 4;
#pragma unroll
        for (int j = 0; j < MFragments; ++j) {
            const int row = (token_fragment + j) * qwen38_prefill::TOKEN_ROWS + (lane & 3) * 2;
            const auto& v = accum[i][j];
            tile[row * Pitch + col] = __float2bfloat16_rn(v[0] * alpha);
            tile[(row + 1) * Pitch + col] = __float2bfloat16_rn(v[1] * alpha);
            tile[row * Pitch + col + 8] = __float2bfloat16_rn(v[2] * alpha);
            tile[(row + 1) * Pitch + col + 8] = __float2bfloat16_rn(v[3] * alpha);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < Rows * Groups; i += Threads) {
        const int row = i / Groups;
        if (row_base + row >= m) continue;
        const int col = i % Groups;
        const auto* g = reinterpret_cast<const __nv_bfloat162*>(tile + row * Pitch + col * 8);
        const auto* u = g + Half / 2;
        float2 pairs[4];
        float local_max = 0.0f;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const float2 gate = __bfloat1622float2(g[pair]);
            const float2 up = __bfloat1622float2(u[pair]);
            pairs[pair] = make_float2(swiglu_bf16(gate.x, up.x), swiglu_bf16(gate.y, up.y));
            local_max = fmaxf(local_max, fmaxf(fabsf(pairs[pair].x), fabsf(pairs[pair].y)));
        }
        const size_t offset = static_cast<size_t>(row_base + row) * (width / 8) + col_base / 8 + col;
        quantize_nvfp4_pairs(pairs, local_max, offset, output, scales, inverse);
    }
}

enum class ProjectionOutput { Dense, GateAndUp, Greedy };

constexpr int VocabColumns = 128;
constexpr int VocabBits = 18;
constexpr int MaximumVocabulary = 1 << VocabBits;

__device__ __forceinline__ uint32_t local_score(float value, int column) {
    unsigned bits = __bfloat16_as_ushort(__float2bfloat16_rn(value));
    const unsigned magnitude = bits & 0x7fff;
    if (magnitude > 0x7f80 || bits == 0xff80) return 0;  // NaN or negative infinity.
    if (!magnitude) bits = 0;  // The reference treats both signed zeroes as equal.
    const unsigned ordered = (bits & 0x8000) ? (bits ^ 0xffff) : (bits ^ 0x8000);
    return (ordered << 7) | (VocabColumns - 1 - column);
}

template<int Rows, int Threads, int NFragments, int MFragments>
__device__ __forceinline__ void store_vocab_registers(
    const float (&accum)[NFragments][MFragments][4], uint32_t* output,
    void* shared, int m, int row_base, int weight_fragment, int token_fragment, float alpha) {
    constexpr int ColWarps = VocabColumns / (NFragments * qwen38_prefill::WEIGHT_ROWS);
    const int lane = threadIdx.x & 31;
    const int group = lane / 4;
    const int pair = (lane & 3) * 2;
    auto* scores = static_cast<uint32_t*>(shared);
#pragma unroll
    for (int j = 0; j < MFragments; ++j) {
        uint32_t best0 = 0, best1 = 0;
#pragma unroll
        for (int i = 0; i < NFragments; ++i) {
            const int col = (weight_fragment + i) * qwen38_prefill::WEIGHT_ROWS + group;
            const auto& v = accum[i][j];
            best0 = max(best0, max(local_score(v[0] * alpha, col), local_score(v[2] * alpha, col + 8)));
            best1 = max(best1, max(local_score(v[1] * alpha, col), local_score(v[3] * alpha, col + 8)));
        }
#pragma unroll
        for (int offset = 16; offset >= 4; offset /= 2) {
            best0 = max(best0, __shfl_xor_sync(0xffffffffu, best0, offset));
            best1 = max(best1, __shfl_xor_sync(0xffffffffu, best1, offset));
        }
        if (lane < 4) {
            const int row = (token_fragment + j) * qwen38_prefill::TOKEN_ROWS + pair;
            const int column_warp = weight_fragment / NFragments;
            scores[column_warp * Rows + row] = best0;
            scores[column_warp * Rows + row + 1] = best1;
        }
    }
    __syncthreads();
    for (int row = threadIdx.x; row < Rows && row_base + row < m; row += Threads) {
        uint32_t best = 0;
#pragma unroll
        for (int part = 0; part < ColWarps; ++part)
            best = max(best, scores[part * Rows + row]);
        output[static_cast<size_t>(row_base + row) * gridDim.y + blockIdx.y] = best;
    }
}

__global__ void reduce_vocab_tiles(const uint32_t* keys, int32_t* ids, int tiles) {
    const int row = blockIdx.x;
    const auto* input = keys + static_cast<size_t>(row) * tiles;
    uint64_t best = 0;
    for (int tile = threadIdx.x; tile < tiles; tile += blockDim.x) {
        const uint32_t packed = input[tile];
        const int token = tile * VocabColumns + (VocabColumns - 1 - (packed & 127));
        const uint64_t key = packed == 0 ? 0 :
            (static_cast<uint64_t>(packed >> 7) << VocabBits) | (MaximumVocabulary - 1 - token);
        best = max(best, key);
    }
    __shared__ uint64_t warp_best[8];
#pragma unroll
    for (int offset = 16; offset; offset /= 2)
        best = max(best, __shfl_xor_sync(0xffffffffu, best, offset));
    if (!(threadIdx.x & 31)) warp_best[threadIdx.x / 32] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int warp = 1; warp < 8; ++warp) best = max(best, warp_best[warp]);
        ids[row] = best ? MaximumVocabulary - 1 - (best & (MaximumVocabulary - 1)) : 0;
    }
}

template<int Columns, int Rows, int WarpColumns, ProjectionOutput Output = ProjectionOutput::Dense>
__global__ __launch_bounds__(32 * (Columns / WarpColumns) * (Rows / 32))
void project_nvfp4_prefill(
    const WeightTile* __restrict__ weight,
    const uint8_t* __restrict__ activation,
    const uint32_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ output, int m, int n, int k, float alpha,
    uint8_t* __restrict__ down_scales = nullptr, float down_inverse = 0.0f) {
    using namespace qwen38_prefill;
    constexpr int NFragments = WarpColumns / WEIGHT_ROWS;
    constexpr int MFragments = 32 / TOKEN_ROWS;
    constexpr int RowWarps = Rows / 32;
    constexpr int Threads = 32 * (Columns / WarpColumns) * RowWarps;
    struct alignas(16) Tile {
        WeightTile weight[Columns / WEIGHT_ROWS][K_STEPS];
        uint8_t activation[K_STEPS][Rows * ROW_BYTES];
        uint32_t scales[K_STEPS][Rows];
    };
    __shared__ Tile tiles[2];
    static_assert(sizeof(tiles) <= 48 * 1024);
    static_assert(Rows * (Columns + 8) * sizeof(__nv_bfloat16) <= sizeof(tiles));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * Rows;
    constexpr bool Fused = Output == ProjectionOutput::GateAndUp;
    const int col_base = blockIdx.y * (Fused ? Columns / 2 : Columns);
    const int weight_fragment = ((tid / 32) / RowWarps) * NFragments;
    const int token_fragment = ((tid / 32) % RowWarps) * MFragments;
    const int k_tiles = k / K_TILE;
    const auto stage = [&](int kb, Tile& tile) {
        constexpr int CopiesPerWeightTile = sizeof(WeightTile) / COPY_BYTES;
        constexpr int ValueCopies = WEIGHT_ROWS * ROW_BYTES / COPY_BYTES;
#pragma unroll
        for (int i = tid; i < Columns / WEIGHT_ROWS * K_STEPS * CopiesPerWeightTile; i += Threads) {
            const int fragment = i / (K_STEPS * CopiesPerWeightTile);
            const int step = (i / CopiesPerWeightTile) % K_STEPS;
            const int copy = i % CopiesPerWeightTile;
            constexpr int HalfFragments = Columns / (2 * WEIGHT_ROWS);
            const int physical_fragment = Fused
                ? fragment % HalfFragments + (fragment / HalfFragments) * (n / (2 * WEIGHT_ROWS))
                : fragment;
            const auto* source = weight + qwen38_prefill::packed_weight_index<K_STEPS>(
                col_base / WEIGHT_ROWS + physical_fragment, kb * K_STEPS + step, n / WEIGHT_ROWS, k_tiles);
            auto* dest = reinterpret_cast<uint8_t*>(&tile.weight[fragment][step]);
            auto* address = copy < ValueCopies ? fragment_address(dest, copy / 2, copy & 1)
                                               : dest + copy * COPY_BYTES;
            stage_16(address, reinterpret_cast<const uint8_t*>(source) + copy * COPY_BYTES, COPY_BYTES);
        }
        constexpr int CopiesPerRow = (SCALE_K / 2) / COPY_BYTES;
#pragma unroll
        for (int i = tid; i < Rows * CopiesPerRow; i += Threads) {
            const int row = i / CopiesPerRow;
            const int copy = i % CopiesPerRow;
            const int token = row_base + row;
            const bool valid = token < m;
            const auto* source = valid ? activation + static_cast<size_t>(token) * (k / 2)
                                         + kb * (SCALE_K / 2) + copy * COPY_BYTES : activation;
            stage_16(fragment_address(tile.activation[copy / 2], row, copy & 1),
                     source, valid ? COPY_BYTES : 0);
            if ((copy & 1) == 0) {
                const auto* scale = valid ? scales + static_cast<size_t>(token) * k_tiles
                                            + kb * K_STEPS + copy / 2 : scales;
                stage_4(&tile.scales[copy / 2][row], scale, valid ? 4 : 0);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float accum[NFragments][MFragments][4]{};
    stage(0, tiles[0]);
    const int k_blocks = k / SCALE_K;
    for (int kb = 0; kb < k_blocks; ++kb) {
        if (kb + 1 < k_blocks) {
            stage(kb + 1, tiles[(kb + 1) & 1]);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        auto& tile = tiles[kb & 1];
        const int scale_weight_row = lane / 4 + (lane & 1) * 8;
        const int scale_token_row = lane / 4;
#pragma unroll
        for (int step = 0; step < K_STEPS; ++step) {
            uint4 a[NFragments];
            uint2 b[MFragments];
            uint32_t sa[NFragments], sb[MFragments];
#pragma unroll
            for (int i = 0; i < NFragments; ++i) {
                auto& fragment = tile.weight[weight_fragment + i][step];
                a[i] = load_weight(reinterpret_cast<uint8_t*>(fragment.values), lane);
                sa[i] = fragment.scales[scale_weight_row];
            }
#pragma unroll
            for (int j = 0; j < MFragments; ++j) {
                const int row = (token_fragment + j) * TOKEN_ROWS;
                b[j] = load_activation(tile.activation[step] + row * ROW_BYTES, lane);
                sb[j] = tile.scales[step][row + scale_token_row];
            }
#pragma unroll
            for (int i = 0; i < NFragments; ++i) {
#pragma unroll
                for (int j = 0; j < MFragments; ++j) {
                    nvfp4_mma(accum[i][j], a[i].x, a[i].y, a[i].z, a[i].w, b[j].x, b[j].y, sa[i], sb[j]);
                }
            }
        }
        __syncthreads();
    }
    if constexpr (Fused) {
        quantize_gate_up_tile<Columns, Rows, Threads>(
            accum, reinterpret_cast<uint32_t*>(output), down_scales, tiles, m, n / 2, row_base,
            col_base, weight_fragment, token_fragment, alpha, down_inverse);
    } else if constexpr (Output == ProjectionOutput::Greedy) {
        static_assert(Columns == VocabColumns);
        store_vocab_registers<Rows, Threads>(
            accum, reinterpret_cast<uint32_t*>(output), tiles, m, row_base,
            weight_fragment, token_fragment, alpha);
    } else {
        store<Columns, Rows, Threads, true>(
            accum, output, tiles, m, n, row_base, col_base, weight_fragment, token_fragment, alpha);
    }
}

}  // namespace

extern "C" int qwen38_nvfp4_pack_part(
    const uint8_t* weight, const uint8_t* scales, uint8_t* packed, int n, int k,
    int output_rows, int first_row, void* stream) {
    if (!qwen38_prefill::valid_weight_partition(n, output_rows, first_row)
        || k <= 0 || k % K_TILE != 0) return -3;
    const int k_tiles = k / K_TILE;
    const dim3 grid(n / OUTPUT_TILE, k_tiles);
    pack_nvfp4_decode_weights<<<grid, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint4*>(weight), reinterpret_cast<const uint32_t*>(scales),
        reinterpret_cast<WeightTile*>(packed), k_tiles, output_rows / OUTPUT_TILE,
        first_row / OUTPUT_TILE);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int qwen38_nvfp4_pack(
    const uint8_t* weight, const uint8_t* scales, uint8_t* packed, int n, int k, void* stream) {
    return qwen38_nvfp4_pack_part(weight, scales, packed, n, k, n, 0, stream);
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
    if (m <= 0 || m > qwen38_prefill::MAX_ROWS || k <= 0 || k % K_TILE != 0) return -3;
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
    if (m <= 0 || m > qwen38_prefill::MAX_ROWS || n <= 0 || n % OUTPUT_TILE != 0
        || k <= 0 || k % K_TILE != 0) return -3;
    const int blocks = (n / OUTPUT_TILE + WARPS - 1) / WARPS;
    const auto* w = reinterpret_cast<const WeightTile*>(weight);
    const auto* a = reinterpret_cast<const uint32_t*>(activation);
    const auto* s = reinterpret_cast<const uint32_t*>(scales);
    auto* out = reinterpret_cast<__nv_bfloat16*>(output);
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (m > 16 && k % SCALE_K == 0 && n % 64 == 0) {
        // The wider column tile helps down projections and short chunks.
        if (n % 128 == 0 && m > 128 && (k <= n || m <= 512)) {
            const dim3 grid((m + 127) / 128, n / 128);
            project_nvfp4_prefill<128, 128, 64><<<grid, 256, 0, cuda_stream>>>(
                w, activation, s, out, m, n, k, alpha);
        } else if (n % 128 == 0 && (m <= 64 || k > n)) {
            const dim3 grid((m + 63) / 64, n / 128);
            project_nvfp4_prefill<128, 64, 32><<<grid, 256, 0, cuda_stream>>>(
                w, activation, s, out, m, n, k, alpha);
        } else {
            const dim3 grid((m + 63) / 64, n / 64);
            project_nvfp4_prefill<64, 64, 32><<<grid, 128, 0, cuda_stream>>>(
                w, activation, s, out, m, n, k, alpha);
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (m <= TOKEN_TILE) {
        project_nvfp4_decode<1><<<blocks, WARPS * 32, 0, cuda_stream>>>(w, a, s, out, m, n, k / K_TILE, alpha);
    } else {
        const dim3 grid(blocks, (m + 2 * TOKEN_TILE - 1) / (2 * TOKEN_TILE));
        project_nvfp4_decode<2><<<grid, WARPS * 32, 0, cuda_stream>>>(w, a, s, out, m, n, k / K_TILE, alpha);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int qwen38_nvfp4_gate_quant(
    const uint8_t* weight, const uint8_t* activation, const uint8_t* scales,
    uint8_t* output, uint8_t* down_scales, int m, int width, int k, float alpha,
    float inverse, void* raw) {
    if (m <= 16 || m > 64 || width <= 0 || width % 64 != 0 || k <= 0 || k % SCALE_K != 0)
        return -3;
    auto stream = static_cast<cudaStream_t>(raw);
    const dim3 grid(1, width / 64);
    project_nvfp4_prefill<128, 64, 32, ProjectionOutput::GateAndUp><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const WeightTile*>(weight), activation,
        reinterpret_cast<const uint32_t*>(scales), reinterpret_cast<__nv_bfloat16*>(output),
        m, 2 * width, k, alpha, down_scales, inverse);
    return cudaGetLastError();
}

extern "C" int qwen38_nvfp4_greedy_head(
    const uint8_t* weight, const uint8_t* activation, const uint8_t* scales,
    uint32_t* tiles, int32_t* tokens, int m, int n, int k, float alpha, void* raw) {
    if (m <= 16 || m > 64 || n <= 0 || n > MaximumVocabulary || n % VocabColumns != 0
        || k <= 0 || k % SCALE_K != 0) return -3;
    const auto stream = static_cast<cudaStream_t>(raw);
    const dim3 grid(1, n / VocabColumns);
    project_nvfp4_prefill<128, 64, 32, ProjectionOutput::Greedy><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const WeightTile*>(weight), activation,
        reinterpret_cast<const uint32_t*>(scales), reinterpret_cast<__nv_bfloat16*>(tiles),
        m, n, k, alpha);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    reduce_vocab_tiles<<<m, 256, 0, stream>>>(tiles, tokens, grid.y);
    return cudaGetLastError();
}
