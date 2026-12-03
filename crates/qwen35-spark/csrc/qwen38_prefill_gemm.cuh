#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace qwen38_prefill {

constexpr int VERIFICATION_ROWS = 54;

// This bounds a workspace chunk. A request can contain multiple chunks.
constexpr int MAX_ROWS = 2048;
constexpr int WEIGHT_ROWS = 16;
constexpr int TOKEN_ROWS = 8;
constexpr int ROW_BYTES = 32;
constexpr int COPY_BYTES = 16;

inline bool valid_weight_partition(int part_rows, int rows, int first_row) {
    return part_rows > 0 && part_rows % WEIGHT_ROWS == 0
        && rows >= part_rows && rows % WEIGHT_ROWS == 0
        && first_row >= 0 && first_row % WEIGHT_ROWS == 0 && first_row <= rows - part_rows;
}

template<int KTilesPerGroup>
__device__ __forceinline__ size_t packed_weight_index(
    int output_tile, int k_tile, int output_tiles, int k_tiles) {
    // Store the same 128 input elements for eight neighboring output tiles
    // together so work on adjacent outputs reads from the same region.
    constexpr int OutputTilesPerGroup = 8;
    if (output_tiles % OutputTilesPerGroup != 0 || k_tiles % KTilesPerGroup != 0) {
        return static_cast<size_t>(output_tile) * k_tiles + k_tile;
    }
    const size_t output_group = static_cast<size_t>(output_tile / OutputTilesPerGroup);
    const int k_group = k_tile / KTilesPerGroup;
    const int tile_in_group = (output_tile % OutputTilesPerGroup) * KTilesPerGroup
                              + k_tile % KTilesPerGroup;
    return (output_group * k_tiles + k_group * KTilesPerGroup) * OutputTilesPerGroup
           + tile_in_group;
}

__device__ __forceinline__ uint8_t* fragment_address(uint8_t* tile, int row, int half) {
    // XOR the two 16-byte halves at each four-row boundary for ldmatrix.
    return tile + row * ROW_BYTES + (half ^ ((row >> 2) & 1)) * COPY_BYTES;
}

__device__ __forceinline__ unsigned shared_address(const void* pointer) {
    return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}

__device__ __forceinline__ void stage_16(void* destination, const void* source, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(shared_address(destination)), "l"(source), "r"(bytes) : "memory");
}

__device__ __forceinline__ void stage_4(void* destination, const void* source, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                 :: "r"(shared_address(destination)), "l"(source), "r"(bytes) : "memory");
}

__device__ __forceinline__ uint4 load_weight(uint8_t* tile, int lane) {
    const unsigned pointer = shared_address(fragment_address(tile, lane & 15, lane >> 4));
    uint4 result;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(result.x), "=r"(result.y), "=r"(result.z), "=r"(result.w)
                 : "r"(pointer));
    return result;
}

__device__ __forceinline__ uint2 load_activation(uint8_t* tile, int lane) {
    const unsigned pointer = shared_address(fragment_address(tile, lane & 7, (lane >> 3) & 1));
    uint2 result;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(result.x), "=r"(result.y) : "r"(pointer));
    return result;
}

template<int Columns, int Rows, int Threads, bool Coalesce, int WeightFragments, int TokenFragments>
__device__ __forceinline__ void store(
    const float (&accum)[WeightFragments][TokenFragments][4],
    __nv_bfloat16* output, void* shared, int m, int n, int row_base, int col_base,
    int weight_fragment, int token_fragment, float scale) {
    const int lane = threadIdx.x & 31;
    const int group = lane / 4;
    const int pair = (lane & 3) * 2;
    constexpr int Pitch = Columns + 8;
    auto* tile = static_cast<__nv_bfloat16*>(shared);
    // MMA has weights in operand A, so its accumulator has output columns in
    // groups of eight. For larger blocks, transpose to contiguous token rows.
#pragma unroll
    for (int i = 0; i < WeightFragments; ++i) {
        const int col = (weight_fragment + i) * WEIGHT_ROWS + group;
#pragma unroll
        for (int j = 0; j < TokenFragments; ++j) {
            const int row = (token_fragment + j) * TOKEN_ROWS + pair;
            const auto& values = accum[i][j];
            if constexpr (Coalesce) {
                tile[row * Pitch + col] = __float2bfloat16_rn(values[0] * scale);
                tile[(row + 1) * Pitch + col] = __float2bfloat16_rn(values[1] * scale);
                tile[row * Pitch + col + 8] = __float2bfloat16_rn(values[2] * scale);
                tile[(row + 1) * Pitch + col + 8] = __float2bfloat16_rn(values[3] * scale);
            } else {
                const int token = row_base + row;
                if (token < m) {
                    auto* dest = output + static_cast<size_t>(token) * n + col_base + col;
                    dest[0] = __float2bfloat16_rn(values[0] * scale);
                    dest[8] = __float2bfloat16_rn(values[2] * scale);
                }
                if (token + 1 < m) {
                    auto* dest = output + static_cast<size_t>(token + 1) * n + col_base + col;
                    dest[0] = __float2bfloat16_rn(values[1] * scale);
                    dest[8] = __float2bfloat16_rn(values[3] * scale);
                }
            }
        }
    }
    if constexpr (Coalesce) {
        __syncthreads();
        constexpr int VectorsPerRow = Columns / 8;
        for (int i = threadIdx.x; i < Rows * VectorsPerRow; i += Threads) {
            const int row = i / VectorsPerRow;
            const int col = (i % VectorsPerRow) * 8;
            if (row_base + row < m) {
                auto* dest = output + static_cast<size_t>(row_base + row) * n + col_base + col;
                *reinterpret_cast<uint4*>(dest) =
                    *reinterpret_cast<const uint4*>(tile + row * Pitch + col);
            }
        }
    }
}

}  // namespace qwen38_prefill
