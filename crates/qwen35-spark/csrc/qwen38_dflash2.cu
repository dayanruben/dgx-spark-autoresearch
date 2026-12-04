#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>

extern "C" int qwen38_dflash2_attend(const void* query, const uint8_t* cache, const int* position,
    void* output, float* partials, void* stream);

namespace {

using BF = __nv_bfloat16;
constexpr int Hidden = 5120;
constexpr int Intermediate = 17408;
constexpr int Queries = 9;
constexpr int Layers = 5;
constexpr int Head = 128;
constexpr int QueryHeads = 32;
constexpr int KvHeads = 8;
constexpr int QueryWidth = QueryHeads * Head;
constexpr int KvWidth = KvHeads * Head;
constexpr int QkvWidth = QueryWidth + 2 * KvWidth;
constexpr int Window = 2048;
constexpr int Ring = 4096;
constexpr int Candidates = 16;
constexpr int Rank = 256;
constexpr int GroupSize = 16;
constexpr int Groups = Hidden / GroupSize;
constexpr int Threads = 128;
constexpr float Epsilon = 1e-6f;

// Reuse the BF16 context-in weights across four small requests.
// Each warp accumulates each dot product in input-column order and shares
// its weight fragment between the two 16-row slices.
template<bool Tiled, int Warps>
__global__ __launch_bounds__(32 * Warps) void packed_context_in(
    const BF* __restrict__ weight, const BF* __restrict__ input,
    BF* __restrict__ output, int rows) {
    using namespace nvcuda::wmma;
    constexpr int Tile = 16;
    constexpr int Features = Layers * Hidden;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int column = (blockIdx.x * Warps + warp) * Tile;
    __shared__ __align__(32) float scores[Warps][Tile * Tile];
    fragment<accumulator, Tile, Tile, Tile, float> low, high;
    fill_fragment(low, 0.0f);
    fill_fragment(high, 0.0f);
    for (int k = 0; k < Features; k += Tile) {
        fragment<matrix_a, Tile, Tile, Tile, BF, row_major> w;
        fragment<matrix_b, Tile, Tile, Tile, BF, col_major> x;
        if constexpr (Tiled) {
            load_matrix_sync(w, weight + column * Features + k * Tile, Tile);
        } else {
            load_matrix_sync(w, weight + column * Features + k, Features);
        }
        load_matrix_sync(x, input + k, Features);
        mma_sync(low, w, x, low);
        if (rows > Tile) {
            load_matrix_sync(x, input + Tile * Features + k, Features);
            mma_sync(high, w, x, high);
        }
    }
    for (int first = 0; first < rows; first += Tile) {
        const auto& acc = first == 0 ? low : high;
        store_matrix_sync(scores[warp], acc, Tile, mem_col_major);
        __syncwarp();
        for (int i = lane; i < Tile * Tile; i += 32) {
            const int row = first + i / Tile;
            if (row < rows) output[row * Hidden + column + i % Tile] =
                __float2bfloat16_rn(scores[warp][i]);
        }
        __syncwarp();
    }
}

// Store each 16 x 16 WMMA weight tile as one contiguous BF16 region.
__global__ void tile_context_in_weights(
    const uint4* __restrict__ weight, uint4* __restrict__ packed) {
    constexpr int Tile = 16;
    constexpr int Features = Layers * Hidden;
    constexpr int ValuesPerCopy = sizeof(uint4) / sizeof(BF);
    constexpr int CopiesPerTile = Tile * Tile / ValuesPerCopy;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= Hidden * Features / ValuesPerCopy) return;
    const int tile = index / CopiesPerTile;
    const int copy = index % CopiesPerTile;
    const int column = tile / (Features / Tile) * Tile + copy / (Tile / ValuesPerCopy);
    const int k = tile % (Features / Tile) * Tile + (copy % (Tile / ValuesPerCopy)) * ValuesPerCopy;
    packed[index] = weight[(column * Features + k) / ValuesPerCopy];
}

static_assert(Ring >= Window + Queries && (Ring & (Ring - 1)) == 0);

__device__ __forceinline__ float fp32(BF x) { return __bfloat162float(x); }
__device__ __forceinline__ BF bf16(float x) { return __float2bfloat16_rn(x); }

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

template <bool Maximum>
__device__ __forceinline__ float block_reduce(float value, float* partial) {
    const float initial = Maximum ? -CUDART_INF_F : 0.0f;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, value, offset);
        value = Maximum ? fmaxf(value, other) : value + other;
    }
    if (lane == 0) partial[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < Threads / 32 ? partial[lane] : initial;
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, value, offset);
            value = Maximum ? fmaxf(value, other) : value + other;
        }
        if (lane == 0) partial[0] = value;
    }
    __syncthreads();
    const float result = partial[0];
    __syncthreads();
    return result;
}

template <bool AddResidual>
__global__ void rms(const BF* __restrict__ input, BF* __restrict__ residual,
                    const BF* __restrict__ weight, BF* __restrict__ output) {
    const int start = blockIdx.x * Hidden;
    float acc = 0.0f;
    float values[Hidden / Threads];
    __shared__ float partial[Threads / 32];
#pragma unroll
    for (int i = 0; i < Hidden / Threads; ++i) {
        const int offset = start + threadIdx.x + i * Threads;
        float x = fp32(input[offset]);
        if constexpr (AddResidual) {
            x += fp32(residual[offset]);
            residual[offset] = bf16(x);
            x = fp32(residual[offset]);
        }
        values[i] = x;
        acc = fmaf(x, x, acc);
    }
    const float inv = rsqrtf(block_reduce<false>(acc, partial) / Hidden + Epsilon);
#pragma unroll
    for (int i = 0; i < Hidden / Threads; ++i) {
        const int col = threadIdx.x + i * Threads;
        output[start + col] = bf16(values[i] * inv * fp32(weight[col]));
    }
}

__global__ void grouped_convolution(
    const BF* __restrict__ input, const BF* __restrict__ coefficients,
    const BF* __restrict__ kernel, BF* __restrict__ output, int side) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * Threads + threadIdx.x;
    const int group = col / GroupSize;
    const auto* delta = coefficients + (row * 4 + side * 2) * Groups;
    const auto* base = kernel + side * 2 * Hidden;
    const float current = fp32(base[col]) + fp32(delta[group]);
    float value = current * fp32(input[row * Hidden + col]);
    if (row % Queries > 0) {
        const float previous = fp32(base[Hidden + col]) + fp32(delta[Groups + group]);
        value = fmaf(previous, fp32(input[(row - 1) * Hidden + col]), value);
    }
    output[row * Hidden + col] = bf16(value);
}

__global__ void swiglu(const BF* __restrict__ gate_up, BF* __restrict__ output) {
    const int col = blockIdx.x * Threads + threadIdx.x;
    const int row = blockIdx.y;
    const int in = row * 2 * Intermediate + col;
    const float gate = fp32(gate_up[in]);
    const BF activated = bf16(gate / (1.0f + expf(-gate)));
    output[row * Intermediate + col] = __hmul(activated, gate_up[in + Intermediate]);
}

__global__ void collect_features(
    const __nv_bfloat162* __restrict__ hidden, const __nv_bfloat162* __restrict__ residual,
    __nv_bfloat162* __restrict__ features, int tap) {
    constexpr int Width = Hidden / 2;
    const int col = blockIdx.x * Threads + threadIdx.x;
    const int row = blockIdx.y;
    features[(row * Layers + tap) * Width + col] = __hadd2(
        hidden[row * Width + col], residual[row * Width + col]);
}

__global__ void build_rope(const float* __restrict__ frequencies, BF* __restrict__ out, int positions) {
    const int offset = blockIdx.x * blockDim.x + threadIdx.x;
    if (offset >= positions * (Head / 2)) return;
    const int col = offset % (Head / 2);
    const int row = offset / (Head / 2);
    const float theta = __fmul_rn(static_cast<float>(row), frequencies[col]);
    double s, c;
    sincos(static_cast<double>(theta), &s, &c);
    out[row * Head + col] = bf16(__double2float_rn(c));
    out[row * Head + col + Head / 2] = bf16(__double2float_rn(s));
}

__device__ __forceinline__ uint8_t* kv_slot(uint8_t* cache, int head, int position) {
    return cache + (head * Ring + (position & (Ring - 1))) * 2 * Head;
}

__device__ __forceinline__ BF norm_rope(
    const BF* input, const BF* weight, const BF* rope, float* reduced, BF* normalized) {
    const int i = threadIdx.x;
    const float x = fp32(input[i]);
    const float inv = rsqrtf(block_reduce<false>(x * x, reduced) / Head + Epsilon);
    normalized[i] = bf16(x * inv * fp32(weight[i]));
    __syncthreads();
    const int lane = i & (Head / 2 - 1);
    const float sign = i < Head / 2 ? -1.0f : 1.0f;
    const float rotated = __fmul_rn(sign * fp32(normalized[i ^ (Head / 2)]), fp32(rope[lane + Head / 2]));
    return bf16(__fadd_rn(__fmul_rn(fp32(normalized[i]), fp32(rope[lane])), rotated));
}

template <bool Context>
__global__ void prepare_heads(
    const BF* __restrict__ values, const BF* __restrict__ q_weight,
    const BF* __restrict__ k_weight, const BF* __restrict__ rope, const int* position,
    int first, int layer, BF* __restrict__ query, uint8_t* __restrict__ cache) {
    const int row = blockIdx.y;
    const int head = blockIdx.x;
    const bool is_query = !Context && head < QueryHeads;
    const int kv_head = Context ? head : head - QueryHeads;
    const int pos = (Context ? first : *position) + row;
    const BF* qkv = Context ? values + (row * Layers + layer) * 2 * KvWidth
                            : values + row * QkvWidth;
    const int offset = is_query ? head * Head : (Context ? 0 : QueryWidth) + kv_head * Head;
    __shared__ float reduced[Threads / 32];
    __shared__ BF normalized[Head];
    const BF x = norm_rope(qkv + offset, is_query ? q_weight : k_weight,
                           rope + pos * Head, reduced, normalized);
    const int i = threadIdx.x;
    if (is_query) {
        query[(row * QueryHeads + head) * Head + i] = x;
    } else {
        auto* slot = kv_slot(cache, kv_head, pos);
        slot[i] = __nv_fp8_e4m3(x).__x;
        slot[i + Head] = __nv_fp8_e4m3(qkv[offset + KvWidth + i]).__x;
    }
}

__global__ void select_candidates(
    const BF* __restrict__ projected, const BF* __restrict__ predecessor,
    const BF* __restrict__ successor, const float* __restrict__ unary,
    const int* __restrict__ ids, const uint32_t* query_ids, uint32_t* __restrict__ tokens) {
    const int lane = threadIdx.x & 31;
    const int candidate = threadIdx.x / 32;
    const int request = blockIdx.x;
    const int first = request * (Queries - 1);
    __shared__ float scores[Candidates];
    __shared__ int previous;
    if (threadIdx.x == 0) previous = query_ids[request * Queries];
    __syncthreads();
    for (int step = 0; step < Queries - 1; ++step) {
        const int entry = (first + step) * Candidates + candidate;
        const auto* lhs = predecessor + previous * Rank;
        const auto* rhs = successor + ids[entry] * Rank;
        const auto* h = projected + (first + step) * Rank;
        float dot = 0.0f;
#pragma unroll
        for (int i = lane; i < Rank; i += 32) {
            const float x = fp32(__hmul(lhs[i], h[i]));
            dot = fmaf(x, fp32(rhs[i]), dot);
        }
        dot = warp_sum(dot);
        if (lane == 0) scores[candidate] = unary[entry] + fp32(bf16(dot));
        __syncthreads();
        if (threadIdx.x == 0) {
            int best = 0;
            for (int i = 1; i < Candidates; ++i) {
                if (scores[i] > scores[best]) best = i;
            }
            previous = ids[(first + step) * Candidates + best];
            tokens[first + step] = previous;
        }
        __syncthreads();
    }
}

__global__ void fork_candidate_edges(
    const BF* __restrict__ projected, const BF* __restrict__ predecessor,
    const BF* __restrict__ successor, const float* __restrict__ unary,
    const int* __restrict__ ids, const uint32_t* query_ids, float* __restrict__ edges) {
    const int lane = threadIdx.x & 31;
    const int candidate = threadIdx.x / 32;
    const int step = blockIdx.x;
    const int incoming = blockIdx.y;
    const int request = blockIdx.z;
    const int row = request * (Queries - 1) + step;
    const int previous = step == 0 ? query_ids[request * Queries]
                                   : ids[(row - 1) * Candidates + incoming];
    const int entry = row * Candidates + candidate;
    const auto* lhs = predecessor + previous * Rank;
    const auto* rhs = successor + ids[entry] * Rank;
    const auto* h = projected + row * Rank;
    float dot = 0.0f;
#pragma unroll
    for (int i = lane; i < Rank; i += 32) {
        dot = fmaf(fp32(__hmul(lhs[i], h[i])), fp32(rhs[i]), dot);
    }
    dot = warp_sum(dot);
    if (lane == 0) edges[(row * Candidates + incoming) * Candidates + candidate] =
        unary[entry] + fp32(bf16(dot));
}

struct RankedFork {
    int first;
    int second;
    float first_probability;
    float second_probability;
};

__device__ __forceinline__ RankedFork rank_fork(const float* logits) {
    int first = 0;
    for (int i = 1; i < Candidates; ++i) {
        if (logits[i] > logits[first]) first = i;
    }
    int second = first == 0 ? 1 : 0;
    for (int i = 0; i < Candidates; ++i) {
        if (i != first && logits[i] > logits[second]) second = i;
    }
    constexpr float inverse_temperature = 1.0f / 1.5f;
    float total = 0.0f;
    for (int i = 0; i < Candidates; ++i) {
        total += __expf((logits[i] - logits[first]) * inverse_temperature);
    }
    const float inv = 1.0f / total;
    return {first, second, inv, __expf((logits[second] - logits[first]) * inverse_temperature) * inv};
}

__global__ void plan_fork(
    const float* __restrict__ edges, const int* __restrict__ ids,
    const uint32_t* __restrict__ anchors, const uint32_t* __restrict__ greedy,
    const int* __restrict__ positions, int primary_rows, uint32_t* __restrict__ tokens,
    int* __restrict__ lengths, int* __restrict__ ancestor_rows) {
    const int request = blockIdx.x;
    const int base = request * (Queries - 1);
    const int target = request * Queries;
    tokens[target] = anchors[request * Queries];
    for (int i = 1; i < primary_rows; ++i) tokens[target + i] = greedy[base + i - 1];

    int source = 0;
    float survival = 1.0f;
    float best = -1.0f;
    // Estimate the verified tokens gained from a second choice and its tail,
    // discounted by the probability that the shared prefix survives.
    for (int step = 0; step < primary_rows - 1; ++step) {
        const int row = base + step;
        const auto prefix = rank_fork(edges + (row * Candidates + source) * Candidates);
        const auto tail = rank_fork(edges + ((row + 1) * Candidates + prefix.second) * Candidates);
        const float value = survival * prefix.second_probability * (1.0f + tail.first_probability);
        if (step == 0 || value > best) {
            best = value;
            ancestor_rows[request] = step + 1;
            tokens[target + primary_rows] = ids[row * Candidates + prefix.second];
            tokens[target + primary_rows + 1] = ids[(row + 1) * Candidates + tail.first];
        }
        survival *= prefix.first_probability;
        source = prefix.first;
    }
    const int first = positions[request] + ancestor_rows[request] + 1;
    lengths[target + primary_rows] = first;
    lengths[target + primary_rows + 1] = first + 1;
}

struct Edge {
    float score;
    int parent, rank;
};

__device__ bool better(Edge a, Edge b) {
    return a.score > b.score
        || (a.score == b.score && (a.parent < b.parent
        || (a.parent == b.parent && a.rank < b.rank)));
}

constexpr int Width = 32;
constexpr int Nodes = 21;
constexpr int Levels = Queries - 1;
constexpr int RouteWidth = 16;
constexpr int ShortAttentionTokens = 12288;

__global__ void plan_tree(
    const float* input, const int* candidates, const uint32_t* anchor, const int* position,
    uint32_t* tokens, int* lengths, int* parents, int* routes) {
    const int lane = threadIdx.x;
    const int prefix = *position;
    const float inverse_temperature = prefix <= ShortAttentionTokens ? 1.f / 1.25f : 1.f / 2.25f;
    __shared__ int lineage[Nodes];
    __shared__ unsigned children[Nodes], selected_tokens[Nodes];
    __shared__ int to_depth_first[Nodes], from_depth_first[Nodes];
    __shared__ float probability[Levels][Candidates][Candidates + 1];
    __shared__ float mass[Nodes];
    __shared__ int chosen[Nodes], depths[Nodes], ranks[Nodes];

    if (lane < Candidates) {
        for (int step = 0; step < Levels; ++step) {
            const float* scores = input + (step * Candidates + lane) * Candidates;
            float largest = scores[0];
#pragma unroll
            for (int rank = 1; rank < Candidates; ++rank) largest = fmaxf(largest, scores[rank]);
            float total = 0.f;
#pragma unroll
            for (int rank = 0; rank < Candidates; ++rank) {
                const float weight = __expf((scores[rank] - largest) * inverse_temperature);
                probability[step][lane][rank] = weight;
                total += weight;
            }
            const float inverse = 1.f / total;
#pragma unroll
            for (int rank = 0; rank < Candidates; ++rank) probability[step][lane][rank] *= inverse;
        }
    }
    if (lane == 0) {
        selected_tokens[0] = *anchor;
        children[0] = 0;
        lineage[0] = -1;
        mass[0] = 1.f;
        depths[0] = ranks[0] = chosen[0] = 0;
    }
    __syncwarp();
    for (int node = 1; node < Nodes; ++node) {
        Edge best{-1.f, Width, Candidates};
        if (lane < node && depths[lane] < Levels) {
            const auto* row = probability[depths[lane]][ranks[lane]];
            const int used = chosen[lane];
#pragma unroll
            for (int rank = 0; rank < Candidates; ++rank) {
                if (used & (1 << rank)) continue;
                const Edge candidate{mass[lane] * row[rank], lane, rank};
                if (better(candidate, best)) best = candidate;
            }
        }
        for (int step = Width / 2; step; step /= 2) {
            const Edge peer{
                __shfl_down_sync(0xffffffffu, best.score, step),
                __shfl_down_sync(0xffffffffu, best.parent, step),
                __shfl_down_sync(0xffffffffu, best.rank, step),
            };
            if (better(peer, best)) best = peer;
        }
        if (lane == 0) {
            const int step = depths[best.parent];
            selected_tokens[node] = candidates[step * Candidates + best.rank];
            lineage[node] = best.parent;
            children[best.parent] |= 1u << node;
            children[node] = 0;
            chosen[best.parent] |= 1 << best.rank;
            chosen[node] = 0;
            depths[node] = step + 1;
            ranks[node] = best.rank;
            mass[node] = best.score;
        }
        __syncwarp();
    }
    if (lane == 0) {
        unsigned visited = 0;
        int node = 0;
        for (int written = 0; written < Nodes; ++written) {
            to_depth_first[node] = written;
            from_depth_first[written] = node;
            visited |= 1u << node;
            if (written + 1 == Nodes) break;
            while ((children[node] & ~visited) == 0) node = lineage[node];
            node = __ffs(children[node] & ~visited) - 1;
        }
    }
    __syncwarp();
    if (lane < Nodes) {
        const int node = from_depth_first[lane];
        int parent = lineage[node];
        parents[lane] = parent < 0 ? -1 : to_depth_first[parent];
        tokens[lane] = selected_tokens[node];
        const int depth = depths[node];
        lengths[lane] = prefix + depth + 1;
        int* route = routes + lane * RouteWidth;
        route[0] = depth;
        for (int edge = depth; edge > 0; --edge) {
            route[edge] = to_depth_first[parent];
            parent = lineage[parent];
        }
    }
}

}  // namespace

extern "C" int qwen38_dflash2_fork(
    const BF* projected, const BF* predecessor, const BF* successor, const float* unary,
    const int* ids, const uint32_t* anchors, const uint32_t* greedy, const int* positions,
    int requests, int primary_rows, float* edges, uint32_t* tokens, int* lengths,
    int* ancestor_rows, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    if (primary_rows + 2 != Queries || requests <= 0) return cudaErrorInvalidValue;
    fork_candidate_edges<<<dim3(Queries - 1, Candidates, requests), Candidates * 32, 0, s>>>(
        projected, predecessor, successor, unary, ids, anchors, edges);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    plan_fork<<<requests, 1, 0, s>>>(edges, ids, anchors, greedy, positions, primary_rows,
        tokens, lengths, ancestor_rows);
    return cudaGetLastError();
}

extern "C" int qwen38_dflash2_packed_context_in(const BF* weight, const BF* input,
    BF* output, int rows, void* stream) {
    if (rows < 1 || rows > 32) return cudaErrorInvalidValue;
    packed_context_in<false, 4><<<Hidden / 64, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        weight, input, output, rows);
    return cudaGetLastError();
}

extern "C" int qwen38_dflash2_tile_context_in(const BF* weight, BF* packed, void* stream) {
    constexpr int Copies = Hidden * Layers * Hidden * sizeof(BF) / sizeof(uint4);
    tile_context_in_weights<<<(Copies + 127) / 128, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint4*>(weight), reinterpret_cast<uint4*>(packed));
    return cudaGetLastError();
}

extern "C" int qwen38_dflash2_tiled_context_in(const BF* weight, const BF* input,
    BF* output, int rows, void* stream) {
    if (rows < 1 || rows > 32) return cudaErrorInvalidValue;
    packed_context_in<true, 1><<<Hidden / 16, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        weight, input, output, rows);
    return cudaGetLastError();
}

extern "C" int qwen38_dflash2_linear(void* handle, const BF* weight, const BF* input, BF* output,
    int rows, int n, int k, void* workspace, size_t workspace_bytes, void* stream) {
    auto blas = static_cast<cublasHandle_t>(handle);
    auto status = cublasSetStream(blas, static_cast<cudaStream_t>(stream));
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    status = cublasSetWorkspace(blas, workspace, workspace_bytes);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    const float one = 1.0f;
    const float zero = 0.0f;
    return cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k,
        &one, weight, CUDA_R_16BF, k, input, CUDA_R_16BF, k, &zero, output, CUDA_R_16BF, n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

extern "C" int qwen38_dflash2_norm(const BF* input, BF* residual, const BF* weight, BF* output,
    int rows, void* stream) {
    auto s = static_cast<cudaStream_t>(stream);
    if (residual) rms<true><<<rows, Threads, 0, s>>>(input, residual, weight, output);
    else rms<false><<<rows, Threads, 0, s>>>(input, nullptr, weight, output);
    return cudaGetLastError();
}

extern "C" int qwen38_dflash2_convolve(const BF* input, const BF* coefficients, const BF* kernel,
    BF* output, int side, int rows, void* stream) {
    grouped_convolution<<<dim3(Hidden / Threads, rows), Threads, 0, static_cast<cudaStream_t>(stream)>>>(
        input, coefficients, kernel, output, side);
    return cudaGetLastError();
}

extern "C" int qwen38_dflash2_swiglu(const BF* gate_up, BF* output, int rows, void* stream) {
    swiglu<<<dim3(Intermediate / Threads, rows), Threads, 0, static_cast<cudaStream_t>(stream)>>>(
        gate_up, output);
    return cudaGetLastError();
}

extern "C" int qwen38_dflash2_collect(const BF* hidden, const BF* residual, BF* features,
    int tap, int rows, void* stream) {
    collect_features<<<dim3(Hidden / (2 * Threads), rows), Threads, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat162*>(hidden), reinterpret_cast<const __nv_bfloat162*>(residual),
        reinterpret_cast<__nv_bfloat162*>(features), tap);
    return cudaGetLastError();
}

extern "C" int qwen38_dflash2_rope(const float* frequencies, BF* table, int positions, void* stream) {
    build_rope<<<(positions * (Head / 2) + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        frequencies, table, positions);
    return cudaGetLastError();
}

extern "C" int qwen38_dflash2_store_context(const BF* projection, const BF* k_norm, const BF* rope,
    uint8_t* cache, int rows, int start, int layer, void* stream) {
    prepare_heads<true><<<dim3(KvHeads, rows), Threads, 0, static_cast<cudaStream_t>(stream)>>>(
        projection, nullptr, k_norm, rope, nullptr, start, layer, nullptr, cache);
    return cudaGetLastError();
}

extern "C" int qwen38_dflash2_attention(const BF* qkv, const BF* q_norm, const BF* k_norm,
    const BF* rope, const int* position, uint8_t* cache, BF* query, BF* output, float* partials,
    void* stream) {
    auto s = static_cast<cudaStream_t>(stream);
    prepare_heads<false><<<dim3(QueryHeads + KvHeads, Queries), Threads, 0, s>>>(
        qkv, q_norm, k_norm, rope, position, 0, 0, query, cache);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    return qwen38_dflash2_attend(query, cache, position, output, partials, stream);
}

extern "C" int qwen38_dflash2_select(const BF* projected, const BF* predecessor, const BF* successor,
    const float* unary, const int* ids, const uint32_t* query_ids, uint32_t* tokens,
    int requests, void* stream) {
    select_candidates<<<requests, Candidates * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        projected, predecessor, successor, unary, ids, query_ids, tokens);
    return cudaGetLastError();
}

extern "C" int qwen38_dflash2_plan_tree(
    const BF* projected, const BF* predecessor, const BF* successor, const float* unary,
    const int* ids, const uint32_t* anchor, const int* position, float* edges,
    uint32_t* tokens, int* lengths, int* parents, int* routes, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    fork_candidate_edges<<<dim3(Levels, Candidates, 1), Candidates * 32, 0, s>>>(
        projected, predecessor, successor, unary, ids, anchor, edges);
    const auto valid = cudaGetLastError();
    if (valid != cudaSuccess) return valid;
    plan_tree<<<1, Width, 0, s>>>(edges, ids, anchor, position, tokens, lengths, parents, routes);
    return cudaGetLastError();
}
