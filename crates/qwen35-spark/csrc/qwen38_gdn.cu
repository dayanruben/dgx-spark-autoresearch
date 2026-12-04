#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "qwen38_prefill_gemm.cuh"

extern "C" __device__ float __nv_logf(float);
extern "C" __device__ float __nv_expf(float);

namespace {

constexpr int KeyHeads = 16;
constexpr int ValueHeads = 48;
constexpr int HeadWidth = 128;
constexpr int KeyWidth = KeyHeads * HeadWidth;
constexpr int ValueWidth = ValueHeads * HeadWidth;
constexpr int ConvWidth = 2 * KeyWidth + ValueWidth;
constexpr int QkvzWidth = ConvWidth + ValueWidth;
constexpr int History = 3;
constexpr int Threads = 256;
constexpr int MaxRows = 16;
constexpr float QueryScale = 0.08838834764831844f;
constexpr float Epsilon = 1e-6f;

// The committed recurrence reuses these FP32 operands in their original order.
struct alignas(16) RecurrentUpdate {
    float key[HeadWidth];
    float delta[HeadWidth];
    float decay;
};
static_assert(sizeof(RecurrentUpdate) == (2 * HeadWidth + 4) * sizeof(float));

template <int Group>
__device__ __forceinline__ float reduce_sum(float x) {
#pragma unroll
    for (int offset = Group / 2; offset > 0; offset /= 2) {
        x += __shfl_xor_sync(0xffffffffu, x, offset);
    }
    return x;
}

__device__ __forceinline__ float sigmoid(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ __nv_bfloat16 convolve_channel(
    const __nv_bfloat16* taps, __nv_bfloat16 t0, __nv_bfloat16 t1,
    __nv_bfloat16 t2, __nv_bfloat16 x) {
    // Convolution rounds each product to BF16 before the FP32 sum.
    float value = __bfloat162float(__hmul(taps[0], t0));
    value += __bfloat162float(__hmul(taps[1], t1));
    value += __bfloat162float(__hmul(taps[2], t2));
    value += __bfloat162float(__hmul(taps[3], x));
    return __float2bfloat16_rn(__fdividef(value, 1.0f + __expf(-value)));
}

template <bool Indexed>
__global__ void convolve(
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ weights,
    __nv_bfloat16* __restrict__ histories,
    __nv_bfloat16* __restrict__ convolved,
    const int32_t* __restrict__ slots) {
    static_assert(ConvWidth % Threads == 0);
    const int row = blockIdx.y;
    const int slot = Indexed ? slots[row] : row;
    const int channel = blockIdx.x * Threads + threadIdx.x;
    const auto* taps = weights + channel * (History + 1);
    auto* history = histories + slot * History * ConvWidth + channel;
    const auto x = qkvz[row * QkvzWidth + channel];
    const auto t0 = history[0];
    const auto t1 = history[ConvWidth];
    const auto t2 = history[2 * ConvWidth];
    convolved[row * ConvWidth + channel] = convolve_channel(taps, t0, t1, t2, x);
    history[0] = t1;
    history[ConvWidth] = t2;
    history[2 * ConvWidth] = x;
}

template<bool Forked>
__global__ void convolve_verification(
    const __nv_bfloat16* __restrict__ qkvz, const __nv_bfloat16* __restrict__ weights,
    const __nv_bfloat16* __restrict__ initial, __nv_bfloat16* __restrict__ snapshots,
    __nv_bfloat16* __restrict__ convolved, int primary_rows, const int* ancestor_rows) {
    const int row = blockIdx.y;
    const int channel = blockIdx.x * Threads + threadIdx.x;
    const bool alternate = Forked && row >= primary_rows;
    const int shared = alternate ? *ancestor_rows : 0;
    const int position = alternate ? shared + (row - primary_rows) : row;
    __nv_bfloat16 history[History + 1];
#pragma unroll
    for (int tap = 0; tap <= History; ++tap) {
        const int token = position + tap - History;
        const int source = alternate && token >= shared ? primary_rows + token - shared : token;
        history[tap] = token < 0 ? initial[(token + History) * ConvWidth + channel]
                                 : qkvz[source * QkvzWidth + channel];
    }
    convolved[row * ConvWidth + channel] = convolve_channel(
        weights + channel * (History + 1), history[0], history[1], history[2], history[3]);
#pragma unroll
    for (int tap = 0; tap < History; ++tap) {
        snapshots[(row * History + tap) * ConvWidth + channel] = history[tap + 1];
    }
}

__global__ void tree_convolve(const __nv_bfloat16* qkvz, const __nv_bfloat16* weights, const __nv_bfloat16* initial,
                              const int* lineage, __nv_bfloat16* snapshots, __nv_bfloat16* convolved) {
    const int row = blockIdx.y;
    const int channel = blockIdx.x * Threads + threadIdx.x;
    const int* route = lineage + row * MaxRows;
    const int depth = route[0];
    __nv_bfloat16 taps[History + 1];
#pragma unroll
    for (int i = 0; i < History; ++i) {
        const int token = depth + i - History;
        taps[i] = token < 0 ? initial[(token + History) * ConvWidth + channel]
                            : qkvz[route[token + 1] * QkvzWidth + channel];
    }
    taps[History] = qkvz[row * QkvzWidth + channel];
    convolved[row * ConvWidth + channel] = convolve_channel(
        weights + channel * (History + 1), taps[0], taps[1], taps[2], taps[3]);
#pragma unroll
    for (int i = 0; i < History; ++i) {
        snapshots[(row * History + i) * ConvWidth + channel] = taps[i + 1];
    }
}

__device__ __forceinline__ float4 load_state(const float4* ptr) {
    float4 h;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(h.x), "=f"(h.y), "=f"(h.z), "=f"(h.w)
                 : "l"(ptr) : "memory");
    return h;
}

template <bool StreamState>
__device__ __forceinline__ void store_state(float4* ptr, float4 h) {
    if constexpr (StreamState) {
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(ptr), "f"(h.x), "f"(h.y), "f"(h.z), "f"(h.w) : "memory");
    } else {
        *ptr = h;
    }
}

__device__ __forceinline__ void decay_state(float4& h, float decay) {
    h.x *= decay;
    h.y *= decay;
    h.z *= decay;
    h.w *= decay;
}

__device__ __forceinline__ void apply_delta(float4& h, float4 k, float delta) {
    h.x = fmaf(k.x, delta, h.x);
    h.y = fmaf(k.y, delta, h.y);
    h.z = fmaf(k.z, delta, h.z);
    h.w = fmaf(k.w, delta, h.w);
}

template <bool Record = false>
__device__ __forceinline__ float advance_state(
    float4& h, float4 k, float4 q, float value, float decay, float beta, float& y) {
    decay_state(h, decay);
    float dot = h.x * k.x;
    dot = fmaf(h.y, k.y, dot);
    dot = fmaf(h.z, k.z, dot);
    dot = fmaf(h.w, k.w, dot);
    float delta = (value - reduce_sum<32>(dot)) * beta;
    if constexpr (Record) {
        // The butterfly reduces each finite row to the same value in all lanes.
        // Use the recorded value explicitly for both verification and commit.
        delta = __shfl_sync(0xffffffffu, delta, 0);
    }
    apply_delta(h, k, delta);
    float acc = h.x * q.x;
    acc = fmaf(h.y, q.y, acc);
    acc = fmaf(h.z, q.z, acc);
    acc = fmaf(h.w, q.w, acc);
    y = reduce_sum<32>(acc);
    return delta;
}

template <bool StreamState, bool Indexed, bool Chronological = false,
          bool Forked = false, int BlockThreads = Threads, bool Tree = false>
__global__ void __launch_bounds__(BlockThreads) recurrent_update(
    const __nv_bfloat16* __restrict__ convolved,
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ ba,
    const float* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_weight,
    float* __restrict__ states,
    __nv_bfloat16* __restrict__ output,
    const int32_t* __restrict__ slots,
    const float* __restrict__ previous,
    RecurrentUpdate* __restrict__ updates,
    int rows, int primary_rows, const int* ancestor_rows) {
    constexpr int WarpWidth = 32;
    constexpr int ValuesPerBlock = BlockThreads / WarpWidth;
    constexpr int NormElements = HeadWidth / WarpWidth;
    constexpr int Tiles = HeadWidth / ValuesPerBlock;
    const int batch_row = blockIdx.y;
    const int slot = Indexed ? slots[batch_row] : batch_row;
    const int head = blockIdx.x;
    const int key_head = head / (ValueHeads / KeyHeads);
    const int tid = threadIdx.x;
    const int lane = tid % WarpWidth;
    __shared__ __align__(16) float q_unit[HeadWidth], k_unit[HeadWidth];
    __shared__ float y[HeadWidth];
    __shared__ float decay, beta;

    float4 rolling[Chronological ? Tiles : 1];
    float4 at_fork[Forked ? Tiles : 1];
    float4 root_state[Tree ? Tiles : 1];
    const int shared_rows = Forked ? *ancestor_rows : 0;
    if constexpr (Chronological) {
        // One CTA keeps this head's FP32 recurrence across the suffix.
        const auto* initial = previous + head * HeadWidth * HeadWidth;
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const int col = tid / WarpWidth + tile * ValuesPerBlock;
            rolling[tile] = load_state(reinterpret_cast<const float4*>(initial + col * HeadWidth) + lane);
        }
    }

    for (int step = 0; step < (Chronological ? rows : 1); ++step) {
        if constexpr (Forked) {
            // Snapshot the exact FP32 state after the shared primary rows.
            if (step == shared_rows) {
#pragma unroll
                for (int tile = 0; tile < Tiles; ++tile) at_fork[tile] = rolling[tile];
            }
            if (step == primary_rows) {
#pragma unroll
                for (int tile = 0; tile < Tiles; ++tile) rolling[tile] = at_fork[tile];
            }
        }
        const int row = Chronological ? step : batch_row;
        if constexpr (Tree) {
            static_assert(Chronological && !Forked);
            const int* route = ancestor_rows + row * MaxRows;
            const int depth = route[0];
            if (row != 0 && route[depth] != row - 1) {
#pragma unroll
                for (int tile = 0; tile < Tiles; ++tile) rolling[tile] = root_state[tile];
                // Recreate the exact parent state from the root and verified updates.
                for (int edge = 2; edge <= depth; ++edge) {
                    const auto& update = updates[route[edge] * ValueHeads + head];
                    const float4 key = reinterpret_cast<const float4*>(update.key)[lane];
#pragma unroll
                    for (int tile = 0; tile < Tiles; ++tile) {
                        const int col = tid / WarpWidth + tile * ValuesPerBlock;
                        decay_state(rolling[tile], update.decay);
                        apply_delta(rolling[tile], key, update.delta[col]);
                    }
                }
            }
        }
        const auto* q = convolved + row * ConvWidth + key_head * HeadWidth;
        const auto* k = q + KeyWidth;
        const auto* v = convolved + row * ConvWidth + 2 * KeyWidth + head * HeadWidth;
        const auto* z = qkvz + row * QkvzWidth + ConvWidth + head * HeadWidth;
        auto* update = Chronological ? updates + (row * ValueHeads + head) : nullptr;
        auto* result = output + row * ValueWidth + head * HeadWidth;

        if (tid < WarpWidth) {
            float q_values[NormElements];
            float k_values[NormElements];
            float q_square = 0.0f;
            float k_square = 0.0f;
#pragma unroll
            for (int i = 0; i < NormElements; ++i) {
                const int j = tid + i * WarpWidth;
                q_values[i] = __bfloat162float(q[j]);
                k_values[i] = __bfloat162float(k[j]);
                q_square += q_values[i] * q_values[i];
                k_square += k_values[i] * k_values[i];
            }
            const float q_scale = rsqrtf(reduce_sum<WarpWidth>(q_square) + Epsilon) * QueryScale;
            const float k_scale = rsqrtf(reduce_sum<WarpWidth>(k_square) + Epsilon);
#pragma unroll
            for (int i = 0; i < NormElements; ++i) {
                const int j = tid + i * WarpWidth;
                q_unit[j] = q_values[i] * q_scale;
                k_unit[j] = k_values[i] * k_scale;
                if constexpr (Chronological) update->key[j] = k_unit[j];
            }
            if (tid == 0) {
                const float b = __bfloat162float(ba[row * 2 * ValueHeads + head]);
                const float a = __bfloat162float(ba[row * 2 * ValueHeads + ValueHeads + head]);
                const float step_input = a + __bfloat162float(dt_bias[head]);
                const float softplus = step_input > 20.0f ? step_input : log1pf(__expf(step_input));
                decay = __expf(-__expf(a_log[head]) * softplus);
                beta = sigmoid(b);
                if constexpr (Chronological) update->decay = decay;
            }
        }
        __syncthreads();

        // One warp updates a full value row in the reference reduction order.
        // Aligned 16-byte transactions keep the FP32 state contiguous across lanes.
        const auto* qv = reinterpret_cast<const float4*>(q_unit);
        const auto* kv = reinterpret_cast<const float4*>(k_unit);
        const float4 q_values = qv[lane];
        const float4 k_values = kv[lane];
        const float d = decay;
        const float b = beta;
        if constexpr (Chronological) {
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
                const int col = tid / WarpWidth + tile * ValuesPerBlock;
                float sum;
                const float delta = advance_state<true>(
                    rolling[tile], k_values, q_values, __bfloat162float(v[col]), d, b, sum);
                if constexpr (Tree) {
                    if (row == 0) root_state[tile] = rolling[tile];
                }
                if (lane == 0) {
                    update->delta[col] = delta;
                    y[col] = __bfloat162float(__float2bfloat16_rn(sum));
                }
            }
        } else {
            auto* state = states + (slot * ValueHeads + head) * HeadWidth * HeadWidth;
#pragma unroll 4
            for (int tile = 0; tile < Tiles; ++tile) {
                const int col = tid / WarpWidth + tile * ValuesPerBlock;
                auto* ptr = reinterpret_cast<float4*>(state + col * HeadWidth) + lane;
                auto h = load_state(ptr);
                float sum;
                advance_state(h, k_values, q_values, __bfloat162float(v[col]), d, b, sum);
                store_state<StreamState>(ptr, h);
                if (lane == 0) y[col] = __bfloat162float(__float2bfloat16_rn(sum));
            }
        }
        __syncthreads();

        // The recurrent result is rounded to BF16 before gated RMS normalization.
        if (tid < WarpWidth) {
            float square = 0.0f;
#pragma unroll
            for (int i = 0; i < NormElements; ++i) {
                const float value = y[tid + i * WarpWidth];
                square += value * value;
            }
            const float inv_rms = rsqrtf(reduce_sum<WarpWidth>(square) / HeadWidth + Epsilon);
#pragma unroll
            for (int i = 0; i < NormElements; ++i) {
                const int j = tid + i * WarpWidth;
                const float gate_input = __bfloat162float(z[j]);
                const float gate = gate_input * sigmoid(gate_input);
                result[j] = __float2bfloat16_rn(
                    y[j] * inv_rms * __bfloat162float(norm_weight[j]) * gate);
            }
        }
    }
}

constexpr int CommitValues = 32;
constexpr int CommitBlocksPerHead = HeadWidth / CommitValues;
constexpr int CommitStateBlocks = ValueHeads * CommitBlocksPerHead;
constexpr int CommitHistoryWords = History * ConvWidth / (sizeof(uint4) / sizeof(__nv_bfloat16));
constexpr int CommitBlocks = CommitStateBlocks + CommitHistoryWords / Threads;
constexpr int CommitLayers = 48;
static_assert(CommitHistoryWords % Threads == 0);

template <bool Tree = false>
__device__ __forceinline__ void commit_recurrence(
    const RecurrentUpdate* __restrict__ updates, const uint4* __restrict__ history_snapshot,
    float* __restrict__ state, uint4* __restrict__ history, int accepted, int shared, int gap,
    const int* path = nullptr) {
    if (blockIdx.x >= CommitStateBlocks) {
        const int word = (blockIdx.x - CommitStateBlocks) * Threads + threadIdx.x;
        history[word] = history_snapshot[word];
        return;
    }
    constexpr int WarpWidth = 32;
    constexpr int ValuesPerBlock = Threads / WarpWidth;
    constexpr int Tiles = CommitValues / ValuesPerBlock;
    const int head = blockIdx.x / CommitBlocksPerHead;
    const int first_value = (blockIdx.x % CommitBlocksPerHead) * CommitValues + threadIdx.x / WarpWidth;
    const int lane = threadIdx.x % WarpWidth;
    auto* dst = reinterpret_cast<float4*>(state + (head * HeadWidth + first_value) * HeadWidth) + lane;
    constexpr int TileStride = ValuesPerBlock * HeadWidth / 4;
    float4 rolling[Tiles];
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) rolling[tile] = load_state(dst + tile * TileStride);
    for (int step = 0; step < accepted; ++step) {
        const int row = Tree ? path[step] : step + (step >= shared ? gap : 0);
        const auto& update = updates[row * ValueHeads + head];
        const float4 key = reinterpret_cast<const float4*>(update.key)[lane];
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            decay_state(rolling[tile], update.decay);
            apply_delta(rolling[tile], key, update.delta[first_value + tile * ValuesPerBlock]);
        }
    }
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) store_state<true>(dst + tile * TileStride, rolling[tile]);
}

__global__ void __launch_bounds__(Threads) commit_verified_recurrence(
    const RecurrentUpdate* __restrict__ updates, const uint4* __restrict__ history_snapshot,
    float* __restrict__ state, uint4* __restrict__ history, int accepted, int shared, int gap) {
    commit_recurrence(updates, history_snapshot, state, history, accepted, shared, gap);
}

struct GdnCommitLayer {
    const float* updates;
    const __nv_bfloat16* snapshots;
    float* state;
    __nv_bfloat16* history;
};

struct GdnCommitPath {
    int32_t slot, first, last, accepted, shared, gap;
};

struct CommitPlan {
    GdnCommitLayer layers[CommitLayers];
    GdnCommitPath paths[MaxRows];
};
static_assert(sizeof(CommitPlan) <= 4096);

// Each block updates one part of a single request's state in one layer.
__global__ void __launch_bounds__(Threads) commit_verified_batch(const __grid_constant__ CommitPlan plan) {
    const auto& layer = plan.layers[blockIdx.z];
    const auto& path = plan.paths[blockIdx.y];
    commit_recurrence(
        reinterpret_cast<const RecurrentUpdate*>(layer.updates) + path.first * ValueHeads,
        reinterpret_cast<const uint4*>(layer.snapshots) + path.last * CommitHistoryWords,
        layer.state + path.slot * ValueHeads * HeadWidth * HeadWidth,
        reinterpret_cast<uint4*>(layer.history) + path.slot * CommitHistoryWords,
        path.accepted, path.shared, path.gap);
}

// Match the Triton exponent and division in prompt convolution and gating.
__device__ __forceinline__ float prefill_exp(float x) {
    float result;
    const float scaled = x * 1.4426950408889634f;
    asm("ex2.approx.f32 %0,%1;" : "=f"(result) : "f"(scaled));
    return result;
}

__device__ __forceinline__ float prefill_div(float numerator, float denominator) {
    float result;
    asm("div.full.f32 %0,%1,%2;" : "=f"(result) : "f"(numerator), "f"(denominator));
    return result;
}

__device__ __forceinline__ float prefill_decay(float log_decay) {
    constexpr float LogMinNormal = -87.33654f;
    if (log_decay >= LogMinNormal) return __nv_expf(log_decay);
    // Preserve subnormal gates despite the translation unit's FTZ setting.
    const double wide = exp(static_cast<double>(log_decay));
    float decay;
    asm("cvt.rn.f32.f64 %0,%1;" : "=f"(decay) : "d"(wide));
    return decay;
}

constexpr int PrepareThreads = 128;
constexpr int PrepareGroup = 16;
constexpr int PrepareElements = HeadWidth / PrepareGroup;

__device__ __forceinline__ float prefill_square_sum(const float (&values)[PrepareElements]) {
    // The prompt reductions use eight adjacent elements per lane.
    float square = values[1] * values[1];
    square = fmaf(values[0], values[0], square);
#pragma unroll
    for (int i = 2; i < PrepareElements; ++i) {
        square = fmaf(values[i], values[i], square);
    }
    const unsigned mask = __activemask();
#pragma unroll
    for (int step = PrepareGroup / 2; step > 0; step /= 2) {
        square += __shfl_xor_sync(mask, square, step, PrepareGroup);
    }
    return square;
}

template<int RowsPerGroup>
__global__ void prepare_gdn_prefill(
    const __nv_bfloat16* __restrict__ qkvz, const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ weights, const float* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias, const __nv_bfloat16* __restrict__ history,
    __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v, float* __restrict__ alpha, float* __restrict__ beta,
    int rows) {
    const int feature_head = blockIdx.y;
    const int lane = threadIdx.x % PrepareGroup;
    const int group = threadIdx.x / PrepareGroup;
    const int first = (blockIdx.x * (PrepareThreads / PrepareGroup) + group) * RowsPerGroup;
    if (first >= rows) return;

    const bool normalize = feature_head < 2 * KeyHeads;
    const int output_head = normalize ? feature_head % KeyHeads : feature_head - 2 * KeyHeads;
    const int output_width = normalize ? KeyWidth : ValueWidth;
    auto* destination = feature_head < KeyHeads ? q : (normalize ? k : v);
    __nv_bfloat16 taps[History + 1][PrepareElements], input[History][PrepareElements];
#pragma unroll
    for (int i = 0; i < PrepareElements; ++i) {
        const int channel = feature_head * HeadWidth + lane * PrepareElements + i;
#pragma unroll
        for (int tap = 0; tap <= History; ++tap) {
            taps[tap][i] = weights[channel * (History + 1) + tap];
            if (tap < History) {
                const int token = first + tap - History;
                input[tap][i] = token >= 0 ? qkvz[token * QkvzWidth + channel]
                                           : history[(token + History) * ConvWidth + channel];
            }
        }
    }
#pragma unroll
    for (int offset = 0; offset < RowsPerGroup; ++offset) {
        const int row = first + offset;
        if (row >= rows) break;
        float values[PrepareElements];
#pragma unroll
        for (int i = 0; i < PrepareElements; ++i) {
            const int channel = feature_head * HeadWidth + lane * PrepareElements + i;
            const auto x = qkvz[row * QkvzWidth + channel];
            float sum = __bfloat162float(__hmul(input[0][i], taps[0][i]));
#pragma unroll
            for (int tap = 1; tap < History; ++tap) {
                sum += __bfloat162float(__hmul(input[tap][i], taps[tap][i]));
                input[tap - 1][i] = input[tap][i];
            }
            sum += __bfloat162float(__hmul(x, taps[History][i]));
            input[History - 1][i] = x;
            values[i] = __bfloat162float(
                __float2bfloat16_rn(prefill_div(sum, 1.0f + prefill_exp(-sum))));
        }
        float inverse_norm = 1.0f;
        if (normalize) {
            inverse_norm = prefill_div(1.0f, sqrtf(prefill_square_sum(values) + Epsilon));
        } else if (lane == 0) {
            const int ba_offset = row * 2 * ValueHeads + output_head;
            const float a = __bfloat162float(ba[ba_offset + ValueHeads]);
            const float b = __bfloat162float(ba[ba_offset]);
            const float x = a + __bfloat162float(dt_bias[output_head]);
            const float softplus = x > 20.0f ? x
                : (x > 0.0f ? x + __nv_logf(1.0f + prefill_exp(-x))
                              : __nv_logf(1.0f + prefill_exp(x)));
            const int index = row * ValueHeads + output_head;
            alpha[index] = prefill_decay(-prefill_exp(a_log[output_head]) * softplus);
            beta[index] = prefill_div(1.0f, 1.0f + prefill_exp(-b));
        }
        auto* result = destination + row * output_width + output_head * HeadWidth
                                      + lane * PrepareElements;
#pragma unroll
        for (int i = 0; i < PrepareElements; ++i) {
            result[i] = __float2bfloat16_rn(values[i] * inverse_norm);
        }
    }
}

__global__ void finish_gdn_prefill(
    const __nv_bfloat16* __restrict__ qkvz, const __nv_bfloat16* __restrict__ weights,
    __nv_bfloat16* __restrict__ history, __nv_bfloat16* __restrict__ output,
    int rows, int norm_blocks) {
    constexpr int Groups = Threads / PrepareGroup;
    if (blockIdx.x >= norm_blocks) {
        const int channel = (blockIdx.x - norm_blocks) * Threads + threadIdx.x;
        if (channel < ConvWidth) {
#pragma unroll
            for (int i = 0; i < History; ++i) {
                const int token = rows - History + i;
                history[i * ConvWidth + channel] = token >= 0
                    ? qkvz[token * QkvzWidth + channel]
                    : history[(token + History) * ConvWidth + channel];
            }
        }
        return;
    }
    const int group = blockIdx.x * Groups + threadIdx.x / PrepareGroup;
    if (group >= rows * ValueHeads) return;
    const int row = group / ValueHeads;
    const int head = group % ValueHeads;
    const int start = (threadIdx.x % PrepareGroup) * PrepareElements;
    const auto* gate = qkvz + row * QkvzWidth + ConvWidth + head * HeadWidth;
    auto* y = output + group * HeadWidth;
    float raw[PrepareElements];
#pragma unroll
    for (int i = 0; i < PrepareElements; ++i) {
        raw[i] = __bfloat162float(y[start + i]);
    }
    const float inverse_norm = rsqrtf(prefill_div(prefill_square_sum(raw), HeadWidth) + Epsilon);
#pragma unroll
    for (int i = 0; i < PrepareElements; ++i) {
        const int dim = start + i;
        const float z = __bfloat162float(gate[dim]);
        const float silu = z * prefill_div(1.0f, 1.0f + prefill_exp(-z));
        y[dim] = __float2bfloat16_rn(raw[i] * inverse_norm * __bfloat162float(weights[dim]) * silu);
    }
}

}  // namespace

extern "C" int qwen38_gdn_prefill_prepare(
    const __nv_bfloat16* qkvz, const __nv_bfloat16* ba, const __nv_bfloat16* weights,
    const float* a_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* history,
    __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v, float* alpha, float* beta,
    int rows, void* stream) {
    if (rows <= 0 || rows > qwen38_prefill::MAX_ROWS) return cudaErrorInvalidValue;
    constexpr int Groups = PrepareThreads / PrepareGroup;
    auto s = static_cast<cudaStream_t>(stream);
    if (rows <= 128) {
        const dim3 grid((rows + Groups * 4 - 1) / (Groups * 4), 2 * KeyHeads + ValueHeads);
        prepare_gdn_prefill<4><<<grid, PrepareThreads, 0, s>>>(
            qkvz, ba, weights, a_log, dt_bias, history, q, k, v, alpha, beta, rows);
    } else {
        const dim3 grid((rows + Groups * 2 - 1) / (Groups * 2), 2 * KeyHeads + ValueHeads);
        prepare_gdn_prefill<2><<<grid, PrepareThreads, 0, s>>>(
            qkvz, ba, weights, a_log, dt_bias, history, q, k, v, alpha, beta, rows);
    }
    return cudaGetLastError();
}

extern "C" int qwen38_gdn_prefill_finish(
    const __nv_bfloat16* qkvz, const __nv_bfloat16* weights, __nv_bfloat16* history,
    __nv_bfloat16* output, int rows, void* stream) {
    if (rows <= 0 || rows > qwen38_prefill::MAX_ROWS) return cudaErrorInvalidValue;
    constexpr int Groups = Threads / PrepareGroup;
    const int norm_blocks = (rows * ValueHeads + Groups - 1) / Groups;
    const int history_blocks = (ConvWidth + Threads - 1) / Threads;
    finish_gdn_prefill<<<norm_blocks + history_blocks, Threads, 0, static_cast<cudaStream_t>(stream)>>>(
        qkvz, weights, history, output, rows, norm_blocks);
    return cudaGetLastError();
}

template <bool Indexed>
static int launch_decode(
    const __nv_bfloat16* qkvz, const __nv_bfloat16* ba, const __nv_bfloat16* conv_weights,
    const float* a_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* norm_weight,
    __nv_bfloat16* histories, float* states, __nv_bfloat16* convolved,
    __nv_bfloat16* output, const int32_t* slots, int rows, bool stream_state, void* stream) {
    if (rows < 1 || rows > MaxRows) return static_cast<int>(cudaErrorInvalidValue);
    auto s = static_cast<cudaStream_t>(stream);
    convolve<Indexed><<<dim3(ConvWidth / Threads, rows), Threads, 0, s>>>(
        qkvz, conv_weights, histories, convolved, slots);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    const dim3 grid(ValueHeads, rows);
    if (stream_state) {
        recurrent_update<true, Indexed><<<grid, Threads, 0, s>>>(
            convolved, qkvz, ba, a_log, dt_bias, norm_weight, states, output, slots, nullptr, nullptr,
            1, 1, nullptr);
    } else {
        recurrent_update<false, Indexed><<<grid, Threads, 0, s>>>(
            convolved, qkvz, ba, a_log, dt_bias, norm_weight, states, output, slots, nullptr, nullptr,
            1, 1, nullptr);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int qwen38_gdn_decode(
    const __nv_bfloat16* qkvz, const __nv_bfloat16* ba, const __nv_bfloat16* conv_weights,
    const float* a_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* norm_weight,
    __nv_bfloat16* histories, float* states, __nv_bfloat16* convolved,
    __nv_bfloat16* output, int rows, bool stream_state, void* stream) {
    return launch_decode<false>(qkvz, ba, conv_weights, a_log, dt_bias, norm_weight,
        histories, states, convolved, output, nullptr, rows, stream_state, stream);
}

extern "C" int qwen38_gdn_decode_indexed(
    const __nv_bfloat16* qkvz, const __nv_bfloat16* ba, const __nv_bfloat16* conv_weights,
    const float* a_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* norm_weight,
    __nv_bfloat16* histories, float* states, __nv_bfloat16* convolved,
    __nv_bfloat16* output, const int32_t* slots, int rows, bool stream_state, void* stream) {
    if (slots == nullptr) {
        return qwen38_gdn_decode(qkvz, ba, conv_weights, a_log, dt_bias, norm_weight,
            histories, states, convolved, output, rows, stream_state, stream);
    }
    return launch_decode<true>(qkvz, ba, conv_weights, a_log, dt_bias, norm_weight,
        histories, states, convolved, output, slots, rows, stream_state, stream);
}

extern "C" int qwen38_gdn_verify_fork(
    const __nv_bfloat16* qkvz, const __nv_bfloat16* ba, const __nv_bfloat16* conv_weights,
    const float* a_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* norm_weight,
    const __nv_bfloat16* initial_history, const float* initial_state,
    __nv_bfloat16* history_snapshots, float* updates,
    __nv_bfloat16* convolved, __nv_bfloat16* output, int primary_rows,
    int fork_rows, const int* ancestor_rows, const int* lineage, void* stream) {
    if (lineage) {
        if (primary_rows < 1 || primary_rows > 32 || fork_rows != 0) return cudaErrorInvalidValue;
        const auto s = static_cast<cudaStream_t>(stream);
        tree_convolve<<<dim3(ConvWidth / Threads, primary_rows), Threads, 0, s>>>(
            qkvz, conv_weights, initial_history, lineage, history_snapshots, convolved);
        if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
        recurrent_update<true, false, true, false, Threads, true><<<ValueHeads, Threads, 0, s>>>(
            convolved, qkvz, ba, a_log, dt_bias, norm_weight, nullptr, output,
            nullptr, initial_state, reinterpret_cast<RecurrentUpdate*>(updates), primary_rows,
            primary_rows, lineage);
        return cudaGetLastError();
    }
    if (primary_rows < 1 || primary_rows > MaxRows || fork_rows < 0 || fork_rows > MaxRows - primary_rows
        || (fork_rows != 0 && (!ancestor_rows || primary_rows < 2))) return cudaErrorInvalidValue;
    const int rows = primary_rows + fork_rows;
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 convolution(ConvWidth / Threads, rows);
    if (fork_rows) {
        convolve_verification<true><<<convolution, Threads, 0, s>>>(
            qkvz, conv_weights, initial_history, history_snapshots, convolved, primary_rows, ancestor_rows);
    } else {
        convolve_verification<false><<<convolution, Threads, 0, s>>>(
            qkvz, conv_weights, initial_history, history_snapshots, convolved, rows, nullptr);
    }
    if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
    auto* verified = reinterpret_cast<RecurrentUpdate*>(updates);
    if (fork_rows) {
        recurrent_update<true, false, true, true, 512><<<ValueHeads, 512, 0, s>>>(
            convolved, qkvz, ba, a_log, dt_bias, norm_weight, nullptr, output,
            nullptr, initial_state, verified, rows, primary_rows, ancestor_rows);
    } else {
        recurrent_update<true, false, true><<<ValueHeads, Threads, 0, s>>>(
            convolved, qkvz, ba, a_log, dt_bias, norm_weight, nullptr, output,
            nullptr, initial_state, verified, rows, rows, nullptr);
    }
    return cudaGetLastError();
}

extern "C" int qwen38_gdn_verify(
    const __nv_bfloat16* qkvz, const __nv_bfloat16* ba, const __nv_bfloat16* conv_weights,
    const float* a_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* norm_weight,
    const __nv_bfloat16* initial_history, const float* initial_state,
    __nv_bfloat16* history_snapshots, float* updates,
    __nv_bfloat16* convolved, __nv_bfloat16* output, int rows, void* stream) {
    return qwen38_gdn_verify_fork(qkvz, ba, conv_weights, a_log, dt_bias, norm_weight,
        initial_history, initial_state, history_snapshots, updates, convolved, output,
        rows, 0, nullptr, nullptr, stream);
}

extern "C" int qwen38_gdn_commit_path(
    const float* updates, const __nv_bfloat16* history_snapshot,
    float* state, __nv_bfloat16* history, int accepted, int shared, int gap, void* stream) {
    if (accepted < 1 || accepted > MaxRows || shared < 1 || shared > accepted || gap < 0) {
        return cudaErrorInvalidValue;
    }
    commit_verified_recurrence<<<CommitBlocks, Threads, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const RecurrentUpdate*>(updates),
        reinterpret_cast<const uint4*>(history_snapshot), state,
        reinterpret_cast<uint4*>(history), accepted, shared, gap);
    return cudaGetLastError();
}

extern "C" int qwen38_gdn_commit_batch(const GdnCommitLayer* layers, const GdnCommitPath* paths,
    int requests, void* stream) {
    if (requests < 1 || requests > MaxRows) return cudaErrorInvalidValue;
    CommitPlan plan{};
    for (int i = 0; i < CommitLayers; ++i) plan.layers[i] = layers[i];
    for (int i = 0; i < requests; ++i) plan.paths[i] = paths[i];
    const dim3 grid(CommitBlocks, requests, CommitLayers);
    commit_verified_batch<<<grid, Threads, 0, static_cast<cudaStream_t>(stream)>>>(plan);
    return cudaGetLastError();
}

extern "C" int qwen38_gdn_commit(
    const float* updates, const __nv_bfloat16* history_snapshot,
    float* state, __nv_bfloat16* history, int accepted, void* stream) {
    return qwen38_gdn_commit_path(updates, history_snapshot, state, history, accepted, accepted, 0, stream);
}

namespace {

struct TreeRecurrentCommit {
    GdnCommitLayer layers[CommitLayers];
    int rows[MaxRows];
    int accepted, slot;
};
static_assert(sizeof(TreeRecurrentCommit) <= 4096);

__global__ void __launch_bounds__(Threads) commit_recurrent_tree(
    const __grid_constant__ TreeRecurrentCommit plan) {
    const auto& layer = plan.layers[blockIdx.y];
    const int last = plan.rows[plan.accepted - 1];
    commit_recurrence<true>(
        reinterpret_cast<const RecurrentUpdate*>(layer.updates),
        reinterpret_cast<const uint4*>(layer.snapshots) + last * CommitHistoryWords,
        layer.state + plan.slot * ValueHeads * HeadWidth * HeadWidth,
        reinterpret_cast<uint4*>(layer.history) + plan.slot * CommitHistoryWords,
        plan.accepted, 0, 0, plan.rows);
}

}  // namespace

extern "C" int qwen38_tree_recurrent_commit(
    const GdnCommitLayer* layers, int slot, int accepted, const int* nodes, void* stream) {
    if (slot < 0 || slot >= MaxRows || accepted < 1 || accepted > MaxRows) return cudaErrorInvalidValue;
    TreeRecurrentCommit plan{};
    for (int i = 0; i < CommitLayers; ++i) plan.layers[i] = layers[i];
    for (int i = 0; i < accepted; ++i) plan.rows[i] = nodes[i];
    plan.accepted = accepted;
    plan.slot = slot;
    commit_recurrent_tree<<<dim3(CommitBlocks, CommitLayers), Threads, 0, static_cast<cudaStream_t>(stream)>>>(plan);
    return cudaGetLastError();
}
