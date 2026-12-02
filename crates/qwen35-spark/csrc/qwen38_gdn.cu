#include <cuda_bf16.h>
#include <cuda_runtime.h>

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

__global__ void convolve(
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ weights,
    __nv_bfloat16* __restrict__ histories,
    __nv_bfloat16* __restrict__ convolved) {
    static_assert(ConvWidth % Threads == 0);
    const int row = blockIdx.y;
    const int channel = blockIdx.x * Threads + threadIdx.x;
    const auto* taps = weights + channel * (History + 1);
    auto* history = histories + row * History * ConvWidth + channel;
    const auto x = qkvz[row * QkvzWidth + channel];
    const auto t0 = history[0];
    const auto t1 = history[ConvWidth];
    const auto t2 = history[2 * ConvWidth];
    // Convolution rounds the individual products to BF16 before the FP32 sum.
    float value = __bfloat162float(__hmul(taps[0], t0));
    value += __bfloat162float(__hmul(taps[1], t1));
    value += __bfloat162float(__hmul(taps[2], t2));
    value += __bfloat162float(__hmul(taps[3], x));
    convolved[row * ConvWidth + channel] =
        __float2bfloat16_rn(__fdividef(value, 1.0f + __expf(-value)));
    history[0] = t1;
    history[ConvWidth] = t2;
    history[2 * ConvWidth] = x;
}

template <bool StreamState>
__global__ void __launch_bounds__(Threads) recurrent_update(
    const __nv_bfloat16* __restrict__ convolved,
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ ba,
    const float* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_weight,
    float* __restrict__ states,
    __nv_bfloat16* __restrict__ output) {
    constexpr int WarpWidth = 32;
    constexpr int ValuesPerBlock = Threads / WarpWidth;
    constexpr int NormElements = HeadWidth / WarpWidth;
    const int row = blockIdx.y;
    const int head = blockIdx.x;
    const int key_head = head / (ValueHeads / KeyHeads);
    const int tid = threadIdx.x;
    const auto* q = convolved + row * ConvWidth + key_head * HeadWidth;
    const auto* k = q + KeyWidth;
    const auto* v = convolved + row * ConvWidth + 2 * KeyWidth + head * HeadWidth;
    const auto* z = qkvz + row * QkvzWidth + ConvWidth + head * HeadWidth;
    auto* state = states + (row * ValueHeads + head) * HeadWidth * HeadWidth;
    auto* result = output + row * ValueWidth + head * HeadWidth;
    __shared__ __align__(16) float q_unit[HeadWidth], k_unit[HeadWidth];
    __shared__ float y[HeadWidth];
    __shared__ float decay, beta;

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
        }
        if (tid == 0) {
            const float b = __bfloat162float(ba[row * 2 * ValueHeads + head]);
            const float a = __bfloat162float(ba[row * 2 * ValueHeads + ValueHeads + head]);
            const float step = a + __bfloat162float(dt_bias[head]);
            const float softplus = step > 20.0f ? step : log1pf(__expf(step));
            decay = __expf(-__expf(a_log[head]) * softplus);
            beta = sigmoid(b);
        }
    }
    __syncthreads();

    // One warp updates a full value row in the reference reduction order.
    // Aligned 16-byte transactions keep the FP32 state contiguous across lanes.
    const int lane = tid % WarpWidth;
    const auto* qv = reinterpret_cast<const float4*>(q_unit);
    const auto* kv = reinterpret_cast<const float4*>(k_unit);
    const float4 q_values = qv[lane];
    const float4 k_values = kv[lane];
    const float d = decay;
    const float b = beta;
#pragma unroll 4
    for (int tile = 0; tile < HeadWidth / ValuesPerBlock; ++tile) {
        const int col = tid / WarpWidth + tile * ValuesPerBlock;
        auto* ptr = reinterpret_cast<float4*>(state + col * HeadWidth) + lane;
        float4 h;
        asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(h.x), "=f"(h.y), "=f"(h.z), "=f"(h.w)
                     : "l"(ptr) : "memory");
        h.x *= d;
        h.y *= d;
        h.z *= d;
        h.w *= d;
        float dot = h.x * k_values.x;
        dot = fmaf(h.y, k_values.y, dot);
        dot = fmaf(h.z, k_values.z, dot);
        dot = fmaf(h.w, k_values.w, dot);
        const float delta = (__bfloat162float(v[col]) - reduce_sum<WarpWidth>(dot)) * b;
        h.x = fmaf(k_values.x, delta, h.x);
        h.y = fmaf(k_values.y, delta, h.y);
        h.z = fmaf(k_values.z, delta, h.z);
        h.w = fmaf(k_values.w, delta, h.w);
        if constexpr (StreamState) {
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(ptr), "f"(h.x), "f"(h.y), "f"(h.z), "f"(h.w) : "memory");
        } else {
            *ptr = h;
        }
        float acc = h.x * q_values.x;
        acc = fmaf(h.y, q_values.y, acc);
        acc = fmaf(h.z, q_values.z, acc);
        acc = fmaf(h.w, q_values.w, acc);
        acc = reduce_sum<WarpWidth>(acc);
        if (lane == 0) y[col] = __bfloat162float(__float2bfloat16_rn(acc));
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

}  // namespace

extern "C" int qwen38_gdn_decode(
    const __nv_bfloat16* qkvz, const __nv_bfloat16* ba, const __nv_bfloat16* conv_weights,
    const float* a_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* norm_weight,
    __nv_bfloat16* histories, float* states, __nv_bfloat16* convolved,
    __nv_bfloat16* output, int rows, bool stream_state, void* stream) {
    if (rows < 1 || rows > MaxRows) return static_cast<int>(cudaErrorInvalidValue);
    auto s = static_cast<cudaStream_t>(stream);
    convolve<<<dim3(ConvWidth / Threads, rows), Threads, 0, s>>>(
        qkvz, conv_weights, histories, convolved);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int>(error);
    const dim3 grid(ValueHeads, rows);
    if (stream_state) {
        recurrent_update<true><<<grid, Threads, 0, s>>>(
            convolved, qkvz, ba, a_log, dt_bias, norm_weight, states, output);
    } else {
        recurrent_update<false><<<grid, Threads, 0, s>>>(
            convolved, qkvz, ba, a_log, dt_bias, norm_weight, states, output);
    }
    return static_cast<int>(cudaGetLastError());
}
