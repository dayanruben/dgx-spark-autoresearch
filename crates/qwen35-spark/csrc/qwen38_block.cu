#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

constexpr int Hidden = 5120;
constexpr int BaWidth = 96;
constexpr int MaxRows = 16;
constexpr int Warp = 32;
constexpr int Threads = 256;
constexpr int Elements = Hidden / Threads;
static_assert(Hidden % Threads == 0);

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = Warp / 2; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

template <bool AddResidual>
__global__ void gemma_rms_norm(
    const __nv_bfloat16* __restrict__ input,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weights,
    __nv_bfloat16* __restrict__ output) {
    const int offset = blockIdx.x * Hidden + threadIdx.x;
    const int lane = threadIdx.x % Warp;
    const int warp = threadIdx.x / Warp;
    __shared__ float partial[Warp];
    float values[Elements];
    float square = 0.0f;
#pragma unroll
    for (int i = 0; i < Elements; ++i) {
        const int index = offset + i * Threads;
        float x = __bfloat162float(input[index]);
        if constexpr (AddResidual) {
            x += __bfloat162float(residual[index]);
            residual[index] = __float2bfloat16_rn(x);
        }
        values[i] = x;
        square += x * x;
    }
    square = warp_sum(square);
    if (lane == 0) partial[warp] = square;
    __syncthreads();
    if (warp == 0) {
        square = lane < Threads / Warp ? partial[lane] : 0.0f;
        square = warp_sum(square);
        if (lane == 0) partial[0] = rsqrtf(square / Hidden + 1e-6f);
    }
    __syncthreads();

    // Normalize the FP32 sum while persisting its separately rounded BF16 residual.
    const float scale = partial[0];
#pragma unroll
    for (int i = 0; i < Elements; ++i) {
        const int col = threadIdx.x + i * Threads;
        const float gamma = __bfloat162float(weights[col]) + 1.0f;
        output[offset + i * Threads] = __float2bfloat16_rn((values[i] * scale) * gamma);
    }
}

}  // namespace

extern "C" int qwen38_gemma_norm(
    const __nv_bfloat16* input, __nv_bfloat16* residual, const __nv_bfloat16* weights,
    __nv_bfloat16* output, int rows, void* stream) {
    if (rows < 1 || rows > MaxRows) return static_cast<int>(cudaErrorInvalidValue);
    auto s = static_cast<cudaStream_t>(stream);
    if (residual) {
        gemma_rms_norm<true><<<rows, Threads, 0, s>>>(input, residual, weights, output);
    } else {
        gemma_rms_norm<false><<<rows, Threads, 0, s>>>(input, nullptr, weights, output);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int qwen38_blas_create(void** out) {
    cublasHandle_t handle = nullptr;
    const auto status = cublasCreate(&handle);
    if (status == CUBLAS_STATUS_SUCCESS) *out = handle;
    return static_cast<int>(status);
}

extern "C" void qwen38_blas_destroy(void* handle) {
    cublasDestroy(static_cast<cublasHandle_t>(handle));
}

extern "C" int qwen38_gdn_ba(
    void* handle, const void* weight, const void* input, void* output, int rows, void* stream) {
    if (rows < 1 || rows > MaxRows) return CUBLAS_STATUS_INVALID_VALUE;
    auto blas = static_cast<cublasHandle_t>(handle);
    const auto status = cublasSetStream(blas, static_cast<cudaStream_t>(stream));
    if (status != CUBLAS_STATUS_SUCCESS) return static_cast<int>(status);

    // Use the same BF16 output and cuBLAS reduction path as the pinned linear op.
    const float alpha = 1.0f;
    const float beta = 0.0f;
    return static_cast<int>(cublasGemmEx(
        blas, CUBLAS_OP_T, CUBLAS_OP_N, BaWidth, rows, Hidden,
        &alpha, weight, CUDA_R_16BF, Hidden, input, CUDA_R_16BF, Hidden, &beta,
        output, CUDA_R_16BF, BaWidth, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
