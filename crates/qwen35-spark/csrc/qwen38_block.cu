#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits.h>

#include "qwen38_prefill_gemm.cuh"

namespace {

constexpr int Hidden = 5120;
constexpr int BaWidth = 96;
constexpr int MaxRows = 16;
constexpr int Warp = 32;
constexpr int MeanThreads = 512;
constexpr int MinBlockThreads = 128;
constexpr int Vector = 4;

__global__ void gather_embeddings(const uint4* __restrict__ table,
                                  const uint32_t* __restrict__ tokens,
                                  uint4* __restrict__ output) {
    constexpr int units = Hidden * sizeof(__nv_bfloat16) / sizeof(uint4);
    const int row = blockIdx.x;
    const size_t source = static_cast<size_t>(tokens[row]) * units;
    for (int unit = threadIdx.x; unit < units; unit += blockDim.x) {
        output[row * units + unit] = table[source + unit];
    }
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = Warp / 2; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

template <bool AddResidual>
__device__ __forceinline__ float activation(
    const __nv_bfloat16* input, const __nv_bfloat16* residual, int index) {
    float x = __bfloat162float(input[index]);
    if constexpr (AddResidual) x += __bfloat162float(residual[index]);
    return x;
}

template <bool AddResidual>
__global__ void gemma_rms_norm(
    const __nv_bfloat16* __restrict__ input,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weights,
    __nv_bfloat16* __restrict__ output, int width) {
    const int row = blockIdx.x * Hidden;
    const int tid = threadIdx.x;
    __shared__ float partial[MeanThreads];
    __shared__ float4 values[Hidden / Vector];
    // Stage the unrounded sum once. The physical block can load and store
    // with more threads than the logical reduction uses at larger batches.
    for (int group = tid; group < Hidden / Vector; group += blockDim.x) {
        const int i = row + group * Vector;
        float4 v{
            activation<AddResidual>(input, residual, i),
            activation<AddResidual>(input, residual, i + 1),
            activation<AddResidual>(input, residual, i + 2),
            activation<AddResidual>(input, residual, i + 3),
        };
        if constexpr (AddResidual) {
            residual[i] = __float2bfloat16_rn(v.x);
            residual[i + 1] = __float2bfloat16_rn(v.y);
            residual[i + 2] = __float2bfloat16_rn(v.z);
            residual[i + 3] = __float2bfloat16_rn(v.w);
        }
        values[group] = v;
    }
    __syncthreads();
    // Match the pinned FP32 mean's vector accumulators and reduction tree.
    float square = 0.0f;
    if (tid < width) {
        float4 sums{};
        for (int i = tid; i < Hidden / Vector; i += width) {
            const float4 x = values[i];
            sums.x += __fmul_rn(x.x, x.x);
            sums.y += __fmul_rn(x.y, x.y);
            sums.z += __fmul_rn(x.z, x.z);
            sums.w += __fmul_rn(x.w, x.w);
        }
        square = ((sums.x + sums.y) + sums.z) + sums.w;
        partial[tid] = square;
    }
    for (int stride = width / 2; stride >= Warp; stride /= 2) {
        __syncthreads();
        if (tid < stride) {
            square += partial[tid + stride];
            partial[tid] = square;
        }
    }
    if (tid < Warp) {
        square = warp_sum(square);
        if (tid == 0) {
            const float mean = __fmul_rn(square, 1.0f / Hidden);
            partial[0] = rsqrtf(mean + 1e-6f);
        }
    }
    __syncthreads();

    // Use the unrounded FP32 sum for normalization. The residual is BF16.
    const float scale = partial[0];
    for (int group = tid; group < Hidden / Vector; group += blockDim.x) {
        const int col = group * Vector;
        const auto x = values[group];
        const float stored[] = {x.x, x.y, x.z, x.w};
        #pragma unroll
        for (int i = 0; i < Vector; ++i) {
            const float gamma = __bfloat162float(weights[col + i]) + 1.0f;
            output[row + col + i] = __float2bfloat16_rn((stored[i] * scale) * gamma);
        }
    }
}

}  // namespace

extern "C" int qwen38_embed(const void* table, const uint32_t* tokens, void* output,
                            int rows, void* stream) {
    if (rows < 1 || rows > qwen38_prefill::MAX_ROWS) return cudaErrorInvalidValue;
    gather_embeddings<<<rows, MinBlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint4*>(table), tokens, static_cast<uint4*>(output));
    return cudaGetLastError();
}

static int launch_gemma_norm(
    const __nv_bfloat16* input, __nv_bfloat16* residual, const __nv_bfloat16* weights,
    __nv_bfloat16* output, int rows, int reduction_rows, bool last_only, void* stream) {
    if (rows < 1 || rows > qwen38_prefill::MAX_ROWS) return static_cast<int>(cudaErrorInvalidValue);
    auto s = static_cast<cudaStream_t>(stream);
    // The reference gives each row at least one warp as the batch grows.
    const int threads_per_row = MeanThreads >> (31 - __builtin_clz(static_cast<unsigned>(reduction_rows)));
    const int width = threads_per_row > Warp ? threads_per_row : Warp;
    const int threads = width > MinBlockThreads ? width : MinBlockThreads;
    const int grid = last_only ? 1 : rows;
    // The final token retains the full prompt's reduction width even
    // though the other normalized rows do not feed the vocabulary head.
    const int first = last_only ? (rows - 1) * Hidden : 0;
    if (residual) {
        gemma_rms_norm<true><<<grid, threads, 0, s>>>(input + first, residual + first, weights, output, width);
    } else {
        gemma_rms_norm<false><<<grid, threads, 0, s>>>(input + first, nullptr, weights, output, width);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int qwen38_gemma_norm(
    const __nv_bfloat16* input, __nv_bfloat16* residual, const __nv_bfloat16* weights,
    __nv_bfloat16* output, int rows, void* stream) {
    return launch_gemma_norm(input, residual, weights, output, rows, rows, false, stream);
}

extern "C" int qwen38_gemma_norm_last(
    const __nv_bfloat16* input, __nv_bfloat16* residual, const __nv_bfloat16* weights,
    __nv_bfloat16* output, int rows, void* stream) {
    return launch_gemma_norm(input, residual, weights, output, rows, rows, true, stream);
}

extern "C" int qwen38_gemma_norm_verify(
    const __nv_bfloat16* input, __nv_bfloat16* residual, const __nv_bfloat16* weights,
    __nv_bfloat16* output, int rows, void* stream) {
    if (rows < 1 || rows > qwen38_prefill::VERIFICATION_ROWS) return cudaErrorInvalidValue;
    return launch_gemma_norm(input, residual, weights, output, rows, 1, false, stream);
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

static bool loaded_library(const void* symbol, const char* filename) {
    Dl_info info{};
    char path[PATH_MAX];
    if (dladdr(symbol, &info) == 0 || !info.dli_fname || !realpath(info.dli_fname, path)) {
        return false;
    }
    const char* basename = std::strrchr(path, '/');
    return basename && std::strcmp(basename + 1, filename) == 0;
}

extern "C" bool qwen38_blas_supports_prompt_checkpoints() {
    // The prompt BA reduction classes were measured with these runtime builds.
    return loaded_library(reinterpret_cast<const void*>(&cublasGetProperty), "libcublas.so.13.1.1.3")
        && loaded_library(reinterpret_cast<const void*>(&cublasLtGetVersion), "libcublasLt.so.13.1.1.3");
}

static int project_gdn_ba(
    void* handle, const void* weight, const void* input, void* output, int rows,
    void* workspace, size_t workspace_bytes, void* stream) {
    auto blas = static_cast<cublasHandle_t>(handle);
    auto status = cublasSetStream(blas, static_cast<cudaStream_t>(stream));
    if (status != CUBLAS_STATUS_SUCCESS) return static_cast<int>(status);
    if (workspace != nullptr) {
        // Setting the stream resets the cuBLAS workspace selection.
        status = cublasSetWorkspace(blas, workspace, workspace_bytes);
        if (status != CUBLAS_STATUS_SUCCESS) return static_cast<int>(status);
    }

    // Use the same BF16 output and cuBLAS reduction path as the pinned linear op.
    const float alpha = 1.0f;
    const float beta = 0.0f;
    return static_cast<int>(cublasGemmEx(
        blas, CUBLAS_OP_T, CUBLAS_OP_N, BaWidth, rows, Hidden,
        &alpha, weight, CUDA_R_16BF, Hidden, input, CUDA_R_16BF, Hidden, &beta,
        output, CUDA_R_16BF, BaWidth, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

extern "C" int qwen38_gdn_ba(
    void* handle, const void* weight, const void* input, void* output, int rows, void* stream) {
    if (rows < 1 || rows > MaxRows) return CUBLAS_STATUS_INVALID_VALUE;
    return project_gdn_ba(handle, weight, input, output, rows, nullptr, 0, stream);
}

extern "C" int qwen38_gdn_ba_verify(
    void* handle, const void* weight, const __nv_bfloat16* input, __nv_bfloat16* output,
    int rows, void* stream) {
    if (rows < 1 || rows > qwen38_prefill::VERIFICATION_ROWS) return CUBLAS_STATUS_INVALID_VALUE;
    if (rows == 1) return project_gdn_ba(handle, weight, input, output, 1, nullptr, 0, stream);
    auto blas = static_cast<cublasHandle_t>(handle);
    const auto status = cublasSetStream(blas, static_cast<cudaStream_t>(stream));
    if (status != CUBLAS_STATUS_SUCCESS) return static_cast<int>(status);
    // Use the single-row reduction geometry for each input, with zero stride
    // for the shared BA weights.
    const float alpha = 1.0f;
    const float beta = 0.0f;
    return static_cast<int>(cublasGemmStridedBatchedEx(
        blas, CUBLAS_OP_T, CUBLAS_OP_N, BaWidth, 1, Hidden,
        &alpha, weight, CUDA_R_16BF, Hidden, 0, input, CUDA_R_16BF, Hidden, Hidden,
        &beta, output, CUDA_R_16BF, BaWidth, BaWidth, rows, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

extern "C" int qwen38_gdn_ba_prefill(
    void* handle, const void* weight, const void* input, void* output, int rows,
    void* workspace, size_t workspace_bytes, void* stream) {
    if (rows < 1 || rows > qwen38_prefill::MAX_ROWS || workspace == nullptr) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    return project_gdn_ba(handle, weight, input, output, rows, workspace, workspace_bytes, stream);
}
