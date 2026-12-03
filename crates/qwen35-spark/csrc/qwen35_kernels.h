#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* qwen35_stream_t;
typedef void* qwen35_graph_exec_t;

// ---------------------------------------------------------------------------
// Device, memory, stream, and CUDA graph lifecycle (NVIDIA GB10 SM 12.1)
// ---------------------------------------------------------------------------

int qwen35_cuda_init(
    int* out_device_id,
    size_t* out_free_bytes,
    size_t* out_total_bytes);

int qwen35_cuda_mem_info(size_t* out_free_bytes, size_t* out_total_bytes);
int qwen35_cuda_malloc(void** out_ptr, size_t bytes);
int qwen35_cuda_free(void* ptr);
int qwen35_cuda_memset(void* ptr, int value, size_t bytes, qwen35_stream_t stream);
int qwen35_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, qwen35_stream_t stream);
int qwen35_cuda_memcpy_h2d_staged(void* dst, const void* src, size_t bytes, qwen35_stream_t stream);
int qwen35_cuda_release_upload_staging(void);
int qwen35_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, qwen35_stream_t stream);
int qwen35_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes, qwen35_stream_t stream);
int qwen35_cuda_stream_create(qwen35_stream_t* out_stream);
int qwen35_cuda_stream_destroy(qwen35_stream_t stream);
int qwen35_cuda_stream_sync(qwen35_stream_t stream);
int qwen35_cuda_event_create(void** out_event);
int qwen35_cuda_event_destroy(void* event);
int qwen35_cuda_event_record(void* event, qwen35_stream_t stream);
int qwen35_cuda_stream_wait(qwen35_stream_t stream, void* event);
const char* qwen35_cuda_last_error_str(void);

int qwen35_graph_begin_capture(qwen35_stream_t stream);
int qwen35_graph_end_capture(qwen35_stream_t stream, qwen35_graph_exec_t* out_exec);
int qwen35_graph_launch(qwen35_graph_exec_t exec, qwen35_stream_t stream);
int qwen35_graph_destroy(qwen35_graph_exec_t exec);

// ---------------------------------------------------------------------------
// GGML Q5_K (176B/256) & Q6_K (210B/256) GEMV / GEMM / Embedding kernels
// ---------------------------------------------------------------------------

// Internal Q8_1_F32 scratch size per token: (k / 32) * 40 bytes.
size_t qwen35_q8_1_bytes(int m, int k);

// Quantize FP32 activations x[m, k] -> Q8_1_F32 blocks[m, k/32] (k % 32 == 0).
int qwen35_quantize_q8_1(
    const float* x_f32,
    void* out_q8_1,
    int m,
    int k,
    qwen35_stream_t stream);

// High-bandwidth SM121 decode GEMV (m in 1..16) using pre-quantized Q8_1_F32 activations.
// w_q5k: [n, k] in GGML block_q5_K format (k % 256 == 0).
// y_f32: [m, n] row-major FP32.
int qwen35_gemv_q5k_q8_1(
    const void* w_q5k,
    const void* x_q8_1,
    float* y_f32,
    int m,
    int n,
    int k,
    qwen35_stream_t stream);

// High-bandwidth SM121 decode GEMV (m in 1..16) for GGML block_q6_K weights.
int qwen35_gemv_q6k_q8_1(
    const void* w_q6k,
    const void* x_q8_1,
    float* y_f32,
    int m,
    int n,
    int k,
    qwen35_stream_t stream);

// Fused dual-projection SwiGLU decode GEMV (m in 1..4):
//   out[m, row] = silu((W_gate @ x)[m, row]) * (W_up @ x)[m, row]
// Reads Q8_1_F32 activation x once for both Q5_K weight matrices.
int qwen35_gemv_q5k_gate_up_swiglu(
    const void* w_gate_q5k,
    const void* w_up_q5k,
    const void* x_q8_1,
    float* out_f32,
    int m,
    int n,
    int k,
    qwen35_stream_t stream);

// Token embedding lookup from Q5_K table [vocab, d] -> FP32 out[m, d].
// token_ids resides in device memory (CUDA-graph capture safe).
int qwen35_embed_q5k_f32(
    const void* embed_q5k,
    const int32_t* token_ids,
    float* out_f32,
    int m,
    int d,
    qwen35_stream_t stream);

// Fast BF16 dequantizers and cuBLASLt Tensor Core GEMM for prefill (m > 4).
int qwen35_dequant_q5k_to_bf16(
    const void* src_q5k,
    uint16_t* dst_bf16,
    int n_rows,
    int k,
    qwen35_stream_t stream);

int qwen35_dequant_q6k_to_bf16(
    const void* src_q6k,
    uint16_t* dst_bf16,
    int n_rows,
    int k,
    qwen35_stream_t stream);

int qwen35_f32_to_bf16(
    const float* src_f32,
    uint16_t* dst_bf16,
    int n_elems,
    qwen35_stream_t stream);

// Computes row-major C[m, n] = A[m, k] @ B[n, k]^T using cuBLASLt BF16 Tensor Cores -> FP32.
int qwen35_cublaslt_bf16_gemm_f32(
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    float* c_f32,
    int m,
    int n,
    int k,
    qwen35_stream_t stream);

// Pre-converted BF16 activation GEMM helpers for prefill (reuse x_bf16 across projections).
int qwen35_gemm_q5k_bf16_in(
    const void* w_q5k,
    const uint16_t* x_bf16,
    float* y_f32,
    void* w_scratch,
    size_t w_scratch_bytes,
    int m,
    int n,
    int k,
    qwen35_stream_t stream);

int qwen35_gemm_q6k_bf16_in(
    const void* w_q6k,
    const uint16_t* x_bf16,
    float* y_f32,
    void* w_scratch,
    size_t w_scratch_bytes,
    int m,
    int n,
    int k,
    qwen35_stream_t stream);

// Fused SwiGLU + BF16 conversion for FFN prefill: out_bf16[i] = bf16(silu(gate[i]) * up[i]).
int qwen35_swiglu_to_bf16(
    const float* gate,
    const float* up,
    uint16_t* out_bf16,
    int n_elems,
    qwen35_stream_t stream);

// Unified Q5_K linear projection:
//   - m <= 4: quantizes x -> Q8_1_F32 in scratch and launches SM121 __dp4a GEMV.
//   - m >  4: converts x -> BF16, dequantizes W -> BF16 (tiled across N if needed) + cuBLASLt.
int qwen35_gemm_q5k_f32(
    const void* w_q5k,
    const float* x_f32,
    float* y_f32,
    void* scratch,
    size_t scratch_bytes,
    int m,
    int n,
    int k,
    qwen35_stream_t stream);

// Unified Q6_K linear projection (same m <= 4 / m > 4 dispatch as Q5_K).
int qwen35_gemm_q6k_f32(
    const void* w_q6k,
    const float* x_f32,
    float* y_f32,
    void* scratch,
    size_t scratch_bytes,
    int m,
    int n,
    int k,
    qwen35_stream_t stream);

// ---------------------------------------------------------------------------
// Qwen3.5 Trunk Operators (Gated DeltaNet + Full GQA + FFN + Sampling)
// ---------------------------------------------------------------------------

// RMSNorm: out[t, i] = (x[t, i] / sqrt(mean(x[t]^2) + eps)) * weight[i]
// Uses raw GGUF weight directly (+1.0 is already baked into Qwen3.5 GGUF norm weights).
int qwen35_rmsnorm_f32(
    const float* x,
    const float* weight,
    float* out,
    int m,
    int d,
    float eps,
    qwen35_stream_t stream);

// Fused MTP concatenation + double RMSNorm:
// out_2d[t, 0..d]   = rmsnorm(e_f32[t, :], enorm_w, eps)
// out_2d[t, d..2*d] = rmsnorm(h_f32[t, :], hnorm_w, eps)
int qwen35_mtp_concat_norm_f32(
    const float* e_f32,
    const float* h_f32,
    const float* enorm_w,
    const float* hnorm_w,
    float* out_2d,
    int m,
    int d,
    float eps,
    qwen35_stream_t stream);

// Fused RMSNorm + Q8_1_F32 quantization (eliminates intermediate FP32 global write/read).
// Requires d % 32 == 0.
int qwen35_rmsnorm_q8_1_f32(
    const float* x,
    const float* weight,
    void* out_q8_1,
    int m,
    int d,
    float eps,
    qwen35_stream_t stream);

// Fused residual add (x_inout += residual) + RMSNorm + Q8_1_F32 quantization.
// Requires d % 32 == 0.
int qwen35_residual_add_rmsnorm_q8_1_f32(
    float* x_inout,
    const float* residual,
    const float* weight,
    void* out_q8_1,
    int m,
    int d,
    float eps,
    qwen35_stream_t stream);

// 4-tap depthwise causal Conv1D + SiLU over c channels (c=10240).
//   x:          [m, c] FP32 row-major
//   weight:     [c, 4] FP32 (GGUF dims (4, c): tap 0=oldest t-3, 1=t-2, 2=t-1, 3=current t)
//   conv_state: [3, c] FP32 row-major (row 0=t-3, row 1=t-2, row 2=t-1), updated in-place
//   out:        [m, c] FP32 row-major (may alias x)
int qwen35_causal_conv1d_silu_f32(
    const float* x,
    const float* weight,
    float* conv_state,
    float* out,
    int m,
    int c,
    qwen35_stream_t stream);

// GDN prep:
//   - L2-normalizes q[m, n_k_heads, head_dim] and k[m, n_k_heads, head_dim] in-place:
//       x <- x / sqrt(sum(x^2) + eps)
//     (q_inout and k_inout advance by qk_tok_stride floats per token, e.g. 10240 when
//      packed inside conv_out, or n_k_heads*head_dim when separate)
//   - Computes gate_out[m, n_v_heads] = softplus(alpha_raw + dt_bias) * ssm_a
//   - Computes beta_out[m, n_v_heads] = sigmoid(beta_raw)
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
    qwen35_stream_t stream);

// Gated DeltaNet recurrence (S_v = head_dim = 128, n_k_heads = 16, n_v_heads = 48):
//   k_head = v_head % n_k_heads (cyclic modulo, matching llama.cpp gated_delta_net.cu)
//   state: [n_v_heads, 128, 128] FP32 transposed [v_head][col][row], updated in-place
//   out:   [m, n_v_heads, 128] FP32 contiguous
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
    qwen35_stream_t stream);

// Per-head gated RMSNorm: out[t, h, d] = rmsnorm(x[t, h, :], weight[:], eps)[d] * silu(z[t, h, d])
int qwen35_gated_rmsnorm_silu_f32(
    const float* x,
    const float* weight,
    const float* z,
    float* out,
    int m,
    int n_heads,
    int head_dim,
    float eps,
    qwen35_stream_t stream);

// Fused per-head gated RMSNorm * silu(z) + direct Q8_1_F32 quantization (head_dim == 128).
int qwen35_gated_rmsnorm_silu_q8_1_f32(
    const float* x,
    const float* weight,
    const float* z,
    void* out_q8_1,
    int m,
    int n_heads,
    int head_dim,
    float eps,
    qwen35_stream_t stream);

// Full Attention Q/gate de-interleave + Q/K RMSNorm + partial NeoX RoPE + FP16 KV cache write:
//   q_gate_in: [m, n_q_heads, 2 * head_dim] FP32 (per head: [Q(256), gate(256)])
//   k_in, v_in: [m, n_kv_heads, head_dim] FP32
//   q_out, gate_out: [m, n_q_heads, head_dim] FP32
//   k_cache, v_cache: [n_kv_heads, max_ctx, head_dim] FP16 (uint16_t)
//   d_start_pos: optional device int32* for CUDA-graph decode; if NULL, uses start_pos_host.
//   n_rot: 64 (split-half (i, i+32) for i in 0..32, dims 64..head_dim unchanged).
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
    qwen35_stream_t stream);

// Full GQA decode attention (m = 1) with fused output *= sigmoid(gate).
//   d_seq_len: optional device int32* holding total valid KV length (pos + 1); if NULL, uses seq_len_host.
//   k_cache_f16, v_cache_f16: [n_kv_heads, max_ctx, head_dim] FP16.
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
    qwen35_stream_t stream);

// Full GQA causal multi-row decode attention (m in 1..4) with optional device d_start_pos.
// Token t in 0..m-1 attends to KV positions 0..(d_start_pos ? *d_start_pos : start_pos_host) + t.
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
    qwen35_stream_t stream);

// Full GQA causal prefill attention (m >= 1) with fused output *= sigmoid(gate).
// Token t in 0..m-1 attends to KV positions 0..start_pos + t (inclusive).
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
    qwen35_stream_t stream);

// Extract exact top-k (values, indices) descending from logits[vocab_size] on GPU (k_eff in 1..64).
int qwen35_extract_topk_f32(
    const float* logits,
    float* out_vals,
    int32_t* out_idxs,
    int vocab_size,
    int k_eff,
    qwen35_stream_t stream);

// Elementwise SwiGLU: out[i] = silu(gate[i]) * up[i]
int qwen35_swiglu_f32(
    const float* gate,
    const float* up,
    float* out,
    int n_elems,
    qwen35_stream_t stream);

// Elementwise residual addition: out[i] = a[i] + b[i] (may alias a or b).
int qwen35_residual_add_f32(
    const float* a,
    const float* b,
    float* out,
    int n_elems,
    qwen35_stream_t stream);

// Fast GPU argmax over FP32 logits[vocab_size] -> device int32 out_token[0].
int qwen35_argmax_f32(
    const float* logits,
    int32_t* out_token,
    int vocab_size,
    qwen35_stream_t stream);

// GPU temperature + top-k + top-p nucleus sampling -> device int32 out_token[0].
// Falls back to argmax when temperature <= 0.0f or top_k == 1.
int qwen35_sample_top_k_p_f32(
    const float* logits,
    int32_t* out_token,
    int vocab_size,
    float temperature,
    int top_k,
    float top_p,
    uint64_t seed,
    qwen35_stream_t stream);

#ifdef __cplusplus
}
#endif
