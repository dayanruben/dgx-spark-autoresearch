//! Safe Rust FFI wrappers for native SM 12.1 (`sm_121a`) Qwen3.5 CUDA kernels on NVIDIA DGX Spark GB10.

use std::ffi::{CStr, c_char, c_void};
use std::fmt;
use std::marker::PhantomData;

use anyhow::{Context, Result, bail};

/// Verified UUID of NVIDIA DGX Spark GB10 (SM 12.1, 48 SMs, 128 GiB unified LPDDR5X).
pub const GB10_UUID: &str = ds_config::GB10_UUID;

/// Number of elements per GGML K-quant super-block (`Q5_K` and `Q6_K`).
pub const QK_K: usize = 256;
/// Byte size of one GGML `block_q5_K` (256 elements).
pub const BLOCK_Q5_K_BYTES: usize = 176;
/// Byte size of one GGML `block_q6_K` (256 elements).
pub const BLOCK_Q6_K_BYTES: usize = 210;

/// Raw C FFI bindings to `csrc/qwen35_kernels.cu`.
pub mod ffi {
    use std::ffi::{c_char, c_void};

    /// Opaque CUDA stream handle.
    pub type Qwen35Stream = *mut c_void;
    /// Opaque instantiated CUDA graph executable handle.
    pub type Qwen35GraphExec = *mut c_void;

    unsafe extern "C" {
        /// Bind NVIDIA GB10 (SM 12.1), initialize cuBLASLt + scratch, and query memory info.
        pub fn qwen35_cuda_init(
            out_device_id: *mut i32,
            out_free_bytes: *mut usize,
            out_total_bytes: *mut usize,
        ) -> i32;
        /// Query current CUDA free and total memory bytes.
        pub fn qwen35_cuda_mem_info(
            out_free_bytes: *mut usize,
            out_total_bytes: *mut usize,
        ) -> i32;
        /// Allocate device memory via `cudaMalloc`.
        pub fn qwen35_cuda_malloc(out_ptr: *mut *mut c_void, bytes: usize) -> i32;
        /// Free device memory via `cudaFree`.
        pub fn qwen35_cuda_free(ptr: *mut c_void) -> i32;
        /// Asynchronously fill device memory on a stream.
        pub fn qwen35_cuda_memset(
            ptr: *mut c_void,
            value: i32,
            bytes: usize,
            stream: Qwen35Stream,
        ) -> i32;
        /// Asynchronous host-to-device copy on a stream.
        pub fn qwen35_cuda_memcpy_h2d(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: Qwen35Stream,
        ) -> i32;
        /// Double-buffered pinned-staging host-to-device upload (fast mmap -> GB10 weight loading).
        pub fn qwen35_cuda_memcpy_h2d_staged(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: Qwen35Stream,
        ) -> i32;
        /// Release temporary pinned host staging buffers after weight loading.
        pub fn qwen35_cuda_release_upload_staging() -> i32;
        /// Asynchronous device-to-host copy on a stream.
        pub fn qwen35_cuda_memcpy_d2h(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: Qwen35Stream,
        ) -> i32;
        /// Asynchronous device-to-device copy on a stream.
        pub fn qwen35_cuda_memcpy_d2d(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: Qwen35Stream,
        ) -> i32;
        /// Create a non-blocking CUDA stream.
        pub fn qwen35_cuda_stream_create(out_stream: *mut Qwen35Stream) -> i32;
        /// Destroy a CUDA stream.
        pub fn qwen35_cuda_stream_destroy(stream: Qwen35Stream) -> i32;
        /// Synchronize a CUDA stream.
        pub fn qwen35_cuda_stream_sync(stream: Qwen35Stream) -> i32;
        pub(crate) fn qwen35_cuda_event_create(out_event: *mut *mut c_void) -> i32;
        pub(crate) fn qwen35_cuda_event_destroy(event: *mut c_void) -> i32;
        pub(crate) fn qwen35_cuda_event_record(event: *mut c_void, stream: Qwen35Stream) -> i32;
        pub(crate) fn qwen35_cuda_stream_wait(stream: Qwen35Stream, event: *mut c_void) -> i32;
        /// Return the last CUDA runtime error string.
        pub fn qwen35_cuda_last_error_str() -> *const c_char;

        /// Begin thread-local CUDA graph capture on a stream.
        pub fn qwen35_graph_begin_capture(stream: Qwen35Stream) -> i32;
        /// End capture and instantiate a CUDA graph executable.
        pub fn qwen35_graph_end_capture(
            stream: Qwen35Stream,
            out_exec: *mut Qwen35GraphExec,
        ) -> i32;
        /// Replay a captured CUDA graph executable on a stream.
        pub fn qwen35_graph_launch(exec: Qwen35GraphExec, stream: Qwen35Stream) -> i32;
        /// Destroy a CUDA graph executable.
        pub fn qwen35_graph_destroy(exec: Qwen35GraphExec) -> i32;

        /// Required scratch size in bytes for internal `Q8_1_F32` quantized activations.
        pub fn qwen35_q8_1_bytes(m: i32, k: i32) -> usize;
        /// Quantize FP32 activations `[m, k]` into internal `Q8_1_F32` blocks.
        pub fn qwen35_quantize_q8_1(
            x_f32: *const f32,
            out_q8_1: *mut c_void,
            m: i32,
            k: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// High-bandwidth SM121 decode GEMV (`m` in 1..=16) for `Q5_K` weights and `Q8_1_F32` inputs.
        pub fn qwen35_gemv_q5k_q8_1(
            w_q5k: *const c_void,
            x_q8_1: *const c_void,
            y_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// High-bandwidth SM121 decode GEMV (`m` in 1..=16) for `Q6_K` weights and `Q8_1_F32` inputs.
        pub fn qwen35_gemv_q6k_q8_1(
            w_q6k: *const c_void,
            x_q8_1: *const c_void,
            y_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Fused dual-projection `silu(W_gate @ x) * (W_up @ x)` for `Q5_K` weights (`m` in 1..=4).
        pub fn qwen35_gemv_q5k_gate_up_swiglu(
            w_gate_q5k: *const c_void,
            w_up_q5k: *const c_void,
            x_q8_1: *const c_void,
            out_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Dequantize `Q5_K` embedding rows indexed by device `token_ids` into FP32 `[m, d]`.
        pub fn qwen35_embed_q5k_f32(
            embed_q5k: *const c_void,
            token_ids: *const i32,
            out_f32: *mut f32,
            m: i32,
            d: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Dequantize `Q5_K` rows `[n_rows, k]` into BF16 `[n_rows, k]`.
        pub fn qwen35_dequant_q5k_to_bf16(
            src_q5k: *const c_void,
            dst_bf16: *mut u16,
            n_rows: i32,
            k: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Dequantize `Q6_K` rows `[n_rows, k]` into BF16 `[n_rows, k]`.
        pub fn qwen35_dequant_q6k_to_bf16(
            src_q6k: *const c_void,
            dst_bf16: *mut u16,
            n_rows: i32,
            k: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Convert FP32 tensor to BF16.
        pub fn qwen35_f32_to_bf16(
            src_f32: *const f32,
            dst_bf16: *mut u16,
            n_elems: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Compute row-major `C[m, n] = A[m, k] @ B[n, k]^T` via cuBLASLt BF16 Tensor Cores -> FP32.
        pub fn qwen35_cublaslt_bf16_gemm_f32(
            a_bf16: *const u16,
            b_bf16: *const u16,
            c_f32: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Pre-converted `BF16` activation `Q5_K` GEMM using scratch only for dequantized weights.
        pub fn qwen35_gemm_q5k_bf16_in(
            w_q5k: *const c_void,
            x_bf16: *const u16,
            y_f32: *mut f32,
            w_scratch: *mut c_void,
            w_scratch_bytes: usize,
            m: i32,
            n: i32,
            k: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Pre-converted `BF16` activation `Q6_K` GEMM using scratch only for dequantized weights.
        pub fn qwen35_gemm_q6k_bf16_in(
            w_q6k: *const c_void,
            x_bf16: *const u16,
            y_f32: *mut f32,
            w_scratch: *mut c_void,
            w_scratch_bytes: usize,
            m: i32,
            n: i32,
            k: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Unified `Q5_K` projection (GEMV for `m <= 4`, tiled dequant + cuBLASLt for `m > 4`).
        pub fn qwen35_gemm_q5k_f32(
            w_q5k: *const c_void,
            x_f32: *const f32,
            y_f32: *mut f32,
            scratch: *mut c_void,
            scratch_bytes: usize,
            m: i32,
            n: i32,
            k: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Unified `Q6_K` projection (GEMV for `m <= 4`, tiled dequant + cuBLASLt for `m > 4`).
        pub fn qwen35_gemm_q6k_f32(
            w_q6k: *const c_void,
            x_f32: *const f32,
            y_f32: *mut f32,
            scratch: *mut c_void,
            scratch_bytes: usize,
            m: i32,
            n: i32,
            k: i32,
            stream: Qwen35Stream,
        ) -> i32;

        /// FP32 `RMSNorm` using raw GGUF weight directly (`+1.0` already baked in).
        pub fn qwen35_rmsnorm_f32(
            x: *const f32,
            weight: *const f32,
            out: *mut f32,
            m: i32,
            d: i32,
            eps: f32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Fused MTP concat + double `RMSNorm` (`[e_norm; h_norm]` into `[m, 2*d]`).
        pub fn qwen35_mtp_concat_norm_f32(
            e_f32: *const f32,
            h_f32: *const f32,
            enorm_w: *const f32,
            hnorm_w: *const f32,
            out_2d: *mut f32,
            m: i32,
            d: i32,
            eps: f32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Fused FP32 `RMSNorm` + `Q8_1_F32` quantization (eliminates FP32 global write/read).
        pub fn qwen35_rmsnorm_q8_1_f32(
            x: *const f32,
            weight: *const f32,
            out_q8_1: *mut c_void,
            m: i32,
            d: i32,
            eps: f32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Fused residual add (`x_inout += residual`) + `RMSNorm` + `Q8_1_F32` quantization.
        pub fn qwen35_residual_add_rmsnorm_q8_1_f32(
            x_inout: *mut f32,
            residual: *const f32,
            weight: *const f32,
            out_q8_1: *mut c_void,
            m: i32,
            d: i32,
            eps: f32,
            stream: Qwen35Stream,
        ) -> i32;
        /// 4-tap depthwise causal `Conv1D` + `SiLU` with `[3, c]` rolling state update.
        pub fn qwen35_causal_conv1d_silu_f32(
            x: *const f32,
            weight: *const f32,
            conv_state: *mut f32,
            out: *mut f32,
            m: i32,
            c: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// GDN preparation: L2-norm Q/K, compute `gate = softplus(alpha + dt_bias) * ssm_a` and `beta = sigmoid(beta)`.
        pub fn qwen35_gdn_prep_f32(
            q_inout: *mut f32,
            k_inout: *mut f32,
            alpha_raw: *const f32,
            beta_raw: *const f32,
            dt_bias: *const f32,
            ssm_a: *const f32,
            gate_out: *mut f32,
            beta_out: *mut f32,
            m: i32,
            n_k_heads: i32,
            n_v_heads: i32,
            head_dim: i32,
            qk_tok_stride: i32,
            eps: f32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Gated `DeltaNet` recurrence with cyclic `k_head = v_head % n_k_heads` and transposed FP32 state.
        pub fn qwen35_gated_delta_net_f32(
            q: *const f32,
            k: *const f32,
            v: *const f32,
            gate: *const f32,
            beta: *const f32,
            state: *mut f32,
            out: *mut f32,
            m: i32,
            n_k_heads: i32,
            n_v_heads: i32,
            head_dim: i32,
            q_tok_stride: i32,
            k_tok_stride: i32,
            v_tok_stride: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Per-head `RMSNorm` multiplied by `silu(z)`.
        pub fn qwen35_gated_rmsnorm_silu_f32(
            x: *const f32,
            weight: *const f32,
            z: *const f32,
            out: *mut f32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            eps: f32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Fused per-head `RMSNorm` multiplied by `silu(z)` + `Q8_1_F32` quantization (`head_dim == 128`).
        pub fn qwen35_gated_rmsnorm_silu_q8_1_f32(
            x: *const f32,
            weight: *const f32,
            z: *const f32,
            out_q8_1: *mut c_void,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            eps: f32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Full attention Q/gate de-interleave, Q/K `RMSNorm`, partial `NeoX` `RoPE`, and FP16 KV cache store.
        pub fn qwen35_split_q_gate_norm_rope_f32(
            q_gate_in: *const f32,
            k_in: *const f32,
            v_in: *const f32,
            q_norm_w: *const f32,
            k_norm_w: *const f32,
            q_out: *mut f32,
            gate_out: *mut f32,
            k_cache_f16: *mut u16,
            v_cache_f16: *mut u16,
            d_start_pos: *const i32,
            start_pos_host: i32,
            m: i32,
            n_q_heads: i32,
            n_kv_heads: i32,
            head_dim: i32,
            n_rot: i32,
            max_ctx: i32,
            eps: f32,
            freq_base: f32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Full GQA decode attention (`m = 1`) with optional device `d_seq_len` and fused `*= sigmoid(gate)`.
        pub fn qwen35_gqa_attn_decode_f32(
            q: *const f32,
            gate: *const f32,
            k_cache_f16: *const u16,
            v_cache_f16: *const u16,
            out: *mut f32,
            d_seq_len: *const i32,
            seq_len_host: i32,
            n_q_heads: i32,
            n_kv_heads: i32,
            head_dim: i32,
            max_ctx: i32,
            scale: f32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Full GQA causal multi-row decode attention (`m` in 1..=4) with optional device `d_start_pos`.
        pub fn qwen35_gqa_attn_decode_multi_f32(
            q: *const f32,
            gate: *const f32,
            k_cache_f16: *const u16,
            v_cache_f16: *const u16,
            out: *mut f32,
            m: i32,
            d_start_pos: *const i32,
            start_pos_host: i32,
            n_q_heads: i32,
            n_kv_heads: i32,
            head_dim: i32,
            max_ctx: i32,
            scale: f32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Full GQA causal prefill attention (`m >= 1`) with fused `*= sigmoid(gate)`.
        pub fn qwen35_gqa_attn_prefill_f32(
            q: *const f32,
            gate: *const f32,
            k_cache_f16: *const u16,
            v_cache_f16: *const u16,
            out: *mut f32,
            m: i32,
            start_pos: i32,
            n_q_heads: i32,
            n_kv_heads: i32,
            head_dim: i32,
            max_ctx: i32,
            scale: f32,
            stream: Qwen35Stream,
        ) -> i32;
        /// GPU exact top-k extraction (`k_eff` in 1..=64) writing descending values and indices.
        pub fn qwen35_extract_topk_f32(
            logits: *const f32,
            out_vals: *mut f32,
            out_idxs: *mut i32,
            vocab_size: i32,
            k_eff: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Elementwise `silu(gate) * up`.
        pub fn qwen35_swiglu_f32(
            gate: *const f32,
            up: *const f32,
            out: *mut f32,
            n_elems: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Fused `silu(gate) * up` converted directly to `BF16` for `ffn_down` Tensor Core GEMM.
        pub fn qwen35_swiglu_to_bf16(
            gate: *const f32,
            up: *const f32,
            out_bf16: *mut u16,
            n_elems: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Elementwise `out = a + b` (in-place aliasing permitted).
        pub fn qwen35_residual_add_f32(
            a: *const f32,
            b: *const f32,
            out: *mut f32,
            n_elems: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Fast GPU argmax over `logits[vocab_size]` writing device `out_token[0]`.
        pub fn qwen35_argmax_f32(
            logits: *const f32,
            out_token: *mut i32,
            vocab_size: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// GPU temperature + top-k + top-p sampling writing device `out_token[0]`.
        pub fn qwen35_sample_top_k_p_f32(
            logits: *const f32,
            out_token: *mut i32,
            vocab_size: i32,
            temperature: f32,
            top_k: i32,
            top_p: f32,
            seed: u64,
            stream: Qwen35Stream,
        ) -> i32;
        /// Greedy BF16 sampling with up to `SM_COUNT` stripes per row.
        pub fn qwen38_argmax_bf16_rows(
            logits: *const u16,
            stripe_values: *mut f32,
            stripe_ids: *mut i32,
            output: *mut i32,
            vocab_size: i32,
            rows: i32,
            stream: Qwen35Stream,
        ) -> i32;
        /// Sample one NVIDIA Qwen row directly from BF16 vocabulary logits.
        pub fn qwen38_sample_top_k_p_bf16(
            logits: *const u16,
            out_token: *mut i32,
            vocab_size: i32,
            temperature: f32,
            top_k: i32,
            top_p: f32,
            seed: u64,
            stream: Qwen35Stream,
        ) -> i32;
    }
}

/// Check a CUDA FFI status code and return a descriptive `anyhow::Error` on failure.
///
/// # Errors
/// Returns an error if `code != 0`.
pub fn check_cuda(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    // SAFETY: `qwen35_cuda_last_error_str` returns a static null-terminated CUDA error string.
    let raw_ptr: *const c_char = unsafe { ffi::qwen35_cuda_last_error_str() };
    let msg = if raw_ptr.is_null() {
        "unknown CUDA error".to_string()
    } else {
        // SAFETY: `raw_ptr` is non-null and points to a valid NUL-terminated static C string.
        unsafe { CStr::from_ptr(raw_ptr) }
            .to_string_lossy()
            .into_owned()
    };
    bail!("CUDA error in {op}: code={code} ({msg})");
}

fn to_i32(val: usize, name: &str) -> Result<i32> {
    i32::try_from(val).map_err(|_| anyhow::anyhow!("{name} ({val}) exceeds i32::MAX"))
}

/// Initialized NVIDIA DGX Spark GB10 (SM 12.1) CUDA device handle.
#[derive(Debug, Clone, Copy)]
pub struct Q35Device {
    /// CUDA device ordinal bound for this process.
    pub device_id: i32,
    /// Free memory reported at initialization time in bytes.
    pub initial_free_bytes: usize,
    /// Total memory reported at initialization time in bytes.
    pub total_bytes: usize,
}

impl Q35Device {
    /// Bind NVIDIA GB10 (SM 12.1), initialize cuBLASLt and static scratch buffers.
    ///
    /// # Errors
    /// Returns an error if no SM 12.1 GB10 device is visible or CUDA initialization fails.
    pub fn init() -> Result<Self> {
        let mut dev = -1i32;
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        // SAFETY: Valid mutable pointers to stack locals; initializes CUDA device & runtime state.
        let code = unsafe {
            ffi::qwen35_cuda_init(&raw mut dev, &raw mut free_b, &raw mut total_b)
        };
        if code == -2 {
            bail!("NVIDIA DGX Spark GB10 (SM 12.1, UUID {GB10_UUID}) not visible to CUDA");
        }
        if code == -103 {
            bail!(
                "Qwen requires CUDA_VISIBLE_DEVICES={GB10_UUID} and no CUDA_DEVICE_MODALITY override"
            );
        }
        check_cuda(code, "qwen35_cuda_init")?;
        Ok(Self {
            device_id: dev,
            initial_free_bytes: free_b,
            total_bytes: total_b,
        })
    }

    /// Query current `(free_bytes, total_bytes)` on the active GB10 device.
    ///
    /// # Errors
    /// Returns an error if `cudaMemGetInfo` fails.
    pub fn mem_info() -> Result<(usize, usize)> {
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        // SAFETY: Valid mutable pointers to stack locals.
        let code = unsafe { ffi::qwen35_cuda_mem_info(&raw mut free_b, &raw mut total_b) };
        check_cuda(code, "qwen35_cuda_mem_info")?;
        Ok((free_b, total_b))
    }
}

/// Owned non-blocking CUDA stream.
pub struct Q35Stream {
    raw: ffi::Qwen35Stream,
}

impl fmt::Debug for Q35Stream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Q35Stream").field("raw", &self.raw).finish()
    }
}

// SAFETY: CUDA streams may be passed across host threads when synchronized by caller.
unsafe impl Send for Q35Stream {}
// SAFETY: Concurrent reads of the raw handle are safe; CUDA serializes operations per stream.
unsafe impl Sync for Q35Stream {}

impl Q35Stream {
    /// Create a new non-blocking CUDA stream.
    ///
    /// # Errors
    /// Returns an error if stream creation fails.
    pub fn new() -> Result<Self> {
        let mut raw: ffi::Qwen35Stream = std::ptr::null_mut();
        // SAFETY: Valid mutable pointer for output stream handle.
        let code = unsafe { ffi::qwen35_cuda_stream_create(&raw mut raw) };
        check_cuda(code, "qwen35_cuda_stream_create")?;
        Ok(Self { raw })
    }

    /// Return the raw FFI stream handle.
    pub fn raw(&self) -> ffi::Qwen35Stream {
        self.raw
    }

    /// Block the calling thread until all work enqueued on this stream completes.
    ///
    /// # Errors
    /// Returns an error if stream synchronization fails.
    pub fn sync(&self) -> Result<()> {
        // SAFETY: `self.raw` is a live CUDA stream owned by `self`.
        let code = unsafe { ffi::qwen35_cuda_stream_sync(self.raw) };
        check_cuda(code, "qwen35_cuda_stream_sync")
    }
}

impl Drop for Q35Stream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was created by `qwen35_cuda_stream_create` and is destroyed once.
            let _ = unsafe { ffi::qwen35_cuda_stream_destroy(self.raw) };
        }
    }
}

/// An owned, reusable dependency between streams on the active device.
#[derive(Debug)]
pub(crate) struct Q35Event(std::ptr::NonNull<std::ffi::c_void>);

impl Q35Event {
    pub(crate) fn new() -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: The output pointer is a valid stack local.
        let code = unsafe { ffi::qwen35_cuda_event_create(&raw mut raw) };
        check_cuda(code, "create CUDA event")?;
        let handle = std::ptr::NonNull::new(raw).context("CUDA returned a null event")?;
        Ok(Self(handle))
    }

    pub(crate) fn record(&self, stream: &Q35Stream) -> Result<()> {
        // SAFETY: Both handles are live on the current device.
        let code = unsafe { ffi::qwen35_cuda_event_record(self.0.as_ptr(), stream.raw()) };
        check_cuda(code, "record CUDA event")
    }

    pub(crate) fn wait(&self, stream: &Q35Stream) -> Result<()> {
        // SAFETY: Both handles are live on the current device.
        let code = unsafe { ffi::qwen35_cuda_stream_wait(stream.raw(), self.0.as_ptr()) };
        check_cuda(code, "wait for CUDA event")
    }
}

impl Drop for Q35Event {
    fn drop(&mut self) {
        // SAFETY: This event is uniquely owned and is destroyed once.
        let _ = unsafe { ffi::qwen35_cuda_event_destroy(self.0.as_ptr()) };
    }
}

/// Owned instantiated CUDA graph executable for zero-gap decode replay.
pub struct Q35Graph {
    raw: ffi::Qwen35GraphExec,
}

impl fmt::Debug for Q35Graph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Q35Graph").field("raw", &self.raw).finish()
    }
}

// SAFETY: Instantiated CUDA graph executables can be launched from any host thread.
unsafe impl Send for Q35Graph {}
// SAFETY: Shared read-only references only expose the raw handle for graph launch.
unsafe impl Sync for Q35Graph {}

impl Q35Graph {
    /// Begin capturing kernels launched on `stream` into a CUDA graph.
    ///
    /// # Errors
    /// Returns an error if CUDA stream capture fails to begin.
    pub fn begin_capture(stream: &Q35Stream) -> Result<()> {
        // SAFETY: `stream.raw()` is a valid non-blocking CUDA stream.
        let code = unsafe { ffi::qwen35_graph_begin_capture(stream.raw()) };
        check_cuda(code, "qwen35_graph_begin_capture")
    }

    /// End capture on `stream` and instantiate an executable `Q35Graph`.
    ///
    /// # Errors
    /// Returns an error if ending capture or instantiating the graph fails.
    pub fn end_capture(stream: &Q35Stream) -> Result<Self> {
        let mut raw: ffi::Qwen35GraphExec = std::ptr::null_mut();
        // SAFETY: `stream.raw()` is a live stream currently in capture mode; `raw` is valid.
        let code = unsafe { ffi::qwen35_graph_end_capture(stream.raw(), &raw mut raw) };
        check_cuda(code, "qwen35_graph_end_capture")?;
        Ok(Self { raw })
    }

    /// Replay the captured graph on `stream`.
    ///
    /// # Errors
    /// Returns an error if `cudaGraphLaunch` fails.
    pub fn launch(&self, stream: &Q35Stream) -> Result<()> {
        // SAFETY: `self.raw` is a valid instantiated graph executable and `stream.raw()` is live.
        let code = unsafe { ffi::qwen35_graph_launch(self.raw, stream.raw()) };
        check_cuda(code, "qwen35_graph_launch")
    }
}

impl Drop for Q35Graph {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was instantiated by `qwen35_graph_end_capture` and is destroyed once.
            let _ = unsafe { ffi::qwen35_graph_destroy(self.raw) };
        }
    }
}

/// Owned typed GPU memory allocation on GB10 unified memory.
pub struct Q35Buf<T: Copy> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T: Copy> fmt::Debug for Q35Buf<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Q35Buf")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .finish()
    }
}

// SAFETY: Device pointer ownership is exclusive to `Q35Buf<T>`.
unsafe impl<T: Copy + Send> Send for Q35Buf<T> {}
// SAFETY: Shared references only allow read-only device access.
unsafe impl<T: Copy + Sync> Sync for Q35Buf<T> {}

impl<T: Copy> Q35Buf<T> {
    /// Allocate space for `len` elements of `T` in device memory.
    ///
    /// # Errors
    /// Returns an error on size overflow or `cudaMalloc` failure.
    pub fn alloc(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| anyhow::anyhow!("Q35Buf byte size overflow for len={len}"))?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        if bytes > 0 {
            // SAFETY: `raw` is a valid stack output pointer; `bytes > 0`.
            let code = unsafe { ffi::qwen35_cuda_malloc(&raw mut raw, bytes) };
            check_cuda(code, "qwen35_cuda_malloc")?;
        }
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
            _marker: PhantomData,
        })
    }

    /// Allocate `len` elements and asynchronously zero-initialize them on `stream`.
    ///
    /// # Errors
    /// Returns an error if allocation or `cudaMemsetAsync` fails.
    pub fn alloc_zeroed(len: usize, stream: &Q35Stream) -> Result<Self> {
        let mut buf = Self::alloc(len)?;
        buf.zero(stream)?;
        Ok(buf)
    }

    /// Raw immutable device pointer.
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Raw mutable device pointer.
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Number of typed elements allocated.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if zero elements are allocated.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total allocation size in bytes.
    pub fn byte_len(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    /// Asynchronously zero the entire buffer on `stream`.
    ///
    /// # Errors
    /// Returns an error if `cudaMemsetAsync` fails.
    pub fn zero(&mut self, stream: &Q35Stream) -> Result<()> {
        let bytes = self.byte_len();
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: `self.ptr` points to `bytes` valid device bytes owned by `self`.
        let code =
            unsafe { ffi::qwen35_cuda_memset(self.ptr.cast::<c_void>(), 0, bytes, stream.raw()) };
        check_cuda(code, "qwen35_cuda_memset")
    }

    /// Asynchronously zero `count` elements starting at `offset` on `stream`.
    ///
    /// # Errors
    /// Returns an error if the element range exceeds the allocation or `cudaMemsetAsync` fails.
    pub fn zero_range(&mut self, offset: usize, count: usize, stream: &Q35Stream) -> Result<()> {
        let end = offset
            .checked_add(count)
            .ok_or_else(|| anyhow::anyhow!("zero_range offset overflow"))?;
        if end > self.len {
            bail!(
                "zero_range end {end} exceeds buffer capacity {}",
                self.len
            );
        }
        if count == 0 {
            return Ok(());
        }
        let bytes = count * std::mem::size_of::<T>();
        // SAFETY: `offset + count <= self.len` was verified above, so `ptr.add(offset)`
        // stays strictly within the device allocation.
        let dst_ptr = unsafe { self.ptr.add(offset).cast::<c_void>() };
        // SAFETY: `dst_ptr` points to `bytes` valid writable bytes inside `self`.
        let code = unsafe { ffi::qwen35_cuda_memset(dst_ptr, 0, bytes, stream.raw()) };
        check_cuda(code, "qwen35_cuda_memset")
    }

    /// Asynchronously copy `src` from host into the start of this buffer.
    ///
    /// # Errors
    /// Returns an error if `src.len() > self.len()` or the CUDA copy fails.
    pub fn copy_from_host(&mut self, src: &[T], stream: &Q35Stream) -> Result<()> {
        if src.len() > self.len {
            bail!("H2D copy overflow: src={} > dst={}", src.len(), self.len);
        }
        let bytes = std::mem::size_of_val(src);
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Destination has capacity >= `bytes`; source slice is valid for `bytes`.
        let code = unsafe {
            ffi::qwen35_cuda_memcpy_h2d(
                self.ptr.cast::<c_void>(),
                src.as_ptr().cast::<c_void>(),
                bytes,
                stream.raw(),
            )
        };
        check_cuda(code, "qwen35_cuda_memcpy_h2d")
    }

    /// Asynchronously copy raw bytes from host into the start of this buffer.
    ///
    /// # Errors
    /// Returns an error if `src.len() > self.byte_len()` or the CUDA copy fails.
    pub fn copy_from_bytes(&mut self, src: &[u8], stream: &Q35Stream) -> Result<()> {
        let cap = self.byte_len();
        if src.len() > cap {
            bail!("H2D byte copy overflow: src={} > dst={cap}", src.len());
        }
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: Destination has capacity >= `src.len()`; source slice is valid.
        let code = unsafe {
            ffi::qwen35_cuda_memcpy_h2d(
                self.ptr.cast::<c_void>(),
                src.as_ptr().cast::<c_void>(),
                src.len(),
                stream.raw(),
            )
        };
        check_cuda(code, "qwen35_cuda_memcpy_h2d_bytes")
    }

    /// High-bandwidth staged copy of pageable/mmap host bytes into device memory using
    /// double-buffered pinned host staging.
    ///
    /// # Errors
    /// Returns an error if `src.len() > self.byte_len()` or the CUDA copy fails.
    pub fn copy_from_bytes_staged(&mut self, src: &[u8], stream: &Q35Stream) -> Result<()> {
        let cap = self.byte_len();
        if src.len() > cap {
            bail!("H2D staged byte copy overflow: src={} > dst={cap}", src.len());
        }
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: Destination has capacity >= `src.len()`; source slice is valid for `src.len()`.
        let code = unsafe {
            ffi::qwen35_cuda_memcpy_h2d_staged(
                self.ptr.cast::<c_void>(),
                src.as_ptr().cast::<c_void>(),
                src.len(),
                stream.raw(),
            )
        };
        check_cuda(code, "qwen35_cuda_memcpy_h2d_staged")
    }

    /// Asynchronously copy from this buffer into host slice `dst`.
    ///
    /// # Errors
    /// Returns an error if `dst.len() > self.len()` or the CUDA copy fails.
    pub fn copy_to_host(&self, dst: &mut [T], stream: &Q35Stream) -> Result<()> {
        if dst.len() > self.len {
            bail!("D2H copy overflow: dst={} > src={}", dst.len(), self.len);
        }
        let bytes = std::mem::size_of_val(dst);
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Source has >= `bytes` valid device bytes; `dst` is valid for `bytes`.
        let code = unsafe {
            ffi::qwen35_cuda_memcpy_d2h(
                dst.as_mut_ptr().cast::<c_void>(),
                self.ptr.cast::<c_void>(),
                bytes,
                stream.raw(),
            )
        };
        check_cuda(code, "qwen35_cuda_memcpy_d2h")
    }

    /// Asynchronously copy `count` elements from another device buffer on `stream`.
    ///
    /// # Errors
    /// Returns an error if `count` exceeds either buffer length or the CUDA copy fails.
    pub fn copy_from_device(&mut self, src: &Self, count: usize, stream: &Q35Stream) -> Result<()> {
        if count > src.len || count > self.len {
            bail!(
                "D2D copy overflow: count={count}, src={}, dst={}",
                src.len,
                self.len
            );
        }
        let bytes = count * std::mem::size_of::<T>();
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Both buffers contain at least `bytes` valid device bytes.
        let code = unsafe {
            ffi::qwen35_cuda_memcpy_d2d(
                self.ptr.cast::<c_void>(),
                src.ptr.cast::<c_void>(),
                bytes,
                stream.raw(),
            )
        };
        check_cuda(code, "qwen35_cuda_memcpy_d2d")
    }

    /// Asynchronously copy `count` elements from `src[src_offset..]` to `self[dst_offset..]`.
    ///
    /// # Errors
    /// Returns an error if either slice range exceeds buffer capacity or the CUDA copy fails.
    pub fn copy_range_from_device(
        &mut self,
        dst_offset: usize,
        src: &Self,
        src_offset: usize,
        count: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        let dst_end = dst_offset
            .checked_add(count)
            .ok_or_else(|| anyhow::anyhow!("D2D dst range overflow"))?;
        let src_end = src_offset
            .checked_add(count)
            .ok_or_else(|| anyhow::anyhow!("D2D src range overflow"))?;
        if dst_end > self.len || src_end > src.len {
            bail!(
                "D2D range copy overflow: dst=[{dst_offset}..{dst_end})/{}, src=[{src_offset}..{src_end})/{}",
                self.len,
                src.len
            );
        }
        let bytes = count * std::mem::size_of::<T>();
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: `dst_offset < dst_end <= self.len`, so destination pointer stays in-bounds.
        let dst_ptr = unsafe { self.ptr.add(dst_offset) };
        // SAFETY: `src_offset < src_end <= src.len`, so source pointer stays in-bounds.
        let src_ptr = unsafe { src.ptr.add(src_offset) };
        // SAFETY: Both pointer ranges are verified valid for `bytes` bytes.
        let code = unsafe {
            ffi::qwen35_cuda_memcpy_d2d(
                dst_ptr.cast::<c_void>(),
                src_ptr.cast::<c_void>(),
                bytes,
                stream.raw(),
            )
        };
        check_cuda(code, "qwen35_cuda_memcpy_d2d_range")
    }

    /// Copy disjoint regions of one device allocation.
    pub(crate) fn copy_within_device(
        &mut self,
        source: std::ops::Range<usize>,
        dst: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        let count = source.end.checked_sub(source.start).context("invalid D2D source range")?;
        let dst_end = dst.checked_add(count).context("D2D destination overflow")?;
        anyhow::ensure!(
            source.end <= self.len && dst_end <= self.len
                && (source.end <= dst || dst_end <= source.start),
            "D2D ranges must be in bounds and disjoint"
        );
        if count == 0 {
            return Ok(());
        }
        let base = self.as_mut_ptr();
        // SAFETY: Both ranges are disjoint slices of this device allocation,
        // which stays live for the stream operation.
        let code = unsafe {
            ffi::qwen35_cuda_memcpy_d2d(
                base.wrapping_add(dst).cast(),
                base.wrapping_add(source.start).cast(),
                count * size_of::<T>(),
                stream.raw(),
            )
        };
        check_cuda(code, "qwen35_cuda_memcpy_d2d_within")
    }
}

impl<T: Copy> Drop for Q35Buf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `qwen35_cuda_malloc` and is freed once.
            let _ = unsafe { ffi::qwen35_cuda_free(self.ptr.cast::<c_void>()) };
        }
    }
}

// ---------------------------------------------------------------------------
// Safe Typed Kernel Launch Wrappers
// ---------------------------------------------------------------------------

/// Compute required scratch bytes for internal `Q8_1_F32` quantized activations `[m, k]`.
///
/// # Errors
/// Returns an error if `m` or `k` exceeds `i32::MAX`.
pub fn q8_1_bytes(m: usize, k: usize) -> Result<usize> {
    let m_i = to_i32(m, "m")?;
    let k_i = to_i32(k, "k")?;
    // SAFETY: Pure arithmetic helper with no pointer dereferences.
    Ok(unsafe { ffi::qwen35_q8_1_bytes(m_i, k_i) })
}

/// Quantize FP32 activations `x[m, k]` into internal `Q8_1_F32` blocks in `out_q8`.
///
/// # Errors
/// Returns an error if buffer sizes are insufficient, `k % 32 != 0`, or the kernel fails.
pub fn quantize_q8_1(
    x: &Q35Buf<f32>,
    out_q8: &mut Q35Buf<u8>,
    m: usize,
    k: usize,
    stream: &Q35Stream,
) -> Result<()> {
    let need = q8_1_bytes(m, k)?;
    if x.len() < m * k || out_q8.len() < need {
        bail!("quantize_q8_1 buffer too small");
    }
    let m_i = to_i32(m, "m")?;
    let k_i = to_i32(k, "k")?;
    // SAFETY: Buffer lengths verified above; stream is live.
    let code = unsafe {
        ffi::qwen35_quantize_q8_1(
            x.as_ptr(),
            out_q8.as_mut_ptr().cast::<c_void>(),
            m_i,
            k_i,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_quantize_q8_1")
}

/// Decode GEMV (`m` in 1..=64) for `Q5_K` weight matrix `[n, k]` and pre-quantized `Q8_1_F32` input.
///
/// # Errors
/// Returns an error on invalid dimensions, undersized buffers, or CUDA failure.
pub fn gemv_q5k_q8_1(
    w_q5k: &Q35Buf<u8>,
    x_q8: &Q35Buf<u8>,
    y: &mut Q35Buf<f32>,
    m: usize,
    n: usize,
    k: usize,
    stream: &Q35Stream,
) -> Result<()> {
    if !(1..=64).contains(&m) || !k.is_multiple_of(QK_K) {
        bail!("gemv_q5k_q8_1 requires m in 1..=64 and k % 256 == 0 (got m={m}, k={k})");
    }
    let w_need = n * (k / QK_K) * BLOCK_Q5_K_BYTES;
    let x_need = q8_1_bytes(m, k)?;
    if w_q5k.len() < w_need || x_q8.len() < x_need || y.len() < m * n {
        bail!("gemv_q5k_q8_1 buffer too small");
    }
    let m_i = to_i32(m, "m")?;
    let n_i = to_i32(n, "n")?;
    let k_i = to_i32(k, "k")?;
    // SAFETY: All device buffer capacities and dimensions verified above.
    let code = unsafe {
        ffi::qwen35_gemv_q5k_q8_1(
            w_q5k.as_ptr().cast::<c_void>(),
            x_q8.as_ptr().cast::<c_void>(),
            y.as_mut_ptr(),
            m_i,
            n_i,
            k_i,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_gemv_q5k_q8_1")
}

/// Decode GEMV (`m` in 1..=64) for `Q6_K` weight matrix `[n, k]` and pre-quantized `Q8_1_F32` input.
///
/// # Errors
/// Returns an error on invalid dimensions, undersized buffers, or CUDA failure.
pub fn gemv_q6k_q8_1(
    w_q6k: &Q35Buf<u8>,
    x_q8: &Q35Buf<u8>,
    y: &mut Q35Buf<f32>,
    m: usize,
    n: usize,
    k: usize,
    stream: &Q35Stream,
) -> Result<()> {
    if !(1..=64).contains(&m) || !k.is_multiple_of(QK_K) {
        bail!("gemv_q6k_q8_1 requires m in 1..=64 and k % 256 == 0 (got m={m}, k={k})");
    }
    let w_need = n * (k / QK_K) * BLOCK_Q6_K_BYTES;
    let x_need = q8_1_bytes(m, k)?;
    if w_q6k.len() < w_need || x_q8.len() < x_need || y.len() < m * n {
        bail!("gemv_q6k_q8_1 buffer too small");
    }
    let m_i = to_i32(m, "m")?;
    let n_i = to_i32(n, "n")?;
    let k_i = to_i32(k, "k")?;
    // SAFETY: All device buffer capacities and dimensions verified above.
    let code = unsafe {
        ffi::qwen35_gemv_q6k_q8_1(
            w_q6k.as_ptr().cast::<c_void>(),
            x_q8.as_ptr().cast::<c_void>(),
            y.as_mut_ptr(),
            m_i,
            n_i,
            k_i,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_gemv_q6k_q8_1")
}

/// Fused dual-projection `SwiGLU` decode GEMV (`silu(W_gate @ x) * (W_up @ x)`) for `Q5_K` weights.
///
/// # Errors
/// Returns an error on invalid dimensions, undersized buffers, or CUDA failure.
#[expect(
    clippy::too_many_arguments,
    reason = "CUDA kernel launch requires explicit tensor buffers and shape arguments"
)]
pub fn gemv_q5k_gate_up_swiglu(
    w_gate_q5k: &Q35Buf<u8>,
    w_up_q5k: &Q35Buf<u8>,
    x_q8: &Q35Buf<u8>,
    out: &mut Q35Buf<f32>,
    m: usize,
    n: usize,
    k: usize,
    stream: &Q35Stream,
) -> Result<()> {
    if !(1..=4).contains(&m) || !k.is_multiple_of(QK_K) {
        bail!("gemv_q5k_gate_up_swiglu requires m in 1..=4 and k % 256 == 0");
    }
    let w_need = n * (k / QK_K) * BLOCK_Q5_K_BYTES;
    let x_need = q8_1_bytes(m, k)?;
    if w_gate_q5k.len() < w_need
        || w_up_q5k.len() < w_need
        || x_q8.len() < x_need
        || out.len() < m * n
    {
        bail!("gemv_q5k_gate_up_swiglu buffer too small");
    }
    let m_i = to_i32(m, "m")?;
    let n_i = to_i32(n, "n")?;
    let k_i = to_i32(k, "k")?;
    // SAFETY: All device buffer capacities and dimensions verified above.
    let code = unsafe {
        ffi::qwen35_gemv_q5k_gate_up_swiglu(
            w_gate_q5k.as_ptr().cast::<c_void>(),
            w_up_q5k.as_ptr().cast::<c_void>(),
            x_q8.as_ptr().cast::<c_void>(),
            out.as_mut_ptr(),
            m_i,
            n_i,
            k_i,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_gemv_q5k_gate_up_swiglu")
}

/// Look up `m` token embeddings from a `Q5_K` embedding table into FP32 `out[m, d]`.
///
/// # Errors
/// Returns an error if `d % 256 != 0`, buffers are undersized, or CUDA launch fails.
pub fn embed_q5k_f32(
    embed_q5k: &Q35Buf<u8>,
    token_ids: &Q35Buf<i32>,
    out: &mut Q35Buf<f32>,
    m: usize,
    d: usize,
    stream: &Q35Stream,
) -> Result<()> {
    if !d.is_multiple_of(QK_K) || token_ids.len() < m || out.len() < m * d {
        bail!("embed_q5k_f32 invalid dimensions or buffer too small");
    }
    let m_i = to_i32(m, "m")?;
    let d_i = to_i32(d, "d")?;
    // SAFETY: Output and token index buffers verified above; embed table owned by caller.
    let code = unsafe {
        ffi::qwen35_embed_q5k_f32(
            embed_q5k.as_ptr().cast::<c_void>(),
            token_ids.as_ptr(),
            out.as_mut_ptr(),
            m_i,
            d_i,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_embed_q5k_f32")
}

/// Unified `Q5_K` linear projection: `output[m, n] = input[m, k] @ W[n, k]^T`.
///
/// Dispatches to SM121 `__dp4a` GEMV for `m <= 4` and tiled BF16 dequant + cuBLASLt
/// Tensor Core GEMM for `m > 4`.
///
/// # Errors
/// Returns an error on invalid dimensions, insufficient scratch, or CUDA failure.
#[expect(
    clippy::too_many_arguments,
    reason = "CUDA GEMM dispatch requires explicit weight, activation, output, scratch, and dims"
)]
pub fn gemm_q5k_f32(
    w_q5k: &Q35Buf<u8>,
    input: &Q35Buf<f32>,
    output: &mut Q35Buf<f32>,
    scratch: &mut Q35Buf<u8>,
    m: usize,
    n: usize,
    k: usize,
    stream: &Q35Stream,
) -> Result<()> {
    if !k.is_multiple_of(QK_K) {
        bail!("gemm_q5k_f32 requires k % 256 == 0 (got k={k})");
    }
    let w_need = n * (k / QK_K) * BLOCK_Q5_K_BYTES;
    if w_q5k.len() < w_need || input.len() < m * k || output.len() < m * n {
        bail!("gemm_q5k_f32 buffer too small");
    }
    let m_i = to_i32(m, "m")?;
    let n_i = to_i32(n, "n")?;
    let k_i = to_i32(k, "k")?;
    // SAFETY: All buffer sizes verified above; scratch size is validated inside the C wrapper.
    let code = unsafe {
        ffi::qwen35_gemm_q5k_f32(
            w_q5k.as_ptr().cast::<c_void>(),
            input.as_ptr(),
            output.as_mut_ptr(),
            scratch.as_mut_ptr().cast::<c_void>(),
            scratch.len(),
            m_i,
            n_i,
            k_i,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_gemm_q5k_f32")
}

/// Unified `Q6_K` linear projection: `output[m, n] = input[m, k] @ W[n, k]^T`.
///
/// # Errors
/// Returns an error on invalid dimensions, insufficient scratch, or CUDA failure.
#[expect(
    clippy::too_many_arguments,
    reason = "CUDA GEMM dispatch requires explicit weight, activation, output, scratch, and dims"
)]
pub fn gemm_q6k_f32(
    w_q6k: &Q35Buf<u8>,
    input: &Q35Buf<f32>,
    output: &mut Q35Buf<f32>,
    scratch: &mut Q35Buf<u8>,
    m: usize,
    n: usize,
    k: usize,
    stream: &Q35Stream,
) -> Result<()> {
    if !k.is_multiple_of(QK_K) {
        bail!("gemm_q6k_f32 requires k % 256 == 0 (got k={k})");
    }
    let w_need = n * (k / QK_K) * BLOCK_Q6_K_BYTES;
    if w_q6k.len() < w_need || input.len() < m * k || output.len() < m * n {
        bail!("gemm_q6k_f32 buffer too small");
    }
    let m_i = to_i32(m, "m")?;
    let n_i = to_i32(n, "n")?;
    let k_i = to_i32(k, "k")?;
    // SAFETY: All buffer sizes verified above; scratch size is validated inside the C wrapper.
    let code = unsafe {
        ffi::qwen35_gemm_q6k_f32(
            w_q6k.as_ptr().cast::<c_void>(),
            input.as_ptr(),
            output.as_mut_ptr(),
            scratch.as_mut_ptr().cast::<c_void>(),
            scratch.len(),
            m_i,
            n_i,
            k_i,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_gemm_q6k_f32")
}

/// Convert `n_elems` FP32 activations into packed `BF16` (`u16`) elements.
///
/// # Errors
/// Returns an error if buffers are undersized or the CUDA launch fails.
pub fn f32_to_bf16(
    src: &Q35Buf<f32>,
    dst_bf16: &mut Q35Buf<u16>,
    n_elems: usize,
    stream: &Q35Stream,
) -> Result<()> {
    if n_elems == 0 {
        return Ok(());
    }
    if src.len() < n_elems || dst_bf16.len() < n_elems {
        bail!("f32_to_bf16 buffer too small");
    }
    let n_i = to_i32(n_elems, "n_elems")?;
    // SAFETY: Input and output capacities verified above.
    let code = unsafe { ffi::qwen35_f32_to_bf16(src.as_ptr(), dst_bf16.as_mut_ptr(), n_i, stream.raw()) };
    check_cuda(code, "qwen35_f32_to_bf16")
}

/// Fused `out_bf16[i] = bf16(silu(gate[i]) * up[i])` for FFN prefill.
///
/// # Errors
/// Returns an error if buffers are undersized or the CUDA launch fails.
pub fn swiglu_to_bf16(
    gate: &Q35Buf<f32>,
    up: &Q35Buf<f32>,
    out_bf16: &mut Q35Buf<u16>,
    n_elems: usize,
    stream: &Q35Stream,
) -> Result<()> {
    if n_elems == 0 {
        return Ok(());
    }
    if gate.len() < n_elems || up.len() < n_elems || out_bf16.len() < n_elems {
        bail!("swiglu_to_bf16 buffer too small");
    }
    let n_i = to_i32(n_elems, "n_elems")?;
    // SAFETY: Gate, up, and BF16 output buffer sizes verified above.
    let code = unsafe {
        ffi::qwen35_swiglu_to_bf16(
            gate.as_ptr(),
            up.as_ptr(),
            out_bf16.as_mut_ptr(),
            n_i,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_swiglu_to_bf16")
}

/// Pre-converted `BF16` activation `Q5_K` GEMM: `output[m, n] = x_bf16[m, k] @ W[n, k]^T`.
///
/// # Errors
/// Returns an error on invalid dimensions, insufficient weight scratch, or CUDA failure.
#[expect(
    clippy::too_many_arguments,
    reason = "CUDA BF16-input GEMM requires weight, BF16 input, output, weight scratch, and dims"
)]
pub fn gemm_q5k_bf16_in(
    w_q5k: &Q35Buf<u8>,
    x_bf16: &Q35Buf<u16>,
    output: &mut Q35Buf<f32>,
    w_scratch: &mut Q35Buf<u8>,
    m: usize,
    n: usize,
    k: usize,
    stream: &Q35Stream,
) -> Result<()> {
    if !k.is_multiple_of(QK_K) {
        bail!("gemm_q5k_bf16_in requires k % 256 == 0 (got k={k})");
    }
    let w_need = n * (k / QK_K) * BLOCK_Q5_K_BYTES;
    if w_q5k.len() < w_need || x_bf16.len() < m * k || output.len() < m * n {
        bail!("gemm_q5k_bf16_in buffer too small");
    }
    let m_i = to_i32(m, "m")?;
    let n_i = to_i32(n, "n")?;
    let k_i = to_i32(k, "k")?;
    // SAFETY: Buffer lengths verified above; scratch size checked inside C wrapper.
    let code = unsafe {
        ffi::qwen35_gemm_q5k_bf16_in(
            w_q5k.as_ptr().cast::<c_void>(),
            x_bf16.as_ptr(),
            output.as_mut_ptr(),
            w_scratch.as_mut_ptr().cast::<c_void>(),
            w_scratch.len(),
            m_i,
            n_i,
            k_i,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_gemm_q5k_bf16_in")
}

/// Pre-converted `BF16` activation `Q6_K` GEMM: `output[m, n] = x_bf16[m, k] @ W[n, k]^T`.
///
/// # Errors
/// Returns an error on invalid dimensions, insufficient weight scratch, or CUDA failure.
#[expect(
    clippy::too_many_arguments,
    reason = "CUDA BF16-input GEMM requires weight, BF16 input, output, weight scratch, and dims"
)]
pub fn gemm_q6k_bf16_in(
    w_q6k: &Q35Buf<u8>,
    x_bf16: &Q35Buf<u16>,
    output: &mut Q35Buf<f32>,
    w_scratch: &mut Q35Buf<u8>,
    m: usize,
    n: usize,
    k: usize,
    stream: &Q35Stream,
) -> Result<()> {
    if !k.is_multiple_of(QK_K) {
        bail!("gemm_q6k_bf16_in requires k % 256 == 0 (got k={k})");
    }
    let w_need = n * (k / QK_K) * BLOCK_Q6_K_BYTES;
    if w_q6k.len() < w_need || x_bf16.len() < m * k || output.len() < m * n {
        bail!("gemm_q6k_bf16_in buffer too small");
    }
    let m_i = to_i32(m, "m")?;
    let n_i = to_i32(n, "n")?;
    let k_i = to_i32(k, "k")?;
    // SAFETY: Buffer lengths verified above; scratch size checked inside C wrapper.
    let code = unsafe {
        ffi::qwen35_gemm_q6k_bf16_in(
            w_q6k.as_ptr().cast::<c_void>(),
            x_bf16.as_ptr(),
            output.as_mut_ptr(),
            w_scratch.as_mut_ptr().cast::<c_void>(),
            w_scratch.len(),
            m_i,
            n_i,
            k_i,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_gemm_q6k_bf16_in")
}

/// Release temporary double-buffered pinned staging memory after model weight loading.
///
/// # Errors
/// Returns an error if CUDA cleanup fails.
pub fn release_upload_staging() -> Result<()> {
    // SAFETY: Caller has synchronized the upload stream before releasing staging memory.
    let code = unsafe { ffi::qwen35_cuda_release_upload_staging() };
    check_cuda(code, "qwen35_cuda_release_upload_staging")
}

/// Fused FP32 `RMSNorm` + `Q8_1_F32` quantization (`d % 32 == 0`).
///
/// # Errors
/// Returns an error if buffers are undersized, `d % 32 != 0`, or the CUDA launch fails.
pub fn rmsnorm_q8_1_f32(
    x: &Q35Buf<f32>,
    weight: &Q35Buf<f32>,
    out_q8: &mut Q35Buf<u8>,
    m: usize,
    d: usize,
    eps: f32,
    stream: &Q35Stream,
) -> Result<()> {
    let need = q8_1_bytes(m, d)?;
    if x.len() < m * d || weight.len() < d || out_q8.len() < need {
        bail!("rmsnorm_q8_1_f32 buffer too small");
    }
    let m_i = to_i32(m, "m")?;
    let d_i = to_i32(d, "d")?;
    // SAFETY: All device buffer capacities verified above.
    let code = unsafe {
        ffi::qwen35_rmsnorm_q8_1_f32(
            x.as_ptr(),
            weight.as_ptr(),
            out_q8.as_mut_ptr().cast::<c_void>(),
            m_i,
            d_i,
            eps,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_rmsnorm_q8_1_f32")
}

/// Fused residual add (`x_inout += residual`) + `RMSNorm` + `Q8_1_F32` quantization (`d % 32 == 0`).
///
/// # Errors
/// Returns an error if buffers are undersized, `d % 32 != 0`, or the CUDA launch fails.
#[expect(
    clippy::too_many_arguments,
    reason = "Fused residual-add + RMSNorm + Q8_1 quant requires x_inout, residual, weight, output, shape, eps, and stream"
)]
pub fn residual_add_rmsnorm_q8_1_f32(
    x_inout: &mut Q35Buf<f32>,
    residual: &Q35Buf<f32>,
    weight: &Q35Buf<f32>,
    out_q8: &mut Q35Buf<u8>,
    m: usize,
    d: usize,
    eps: f32,
    stream: &Q35Stream,
) -> Result<()> {
    let need = q8_1_bytes(m, d)?;
    if x_inout.len() < m * d || residual.len() < m * d || weight.len() < d || out_q8.len() < need {
        bail!("residual_add_rmsnorm_q8_1_f32 buffer too small");
    }
    let m_i = to_i32(m, "m")?;
    let d_i = to_i32(d, "d")?;
    // SAFETY: All device buffer capacities verified above.
    let code = unsafe {
        ffi::qwen35_residual_add_rmsnorm_q8_1_f32(
            x_inout.as_mut_ptr(),
            residual.as_ptr(),
            weight.as_ptr(),
            out_q8.as_mut_ptr().cast::<c_void>(),
            m_i,
            d_i,
            eps,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_residual_add_rmsnorm_q8_1_f32")
}

/// FP32 `RMSNorm` using raw GGUF weight directly (`eps = 1e-6`).
///
/// # Errors
/// Returns an error if buffers are undersized or the CUDA launch fails.
pub fn rmsnorm_f32(
    x: &Q35Buf<f32>,
    weight: &Q35Buf<f32>,
    out: &mut Q35Buf<f32>,
    m: usize,
    d: usize,
    eps: f32,
    stream: &Q35Stream,
) -> Result<()> {
    if x.len() < m * d || weight.len() < d || out.len() < m * d {
        bail!("rmsnorm_f32 buffer too small");
    }
    let m_i = to_i32(m, "m")?;
    let d_i = to_i32(d, "d")?;
    // SAFETY: All device buffer sizes verified above.
    let code = unsafe {
        ffi::qwen35_rmsnorm_f32(
            x.as_ptr(),
            weight.as_ptr(),
            out.as_mut_ptr(),
            m_i,
            d_i,
            eps,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_rmsnorm_f32")
}

/// Fused MTP concat + double `RMSNorm`: writes `[rmsnorm(e, enorm_w); rmsnorm(h, hnorm_w)]`
/// into `out_2d[m, 2 * d]`.
///
/// # Errors
/// Returns an error if buffers are undersized or the CUDA launch fails.
#[expect(
    clippy::too_many_arguments,
    reason = "Fused MTP concat-norm takes embedding, hidden state, both norm weights, output, dims, eps, and stream"
)]
pub fn mtp_concat_norm_f32(
    e_f32: &Q35Buf<f32>,
    h_f32: &Q35Buf<f32>,
    enorm_w: &Q35Buf<f32>,
    hnorm_w: &Q35Buf<f32>,
    out_2d: &mut Q35Buf<f32>,
    m: usize,
    d: usize,
    eps: f32,
    stream: &Q35Stream,
) -> Result<()> {
    let md = m * d;
    if e_f32.len() < md
        || h_f32.len() < md
        || enorm_w.len() < d
        || hnorm_w.len() < d
        || out_2d.len() < 2 * md
    {
        bail!("mtp_concat_norm_f32 buffer too small");
    }
    let m_i = to_i32(m, "m")?;
    let d_i = to_i32(d, "d")?;
    // SAFETY: All device buffer sizes verified above.
    let code = unsafe {
        ffi::qwen35_mtp_concat_norm_f32(
            e_f32.as_ptr(),
            h_f32.as_ptr(),
            enorm_w.as_ptr(),
            hnorm_w.as_ptr(),
            out_2d.as_mut_ptr(),
            m_i,
            d_i,
            eps,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_mtp_concat_norm_f32")
}

/// 4-tap depthwise causal `Conv1D` + `SiLU` with rolling `[3, c]` state update.
///
/// # Errors
/// Returns an error if buffers are undersized or the CUDA launch fails.
pub fn causal_conv1d_silu_f32(
    x: &Q35Buf<f32>,
    weight: &Q35Buf<f32>,
    conv_state: &mut Q35Buf<f32>,
    out: &mut Q35Buf<f32>,
    m: usize,
    c: usize,
    stream: &Q35Stream,
) -> Result<()> {
    if x.len() < m * c || weight.len() < c * 4 || conv_state.len() < 3 * c || out.len() < m * c {
        bail!("causal_conv1d_silu_f32 buffer too small");
    }
    let m_i = to_i32(m, "m")?;
    let c_i = to_i32(c, "c")?;
    // SAFETY: All device buffer sizes verified above.
    let code = unsafe {
        ffi::qwen35_causal_conv1d_silu_f32(
            x.as_ptr(),
            weight.as_ptr(),
            conv_state.as_mut_ptr(),
            out.as_mut_ptr(),
            m_i,
            c_i,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_causal_conv1d_silu_f32")
}

/// Prepare packed `[m, conv_dim]` `conv_out` Q/K slices (in-place L2-norm) and GDN `gate`/`beta`.
///
/// # Errors
/// Returns an error if buffers are undersized or the CUDA launch fails.
#[expect(
    clippy::too_many_arguments,
    reason = "GDN prep fuses Q/K L2-norm with alpha/beta/dt_bias/ssm_a gating"
)]
pub fn gdn_prep_packed_f32(
    conv_qkv: &mut Q35Buf<f32>,
    alpha_raw: &Q35Buf<f32>,
    beta_raw: &Q35Buf<f32>,
    dt_bias: &Q35Buf<f32>,
    ssm_a: &Q35Buf<f32>,
    gate_out: &mut Q35Buf<f32>,
    beta_out: &mut Q35Buf<f32>,
    m: usize,
    key_heads: usize,
    value_heads: usize,
    head_dim: usize,
    eps: f32,
    stream: &Q35Stream,
) -> Result<()> {
    let qk_dim = key_heads * head_dim;
    let conv_dim = 2 * qk_dim + value_heads * head_dim;
    if conv_qkv.len() < m * conv_dim
        || alpha_raw.len() < m * value_heads
        || beta_raw.len() < m * value_heads
        || dt_bias.len() < value_heads
        || ssm_a.len() < value_heads
        || gate_out.len() < m * value_heads
        || beta_out.len() < m * value_heads
    {
        bail!("gdn_prep_packed_f32 buffer too small");
    }
    let m_i = to_i32(m, "m")?;
    let key_heads_i = to_i32(key_heads, "key_heads")?;
    let val_heads_i = to_i32(value_heads, "value_heads")?;
    let hd_i = to_i32(head_dim, "head_dim")?;
    let stride_i = to_i32(conv_dim, "conv_dim")?;
    let q_ptr = conv_qkv.as_mut_ptr();
    // SAFETY: `qk_dim < conv_dim <= conv_qkv.len()`, so offset stays strictly in-bounds.
    let k_ptr = unsafe { q_ptr.add(qk_dim) };
    // SAFETY: All buffer capacities verified above; Q and K regions are disjoint per token.
    let code = unsafe {
        ffi::qwen35_gdn_prep_f32(
            q_ptr,
            k_ptr,
            alpha_raw.as_ptr(),
            beta_raw.as_ptr(),
            dt_bias.as_ptr(),
            ssm_a.as_ptr(),
            gate_out.as_mut_ptr(),
            beta_out.as_mut_ptr(),
            m_i,
            key_heads_i,
            val_heads_i,
            hd_i,
            stride_i,
            eps,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_gdn_prep_f32")
}

/// Run Gated `DeltaNet` recurrence directly on packed `[m, conv_dim]` `conv_qkv`.
///
/// Updates `state` (`[value_heads, head_dim, head_dim]` transposed) in-place and writes
/// `out` (`[m, value_heads, head_dim]`).
///
/// # Errors
/// Returns an error if buffers are undersized or the CUDA launch fails.
#[expect(
    clippy::too_many_arguments,
    reason = "GDN recurrence takes QKV, gate, beta, recurrent state, output, and head dims"
)]
pub fn gated_delta_net_packed_f32(
    conv_qkv: &Q35Buf<f32>,
    gate: &Q35Buf<f32>,
    beta: &Q35Buf<f32>,
    state: &mut Q35Buf<f32>,
    out: &mut Q35Buf<f32>,
    m: usize,
    key_heads: usize,
    value_heads: usize,
    head_dim: usize,
    stream: &Q35Stream,
) -> Result<()> {
    let qk_dim = key_heads * head_dim;
    let v_dim = value_heads * head_dim;
    let conv_dim = 2 * qk_dim + v_dim;
    if conv_qkv.len() < m * conv_dim
        || gate.len() < m * value_heads
        || beta.len() < m * value_heads
        || state.len() < value_heads * head_dim * head_dim
        || out.len() < m * v_dim
    {
        bail!("gated_delta_net_packed_f32 buffer too small");
    }
    let m_i = to_i32(m, "m")?;
    let key_heads_i = to_i32(key_heads, "key_heads")?;
    let val_heads_i = to_i32(value_heads, "value_heads")?;
    let hd_i = to_i32(head_dim, "head_dim")?;
    let stride_i = to_i32(conv_dim, "conv_dim")?;
    let q_ptr = conv_qkv.as_ptr();
    // SAFETY: `qk_dim < conv_dim <= conv_qkv.len()`, so offset stays in-bounds.
    let k_ptr = unsafe { q_ptr.add(qk_dim) };
    // SAFETY: `2 * qk_dim < conv_dim <= conv_qkv.len()`, so offset stays in-bounds.
    let v_ptr = unsafe { q_ptr.add(2 * qk_dim) };
    // SAFETY: All device buffer sizes verified above.
    let code = unsafe {
        ffi::qwen35_gated_delta_net_f32(
            q_ptr,
            k_ptr,
            v_ptr,
            gate.as_ptr(),
            beta.as_ptr(),
            state.as_mut_ptr(),
            out.as_mut_ptr(),
            m_i,
            key_heads_i,
            val_heads_i,
            hd_i,
            stride_i,
            stride_i,
            stride_i,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_gated_delta_net_f32")
}

/// Per-head `RMSNorm` multiplied by `silu(z)` (`[m, n_heads, head_dim]`).
///
/// # Errors
/// Returns an error if buffers are undersized or the CUDA launch fails.
#[expect(
    clippy::too_many_arguments,
    reason = "Gated RMSNorm requires x, weight, gate z, output, shape, eps, and stream"
)]
pub fn gated_rmsnorm_silu_f32(
    x: &Q35Buf<f32>,
    weight: &Q35Buf<f32>,
    z: &Q35Buf<f32>,
    out: &mut Q35Buf<f32>,
    m: usize,
    n_heads: usize,
    head_dim: usize,
    eps: f32,
    stream: &Q35Stream,
) -> Result<()> {
    let total = m * n_heads * head_dim;
    if x.len() < total || weight.len() < head_dim || z.len() < total || out.len() < total {
        bail!("gated_rmsnorm_silu_f32 buffer too small");
    }
    let m_i = to_i32(m, "m")?;
    let nh_i = to_i32(n_heads, "n_heads")?;
    let hd_i = to_i32(head_dim, "head_dim")?;
    // SAFETY: All buffer sizes verified above.
    let code = unsafe {
        ffi::qwen35_gated_rmsnorm_silu_f32(
            x.as_ptr(),
            weight.as_ptr(),
            z.as_ptr(),
            out.as_mut_ptr(),
            m_i,
            nh_i,
            hd_i,
            eps,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_gated_rmsnorm_silu_f32")
}

/// Fused per-head `RMSNorm` multiplied by `silu(z)` + direct `Q8_1_F32` quantization (`head_dim == 128`).
///
/// # Errors
/// Returns an error if buffers are undersized, `head_dim != 128`, or the CUDA launch fails.
#[expect(
    clippy::too_many_arguments,
    reason = "Fused gated RMSNorm + Q8_1 quant requires x, weight, gate z, output, shape, eps, and stream"
)]
pub fn gated_rmsnorm_silu_q8_1_f32(
    x: &Q35Buf<f32>,
    weight: &Q35Buf<f32>,
    z: &Q35Buf<f32>,
    out_q8: &mut Q35Buf<u8>,
    m: usize,
    n_heads: usize,
    head_dim: usize,
    eps: f32,
    stream: &Q35Stream,
) -> Result<()> {
    let total = m * n_heads * head_dim;
    let need = q8_1_bytes(m, n_heads * head_dim)?;
    if x.len() < total || weight.len() < head_dim || z.len() < total || out_q8.len() < need {
        bail!("gated_rmsnorm_silu_q8_1_f32 buffer too small");
    }
    let m_i = to_i32(m, "m")?;
    let nh_i = to_i32(n_heads, "n_heads")?;
    let hd_i = to_i32(head_dim, "head_dim")?;
    // SAFETY: All device buffer capacities verified above.
    let code = unsafe {
        ffi::qwen35_gated_rmsnorm_silu_q8_1_f32(
            x.as_ptr(),
            weight.as_ptr(),
            z.as_ptr(),
            out_q8.as_mut_ptr().cast::<c_void>(),
            m_i,
            nh_i,
            hd_i,
            eps,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_gated_rmsnorm_silu_q8_1_f32")
}

/// Configuration for Full Attention Q/gate split, Q/K `RMSNorm`, partial `NeoX` `RoPE`, and KV cache store.
#[derive(Debug, Clone, Copy)]
pub struct FullAttnRopeParams {
    /// Number of tokens in this step (`m = 1` for decode, `m >= 1` for prefill).
    pub m: usize,
    /// Host fallback starting position (used when `d_start_pos` is `None`).
    pub start_pos_host: i32,
    /// Number of query heads (`24`).
    pub n_q_heads: usize,
    /// Number of KV heads (`4`).
    pub n_kv_heads: usize,
    /// Per-head dimension (`256`).
    pub head_dim: usize,
    /// Number of rotated `RoPE` dimensions (`64`).
    pub n_rot: usize,
    /// Maximum context length allocated in the KV cache.
    pub max_ctx: usize,
    /// `RMSNorm` epsilon (`1e-6`).
    pub eps: f32,
    /// `RoPE` base frequency (`1e7`).
    pub freq_base: f32,
}

/// De-interleave `q_gate_in`, apply Q/K `RMSNorm` + partial `NeoX` `RoPE`, and store K/V into FP16 cache.
///
/// # Errors
/// Returns an error if buffers are undersized or the CUDA launch fails.
#[expect(
    clippy::too_many_arguments,
    reason = "Fused attention prep writes Q, gate, K-cache, and V-cache from QG/K/V and norm weights"
)]
pub fn split_q_gate_norm_rope_f32(
    q_gate_in: &Q35Buf<f32>,
    k_in: &Q35Buf<f32>,
    v_in: &Q35Buf<f32>,
    q_norm_w: &Q35Buf<f32>,
    k_norm_w: &Q35Buf<f32>,
    q_out: &mut Q35Buf<f32>,
    gate_out: &mut Q35Buf<f32>,
    k_cache_f16: &mut Q35Buf<u16>,
    v_cache_f16: &mut Q35Buf<u16>,
    d_start_pos: Option<&Q35Buf<i32>>,
    params: FullAttnRopeParams,
    stream: &Q35Stream,
) -> Result<()> {
    let q_elems = params.m * params.n_q_heads * params.head_dim;
    let kv_elems = params.m * params.n_kv_heads * params.head_dim;
    let cache_elems = params.n_kv_heads * params.max_ctx * params.head_dim;
    if q_gate_in.len() < q_elems * 2
        || k_in.len() < kv_elems
        || v_in.len() < kv_elems
        || q_norm_w.len() < params.head_dim
        || k_norm_w.len() < params.head_dim
        || q_out.len() < q_elems
        || gate_out.len() < q_elems
        || k_cache_f16.len() < cache_elems
        || v_cache_f16.len() < cache_elems
    {
        bail!("split_q_gate_norm_rope_f32 buffer too small");
    }
    let d_pos_ptr = d_start_pos.map_or(std::ptr::null(), Q35Buf::as_ptr);
    let m_i = to_i32(params.m, "m")?;
    let nq_i = to_i32(params.n_q_heads, "n_q_heads")?;
    let nkv_i = to_i32(params.n_kv_heads, "n_kv_heads")?;
    let hd_i = to_i32(params.head_dim, "head_dim")?;
    let rot_i = to_i32(params.n_rot, "n_rot")?;
    let ctx_i = to_i32(params.max_ctx, "max_ctx")?;
    // SAFETY: All buffer sizes verified above; `d_pos_ptr` is either valid or NULL.
    let code = unsafe {
        ffi::qwen35_split_q_gate_norm_rope_f32(
            q_gate_in.as_ptr(),
            k_in.as_ptr(),
            v_in.as_ptr(),
            q_norm_w.as_ptr(),
            k_norm_w.as_ptr(),
            q_out.as_mut_ptr(),
            gate_out.as_mut_ptr(),
            k_cache_f16.as_mut_ptr(),
            v_cache_f16.as_mut_ptr(),
            d_pos_ptr,
            params.start_pos_host,
            m_i,
            nq_i,
            nkv_i,
            hd_i,
            rot_i,
            ctx_i,
            params.eps,
            params.freq_base,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_split_q_gate_norm_rope_f32")
}

/// Full GQA decode attention (`m = 1`) with fused `*= sigmoid(gate)` and optional device `d_seq_len`.
///
/// # Errors
/// Returns an error if buffers are undersized or the CUDA launch fails.
#[expect(
    clippy::too_many_arguments,
    reason = "GQA decode requires Q, gate, K/V caches, output, sequence length, and head geometry"
)]
pub fn gqa_attn_decode_f32(
    q: &Q35Buf<f32>,
    gate: &Q35Buf<f32>,
    k_cache_f16: &Q35Buf<u16>,
    v_cache_f16: &Q35Buf<u16>,
    out: &mut Q35Buf<f32>,
    d_seq_len: Option<&Q35Buf<i32>>,
    seq_len_host: i32,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    scale: f32,
    stream: &Q35Stream,
) -> Result<()> {
    let q_elems = n_q_heads * head_dim;
    let cache_elems = n_kv_heads * max_ctx * head_dim;
    if q.len() < q_elems
        || gate.len() < q_elems
        || out.len() < q_elems
        || k_cache_f16.len() < cache_elems
        || v_cache_f16.len() < cache_elems
    {
        bail!("gqa_attn_decode_f32 buffer too small");
    }
    let d_len_ptr = d_seq_len.map_or(std::ptr::null(), Q35Buf::as_ptr);
    let nq_i = to_i32(n_q_heads, "n_q_heads")?;
    let nkv_i = to_i32(n_kv_heads, "n_kv_heads")?;
    let hd_i = to_i32(head_dim, "head_dim")?;
    let ctx_i = to_i32(max_ctx, "max_ctx")?;
    // SAFETY: All buffer sizes verified above; `d_len_ptr` is either valid or NULL.
    let code = unsafe {
        ffi::qwen35_gqa_attn_decode_f32(
            q.as_ptr(),
            gate.as_ptr(),
            k_cache_f16.as_ptr(),
            v_cache_f16.as_ptr(),
            out.as_mut_ptr(),
            d_len_ptr,
            seq_len_host,
            nq_i,
            nkv_i,
            hd_i,
            ctx_i,
            scale,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_gqa_attn_decode_f32")
}

/// Full GQA causal multi-row decode attention (`m` in 1..=4) with optional device `d_start_pos`.
///
/// # Errors
/// Returns an error if buffers are undersized, `m` is out of range, or the CUDA launch fails.
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-row GQA decode requires Q, gate, K/V caches, output, start position, and geometry"
)]
pub fn gqa_attn_decode_multi_f32(
    q: &Q35Buf<f32>,
    gate: &Q35Buf<f32>,
    k_cache_f16: &Q35Buf<u16>,
    v_cache_f16: &Q35Buf<u16>,
    out: &mut Q35Buf<f32>,
    m: usize,
    d_start_pos: Option<&Q35Buf<i32>>,
    start_pos_host: i32,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    scale: f32,
    stream: &Q35Stream,
) -> Result<()> {
    if !(1..=4).contains(&m) {
        bail!("gqa_attn_decode_multi_f32 requires m in 1..=4 (got {m})");
    }
    if let Some(d_sp) = d_start_pos {
        if d_sp.is_empty() {
            bail!("gqa_attn_decode_multi_f32 d_start_pos cannot be empty");
        }
    } else if start_pos_host < 0 || usize::try_from(start_pos_host).unwrap_or(usize::MAX) + m > max_ctx {
        bail!("gqa_attn_decode_multi_f32 start_pos out of range");
    }
    let q_elems = m * n_q_heads * head_dim;
    let cache_elems = n_kv_heads * max_ctx * head_dim;
    if q.len() < q_elems
        || gate.len() < q_elems
        || out.len() < q_elems
        || k_cache_f16.len() < cache_elems
        || v_cache_f16.len() < cache_elems
    {
        bail!("gqa_attn_decode_multi_f32 buffer too small");
    }
    let d_sp_ptr = d_start_pos.map_or(std::ptr::null(), Q35Buf::as_ptr);
    let m_i = to_i32(m, "m")?;
    let nq_i = to_i32(n_q_heads, "n_q_heads")?;
    let nkv_i = to_i32(n_kv_heads, "n_kv_heads")?;
    let hd_i = to_i32(head_dim, "head_dim")?;
    let ctx_i = to_i32(max_ctx, "max_ctx")?;
    // SAFETY: All buffer sizes and position bounds verified above; `d_sp_ptr` is valid or NULL.
    let code = unsafe {
        ffi::qwen35_gqa_attn_decode_multi_f32(
            q.as_ptr(),
            gate.as_ptr(),
            k_cache_f16.as_ptr(),
            v_cache_f16.as_ptr(),
            out.as_mut_ptr(),
            m_i,
            d_sp_ptr,
            start_pos_host,
            nq_i,
            nkv_i,
            hd_i,
            ctx_i,
            scale,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_gqa_attn_decode_multi_f32")
}

/// Full GQA causal prefill attention (`m >= 1`) with fused `*= sigmoid(gate)`.
///
/// # Errors
/// Returns an error if buffers are undersized or the CUDA launch fails.
#[expect(
    clippy::too_many_arguments,
    reason = "GQA prefill requires Q, gate, K/V caches, output, start_pos, and head geometry"
)]
pub fn gqa_attn_prefill_f32(
    q: &Q35Buf<f32>,
    gate: &Q35Buf<f32>,
    k_cache_f16: &Q35Buf<u16>,
    v_cache_f16: &Q35Buf<u16>,
    out: &mut Q35Buf<f32>,
    m: usize,
    start_pos: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    scale: f32,
    stream: &Q35Stream,
) -> Result<()> {
    let q_elems = m * n_q_heads * head_dim;
    let cache_elems = n_kv_heads * max_ctx * head_dim;
    if q.len() < q_elems
        || gate.len() < q_elems
        || out.len() < q_elems
        || k_cache_f16.len() < cache_elems
        || v_cache_f16.len() < cache_elems
        || start_pos + m > max_ctx
    {
        bail!("gqa_attn_prefill_f32 buffer too small or context overflow");
    }
    let m_i = to_i32(m, "m")?;
    let sp_i = to_i32(start_pos, "start_pos")?;
    let nq_i = to_i32(n_q_heads, "n_q_heads")?;
    let nkv_i = to_i32(n_kv_heads, "n_kv_heads")?;
    let hd_i = to_i32(head_dim, "head_dim")?;
    let ctx_i = to_i32(max_ctx, "max_ctx")?;
    // SAFETY: All buffer sizes and context bounds verified above.
    let code = unsafe {
        ffi::qwen35_gqa_attn_prefill_f32(
            q.as_ptr(),
            gate.as_ptr(),
            k_cache_f16.as_ptr(),
            v_cache_f16.as_ptr(),
            out.as_mut_ptr(),
            m_i,
            sp_i,
            nq_i,
            nkv_i,
            hd_i,
            ctx_i,
            scale,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_gqa_attn_prefill_f32")
}

/// Elementwise `out[i] = silu(gate[i]) * up[i]`.
///
/// # Errors
/// Returns an error if buffers are undersized or the CUDA launch fails.
pub fn swiglu_f32(
    gate: &Q35Buf<f32>,
    up: &Q35Buf<f32>,
    out: &mut Q35Buf<f32>,
    n_elems: usize,
    stream: &Q35Stream,
) -> Result<()> {
    if gate.len() < n_elems || up.len() < n_elems || out.len() < n_elems {
        bail!("swiglu_f32 buffer too small");
    }
    let n_i = to_i32(n_elems, "n_elems")?;
    // SAFETY: All buffer sizes verified above.
    let code =
        unsafe { ffi::qwen35_swiglu_f32(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n_i, stream.raw()) };
    check_cuda(code, "qwen35_swiglu_f32")
}

/// Elementwise `out[i] = a[i] + b[i]` (out-of-place).
///
/// # Errors
/// Returns an error if buffers are undersized or the CUDA launch fails.
pub fn residual_add_f32(
    a: &Q35Buf<f32>,
    b: &Q35Buf<f32>,
    out: &mut Q35Buf<f32>,
    n_elems: usize,
    stream: &Q35Stream,
) -> Result<()> {
    if a.len() < n_elems || b.len() < n_elems || out.len() < n_elems {
        bail!("residual_add_f32 buffer too small");
    }
    let n_i = to_i32(n_elems, "n_elems")?;
    // SAFETY: All buffer sizes verified above.
    let code =
        unsafe { ffi::qwen35_residual_add_f32(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), n_i, stream.raw()) };
    check_cuda(code, "qwen35_residual_add_f32")
}

/// In-place elementwise `x[i] += residual[i]`.
///
/// # Errors
/// Returns an error if buffers are undersized or the CUDA launch fails.
pub fn residual_add_inplace_f32(
    x: &mut Q35Buf<f32>,
    residual: &Q35Buf<f32>,
    n_elems: usize,
    stream: &Q35Stream,
) -> Result<()> {
    if x.len() < n_elems || residual.len() < n_elems {
        bail!("residual_add_inplace_f32 buffer too small");
    }
    let n_i = to_i32(n_elems, "n_elems")?;
    let x_ptr = x.as_mut_ptr();
    // SAFETY: Buffer lengths verified above; kernel explicitly supports `a == out` aliasing.
    let code =
        unsafe { ffi::qwen35_residual_add_f32(x_ptr, residual.as_ptr(), x_ptr, n_i, stream.raw()) };
    check_cuda(code, "qwen35_residual_add_inplace_f32")
}

/// Fast GPU argmax over `logits[vocab_size]`, writing the winning token ID into `out_token[0]`.
///
/// # Errors
/// Returns an error if buffers are undersized or the CUDA launch fails.
pub fn argmax_f32(
    logits: &Q35Buf<f32>,
    out_token: &mut Q35Buf<i32>,
    vocab_size: usize,
    stream: &Q35Stream,
) -> Result<()> {
    if logits.len() < vocab_size || out_token.is_empty() {
        bail!("argmax_f32 buffer too small");
    }
    let v_i = to_i32(vocab_size, "vocab_size")?;
    // SAFETY: Buffer lengths verified above.
    let code =
        unsafe { ffi::qwen35_argmax_f32(logits.as_ptr(), out_token.as_mut_ptr(), v_i, stream.raw()) };
    check_cuda(code, "qwen35_argmax_f32")
}

/// GPU temperature + top-k + top-p sampling, writing the sampled token ID into `out_token[0]`.
///
/// # Errors
/// Returns an error if buffers are undersized or the CUDA launch fails.
#[expect(
    clippy::too_many_arguments,
    reason = "Sampling requires logits, output token, vocab size, temperature, top_k, top_p, seed, stream"
)]
pub fn sample_top_k_p_f32(
    logits: &Q35Buf<f32>,
    out_token: &mut Q35Buf<i32>,
    vocab_size: usize,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    seed: u64,
    stream: &Q35Stream,
) -> Result<()> {
    if logits.len() < vocab_size || out_token.is_empty() {
        bail!("sample_top_k_p_f32 buffer too small");
    }
    let v_i = to_i32(vocab_size, "vocab_size")?;
    // SAFETY: Buffer lengths verified above.
    let code = unsafe {
        ffi::qwen35_sample_top_k_p_f32(
            logits.as_ptr(),
            out_token.as_mut_ptr(),
            v_i,
            temperature,
            top_k,
            top_p,
            seed,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_sample_top_k_p_f32")
}

// ---------------------------------------------------------------------------
// Batched-Row / Slice Offset Helpers (for C=2..4 multi-slot decode and batched MTP)
// ---------------------------------------------------------------------------

/// Contiguous row range `[offset .. offset + len)` inside packed batch buffers.
#[derive(Debug, Clone, Copy)]
pub struct RowSlice {
    /// Starting row index inside packed batch tensors.
    pub offset: usize,
    /// Number of contiguous rows for this slot (`>= 1`).
    pub len: usize,
}

/// Extract exact descending top-k `(val, idx)` pairs from `logits[row * vocab_size ..]`
/// into `out_vals[row * k_stride ..]` and `out_idxs[row * k_stride ..]`.
///
/// # Errors
/// Returns an error if `k_eff` is out of `1..=64` or offsets exceed buffer capacity.
#[expect(
    clippy::too_many_arguments,
    reason = "Row-indexed top-k extraction requires logits, output value/index arrays, row offset, vocab, k_eff, k_stride, stream"
)]
pub fn extract_topk_row_f32(
    logits: &Q35Buf<f32>,
    out_vals: &mut Q35Buf<f32>,
    out_idxs: &mut Q35Buf<i32>,
    row: usize,
    vocab_size: usize,
    k_eff: usize,
    k_stride: usize,
    stream: &Q35Stream,
) -> Result<()> {
    if !(1..=64).contains(&k_eff) || k_eff > vocab_size || k_eff > k_stride {
        bail!("extract_topk_row_f32 invalid k_eff={k_eff} for vocab={vocab_size}, stride={k_stride}");
    }
    let logits_off = row * vocab_size;
    let out_off = row * k_stride;
    if logits_off + vocab_size > logits.len()
        || out_off + k_eff > out_vals.len()
        || out_off + k_eff > out_idxs.len()
    {
        bail!("extract_topk_row_f32 buffer too small");
    }
    let v_i = to_i32(vocab_size, "vocab_size")?;
    let k_i = to_i32(k_eff, "k_eff")?;
    // SAFETY: `logits_off + vocab_size <= logits.len()` verified above.
    let l_ptr = unsafe { logits.as_ptr().add(logits_off) };
    // SAFETY: `out_off + k_eff <= out_vals.len()` verified above.
    let vals_ptr = unsafe { out_vals.as_mut_ptr().add(out_off) };
    // SAFETY: `out_off + k_eff <= out_idxs.len()` verified above.
    let idxs_ptr = unsafe { out_idxs.as_mut_ptr().add(out_off) };
    // SAFETY: All pointer ranges verified in-bounds above.
    let code = unsafe {
        ffi::qwen35_extract_topk_f32(l_ptr, vals_ptr, idxs_ptr, v_i, k_i, stream.raw())
    };
    check_cuda(code, "qwen35_extract_topk_f32")
}

/// Multi-row (`slice.len >= 1`) causal `Conv1D` + `SiLU` reading `x[offset * c..]` and writing `out[offset * c..]`.
///
/// # Errors
/// Returns an error if offsets exceed buffer capacity or the CUDA launch fails.
pub fn causal_conv1d_silu_slice_f32(
    x: &Q35Buf<f32>,
    weight: &Q35Buf<f32>,
    conv_state: &mut Q35Buf<f32>,
    out: &mut Q35Buf<f32>,
    slice: RowSlice,
    c: usize,
    stream: &Q35Stream,
) -> Result<()> {
    if slice.len == 0 {
        return Ok(());
    }
    let off = slice.offset * c;
    let total = slice.len * c;
    if off + total > x.len()
        || weight.len() < c * 4
        || conv_state.len() < 3 * c
        || off + total > out.len()
    {
        bail!("causal_conv1d_silu_slice_f32 buffer too small");
    }
    let m_i = to_i32(slice.len, "m")?;
    let c_i = to_i32(c, "c")?;
    // SAFETY: `off + total <= x.len()` verified above.
    let x_ptr = unsafe { x.as_ptr().add(off) };
    // SAFETY: `off + total <= out.len()` verified above.
    let out_ptr = unsafe { out.as_mut_ptr().add(off) };
    // SAFETY: All pointer ranges verified in-bounds above.
    let code = unsafe {
        ffi::qwen35_causal_conv1d_silu_f32(
            x_ptr,
            weight.as_ptr(),
            conv_state.as_mut_ptr(),
            out_ptr,
            m_i,
            c_i,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_causal_conv1d_silu_slice_f32")
}

/// Single-row (`m = 1`) causal `Conv1D` + `SiLU` reading `x[row * c..]` and writing `out[row * c..]`.
///
/// # Errors
/// Returns an error if offsets exceed buffer capacity or the CUDA launch fails.
pub fn causal_conv1d_silu_row_f32(
    x: &Q35Buf<f32>,
    weight: &Q35Buf<f32>,
    conv_state: &mut Q35Buf<f32>,
    out: &mut Q35Buf<f32>,
    row: usize,
    c: usize,
    stream: &Q35Stream,
) -> Result<()> {
    causal_conv1d_silu_slice_f32(
        x,
        weight,
        conv_state,
        out,
        RowSlice {
            offset: row,
            len: 1,
        },
        c,
        stream,
    )
}

/// Contiguous slice (`slice.len >= 1`) Gated `DeltaNet` recurrence for packed batch buffers.
///
/// # Errors
/// Returns an error if offsets exceed buffer capacity or the CUDA launch fails.
#[expect(
    clippy::too_many_arguments,
    reason = "Slice-indexed GDN step requires packed QKV, gate, beta, per-slot state, output, and dims"
)]
pub fn gated_delta_net_packed_slice_f32(
    conv_qkv: &Q35Buf<f32>,
    gate: &Q35Buf<f32>,
    beta: &Q35Buf<f32>,
    state: &mut Q35Buf<f32>,
    out: &mut Q35Buf<f32>,
    slice: RowSlice,
    key_heads: usize,
    value_heads: usize,
    head_dim: usize,
    stream: &Q35Stream,
) -> Result<()> {
    if slice.len == 0 {
        return Ok(());
    }
    let qk_dim = key_heads * head_dim;
    let v_dim = value_heads * head_dim;
    let conv_dim = 2 * qk_dim + v_dim;
    let qkv_off = slice.offset * conv_dim;
    let gb_off = slice.offset * value_heads;
    let out_off = slice.offset * v_dim;
    if qkv_off + slice.len * conv_dim > conv_qkv.len()
        || gb_off + slice.len * value_heads > gate.len()
        || gb_off + slice.len * value_heads > beta.len()
        || state.len() < value_heads * head_dim * head_dim
        || out_off + slice.len * v_dim > out.len()
    {
        bail!("gated_delta_net_packed_slice_f32 buffer too small");
    }
    let m_i = to_i32(slice.len, "m")?;
    let key_heads_i = to_i32(key_heads, "key_heads")?;
    let val_heads_i = to_i32(value_heads, "value_heads")?;
    let hd_i = to_i32(head_dim, "head_dim")?;
    let stride_i = to_i32(conv_dim, "conv_dim")?;
    // SAFETY: `qkv_off + slice.len * conv_dim <= conv_qkv.len()` verified above.
    let q_ptr = unsafe { conv_qkv.as_ptr().add(qkv_off) };
    // SAFETY: `qkv_off + qk_dim < conv_qkv.len()` verified above.
    let k_ptr = unsafe { q_ptr.add(qk_dim) };
    // SAFETY: `qkv_off + 2 * qk_dim < conv_qkv.len()` verified above.
    let v_ptr = unsafe { q_ptr.add(2 * qk_dim) };
    // SAFETY: `gb_off + slice.len * value_heads <= gate.len()` verified above.
    let g_ptr = unsafe { gate.as_ptr().add(gb_off) };
    // SAFETY: `gb_off + slice.len * value_heads <= beta.len()` verified above.
    let b_ptr = unsafe { beta.as_ptr().add(gb_off) };
    // SAFETY: `out_off + slice.len * v_dim <= out.len()` verified above.
    let out_ptr = unsafe { out.as_mut_ptr().add(out_off) };
    // SAFETY: All pointer ranges verified in-bounds above.
    let code = unsafe {
        ffi::qwen35_gated_delta_net_f32(
            q_ptr,
            k_ptr,
            v_ptr,
            g_ptr,
            b_ptr,
            state.as_mut_ptr(),
            out_ptr,
            m_i,
            key_heads_i,
            val_heads_i,
            hd_i,
            stride_i,
            stride_i,
            stride_i,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_gated_delta_net_packed_slice_f32")
}

/// Single-row (`m = 1`) Gated `DeltaNet` recurrence for batch index `row` inside packed buffers.
///
/// # Errors
/// Returns an error if offsets exceed buffer capacity or the CUDA launch fails.
#[expect(
    clippy::too_many_arguments,
    reason = "Row-indexed GDN step requires packed QKV, gate, beta, per-slot state, output, and dims"
)]
pub fn gated_delta_net_packed_row_f32(
    conv_qkv: &Q35Buf<f32>,
    gate: &Q35Buf<f32>,
    beta: &Q35Buf<f32>,
    state: &mut Q35Buf<f32>,
    out: &mut Q35Buf<f32>,
    row: usize,
    key_heads: usize,
    value_heads: usize,
    head_dim: usize,
    stream: &Q35Stream,
) -> Result<()> {
    gated_delta_net_packed_slice_f32(
        conv_qkv,
        gate,
        beta,
        state,
        out,
        RowSlice {
            offset: row,
            len: 1,
        },
        key_heads,
        value_heads,
        head_dim,
        stream,
    )
}

/// Slice (`params.m >= 1`) full-attention Q/gate split + `RMSNorm` + `RoPE` + KV write starting at `row_offset`.
///
/// # Errors
/// Returns an error if offsets exceed buffer capacity or the CUDA launch fails.
#[expect(
    clippy::too_many_arguments,
    reason = "Slice-indexed attention prep writes batch rows into a specific slot KV cache"
)]
pub fn split_q_gate_norm_rope_slice_f32(
    q_gate_in: &Q35Buf<f32>,
    k_in: &Q35Buf<f32>,
    v_in: &Q35Buf<f32>,
    q_norm_w: &Q35Buf<f32>,
    k_norm_w: &Q35Buf<f32>,
    q_out: &mut Q35Buf<f32>,
    gate_out: &mut Q35Buf<f32>,
    k_cache_f16: &mut Q35Buf<u16>,
    v_cache_f16: &mut Q35Buf<u16>,
    row_offset: usize,
    params: FullAttnRopeParams,
    stream: &Q35Stream,
) -> Result<()> {
    if params.m == 0 {
        return Ok(());
    }
    let q_dim = params.n_q_heads * params.head_dim;
    let kv_dim = params.n_kv_heads * params.head_dim;
    let cache_elems = params.n_kv_heads * params.max_ctx * params.head_dim;
    let interleaved_off = row_offset * q_dim * 2;
    let head_off = row_offset * q_dim;
    let kv_off = row_offset * kv_dim;
    let m_q = params.m * q_dim;
    let m_kv = params.m * kv_dim;
    if interleaved_off + m_q * 2 > q_gate_in.len()
        || kv_off + m_kv > k_in.len()
        || kv_off + m_kv > v_in.len()
        || q_norm_w.len() < params.head_dim
        || k_norm_w.len() < params.head_dim
        || head_off + m_q > q_out.len()
        || head_off + m_q > gate_out.len()
        || k_cache_f16.len() < cache_elems
        || v_cache_f16.len() < cache_elems
    {
        bail!("split_q_gate_norm_rope_slice_f32 buffer too small");
    }
    let m_i = to_i32(params.m, "m")?;
    let nq_i = to_i32(params.n_q_heads, "n_q_heads")?;
    let nkv_i = to_i32(params.n_kv_heads, "n_kv_heads")?;
    let hd_i = to_i32(params.head_dim, "head_dim")?;
    let rot_i = to_i32(params.n_rot, "n_rot")?;
    let ctx_i = to_i32(params.max_ctx, "max_ctx")?;
    // SAFETY: `interleaved_off + m_q * 2 <= q_gate_in.len()`.
    let interleaved_ptr = unsafe { q_gate_in.as_ptr().add(interleaved_off) };
    // SAFETY: `kv_off + m_kv <= k_in.len()`.
    let k_ptr = unsafe { k_in.as_ptr().add(kv_off) };
    // SAFETY: `kv_off + m_kv <= v_in.len()`.
    let v_ptr = unsafe { v_in.as_ptr().add(kv_off) };
    // SAFETY: `head_off + m_q <= q_out.len()`.
    let query_out_ptr = unsafe { q_out.as_mut_ptr().add(head_off) };
    // SAFETY: `head_off + m_q <= gate_out.len()`.
    let gate_out_ptr = unsafe { gate_out.as_mut_ptr().add(head_off) };
    // SAFETY: All pointer ranges verified in-bounds above.
    let code = unsafe {
        ffi::qwen35_split_q_gate_norm_rope_f32(
            interleaved_ptr,
            k_ptr,
            v_ptr,
            q_norm_w.as_ptr(),
            k_norm_w.as_ptr(),
            query_out_ptr,
            gate_out_ptr,
            k_cache_f16.as_mut_ptr(),
            v_cache_f16.as_mut_ptr(),
            std::ptr::null(),
            params.start_pos_host,
            m_i,
            nq_i,
            nkv_i,
            hd_i,
            rot_i,
            ctx_i,
            params.eps,
            params.freq_base,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_split_q_gate_norm_rope_slice_f32")
}

/// Single-row (`m = 1`) full-attention Q/gate split + `RMSNorm` + `RoPE` + KV write for batch row `row`.
///
/// # Errors
/// Returns an error if offsets exceed buffer capacity or the CUDA launch fails.
#[expect(
    clippy::too_many_arguments,
    reason = "Row-indexed attention prep writes one batch row into a specific slot KV cache"
)]
pub fn split_q_gate_norm_rope_row_f32(
    q_gate_in: &Q35Buf<f32>,
    k_in: &Q35Buf<f32>,
    v_in: &Q35Buf<f32>,
    q_norm_w: &Q35Buf<f32>,
    k_norm_w: &Q35Buf<f32>,
    q_out: &mut Q35Buf<f32>,
    gate_out: &mut Q35Buf<f32>,
    k_cache_f16: &mut Q35Buf<u16>,
    v_cache_f16: &mut Q35Buf<u16>,
    row: usize,
    params: FullAttnRopeParams,
    stream: &Q35Stream,
) -> Result<()> {
    split_q_gate_norm_rope_slice_f32(
        q_gate_in,
        k_in,
        v_in,
        q_norm_w,
        k_norm_w,
        q_out,
        gate_out,
        k_cache_f16,
        v_cache_f16,
        row,
        FullAttnRopeParams { m: 1, ..params },
        stream,
    )
}

/// Multi-row (`m` in 1..=4) full GQA causal decode attention starting at batch row `row_offset` against a slot's KV cache.
///
/// # Errors
/// Returns an error if offsets exceed buffer capacity or the CUDA launch fails.
#[expect(
    clippy::too_many_arguments,
    reason = "Slice-indexed GQA multi-row decode requires batched Q/gate/out, per-slot KV cache, start_pos, and geometry"
)]
pub fn gqa_attn_decode_multi_slice_f32(
    q: &Q35Buf<f32>,
    gate: &Q35Buf<f32>,
    k_cache_f16: &Q35Buf<u16>,
    v_cache_f16: &Q35Buf<u16>,
    out: &mut Q35Buf<f32>,
    slice: RowSlice,
    start_pos_host: i32,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    scale: f32,
    stream: &Q35Stream,
) -> Result<()> {
    if !(1..=4).contains(&slice.len) {
        bail!(
            "gqa_attn_decode_multi_slice_f32 requires slice.len in 1..=4 (got {})",
            slice.len
        );
    }
    if start_pos_host < 0
        || usize::try_from(start_pos_host).unwrap_or(usize::MAX) + slice.len > max_ctx
    {
        bail!("gqa_attn_decode_multi_slice_f32 start_pos out of range");
    }
    let q_dim = n_q_heads * head_dim;
    let q_off = slice.offset * q_dim;
    let m_q = slice.len * q_dim;
    let cache_elems = n_kv_heads * max_ctx * head_dim;
    if q_off + m_q > q.len()
        || q_off + m_q > gate.len()
        || q_off + m_q > out.len()
        || k_cache_f16.len() < cache_elems
        || v_cache_f16.len() < cache_elems
    {
        bail!("gqa_attn_decode_multi_slice_f32 buffer too small");
    }
    let m_i = to_i32(slice.len, "m")?;
    let nq_i = to_i32(n_q_heads, "n_q_heads")?;
    let nkv_i = to_i32(n_kv_heads, "n_kv_heads")?;
    let hd_i = to_i32(head_dim, "head_dim")?;
    let ctx_i = to_i32(max_ctx, "max_ctx")?;
    // SAFETY: `q_off + m_q <= q.len()`.
    let q_ptr = unsafe { q.as_ptr().add(q_off) };
    // SAFETY: `q_off + m_q <= gate.len()`.
    let g_ptr = unsafe { gate.as_ptr().add(q_off) };
    // SAFETY: `q_off + m_q <= out.len()`.
    let out_ptr = unsafe { out.as_mut_ptr().add(q_off) };
    // SAFETY: All pointer ranges verified in-bounds above.
    let code = unsafe {
        ffi::qwen35_gqa_attn_decode_multi_f32(
            q_ptr,
            g_ptr,
            k_cache_f16.as_ptr(),
            v_cache_f16.as_ptr(),
            out_ptr,
            m_i,
            std::ptr::null(),
            start_pos_host,
            nq_i,
            nkv_i,
            hd_i,
            ctx_i,
            scale,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_gqa_attn_decode_multi_slice_f32")
}

/// Single-row (`m = 1`) full GQA decode attention for batch row `row` against a specific slot's KV cache.
///
/// # Errors
/// Returns an error if offsets exceed buffer capacity or the CUDA launch fails.
#[expect(
    clippy::too_many_arguments,
    reason = "Row-indexed GQA decode requires batched Q/gate/out, per-slot KV cache, seq_len, and geometry"
)]
pub fn gqa_attn_decode_row_f32(
    q: &Q35Buf<f32>,
    gate: &Q35Buf<f32>,
    k_cache_f16: &Q35Buf<u16>,
    v_cache_f16: &Q35Buf<u16>,
    out: &mut Q35Buf<f32>,
    row: usize,
    seq_len_host: i32,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    scale: f32,
    stream: &Q35Stream,
) -> Result<()> {
    let q_dim = n_q_heads * head_dim;
    let q_off = row * q_dim;
    let cache_elems = n_kv_heads * max_ctx * head_dim;
    if q_off + q_dim > q.len()
        || q_off + q_dim > gate.len()
        || q_off + q_dim > out.len()
        || k_cache_f16.len() < cache_elems
        || v_cache_f16.len() < cache_elems
    {
        bail!("gqa_attn_decode_row_f32 buffer too small");
    }
    let nq_i = to_i32(n_q_heads, "n_q_heads")?;
    let nkv_i = to_i32(n_kv_heads, "n_kv_heads")?;
    let hd_i = to_i32(head_dim, "head_dim")?;
    let ctx_i = to_i32(max_ctx, "max_ctx")?;
    // SAFETY: `q_off + q_dim <= q.len()`.
    let q_ptr = unsafe { q.as_ptr().add(q_off) };
    // SAFETY: `q_off + q_dim <= gate.len()`.
    let g_ptr = unsafe { gate.as_ptr().add(q_off) };
    // SAFETY: `q_off + q_dim <= out.len()`.
    let out_ptr = unsafe { out.as_mut_ptr().add(q_off) };
    // SAFETY: All pointer ranges verified in-bounds above.
    let code = unsafe {
        ffi::qwen35_gqa_attn_decode_f32(
            q_ptr,
            g_ptr,
            k_cache_f16.as_ptr(),
            v_cache_f16.as_ptr(),
            out_ptr,
            std::ptr::null(),
            seq_len_host,
            nq_i,
            nkv_i,
            hd_i,
            ctx_i,
            scale,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_gqa_attn_decode_row_f32")
}

/// Row-indexed argmax over `logits[row * vocab_size .. (row + 1) * vocab_size] -> out_token[row]`.
///
/// # Errors
/// Returns an error if offsets exceed buffer capacity or the CUDA launch fails.
pub fn argmax_row_f32(
    logits: &Q35Buf<f32>,
    out_tokens: &mut Q35Buf<i32>,
    row: usize,
    vocab_size: usize,
    stream: &Q35Stream,
) -> Result<()> {
    let off = row * vocab_size;
    if off + vocab_size > logits.len() || row >= out_tokens.len() {
        bail!("argmax_row_f32 buffer too small");
    }
    let v_i = to_i32(vocab_size, "vocab_size")?;
    // SAFETY: `off + vocab_size <= logits.len()`.
    let l_ptr = unsafe { logits.as_ptr().add(off) };
    // SAFETY: `row < out_tokens.len()`.
    let o_ptr = unsafe { out_tokens.as_mut_ptr().add(row) };
    // SAFETY: Both pointer ranges verified in-bounds above.
    let code = unsafe { ffi::qwen35_argmax_f32(l_ptr, o_ptr, v_i, stream.raw()) };
    check_cuda(code, "qwen35_argmax_row_f32")
}

/// Row-indexed temperature + top-k + top-p sampling over `logits[row * vocab_size ..] -> out_tokens[row]`.
///
/// # Errors
/// Returns an error if offsets exceed buffer capacity or the CUDA launch fails.
#[expect(
    clippy::too_many_arguments,
    reason = "Row-indexed sampling takes logits, output token array, row, vocab size, temp, top_k, top_p, seed, stream"
)]
pub fn sample_top_k_p_row_f32(
    logits: &Q35Buf<f32>,
    out_tokens: &mut Q35Buf<i32>,
    row: usize,
    vocab_size: usize,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    seed: u64,
    stream: &Q35Stream,
) -> Result<()> {
    let off = row * vocab_size;
    if off + vocab_size > logits.len() || row >= out_tokens.len() {
        bail!("sample_top_k_p_row_f32 buffer too small");
    }
    let v_i = to_i32(vocab_size, "vocab_size")?;
    // SAFETY: `off + vocab_size <= logits.len()`.
    let l_ptr = unsafe { logits.as_ptr().add(off) };
    // SAFETY: `row < out_tokens.len()`.
    let o_ptr = unsafe { out_tokens.as_mut_ptr().add(row) };
    // SAFETY: Both pointer ranges verified in-bounds above.
    let code = unsafe {
        ffi::qwen35_sample_top_k_p_f32(
            l_ptr,
            o_ptr,
            v_i,
            temperature,
            top_k,
            top_p,
            seed,
            stream.raw(),
        )
    };
    check_cuda(code, "qwen35_sample_top_k_p_row_f32")
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_FP16_TABLE: [u16; 8] = [
        0x3400, //  0.25
        0xB800, // -0.5
        0x3A00, //  0.75
        0xB000, // -0.125
        0x3600, //  0.375
        0xB400, // -0.25
        0x3800, //  0.5
        0xBA00, // -0.75
    ];

    fn seeded_f32(index: usize, modulus: usize, bias: i16, scale: f32) -> f32 {
        let rem = i16::try_from(index % modulus).expect("modulus fits in i16");
        f32::from(rem - bias) * scale
    }

    #[test]
    fn cuda_gqa_attn_prefill_matches_decode() {
        let _dev = Q35Device::init().expect("GB10 CUDA init should succeed");
        let stream = Q35Stream::new().expect("CUDA stream creation should succeed");

        let n_q_heads = 24_usize;
        let n_kv_heads = 4_usize;
        let head_dim = 256_usize;
        let max_ctx = 256_usize;
        let max_m = 65_usize;
        let scale = 1.0_f32 / 16.0_f32;

        let kv_elems = n_kv_heads * max_ctx * head_dim;
        let k_host: Vec<u16> = (0..kv_elems)
            .map(|i| TEST_FP16_TABLE[(i.wrapping_mul(17).wrapping_add(5)) & 7])
            .collect();
        let v_host: Vec<u16> = (0..kv_elems)
            .map(|i| TEST_FP16_TABLE[(i.wrapping_mul(31).wrapping_add(3)) & 7])
            .collect();

        let mut k_cache = Q35Buf::<u16>::alloc(kv_elems).expect("k_cache alloc");
        let mut v_cache = Q35Buf::<u16>::alloc(kv_elems).expect("v_cache alloc");
        k_cache.copy_from_host(&k_host, &stream).expect("k H2D");
        v_cache.copy_from_host(&v_host, &stream).expect("v H2D");

        let q_elems = max_m * n_q_heads * head_dim;
        let q_host: Vec<f32> = (0..q_elems).map(|i| seeded_f32(i, 29, 14, 0.05)).collect();
        let gate_host: Vec<f32> = (0..q_elems).map(|i| seeded_f32(i, 23, 11, 0.1)).collect();

        let mut q_buf = Q35Buf::<f32>::alloc(q_elems).expect("q alloc");
        let mut gate_buf = Q35Buf::<f32>::alloc(q_elems).expect("gate alloc");
        q_buf.copy_from_host(&q_host, &stream).expect("q H2D");
        gate_buf.copy_from_host(&gate_host, &stream).expect("gate H2D");

        let mut out_prefill = Q35Buf::<f32>::alloc(q_elems).expect("out_prefill alloc");
        let mut out_ref = Q35Buf::<f32>::alloc(q_elems).expect("out_ref alloc");

        for &(m, start_pos) in &[
            (1_usize, 0_usize),
            (2, 13),
            (4, 13),
            (7, 0),
            (8, 13),
            (17, 13),
            (64, 128),
            (65, 128),
        ] {
            out_prefill.zero(&stream).expect("zero prefill");
            out_ref.zero(&stream).expect("zero ref");

            gqa_attn_prefill_f32(
                &q_buf,
                &gate_buf,
                &k_cache,
                &v_cache,
                &mut out_prefill,
                m,
                start_pos,
                n_q_heads,
                n_kv_heads,
                head_dim,
                max_ctx,
                scale,
                &stream,
            )
            .expect("gqa_attn_prefill_f32 launch");

            for row in 0..m {
                let seq_len = i32::try_from(start_pos + row + 1).expect("seq_len fits in i32");
                gqa_attn_decode_row_f32(
                    &q_buf,
                    &gate_buf,
                    &k_cache,
                    &v_cache,
                    &mut out_ref,
                    row,
                    seq_len,
                    n_q_heads,
                    n_kv_heads,
                    head_dim,
                    max_ctx,
                    scale,
                    &stream,
                )
                .expect("gqa_attn_decode_row_f32 launch");
            }
            stream.sync().expect("stream sync");

            let count = m * n_q_heads * head_dim;
            let mut got = vec![0.0_f32; count];
            let mut want = vec![0.0_f32; count];
            out_prefill.copy_to_host(&mut got, &stream).expect("got D2H");
            out_ref.copy_to_host(&mut want, &stream).expect("want D2H");
            stream.sync().expect("D2H sync");

            let mut max_diff = 0.0_f32;
            for (a, b) in got.iter().zip(want.iter()) {
                assert!(
                    a.is_finite() && b.is_finite(),
                    "non-finite attention output for m={m}, start_pos={start_pos}"
                );
                let diff = (a - b).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
            }
            assert!(
                max_diff <= 2e-3,
                "gqa_attn_prefill_f32 diverged from decode reference for m={m}, start_pos={start_pos}: max_abs_diff={max_diff}"
            );
        }
    }

    fn make_synthetic_q5k(rows: usize, blocks_per_row: usize) -> Vec<u8> {
        let mut q5_host = vec![0_u8; rows * blocks_per_row * BLOCK_Q5_K_BYTES];
        for (b_idx, chunk) in q5_host
            .as_chunks_mut::<BLOCK_Q5_K_BYTES>()
            .0
            .iter_mut()
            .enumerate()
        {
            chunk[0] = 0x00;
            chunk[1] = 0x30; // d = 0.125
            for s in &mut chunk[4..16] {
                *s = u8::try_from((b_idx & 7) + 1).expect("fits in u8");
            }
            for (j, byte) in chunk[16..].iter_mut().enumerate() {
                *byte = u8::try_from((b_idx.wrapping_mul(13).wrapping_add(j)) & 0xFF)
                    .expect("masked u8");
            }
        }
        q5_host
    }

    fn make_synthetic_q6k(rows: usize, blocks_per_row: usize) -> Vec<u8> {
        let mut q6_host = vec![0_u8; rows * blocks_per_row * BLOCK_Q6_K_BYTES];
        for (b_idx, chunk) in q6_host
            .as_chunks_mut::<BLOCK_Q6_K_BYTES>()
            .0
            .iter_mut()
            .enumerate()
        {
            for (j, byte) in chunk[..128].iter_mut().enumerate() {
                *byte = u8::try_from((b_idx.wrapping_mul(7).wrapping_add(j)) & 0xFF)
                    .expect("masked u8");
            }
            chunk[128..192].fill(0xFF);
            for (j, byte) in chunk[192..208].iter_mut().enumerate() {
                let signed = i8::try_from(((b_idx + j) & 7) + 1).expect("fits in i8");
                *byte = signed.to_ne_bytes()[0];
            }
            chunk[208] = 0x00;
            chunk[209] = 0x30; // d = 0.125
        }
        q6_host
    }

    #[derive(Clone, Copy)]
    enum TestQuantKind {
        Q5K,
        Q6K,
    }

    #[derive(Clone, Copy)]
    struct GemmDims {
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    }

    fn dispatch_test_gemm(
        kind: TestQuantKind,
        weights: &Q35Buf<u8>,
        x_buf: &Q35Buf<f32>,
        out_buf: &mut Q35Buf<f32>,
        scratch: &mut Q35Buf<u8>,
        dims: GemmDims,
        stream: &Q35Stream,
    ) {
        match kind {
            TestQuantKind::Q5K => gemm_q5k_f32(
                weights,
                x_buf,
                out_buf,
                scratch,
                dims.rows,
                dims.out_dim,
                dims.in_dim,
                stream,
            )
            .expect("Q5_K GEMM"),
            TestQuantKind::Q6K => gemm_q6k_f32(
                weights,
                x_buf,
                out_buf,
                scratch,
                dims.rows,
                dims.out_dim,
                dims.in_dim,
                stream,
            )
            .expect("Q6_K GEMM"),
        }
    }

    impl TestQuantKind {
        fn label(self) -> &'static str {
            match self {
                Self::Q5K => "Q5_K",
                Self::Q6K => "Q6_K",
            }
        }
    }

    fn verify_tiled_gemm_parity(
        kind: TestQuantKind,
        weights: &Q35Buf<u8>,
        x_buf: &Q35Buf<f32>,
        x_host: &[f32],
        scratch: &mut Q35Buf<u8>,
        dims: GemmDims,
        stream: &Q35Stream,
    ) -> Vec<f32> {
        let label = kind.label();
        let mut out_tiled =
            Q35Buf::<f32>::alloc_zeroed(dims.rows * dims.out_dim, stream).expect("out alloc");
        dispatch_test_gemm(kind, weights, x_buf, &mut out_tiled, scratch, dims, stream);

        let mut got = vec![0.0_f32; dims.rows * dims.out_dim];
        out_tiled.copy_to_host(&mut got, stream).expect("got D2H");
        stream.sync().expect("got D2H sync");

        let mut row_x = Q35Buf::<f32>::alloc(dims.in_dim).expect("row_x alloc");
        let mut out_ref = Q35Buf::<f32>::alloc(dims.out_dim).expect("out_ref alloc");
        for row in [0_usize, 11, 19, 64] {
            row_x
                .copy_from_host(
                    &x_host[row * dims.in_dim..(row + 1) * dims.in_dim],
                    stream,
                )
                .expect("row_x H2D");
            out_ref.zero(stream).expect("zero ref");
            let single_dims = GemmDims { rows: 1, ..dims };
            dispatch_test_gemm(kind, weights, &row_x, &mut out_ref, scratch, single_dims, stream);

            let mut want = vec![0.0_f32; dims.out_dim];
            out_ref.copy_to_host(&mut want, stream).expect("want D2H");
            stream.sync().expect("want D2H sync");

            let got_row = &got[row * dims.out_dim..(row + 1) * dims.out_dim];
            let mut max_rel = 0.0_f32;
            for (got_val, want_val) in got_row.iter().zip(want.iter()) {
                assert!(
                    got_val.is_finite() && want_val.is_finite(),
                    "{label} non-finite output"
                );
                let rel = (got_val - want_val).abs() / want_val.abs().max(1.0);
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            assert!(
                max_rel <= 0.02,
                "{label} L2-tiled GEMM diverged from Q8_1 GEMV on row {row}: max_rel={max_rel}"
            );
        }
        got
    }

    #[test]
    fn cuda_l2_tiled_gemm_q5k_q6k_parity() {
        let _dev = Q35Device::init().expect("GB10 CUDA init should succeed");
        let stream = Q35Stream::new().expect("CUDA stream creation should succeed");

        let dims = GemmDims {
            rows: 65,
            out_dim: 2048,
            in_dim: 2560,
        };
        let blocks_per_row = dims.in_dim / QK_K;

        let q5_host = make_synthetic_q5k(dims.out_dim, blocks_per_row);
        let q6_host = make_synthetic_q6k(dims.out_dim, blocks_per_row);
        let x_host: Vec<f32> = (0..dims.rows * dims.in_dim)
            .map(|i| seeded_f32(i, 19, 3, 0.02))
            .collect();

        let mut w5 = Q35Buf::<u8>::alloc(q5_host.len()).expect("w5 alloc");
        let mut w6 = Q35Buf::<u8>::alloc(q6_host.len()).expect("w6 alloc");
        let mut x_buf = Q35Buf::<f32>::alloc(x_host.len()).expect("x alloc");
        let mut scratch = Q35Buf::<u8>::alloc(24 * 1024 * 1024).expect("scratch alloc");

        w5.copy_from_bytes(&q5_host, &stream).expect("w5 H2D");
        w6.copy_from_bytes(&q6_host, &stream).expect("w6 H2D");
        x_buf.copy_from_host(&x_host, &stream).expect("x H2D");

        let got_q5 = verify_tiled_gemm_parity(
            TestQuantKind::Q5K,
            &w5,
            &x_buf,
            &x_host,
            &mut scratch,
            dims,
            &stream,
        );
        let _ = verify_tiled_gemm_parity(
            TestQuantKind::Q6K,
            &w6,
            &x_buf,
            &x_host,
            &mut scratch,
            dims,
            &stream,
        );

        let tail_start_row = 1600_usize;
        let tail_rows = dims.out_dim - tail_start_row;
        let mut w5_tail = Q35Buf::<u8>::alloc(tail_rows * blocks_per_row * BLOCK_Q5_K_BYTES)
            .expect("w5_tail alloc");
        w5_tail
            .copy_from_bytes(
                &q5_host[tail_start_row * blocks_per_row * BLOCK_Q5_K_BYTES..],
                &stream,
            )
            .expect("w5_tail H2D");
        let mut out_tail =
            Q35Buf::<f32>::alloc_zeroed(dims.rows * tail_rows, &stream).expect("out_tail alloc");
        gemm_q5k_f32(
            &w5_tail,
            &x_buf,
            &mut out_tail,
            &mut scratch,
            dims.rows,
            tail_rows,
            dims.in_dim,
            &stream,
        )
        .expect("single-tile tail Q5_K GEMM");
        let mut got_tail = vec![0.0_f32; dims.rows * tail_rows];
        out_tail.copy_to_host(&mut got_tail, &stream).expect("tail D2H");
        stream.sync().expect("tail D2H sync");

        for row in 0..dims.rows {
            for col in 0..tail_rows {
                let tiled_val = got_q5[row * dims.out_dim + tail_start_row + col];
                let tail_val = got_tail[row * tail_rows + col];
                assert!(
                    (tiled_val - tail_val).abs() <= 1e-3_f32.max(1e-4_f32 * tail_val.abs()),
                    "Q5_K L2-tile stride mismatch at row={row}, col={col}: tiled={tiled_val}, tail={tail_val}"
                );
            }
        }

        // Verify pre-converted BF16 GEMM + fused swiglu_to_bf16 match reference paths.
        let mut x_bf16 = Q35Buf::<u16>::alloc(dims.rows * dims.in_dim).expect("x_bf16 alloc");
        let mut out_bf16_in =
            Q35Buf::<f32>::alloc_zeroed(dims.rows * dims.out_dim, &stream).expect("out_bf16 alloc");
        f32_to_bf16(&x_buf, &mut x_bf16, dims.rows * dims.in_dim, &stream).expect("f32_to_bf16");
        gemm_q5k_bf16_in(
            &w5,
            &x_bf16,
            &mut out_bf16_in,
            &mut scratch,
            dims.rows,
            dims.out_dim,
            dims.in_dim,
            &stream,
        )
        .expect("gemm_q5k_bf16_in");
        let mut got_bf16_in = vec![0.0_f32; dims.rows * dims.out_dim];
        out_bf16_in
            .copy_to_host(&mut got_bf16_in, &stream)
            .expect("got_bf16_in D2H");

        stream.sync().expect("bf16_in sync");
        assert_eq!(got_bf16_in, got_q5, "gemm_q5k_bf16_in should match gemm_q5k_f32");
    }

    #[test]
    fn cuda_swiglu_to_bf16_matches_f32() {
        let _dev = Q35Device::init().expect("GB10 CUDA init should succeed");
        let stream = Q35Stream::new().expect("CUDA stream creation should succeed");

        let sw_elems = 4096_usize;
        let gate_host: Vec<f32> = (0..sw_elems).map(|i| seeded_f32(i, 23, 10, 0.25)).collect();
        let up_host: Vec<f32> = (0..sw_elems).map(|i| seeded_f32(i, 17, 8, 0.25)).collect();
        let mut gate_buf = Q35Buf::<f32>::alloc(sw_elems).expect("gate alloc");
        let mut up_buf = Q35Buf::<f32>::alloc(sw_elems).expect("up alloc");
        let mut sw_f32 = Q35Buf::<f32>::alloc(sw_elems).expect("sw_f32 alloc");
        let mut sw_bf16_ref = Q35Buf::<u16>::alloc(sw_elems).expect("sw_bf16_ref alloc");
        let mut sw_bf16_fused = Q35Buf::<u16>::alloc(sw_elems).expect("sw_bf16_fused alloc");
        gate_buf.copy_from_host(&gate_host, &stream).expect("gate H2D");
        up_buf.copy_from_host(&up_host, &stream).expect("up H2D");
        swiglu_f32(&gate_buf, &up_buf, &mut sw_f32, sw_elems, &stream).expect("swiglu_f32");
        f32_to_bf16(&sw_f32, &mut sw_bf16_ref, sw_elems, &stream).expect("ref f32_to_bf16");
        swiglu_to_bf16(&gate_buf, &up_buf, &mut sw_bf16_fused, sw_elems, &stream)
            .expect("swiglu_to_bf16");

        let mut want_sw = vec![0_u16; sw_elems];
        let mut got_sw = vec![0_u16; sw_elems];
        sw_bf16_ref.copy_to_host(&mut want_sw, &stream).expect("want_sw D2H");
        sw_bf16_fused.copy_to_host(&mut got_sw, &stream).expect("got_sw D2H");
        stream.sync().expect("parity D2H sync");

        assert_eq!(got_sw, want_sw, "swiglu_to_bf16 should match swiglu_f32 + f32_to_bf16");
    }

    #[test]
    fn cuda_mtp_concat_norm_matches_rmsnorm() {
        let _dev = Q35Device::init().expect("GB10 CUDA init should succeed");
        let stream = Q35Stream::new().expect("CUDA stream creation should succeed");

        let d = 256_usize;
        let eps = 1e-6_f32;
        for m in [1_usize, 7_usize] {
            let md = m * d;
            let emb_host: Vec<f32> = (0..md).map(|i| seeded_f32(i, 31, 13, 0.25)).collect();
            let hid_host: Vec<f32> = (0..md).map(|i| seeded_f32(i, 37, 17, 0.25)).collect();
            let emb_w_host: Vec<f32> = (0..d).map(|i| 0.5 + seeded_f32(i, 11, 5, 0.1)).collect();
            let hid_w_host: Vec<f32> = (0..d).map(|i| 0.75 + seeded_f32(i, 19, 7, 0.1)).collect();

            let mut emb_dev = Q35Buf::<f32>::alloc(md).expect("e alloc");
            let mut hid_dev = Q35Buf::<f32>::alloc(md).expect("h alloc");
            let mut emb_w_dev = Q35Buf::<f32>::alloc(d).expect("ew alloc");
            let mut hid_w_dev = Q35Buf::<f32>::alloc(d).expect("hw alloc");
            let mut out_2d = Q35Buf::<f32>::alloc(2 * md).expect("out_2d alloc");
            let mut ref_emb = Q35Buf::<f32>::alloc(md).expect("ref_e alloc");
            let mut ref_hid = Q35Buf::<f32>::alloc(md).expect("ref_h alloc");

            emb_dev.copy_from_host(&emb_host, &stream).expect("e H2D");
            hid_dev.copy_from_host(&hid_host, &stream).expect("h H2D");
            emb_w_dev.copy_from_host(&emb_w_host, &stream).expect("ew H2D");
            hid_w_dev.copy_from_host(&hid_w_host, &stream).expect("hw H2D");

            mtp_concat_norm_f32(
                &emb_dev,
                &hid_dev,
                &emb_w_dev,
                &hid_w_dev,
                &mut out_2d,
                m,
                d,
                eps,
                &stream,
            )
            .expect("mtp_concat_norm_f32");
            rmsnorm_f32(&emb_dev, &emb_w_dev, &mut ref_emb, m, d, eps, &stream).expect("ref_e");
            rmsnorm_f32(&hid_dev, &hid_w_dev, &mut ref_hid, m, d, eps, &stream).expect("ref_h");

            let mut got_2d = vec![0.0_f32; 2 * md];
            let mut want_e = vec![0.0_f32; md];
            let mut want_h = vec![0.0_f32; md];
            out_2d.copy_to_host(&mut got_2d, &stream).expect("out_2d D2H");
            ref_emb.copy_to_host(&mut want_e, &stream).expect("ref_e D2H");
            ref_hid.copy_to_host(&mut want_h, &stream).expect("ref_h D2H");
            stream.sync().expect("mtp_concat_norm D2H sync");

            let mut max_diff = 0.0_f32;
            for row in 0..m {
                for i in 0..d {
                    let de = (got_2d[row * 2 * d + i] - want_e[row * d + i]).abs();
                    let dh = (got_2d[row * 2 * d + d + i] - want_h[row * d + i]).abs();
                    max_diff = max_diff.max(de).max(dh);
                }
            }
            assert!(
                max_diff <= 1e-5,
                "mtp_concat_norm_f32 mismatch for m={m}: max_abs_diff={max_diff}"
            );
        }
    }

    #[test]
    fn cuda_gemv_q5k_q6k_multi_m_matches_ref() {
        let _dev = Q35Device::init().expect("GB10 CUDA init should succeed");
        let stream = Q35Stream::new().expect("CUDA stream creation should succeed");

        let out_dim = 512_usize;
        let in_dim = 512_usize;
        let blocks_per_row = in_dim / QK_K;
        let q5_host = make_synthetic_q5k(out_dim, blocks_per_row);
        let q6_host = make_synthetic_q6k(out_dim, blocks_per_row);

        let mut w5 = Q35Buf::<u8>::alloc(q5_host.len()).expect("w5 alloc");
        let mut w6 = Q35Buf::<u8>::alloc(q6_host.len()).expect("w6 alloc");
        w5.copy_from_bytes(&q5_host, &stream).expect("w5 H2D");
        w6.copy_from_bytes(&q6_host, &stream).expect("w6 H2D");

        for m in [5_usize, 8, 12, 16, 30, 64] {
            let x_host: Vec<f32> = (0..m * in_dim)
                .map(|i| seeded_f32(i, 29, 13, 0.05))
                .collect();
            let mut x_buf = Q35Buf::<f32>::alloc(x_host.len()).expect("x alloc");
            let mut x_q8 = Q35Buf::<u8>::alloc(q8_1_bytes(m, in_dim).expect("q8 bytes")).expect("x_q8 alloc");
            let mut out_batch = Q35Buf::<f32>::alloc(m * out_dim).expect("out_batch alloc");
            let mut row_x = Q35Buf::<f32>::alloc(in_dim).expect("row_x alloc");
            let mut row_q8 = Q35Buf::<u8>::alloc(q8_1_bytes(1, in_dim).expect("row q8 bytes")).expect("row_q8 alloc");
            let mut row_out = Q35Buf::<f32>::alloc(out_dim).expect("row_out alloc");

            x_buf.copy_from_host(&x_host, &stream).expect("x H2D");
            quantize_q8_1(&x_buf, &mut x_q8, m, in_dim, &stream).expect("quantize batch");

            for (kind, w_buf) in [(TestQuantKind::Q5K, &w5), (TestQuantKind::Q6K, &w6)] {
                match kind {
                    TestQuantKind::Q5K => {
                        gemv_q5k_q8_1(w_buf, &x_q8, &mut out_batch, m, out_dim, in_dim, &stream)
                            .expect("gemv_q5k_q8_1 multi-m");
                    }
                    TestQuantKind::Q6K => {
                        gemv_q6k_q8_1(w_buf, &x_q8, &mut out_batch, m, out_dim, in_dim, &stream)
                            .expect("gemv_q6k_q8_1 multi-m");
                    }
                }
                let mut got = vec![0.0_f32; m * out_dim];
                out_batch.copy_to_host(&mut got, &stream).expect("got D2H");

                for row in 0..m {
                    row_x
                        .copy_from_host(&x_host[row * in_dim..(row + 1) * in_dim], &stream)
                        .expect("row_x H2D");
                    quantize_q8_1(&row_x, &mut row_q8, 1, in_dim, &stream).expect("quantize row");
                    match kind {
                        TestQuantKind::Q5K => {
                            gemv_q5k_q8_1(w_buf, &row_q8, &mut row_out, 1, out_dim, in_dim, &stream)
                                .expect("gemv_q5k_q8_1 m=1");
                        }
                        TestQuantKind::Q6K => {
                            gemv_q6k_q8_1(w_buf, &row_q8, &mut row_out, 1, out_dim, in_dim, &stream)
                                .expect("gemv_q6k_q8_1 m=1");
                        }
                    }
                    let mut want = vec![0.0_f32; out_dim];
                    row_out.copy_to_host(&mut want, &stream).expect("want D2H");
                    stream.sync().expect("row ref sync");

                    let got_row = &got[row * out_dim..(row + 1) * out_dim];
                    let mut max_diff = 0.0_f32;
                    for (g, w) in got_row.iter().zip(want.iter()) {
                        assert!(g.is_finite() && w.is_finite(), "non-finite GEMV output");
                        max_diff = max_diff.max((g - w).abs());
                    }
                    assert!(
                        max_diff <= 1e-4,
                        "{} multi-m GEMV mismatch at m={m}, row={row}: max_diff={max_diff}",
                        kind.label()
                    );
                }
            }
        }
    }

    #[test]
    fn cuda_extract_topk_matches_cpu_sort() {
        let _dev = Q35Device::init().expect("GB10 CUDA init should succeed");
        let stream = Q35Stream::new().expect("CUDA stream creation should succeed");

        let rows = 3_usize;
        let vocab_size = 5000_usize;
        let k_stride = 64_usize;
        let mut logits_host = vec![0.0_f32; rows * vocab_size];
        for r in 0..rows {
            for i in 0..vocab_size {
                let raw = u16::try_from((i * 37 + r * 101) % 997).expect("modulus fits in u16");
                logits_host[r * vocab_size + i] = f32::from(raw) * 0.01 - 4.5;
            }
        }
        // Inject duplicate top value at two indices on row 1 to test lowest-index tie-break.
        logits_host[vocab_size + 42] = 9.75;
        logits_host[vocab_size + 3100] = 9.75;

        let mut logits_buf = Q35Buf::<f32>::alloc(logits_host.len()).expect("logits alloc");
        logits_buf.copy_from_host(&logits_host, &stream).expect("logits H2D");
        let mut out_vals = Q35Buf::<f32>::alloc(rows * k_stride).expect("vals alloc");
        let mut out_idxs = Q35Buf::<i32>::alloc(rows * k_stride).expect("idxs alloc");

        for (r, &k_eff) in [20_usize, 64, 32].iter().enumerate() {
            extract_topk_row_f32(
                &logits_buf,
                &mut out_vals,
                &mut out_idxs,
                r,
                vocab_size,
                k_eff,
                k_stride,
                &stream,
            )
            .expect("extract_topk_row_f32");
        }
        let mut got_vals = vec![0.0_f32; rows * k_stride];
        let mut got_idxs = vec![0_i32; rows * k_stride];
        out_vals.copy_to_host(&mut got_vals, &stream).expect("vals D2H");
        out_idxs.copy_to_host(&mut got_idxs, &stream).expect("idxs D2H");
        stream.sync().expect("topk D2H sync");

        for (r, &k_eff) in [20_usize, 64, 32].iter().enumerate() {
            let mut pairs: Vec<(usize, f32)> = logits_host[r * vocab_size..(r + 1) * vocab_size]
                .iter()
                .copied()
                .enumerate()
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            for k_i in 0..k_eff {
                let got_idx = got_idxs[r * k_stride + k_i];
                let got_val = got_vals[r * k_stride + k_i];
                let want_idx = i32::try_from(pairs[k_i].0).expect("vocab idx fits in i32");
                let want_val = pairs[k_i].1;
                assert_eq!(
                    got_idx, want_idx,
                    "top-k index mismatch at row={r}, rank={k_i}: got={got_idx}, want={want_idx}"
                );
                assert!(
                    (got_val - want_val).abs() <= 1e-6,
                    "top-k value mismatch at row={r}, rank={k_i}: got={got_val}, want={want_val}"
                );
            }
        }
    }

    #[test]
    fn cuda_gqa_decode_multi_d_start_pos_matches_host() {
        let _dev = Q35Device::init().expect("GB10 CUDA init should succeed");
        let stream = Q35Stream::new().expect("CUDA stream creation should succeed");

        let n_q_heads = 24_usize;
        let n_kv_heads = 4_usize;
        let head_dim = 256_usize;
        let max_ctx = 64_usize;
        let m = 4_usize;
        let start_pos = 19_usize;
        let scale = 1.0_f32 / 16.0_f32;

        let kv_elems = n_kv_heads * max_ctx * head_dim;
        let k_host: Vec<u16> = (0..kv_elems)
            .map(|i| TEST_FP16_TABLE[(i.wrapping_mul(17).wrapping_add(5)) & 7])
            .collect();
        let v_host: Vec<u16> = (0..kv_elems)
            .map(|i| TEST_FP16_TABLE[(i.wrapping_mul(31).wrapping_add(3)) & 7])
            .collect();
        let mut k_cache = Q35Buf::<u16>::alloc(kv_elems).expect("k_cache alloc");
        let mut v_cache = Q35Buf::<u16>::alloc(kv_elems).expect("v_cache alloc");
        k_cache.copy_from_host(&k_host, &stream).expect("k H2D");
        v_cache.copy_from_host(&v_host, &stream).expect("v H2D");

        let q_elems = m * n_q_heads * head_dim;
        let q_host: Vec<f32> = (0..q_elems).map(|i| seeded_f32(i, 29, 14, 0.05)).collect();
        let gate_host: Vec<f32> = (0..q_elems).map(|i| seeded_f32(i, 23, 11, 0.1)).collect();
        let mut q_buf = Q35Buf::<f32>::alloc(q_elems).expect("q alloc");
        let mut gate_buf = Q35Buf::<f32>::alloc(q_elems).expect("gate alloc");
        q_buf.copy_from_host(&q_host, &stream).expect("q H2D");
        gate_buf.copy_from_host(&gate_host, &stream).expect("gate H2D");

        let mut d_sp = Q35Buf::<i32>::alloc(1).expect("d_sp alloc");
        let sp_i32 = i32::try_from(start_pos).expect("start_pos fits in i32");
        d_sp.copy_from_host(&[sp_i32], &stream).expect("d_sp H2D");

        let mut out_dev = Q35Buf::<f32>::alloc(q_elems).expect("out_dev alloc");
        let mut out_host = Q35Buf::<f32>::alloc(q_elems).expect("out_host alloc");

        gqa_attn_decode_multi_f32(
            &q_buf,
            &gate_buf,
            &k_cache,
            &v_cache,
            &mut out_dev,
            m,
            Some(&d_sp),
            0,
            n_q_heads,
            n_kv_heads,
            head_dim,
            max_ctx,
            scale,
            &stream,
        )
        .expect("gqa_attn_decode_multi_f32 with d_start_pos");
        gqa_attn_prefill_f32(
            &q_buf,
            &gate_buf,
            &k_cache,
            &v_cache,
            &mut out_host,
            m,
            start_pos,
            n_q_heads,
            n_kv_heads,
            head_dim,
            max_ctx,
            scale,
            &stream,
        )
        .expect("gqa_attn_prefill_f32 reference");

        let mut got = vec![0.0_f32; q_elems];
        let mut want = vec![0.0_f32; q_elems];
        out_dev.copy_to_host(&mut got, &stream).expect("got D2H");
        out_host.copy_to_host(&mut want, &stream).expect("want D2H");
        stream.sync().expect("sync D2H");
        assert_eq!(got, want, "d_start_pos multi-row GQA output must match host start_pos");
    }
}
