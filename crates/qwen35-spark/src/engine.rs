//! 64-layer Qwen3.5 (`Qwen3.8-3.6-27B`) inference engine for NVIDIA DGX Spark GB10.
//!
//! Combines:
//! - Direct GGUF mmap -> GB10 GPU weight upload (all 64 trunk layers: 48 Gated `DeltaNet` +
//!   16 Full GQA, `Q5_K` / `Q6_K` / `F32`)
//! - Exact hybrid prefix-state caching (snapshots `conv_state` + `ssm_state` + compact FP16 KV)
//! - Single-stream CUDA Graph decode (`B = 1`, zero CPU launch gaps across all 64 layers)
//! - True multi-slot batched decode (`B = 2..=4`, reading weights once across active streams)
//! - Chunked `cuBLASLt` Tensor Core prefill (`M > 4`)
//! - Dedicated continuous-batching scheduler thread for concurrent HTTP/SSE serving

use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};

use crate::cuda::{
    FullAttnRopeParams, Q35Buf, Q35Device, Q35Graph, Q35Stream, RowSlice, argmax_row_f32,
    causal_conv1d_silu_f32, causal_conv1d_silu_row_f32, causal_conv1d_silu_slice_f32, embed_q5k_f32,
    extract_topk_row_f32, f32_to_bf16, gated_delta_net_packed_f32, gated_delta_net_packed_row_f32,
    gated_delta_net_packed_slice_f32, gated_rmsnorm_silu_f32, gated_rmsnorm_silu_q8_1_f32,
    gdn_prep_packed_f32, gemm_q5k_bf16_in, gemm_q5k_f32, gemm_q6k_bf16_in, gemm_q6k_f32,
    gemv_q5k_gate_up_swiglu, gemv_q5k_q8_1, gemv_q6k_q8_1, gqa_attn_decode_f32,
    gqa_attn_decode_multi_f32, gqa_attn_decode_multi_slice_f32, gqa_attn_decode_row_f32,
    gqa_attn_prefill_f32, mtp_concat_norm_f32, q8_1_bytes, quantize_q8_1, release_upload_staging,
    residual_add_inplace_f32, residual_add_rmsnorm_q8_1_f32, rmsnorm_f32, rmsnorm_q8_1_f32,
    sample_top_k_p_row_f32, split_q_gate_norm_rope_f32, split_q_gate_norm_rope_row_f32,
    split_q_gate_norm_rope_slice_f32, swiglu_f32, swiglu_to_bf16,
};
use crate::gguf::{GgmlType, GgufFile, Qwen35Config};
use crate::tokenizer::Qwen35Tokenizer;

/// Maximum batch size natively supported by SM121 `Q5_K`/`Q6_K` batched decode GEMV.
pub const MAX_DECODE_BATCH: usize = 4;
const MTP_DRAFT_LEN: usize = 3;
const MAX_MTP_VERIFY_BATCH: usize = MAX_DECODE_BATCH * (1 + MTP_DRAFT_LEN);
const SMALL_PREFILL_Q8_MAX: usize = 64;
const SAMPLE_TOP_K_CAP: usize = 64;
const GIB: usize = 1024 * 1024 * 1024;
const PREFIX_CACHE_BYTES: usize = 4 * GIB;
pub(crate) const RUNTIME_HEADROOM_BYTES: usize = 8 * GIB;
pub(crate) const SCRATCH_BUDGET_BYTES: usize = 2 * GIB;

fn slot_state_bytes(config: &Qwen35Config, context: usize) -> usize {
    let trunk_attention = config.trunk_layer_count / config.full_attention_interval;
    let attention = trunk_attention + config.nextn_predict_layers;
    let recurrent = config.trunk_layer_count - trunk_attention;
    let kv = 2 * config.head_count_kv * config.key_length * context * size_of::<u16>();
    let conv_width = 2 * config.ssm_group_count * config.ssm_state_size + config.ssm_inner_size;
    let conv = (config.ssm_conv_kernel - 1) * conv_width;
    let ssm = config.ssm_time_step_rank * config.ssm_state_size * config.ssm_state_size;
    attention * kv + recurrent * (conv + ssm) * size_of::<f32>()
}

/// Configuration for [`Qwen35Engine`].
#[derive(Debug, Clone, Copy)]
pub struct EngineConfig {
    /// Maximum context length per slot (tokens).
    pub max_ctx: usize,
    /// Maximum concurrent active slots (`1..=4`).
    pub max_slots: usize,
    /// Chunk size for prefill Tensor Core passes.
    pub prefill_chunk: usize,
    /// Maximum number of hybrid prefix-state snapshots retained in GPU memory.
    pub max_prefix_snapshots: usize,
    /// Enable native `blk.64` Multi-Token Prediction (MTP) speculative decoding for `B=1` decode.
    pub enable_mtp: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_ctx: ds_config::qwen35::CONTEXT_LENGTH,
            max_slots: 4,
            prefill_chunk: 2048,
            max_prefix_snapshots: 8,
            enable_mtp: true,
        }
    }
}

/// Per-request sampling and stopping parameters.
#[derive(Debug, Clone)]
pub struct SamplingParams {
    /// Sampling temperature (`<= 0.0` selects greedy argmax).
    pub temperature: f32,
    /// Top-k cutoff (`1` selects greedy argmax; `<= 0` uses default kernel cap).
    pub top_k: i32,
    /// Nucleus top-p threshold in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Maximum generated tokens for this request.
    pub max_tokens: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 20,
            top_p: 0.95,
            seed: 42,
            max_tokens: 512,
        }
    }
}

/// Timing and token-count breakdown for a completed generation request.
#[derive(Debug, Clone, Copy, Default)]
pub struct RequestTimings {
    /// Prompt tokens evaluated (excluding prefix-cache hits).
    pub prompt_n: usize,
    /// Prompt tokens satisfied from hybrid prefix-state cache.
    pub cache_n: usize,
    /// Prefill duration in milliseconds.
    pub prompt_ms: f64,
    /// Number of generated tokens.
    pub predicted_n: usize,
    /// Total decode duration in milliseconds.
    pub predicted_ms: f64,
}

impl RequestTimings {
    /// Effective prompt evaluation throughput in tokens/sec.
    pub fn prompt_per_second(&self) -> f64 {
        if self.prompt_ms > 0.0 {
            let n_f = u32::try_from(self.prompt_n).map_or(0.0, f64::from);
            n_f / (self.prompt_ms / 1000.0)
        } else {
            0.0
        }
    }

    /// Effective decode throughput in tokens/sec.
    pub fn predicted_per_second(&self) -> f64 {
        if self.predicted_ms > 0.0 {
            let n_f = u32::try_from(self.predicted_n).map_or(0.0, f64::from);
            n_f / (self.predicted_ms / 1000.0)
        } else {
            0.0
        }
    }
}

/// Termination reason for a generation request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FinishReason {
    /// Reached an end-of-generation token (`<|im_end|>` or `<|endoftext|>`).
    Stop,
    /// Reached `max_tokens` or `max_ctx`.
    Length,
}

/// Streaming events emitted by the engine scheduler for one request.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum EngineEvent {
    /// Prefill completed; generation begins with the first sampled token following.
    PrefillDone {
        /// Newly evaluated prompt tokens.
        prompt_n: usize,
        /// Reused cached prefix tokens.
        cache_n: usize,
        /// Prefill latency in milliseconds.
        prompt_ms: f64,
    },
    /// One newly generated token ID.
    Token(u32),
    /// Request completed normally.
    Done {
        /// Reason generation ended.
        finish_reason: FinishReason,
        /// Aggregated timings for this request.
        timings: RequestTimings,
    },
    /// Engine encountered a runtime error while serving this request.
    Error(String),
}

/// Atomic server-wide metrics counters exposed via `GET /metrics`.
#[derive(Debug, Default)]
pub struct EngineMetrics {
    /// Total requests received.
    pub requests_total: AtomicU64,
    /// Total prompt tokens evaluated (excluding cache hits).
    pub prompt_tokens_total: AtomicU64,
    /// Total cached prefix tokens reused.
    pub cached_tokens_total: AtomicU64,
    /// Total prefix cache lookup tokens queried (`prompt_n + cache_n`).
    pub prefix_cache_queries_total: AtomicU64,
    /// Total decode tokens generated.
    pub generated_tokens_total: AtomicU64,
    /// Total prefix cache snapshot hits.
    pub prefix_cache_hits_total: AtomicU64,
    /// Currently active decode slots.
    pub active_slots: AtomicUsize,
    /// Last observed batch decode throughput (tok/s * 100, fixed-point).
    pub last_decode_tps_x100: AtomicU64,
    /// Total `blk.64` MTP speculative decode rounds executed.
    pub mtp_rounds_total: AtomicU64,
    /// Total draft tokens proposed by `blk.64`.
    pub mtp_drafts_total: AtomicU64,
    /// Total draft tokens accepted cleanly by trunk verification.
    pub mtp_accepted_total: AtomicU64,
    /// `DFlash2` verification rounds by active request count.
    pub dflash2_batches: [AtomicU64; crate::QWEN38_MAX_SLOTS],
    /// Total `DFlash2` tokens proposed across all requests.
    pub dflash2_proposed_total: AtomicU64,
    /// Total `DFlash2` proposals matched by greedy verification.
    pub dflash2_matched_total: AtomicU64,
    /// Speculative rounds scored with a tree for one request.
    pub dflash2_tree_rounds: AtomicU64,
    /// Speculative rounds served by a graph captured during worker startup.
    pub dflash2_precaptured_rounds: AtomicU64,
    /// Successful rounds using shared interleaved KV verification.
    pub dflash2_interleaved_rounds: AtomicU64,
}

#[derive(Debug)]
struct QuantWeight {
    buf: Q35Buf<u8>,
    qtype: GgmlType,
}

impl QuantWeight {
    fn upload(gguf: &GgufFile, name: &str, stream: &Q35Stream) -> Result<Self> {
        let view = gguf.tensor(name)?;
        let qtype = view.info.ggml_type;
        ensure!(
            matches!(qtype, GgmlType::Q5_K | GgmlType::Q6_K),
            "tensor {name} has unsupported quant type {qtype:?} (expected Q5_K or Q6_K)"
        );
        let mut buf = Q35Buf::<u8>::alloc(view.data.len())
            .with_context(|| format!("alloc GPU buffer for {name}"))?;
        buf.copy_from_bytes_staged(view.data, stream)
            .with_context(|| format!("upload {name} to GB10"))?;
        Ok(Self { buf, qtype })
    }

    fn gemv_q8(
        &self,
        x_q8: &Q35Buf<u8>,
        y: &mut Q35Buf<f32>,
        m: usize,
        n: usize,
        k: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        match self.qtype {
            GgmlType::Q5_K => gemv_q5k_q8_1(&self.buf, x_q8, y, m, n, k, stream),
            GgmlType::Q6_K => gemv_q6k_q8_1(&self.buf, x_q8, y, m, n, k, stream),
            other => bail!("unsupported quant type {other:?} in gemv_q8"),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Linear projection takes input, output, scratch, matrix dimensions, and CUDA stream"
    )]
    fn gemm_f32(
        &self,
        input: &Q35Buf<f32>,
        output: &mut Q35Buf<f32>,
        scratch: &mut Q35Buf<u8>,
        m: usize,
        n: usize,
        k: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        match self.qtype {
            GgmlType::Q5_K => gemm_q5k_f32(&self.buf, input, output, scratch, m, n, k, stream),
            GgmlType::Q6_K => gemm_q6k_f32(&self.buf, input, output, scratch, m, n, k, stream),
            other => bail!("unsupported quant type {other:?} in gemm_f32"),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "BF16-input GEMM takes BF16 activations, output, weight scratch, dims, and CUDA stream"
    )]
    fn gemm_bf16_in(
        &self,
        x_bf16: &Q35Buf<u16>,
        output: &mut Q35Buf<f32>,
        w_scratch: &mut Q35Buf<u8>,
        m: usize,
        n: usize,
        k: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        match self.qtype {
            GgmlType::Q5_K => {
                gemm_q5k_bf16_in(&self.buf, x_bf16, output, w_scratch, m, n, k, stream)
            }
            GgmlType::Q6_K => {
                gemm_q6k_bf16_in(&self.buf, x_bf16, output, w_scratch, m, n, k, stream)
            }
            other => bail!("unsupported quant type {other:?} in gemm_bf16_in"),
        }
    }
}

fn upload_f32(gguf: &GgufFile, name: &str, stream: &Q35Stream) -> Result<Q35Buf<f32>> {
    let view = gguf.tensor(name)?;
    ensure!(
        view.info.ggml_type == GgmlType::F32,
        "tensor {name} expected F32, found {:?}",
        view.info.ggml_type
    );
    let n_elems = view.data.len() / 4;
    let mut buf =
        Q35Buf::<f32>::alloc(n_elems).with_context(|| format!("alloc F32 GPU buffer {name}"))?;
    buf.copy_from_bytes_staged(view.data, stream)
        .with_context(|| format!("upload F32 tensor {name}"))?;
    Ok(buf)
}

#[derive(Debug)]
struct GdnLayerWeights {
    attn_qkv: QuantWeight,
    attn_gate: QuantWeight,
    ssm_alpha: QuantWeight,
    ssm_beta: QuantWeight,
    ssm_conv1d: Q35Buf<f32>,
    ssm_dt_bias: Q35Buf<f32>,
    ssm_a: Q35Buf<f32>,
    ssm_norm: Q35Buf<f32>,
    ssm_out: QuantWeight,
    gdn_idx: usize,
}

#[derive(Debug)]
struct FullAttnLayerWeights {
    q_proj: QuantWeight,
    k_proj: QuantWeight,
    v_proj: QuantWeight,
    q_norm: Q35Buf<f32>,
    k_norm: Q35Buf<f32>,
    o_proj: QuantWeight,
    slot_idx: usize,
}

#[derive(Debug)]
enum LayerAttn {
    Gdn(GdnLayerWeights),
    Full(FullAttnLayerWeights),
}

#[derive(Debug)]
struct TrunkLayer {
    attn_norm: Q35Buf<f32>,
    attn: LayerAttn,
    post_attn_norm: Q35Buf<f32>,
    ffn_gate: QuantWeight,
    ffn_up: QuantWeight,
    ffn_down: QuantWeight,
}

#[derive(Debug)]
struct MtpLayerWeights {
    enorm: Q35Buf<f32>,
    hnorm: Q35Buf<f32>,
    eh_proj: QuantWeight,
    attn_norm: Q35Buf<f32>,
    attn: FullAttnLayerWeights,
    post_attn_norm: Q35Buf<f32>,
    ffn_gate: QuantWeight,
    ffn_up: QuantWeight,
    ffn_down: QuantWeight,
    shared_head_norm: Q35Buf<f32>,
}

impl MtpLayerWeights {
    fn load(gguf: &GgufFile, il: usize, slot_idx: usize, stream: &Q35Stream) -> Result<(Self, usize)> {
        let pfx = format!("blk.{il}");
        let enorm = upload_f32(gguf, &format!("{pfx}.nextn.enorm.weight"), stream)?;
        let hnorm = upload_f32(gguf, &format!("{pfx}.nextn.hnorm.weight"), stream)?;
        let eh_proj = QuantWeight::upload(gguf, &format!("{pfx}.nextn.eh_proj.weight"), stream)?;
        let attn_norm = upload_f32(gguf, &format!("{pfx}.attn_norm.weight"), stream)?;
        let q_proj = QuantWeight::upload(gguf, &format!("{pfx}.attn_q.weight"), stream)?;
        let k_proj = QuantWeight::upload(gguf, &format!("{pfx}.attn_k.weight"), stream)?;
        let v_proj = QuantWeight::upload(gguf, &format!("{pfx}.attn_v.weight"), stream)?;
        let q_norm = upload_f32(gguf, &format!("{pfx}.attn_q_norm.weight"), stream)?;
        let k_norm = upload_f32(gguf, &format!("{pfx}.attn_k_norm.weight"), stream)?;
        let o_proj = QuantWeight::upload(gguf, &format!("{pfx}.attn_output.weight"), stream)?;
        let post_attn_norm =
            upload_f32(gguf, &format!("{pfx}.post_attention_norm.weight"), stream)?;
        let ffn_gate = QuantWeight::upload(gguf, &format!("{pfx}.ffn_gate.weight"), stream)?;
        let ffn_up = QuantWeight::upload(gguf, &format!("{pfx}.ffn_up.weight"), stream)?;
        let ffn_down = QuantWeight::upload(gguf, &format!("{pfx}.ffn_down.weight"), stream)?;
        let shared_head_norm =
            upload_f32(gguf, &format!("{pfx}.nextn.shared_head_norm.weight"), stream)?;

        let bytes = enorm.byte_len()
            + hnorm.byte_len()
            + eh_proj.buf.byte_len()
            + attn_norm.byte_len()
            + q_proj.buf.byte_len()
            + k_proj.buf.byte_len()
            + v_proj.buf.byte_len()
            + q_norm.byte_len()
            + k_norm.byte_len()
            + o_proj.buf.byte_len()
            + post_attn_norm.byte_len()
            + ffn_gate.buf.byte_len()
            + ffn_up.buf.byte_len()
            + ffn_down.buf.byte_len()
            + shared_head_norm.byte_len();

        let layer = Self {
            enorm,
            hnorm,
            eh_proj,
            attn_norm,
            attn: FullAttnLayerWeights {
                q_proj,
                k_proj,
                v_proj,
                q_norm,
                k_norm,
                o_proj,
                slot_idx,
            },
            post_attn_norm,
            ffn_gate,
            ffn_up,
            ffn_down,
            shared_head_norm,
        };
        Ok((layer, bytes))
    }
}

#[derive(Debug)]
struct ModelWeights {
    token_embd: QuantWeight,
    layers: Vec<TrunkLayer>,
    mtp: Option<MtpLayerWeights>,
    output_norm: Q35Buf<f32>,
    output: QuantWeight,
    n_gdn_layers: usize,
    n_attn_layers: usize,
    total_gpu_bytes: usize,
}

impl ModelWeights {
    #[expect(
        clippy::too_many_lines,
        reason = "Sequential GGUF weight upload across 48 GDN + 16 full-attention trunk layers"
    )]
    fn load(gguf: &GgufFile, cfg: &Qwen35Config, stream: &Q35Stream) -> Result<Self> {
        let mut total_bytes = 0usize;
        let token_embd = QuantWeight::upload(gguf, "token_embd.weight", stream)?;
        total_bytes += token_embd.buf.byte_len();

        let mut layers = Vec::with_capacity(cfg.trunk_layer_count);
        let mut gdn_idx = 0usize;
        let mut attn_idx = 0usize;

        for il in 0..cfg.trunk_layer_count {
            let attn_norm = upload_f32(gguf, &format!("blk.{il}.attn_norm.weight"), stream)?;
            total_bytes += attn_norm.byte_len();

            let attn = if cfg.is_full_attention_layer(il) {
                let attn_q = QuantWeight::upload(gguf, &format!("blk.{il}.attn_q.weight"), stream)?;
                let attn_k = QuantWeight::upload(gguf, &format!("blk.{il}.attn_k.weight"), stream)?;
                let attn_v = QuantWeight::upload(gguf, &format!("blk.{il}.attn_v.weight"), stream)?;
                let query_norm =
                    upload_f32(gguf, &format!("blk.{il}.attn_q_norm.weight"), stream)?;
                let key_norm =
                    upload_f32(gguf, &format!("blk.{il}.attn_k_norm.weight"), stream)?;
                let attn_output =
                    QuantWeight::upload(gguf, &format!("blk.{il}.attn_output.weight"), stream)?;
                total_bytes += attn_q.buf.byte_len()
                    + attn_k.buf.byte_len()
                    + attn_v.buf.byte_len()
                    + query_norm.byte_len()
                    + key_norm.byte_len()
                    + attn_output.buf.byte_len();
                let w = LayerAttn::Full(FullAttnLayerWeights {
                    q_proj: attn_q,
                    k_proj: attn_k,
                    v_proj: attn_v,
                    q_norm: query_norm,
                    k_norm: key_norm,
                    o_proj: attn_output,
                    slot_idx: attn_idx,
                });
                attn_idx += 1;
                w
            } else {
                let attn_qkv =
                    QuantWeight::upload(gguf, &format!("blk.{il}.attn_qkv.weight"), stream)?;
                let attn_gate =
                    QuantWeight::upload(gguf, &format!("blk.{il}.attn_gate.weight"), stream)?;
                let ssm_alpha =
                    QuantWeight::upload(gguf, &format!("blk.{il}.ssm_alpha.weight"), stream)?;
                let ssm_beta =
                    QuantWeight::upload(gguf, &format!("blk.{il}.ssm_beta.weight"), stream)?;
                let ssm_conv1d =
                    upload_f32(gguf, &format!("blk.{il}.ssm_conv1d.weight"), stream)?;
                let ssm_dt_bias = upload_f32(gguf, &format!("blk.{il}.ssm_dt.bias"), stream)?;
                let ssm_a = upload_f32(gguf, &format!("blk.{il}.ssm_a"), stream)?;
                let ssm_norm = upload_f32(gguf, &format!("blk.{il}.ssm_norm.weight"), stream)?;
                let ssm_out =
                    QuantWeight::upload(gguf, &format!("blk.{il}.ssm_out.weight"), stream)?;
                total_bytes += attn_qkv.buf.byte_len()
                    + attn_gate.buf.byte_len()
                    + ssm_alpha.buf.byte_len()
                    + ssm_beta.buf.byte_len()
                    + ssm_conv1d.byte_len()
                    + ssm_dt_bias.byte_len()
                    + ssm_a.byte_len()
                    + ssm_norm.byte_len()
                    + ssm_out.buf.byte_len();
                let w = LayerAttn::Gdn(GdnLayerWeights {
                    attn_qkv,
                    attn_gate,
                    ssm_alpha,
                    ssm_beta,
                    ssm_conv1d,
                    ssm_dt_bias,
                    ssm_a,
                    ssm_norm,
                    ssm_out,
                    gdn_idx,
                });
                gdn_idx += 1;
                w
            };

            let post_attn_norm =
                upload_f32(gguf, &format!("blk.{il}.post_attention_norm.weight"), stream)?;
            let ffn_gate = QuantWeight::upload(gguf, &format!("blk.{il}.ffn_gate.weight"), stream)?;
            let ffn_up = QuantWeight::upload(gguf, &format!("blk.{il}.ffn_up.weight"), stream)?;
            let ffn_down = QuantWeight::upload(gguf, &format!("blk.{il}.ffn_down.weight"), stream)?;
            total_bytes += post_attn_norm.byte_len()
                + ffn_gate.buf.byte_len()
                + ffn_up.buf.byte_len()
                + ffn_down.buf.byte_len();

            layers.push(TrunkLayer {
                attn_norm,
                attn,
                post_attn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let output_norm = upload_f32(gguf, "output_norm.weight", stream)?;
        let output = QuantWeight::upload(gguf, "output.weight", stream)?;
        total_bytes += output_norm.byte_len() + output.buf.byte_len();

        let mtp = if cfg.nextn_predict_layers > 0 {
            let (layer, mtp_bytes) =
                MtpLayerWeights::load(gguf, cfg.trunk_layer_count, attn_idx, stream)?;
            total_bytes += mtp_bytes;
            Some(layer)
        } else {
            None
        };

        stream.sync()?;
        release_upload_staging()?;

        Ok(Self {
            token_embd,
            layers,
            mtp,
            output_norm,
            output,
            n_gdn_layers: gdn_idx,
            n_attn_layers: attn_idx,
            total_gpu_bytes: total_bytes,
        })
    }
}

#[derive(Debug)]
struct SlotState {
    conv_states: Vec<Q35Buf<f32>>,
    ssm_states: Vec<Q35Buf<f32>>,
    k_caches: Vec<Q35Buf<u16>>,
    v_caches: Vec<Q35Buf<u16>>,
    mtp_k_cache: Option<Q35Buf<u16>>,
    mtp_v_cache: Option<Q35Buf<u16>>,
    mtp_pending_h: Option<Q35Buf<f32>>,
    mtp_pos: usize,
    mtp_synced: bool,
    d_pos: Q35Buf<i32>,
    d_seq_len: Q35Buf<i32>,
    d_token_in: Q35Buf<i32>,
    decode_graph: Option<Q35Graph>,
    mtp_draft_graph: Option<Q35Graph>,
    mtp_verify_graph_4: Option<Q35Graph>,
    pos: usize,
    tokens: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
enum MtpSlotMode {
    Disabled,
    Enabled,
}

impl SlotState {
    fn alloc(
        cfg: &Qwen35Config,
        n_gdn: usize,
        n_attn: usize,
        mtp_mode: MtpSlotMode,
        max_ctx: usize,
        stream: &Q35Stream,
    ) -> Result<Self> {
        let conv_dim = 2 * cfg.ssm_group_count * cfg.ssm_state_size + cfg.ssm_inner_size;
        let conv_elems = (cfg.ssm_conv_kernel - 1) * conv_dim;
        let ssm_elems = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size;
        let kv_elems = cfg.head_count_kv * max_ctx * cfg.key_length;

        let mut conv_states = Vec::with_capacity(n_gdn);
        let mut ssm_states = Vec::with_capacity(n_gdn);
        for _ in 0..n_gdn {
            conv_states.push(Q35Buf::<f32>::alloc_zeroed(conv_elems, stream)?);
            ssm_states.push(Q35Buf::<f32>::alloc_zeroed(ssm_elems, stream)?);
        }

        let mut k_caches = Vec::with_capacity(n_attn);
        let mut v_caches = Vec::with_capacity(n_attn);
        for _ in 0..n_attn {
            k_caches.push(Q35Buf::<u16>::alloc(kv_elems)?);
            v_caches.push(Q35Buf::<u16>::alloc(kv_elems)?);
        }

        let has_mtp = matches!(mtp_mode, MtpSlotMode::Enabled);
        let (mtp_key_buf, mtp_val_buf, mtp_pending_h) = if has_mtp {
            (
                Some(Q35Buf::<u16>::alloc(kv_elems)?),
                Some(Q35Buf::<u16>::alloc(kv_elems)?),
                Some(Q35Buf::<f32>::alloc_zeroed(cfg.embedding_length, stream)?),
            )
        } else {
            (None, None, None)
        };

        Ok(Self {
            conv_states,
            ssm_states,
            k_caches,
            v_caches,
            mtp_k_cache: mtp_key_buf,
            mtp_v_cache: mtp_val_buf,
            mtp_pending_h,
            mtp_pos: 0,
            mtp_synced: has_mtp,
            d_pos: Q35Buf::<i32>::alloc_zeroed(1, stream)?,
            d_seq_len: Q35Buf::<i32>::alloc_zeroed(1, stream)?,
            d_token_in: Q35Buf::<i32>::alloc_zeroed(1, stream)?,
            decode_graph: None,
            mtp_draft_graph: None,
            mtp_verify_graph_4: None,
            pos: 0,
            tokens: Vec::new(),
        })
    }

    fn reset(&mut self, stream: &Q35Stream) -> Result<()> {
        for conv in &mut self.conv_states {
            conv.zero(stream)?;
        }
        for ssm in &mut self.ssm_states {
            ssm.zero(stream)?;
        }
        if let Some(pending) = &mut self.mtp_pending_h {
            pending.zero(stream)?;
        }
        self.mtp_pos = 0;
        self.mtp_synced = self.mtp_k_cache.is_some();
        self.pos = 0;
        self.tokens.clear();
        Ok(())
    }
}

#[derive(Debug)]
struct PrefixSnapshot {
    tokens: Vec<u32>,
    conv_states: Vec<Q35Buf<f32>>,
    ssm_states: Vec<Q35Buf<f32>>,
    k_caches: Vec<Q35Buf<u16>>,
    v_caches: Vec<Q35Buf<u16>>,
    mtp_k_cache: Option<Q35Buf<u16>>,
    mtp_v_cache: Option<Q35Buf<u16>>,
    mtp_pending_h: Option<Q35Buf<f32>>,
    mtp_synced: bool,
    last_used: u64,
    bytes: usize,
}

#[derive(Debug, Clone, Copy)]
struct KvWindow {
    n_kv: usize,
    head_dim: usize,
    max_ctx: usize,
    n_toks: usize,
}

impl PrefixSnapshot {
    fn capture_kv_compact(
        src_k: &Q35Buf<u16>,
        src_v: &Q35Buf<u16>,
        win: KvWindow,
        stream: &Q35Stream,
    ) -> Result<(Q35Buf<u16>, Q35Buf<u16>)> {
        let compact_elems = win.n_kv * win.n_toks * win.head_dim;
        let mut dst_k = Q35Buf::<u16>::alloc(compact_elems)?;
        let mut dst_v = Q35Buf::<u16>::alloc(compact_elems)?;
        for kh in 0..win.n_kv {
            let src_off = kh * win.max_ctx * win.head_dim;
            let dst_off = kh * win.n_toks * win.head_dim;
            let count = win.n_toks * win.head_dim;
            dst_k.copy_range_from_device(dst_off, src_k, src_off, count, stream)?;
            dst_v.copy_range_from_device(dst_off, src_v, src_off, count, stream)?;
        }
        Ok((dst_k, dst_v))
    }

    fn restore_kv_compact(
        dst_k: &mut Q35Buf<u16>,
        dst_v: &mut Q35Buf<u16>,
        src_k: &Q35Buf<u16>,
        src_v: &Q35Buf<u16>,
        win: KvWindow,
        stream: &Q35Stream,
    ) -> Result<()> {
        for kh in 0..win.n_kv {
            let src_off = kh * win.n_toks * win.head_dim;
            let dst_off = kh * win.max_ctx * win.head_dim;
            let count = win.n_toks * win.head_dim;
            dst_k.copy_range_from_device(dst_off, src_k, src_off, count, stream)?;
            dst_v.copy_range_from_device(dst_off, src_v, src_off, count, stream)?;
        }
        Ok(())
    }

    fn capture_from_slot(
        slot: &SlotState,
        cfg: &Qwen35Config,
        max_ctx: usize,
        tick: u64,
        bytes: usize,
        stream: &Q35Stream,
    ) -> Result<Self> {
        let n_toks = slot.pos;
        let mut conv_states = Vec::with_capacity(slot.conv_states.len());
        for src in &slot.conv_states {
            let mut dst = Q35Buf::<f32>::alloc(src.len())?;
            dst.copy_from_device(src, src.len(), stream)?;
            conv_states.push(dst);
        }
        let mut ssm_states = Vec::with_capacity(slot.ssm_states.len());
        for src in &slot.ssm_states {
            let mut dst = Q35Buf::<f32>::alloc(src.len())?;
            dst.copy_from_device(src, src.len(), stream)?;
            ssm_states.push(dst);
        }
        let win = KvWindow {
            n_kv: cfg.head_count_kv,
            head_dim: cfg.key_length,
            max_ctx,
            n_toks,
        };
        let mut k_caches = Vec::with_capacity(slot.k_caches.len());
        let mut v_caches = Vec::with_capacity(slot.v_caches.len());
        for (src_k, src_v) in slot.k_caches.iter().zip(slot.v_caches.iter()) {
            let (dst_k, dst_v) = Self::capture_kv_compact(src_k, src_v, win, stream)?;
            k_caches.push(dst_k);
            v_caches.push(dst_v);
        }

        let (snap_mtp_k, snap_mtp_v, mtp_pending_h, mtp_synced) = if slot.mtp_synced
            && slot.mtp_pos == n_toks
            && let (Some(mk), Some(mv), Some(mp)) =
                (&slot.mtp_k_cache, &slot.mtp_v_cache, &slot.mtp_pending_h)
        {
            let (dk, dv) = Self::capture_kv_compact(mk, mv, win, stream)?;
            let mut dp = Q35Buf::<f32>::alloc(mp.len())?;
            dp.copy_from_device(mp, mp.len(), stream)?;
            (Some(dk), Some(dv), Some(dp), true)
        } else {
            (None, None, None, false)
        };

        Ok(Self {
            tokens: slot.tokens[..n_toks].to_vec(),
            conv_states,
            ssm_states,
            k_caches,
            v_caches,
            mtp_k_cache: snap_mtp_k,
            mtp_v_cache: snap_mtp_v,
            mtp_pending_h,
            mtp_synced,
            last_used: tick,
            bytes,
        })
    }

    fn restore_into_slot(
        &self,
        slot: &mut SlotState,
        cfg: &Qwen35Config,
        max_ctx: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        let n_toks = self.tokens.len();
        for (dst, src) in slot.conv_states.iter_mut().zip(self.conv_states.iter()) {
            dst.copy_from_device(src, src.len(), stream)?;
        }
        for (dst, src) in slot.ssm_states.iter_mut().zip(self.ssm_states.iter()) {
            dst.copy_from_device(src, src.len(), stream)?;
        }
        let win = KvWindow {
            n_kv: cfg.head_count_kv,
            head_dim: cfg.key_length,
            max_ctx,
            n_toks,
        };
        for ((dst_k, dst_v), (src_k, src_v)) in slot
            .k_caches
            .iter_mut()
            .zip(slot.v_caches.iter_mut())
            .zip(self.k_caches.iter().zip(self.v_caches.iter()))
        {
            Self::restore_kv_compact(dst_k, dst_v, src_k, src_v, win, stream)?;
        }

        if self.mtp_synced
            && let (Some(mk), Some(mv), Some(mp)) =
                (&mut slot.mtp_k_cache, &mut slot.mtp_v_cache, &mut slot.mtp_pending_h)
            && let (Some(sk), Some(sv), Some(sp)) =
                (&self.mtp_k_cache, &self.mtp_v_cache, &self.mtp_pending_h)
        {
            Self::restore_kv_compact(mk, mv, sk, sv, win, stream)?;
            mp.copy_from_device(sp, sp.len(), stream)?;
            slot.mtp_pos = n_toks;
            slot.mtp_synced = true;
        } else {
            slot.mtp_pos = 0;
            slot.mtp_synced = false;
        }

        slot.pos = n_toks;
        slot.tokens.clear();
        slot.tokens.extend_from_slice(&self.tokens);
        Ok(())
    }
}

/// Reusable GPU activation and scratch workspace sized for `max_chunk = max(prefill_chunk, 4)`.
#[derive(Debug)]
struct ScratchWorkspace {
    token_ids: Q35Buf<i32>,
    out_tokens: Q35Buf<i32>,
    hidden: Q35Buf<f32>,
    norm_buf: Q35Buf<f32>,
    last_hidden: Q35Buf<f32>,
    q8_buf: Q35Buf<u8>,
    gemm_scratch: Q35Buf<u8>,
    x_bf16: Q35Buf<u16>,
    // GDN intermediates
    qkv_buf: Q35Buf<f32>,
    conv_out: Q35Buf<f32>,
    z_buf: Q35Buf<f32>,
    alpha_raw: Q35Buf<f32>,
    beta_raw: Q35Buf<f32>,
    gdn_gate: Q35Buf<f32>,
    gdn_beta: Q35Buf<f32>,
    gdn_out: Q35Buf<f32>,
    gdn_norm_out: Q35Buf<f32>,
    // Full GQA intermediates
    q_gate_full: Q35Buf<f32>,
    q_split: Q35Buf<f32>,
    attn_gate: Q35Buf<f32>,
    k_proj: Q35Buf<f32>,
    v_proj: Q35Buf<f32>,
    attn_out: Q35Buf<f32>,
    // Shared projection / FFN intermediates
    proj_out: Q35Buf<f32>,
    ffn_gate: Q35Buf<f32>,
    ffn_up: Q35Buf<f32>,
    ffn_swiglu: Q35Buf<f32>,
    logits: Q35Buf<f32>,
    // MTP speculative decoding & exact GDN rollback buffers
    mtp_h_trunk: Q35Buf<f32>,
    mtp_h_cur: Q35Buf<f32>,
    mtp_h_next: Q35Buf<f32>,
    mtp_topk_vals: Q35Buf<f32>,
    mtp_topk_idxs: Q35Buf<i32>,
    mtp_backup_conv: Vec<Vec<Q35Buf<f32>>>,
    mtp_backup_ssm: Vec<Vec<Q35Buf<f32>>>,
    mtp_replay_qkv: Vec<Q35Buf<f32>>,
    mtp_replay_alpha: Vec<Q35Buf<f32>>,
    mtp_replay_beta: Vec<Q35Buf<f32>>,
}

impl ScratchWorkspace {
    fn alloc(cfg: &Qwen35Config, max_chunk: usize, n_gdn: usize, max_slots: usize) -> Result<Self> {
        let d = cfg.embedding_length;
        let ffn = cfg.feed_forward_length;
        let conv_dim = 2 * cfg.ssm_group_count * cfg.ssm_state_size + cfg.ssm_inner_size;
        let conv_elems = (cfg.ssm_conv_kernel - 1) * conv_dim;
        let nv = cfg.ssm_time_step_rank;
        let ssm_elems = nv * cfg.ssm_state_size * cfg.ssm_state_size;
        let q_dim = cfg.head_count * cfg.key_length;
        let kv_dim = cfg.head_count_kv * cfg.key_length;
        let max_q8_k = ffn.max(d).max(cfg.ssm_inner_size).max(q_dim).max(2 * d);
        let q8_bytes = q8_1_bytes(SMALL_PREFILL_Q8_MAX, max_q8_k)?;
        // 192 MiB holds full dequantized BF16 weights up to FFN [17408, 5120] (170 MiB) in 1 call
        let gemm_scratch_bytes = 192 * 1024 * 1024;

        let mut mtp_backup_conv = Vec::with_capacity(max_slots);
        let mut mtp_backup_ssm = Vec::with_capacity(max_slots);
        for _ in 0..max_slots {
            let mut slot_conv = Vec::with_capacity(n_gdn);
            let mut slot_ssm = Vec::with_capacity(n_gdn);
            for _ in 0..n_gdn {
                slot_conv.push(Q35Buf::<f32>::alloc(conv_elems)?);
                slot_ssm.push(Q35Buf::<f32>::alloc(ssm_elems)?);
            }
            mtp_backup_conv.push(slot_conv);
            mtp_backup_ssm.push(slot_ssm);
        }
        let mut mtp_replay_qkv = Vec::with_capacity(n_gdn);
        let mut mtp_replay_alpha = Vec::with_capacity(n_gdn);
        let mut mtp_replay_beta = Vec::with_capacity(n_gdn);
        for _ in 0..n_gdn {
            mtp_replay_qkv.push(Q35Buf::<f32>::alloc(MAX_MTP_VERIFY_BATCH * conv_dim)?);
            mtp_replay_alpha.push(Q35Buf::<f32>::alloc(MAX_MTP_VERIFY_BATCH * nv)?);
            mtp_replay_beta.push(Q35Buf::<f32>::alloc(MAX_MTP_VERIFY_BATCH * nv)?);
        }

        Ok(Self {
            token_ids: Q35Buf::<i32>::alloc(max_chunk)?,
            out_tokens: Q35Buf::<i32>::alloc(MAX_MTP_VERIFY_BATCH)?,
            hidden: Q35Buf::<f32>::alloc(max_chunk * d)?,
            norm_buf: Q35Buf::<f32>::alloc(max_chunk * d)?,
            last_hidden: Q35Buf::<f32>::alloc(d)?,
            q8_buf: Q35Buf::<u8>::alloc(q8_bytes)?,
            gemm_scratch: Q35Buf::<u8>::alloc(gemm_scratch_bytes)?,
            x_bf16: Q35Buf::<u16>::alloc(max_chunk * ffn)?,
            qkv_buf: Q35Buf::<f32>::alloc(max_chunk * conv_dim)?,
            conv_out: Q35Buf::<f32>::alloc(max_chunk * conv_dim)?,
            z_buf: Q35Buf::<f32>::alloc(max_chunk * cfg.ssm_inner_size)?,
            alpha_raw: Q35Buf::<f32>::alloc(max_chunk * cfg.ssm_time_step_rank)?,
            beta_raw: Q35Buf::<f32>::alloc(max_chunk * cfg.ssm_time_step_rank)?,
            gdn_gate: Q35Buf::<f32>::alloc(max_chunk * cfg.ssm_time_step_rank)?,
            gdn_beta: Q35Buf::<f32>::alloc(max_chunk * cfg.ssm_time_step_rank)?,
            gdn_out: Q35Buf::<f32>::alloc(max_chunk * cfg.ssm_inner_size)?,
            gdn_norm_out: Q35Buf::<f32>::alloc(max_chunk * cfg.ssm_inner_size)?,
            q_gate_full: Q35Buf::<f32>::alloc(max_chunk * q_dim * 2)?,
            q_split: Q35Buf::<f32>::alloc(max_chunk * q_dim)?,
            attn_gate: Q35Buf::<f32>::alloc(max_chunk * q_dim)?,
            k_proj: Q35Buf::<f32>::alloc(max_chunk * kv_dim)?,
            v_proj: Q35Buf::<f32>::alloc(max_chunk * kv_dim)?,
            attn_out: Q35Buf::<f32>::alloc(max_chunk * q_dim)?,
            proj_out: Q35Buf::<f32>::alloc(max_chunk * d)?,
            ffn_gate: Q35Buf::<f32>::alloc(max_chunk * ffn)?,
            ffn_up: Q35Buf::<f32>::alloc(max_chunk * ffn)?,
            ffn_swiglu: Q35Buf::<f32>::alloc(SMALL_PREFILL_Q8_MAX * ffn)?,
            logits: Q35Buf::<f32>::alloc(MAX_MTP_VERIFY_BATCH * cfg.vocab_size)?,
            mtp_h_trunk: Q35Buf::<f32>::alloc(max_chunk * d)?,
            mtp_h_cur: Q35Buf::<f32>::alloc(MAX_DECODE_BATCH * d)?,
            mtp_h_next: Q35Buf::<f32>::alloc(MAX_DECODE_BATCH * d)?,
            mtp_topk_vals: Q35Buf::<f32>::alloc(MAX_MTP_VERIFY_BATCH * SAMPLE_TOP_K_CAP)?,
            mtp_topk_idxs: Q35Buf::<i32>::alloc(MAX_MTP_VERIFY_BATCH * SAMPLE_TOP_K_CAP)?,
            mtp_backup_conv,
            mtp_backup_ssm,
            mtp_replay_qkv,
            mtp_replay_alpha,
            mtp_replay_beta,
        })
    }
}

#[derive(Debug, Clone, Copy)]
enum MtpHiddenSrc {
    NormBuf,
    ScratchCur,
}

#[derive(Debug, Clone, Copy)]
enum MtpVerifyPos {
    Host,
    Device,
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn splitmix64_unit_f32(state: &mut u64) -> f32 {
    let bits = u32::try_from(splitmix64_next(state) >> 40).unwrap_or(0);
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "Uniform 24-bit mantissa mapped cleanly into [0.0, 1.0)"
    )]
    let unit = (bits as f32) / ((1_u32 << 24) as f32);
    unit
}

type SparseDist = Vec<(usize, f32)>;

#[derive(Debug)]
struct MtpDraftBatch {
    drafts: Vec<u32>,
    dists: Vec<SparseDist>,
}

fn top_k_effective(top_k: i32, vocab_size: usize) -> usize {
    if top_k > 0 {
        usize::try_from(top_k)
            .unwrap_or(SAMPLE_TOP_K_CAP)
            .min(SAMPLE_TOP_K_CAP)
            .min(vocab_size)
    } else {
        SAMPLE_TOP_K_CAP.min(vocab_size)
    }
}

pub(crate) fn build_top_kp_from_topk(
    vals: &[f32],
    idxs: &[i32],
    temperature: f32,
    top_p: f32,
) -> SparseDist {
    let inv_temp = 1.0_f32 / temperature.max(1e-6);
    let max_logit = vals.first().copied().unwrap_or(0.0_f32);
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(vals.len());
    let mut sum = 0.0_f32;
    for (&val, &raw_idx) in vals.iter().zip(idxs.iter()) {
        let Ok(tok_id) = usize::try_from(raw_idx) else {
            continue;
        };
        if raw_idx == i32::MAX {
            break;
        }
        let p = ((val - max_logit) * inv_temp).exp();
        probs.push((tok_id, p));
        sum += p;
    }
    if sum > 0.0_f32 {
        for item in &mut probs {
            item.1 /= sum;
        }
    }

    let cutoff = if (0.0_f32..1.0_f32).contains(&top_p) {
        top_p
    } else {
        1.0_f32
    };
    let mut kept = Vec::with_capacity(probs.len());
    let mut cum = 0.0_f32;
    let mut norm_sum = 0.0_f32;
    for (idx, &(tok_id, prob)) in probs.iter().enumerate() {
        if idx > 0 && cum >= cutoff {
            break;
        }
        cum += prob;
        norm_sum += prob;
        kept.push((tok_id, prob));
    }
    if norm_sum > 0.0_f32 {
        for item in &mut kept {
            item.1 /= norm_sum;
        }
    }
    kept
}

fn lookup_dist_prob(dist: &[(usize, f32)], tok_id: usize) -> f32 {
    dist.iter()
        .find_map(|&(id, prob)| if id == tok_id { Some(prob) } else { None })
        .unwrap_or(0.0_f32)
}

pub(crate) fn sample_from_dist(dist: &[(usize, f32)], rng_state: &mut u64) -> u32 {
    let target = splitmix64_unit_f32(rng_state);
    let mut acc = 0.0_f32;
    let mut chosen = dist.first().map_or(0usize, |item| item.0);
    for &(tok_id, prob) in dist {
        acc += prob;
        if target <= acc {
            chosen = tok_id;
            break;
        }
    }
    u32::try_from(chosen).unwrap_or(0)
}

fn sample_residual_dist(
    target_dist: &[(usize, f32)],
    draft_dist: &[(usize, f32)],
    rng_state: &mut u64,
) -> u32 {
    let mut residual: Vec<(usize, f32)> = Vec::with_capacity(target_dist.len());
    let mut res_sum = 0.0_f32;
    for &(tok_id, pt) in target_dist {
        let qd = lookup_dist_prob(draft_dist, tok_id);
        let diff = (pt - qd).max(0.0_f32);
        if diff > 0.0_f32 {
            res_sum += diff;
            residual.push((tok_id, diff));
        }
    }
    if res_sum <= 0.0_f32 {
        return sample_from_dist(target_dist, rng_state);
    }
    let threshold = splitmix64_unit_f32(rng_state) * res_sum;
    let mut acc = 0.0_f32;
    let mut chosen = residual[0].0;
    for &(tok_id, weight) in &residual {
        acc += weight;
        if threshold <= acc {
            chosen = tok_id;
            break;
        }
    }
    u32::try_from(chosen).unwrap_or(0)
}

/// Core 64-layer Qwen3.5 inference engine bound to NVIDIA DGX Spark GB10.
#[derive(Debug)]
pub struct Qwen35Engine {
    device: Q35Device,
    stream: Q35Stream,
    config: Qwen35Config,
    engine_cfg: EngineConfig,
    tokenizer: Arc<Qwen35Tokenizer>,
    weights: ModelWeights,
    slots: Vec<SlotState>,
    scratch: ScratchWorkspace,
    snapshots: Vec<PrefixSnapshot>,
    snap_tick: u64,
    boot_ms: f64,
    im_end_id: Option<u32>,
    newline_id: Option<u32>,
}

impl Qwen35Engine {
    /// Load a Qwen3.5 GGUF checkpoint onto GB10 and allocate slot states + scratch workspace.
    ///
    /// # Errors
    /// Returns an error if GGUF parsing, tokenizer construction, GB10 init, or weight upload fails.
    pub fn load(mut engine_cfg: EngineConfig) -> Result<Self> {
        let t0 = Instant::now();
        engine_cfg.max_slots = engine_cfg.max_slots.clamp(1, MAX_DECODE_BATCH);
        engine_cfg.prefill_chunk = engine_cfg.prefill_chunk.max(16);

        let model_path = ds_config::require_qwen35_gguf()?;
        let gguf = GgufFile::open(&model_path)?;
        let config = gguf.qwen35_config()?;
        ensure!(
            config.context_length == ds_config::qwen35::CONTEXT_LENGTH
                && engine_cfg.max_ctx == config.context_length,
            "Qwen requires its fixed native context of {} tokens",
            ds_config::qwen35::CONTEXT_LENGTH
        );
        let tokenizer = Arc::new(Qwen35Tokenizer::from_gguf(&gguf)?);
        let im_end_id = tokenizer.token_id("<|im_end|>");
        let newline_id = tokenizer.encode("\n").first().copied();

        let device = Q35Device::init()?;
        let checkpoint_bytes = usize::try_from(fs::metadata(&model_path)?.len())?;
        let slot_bytes = slot_state_bytes(&config, engine_cfg.max_ctx);
        let required = checkpoint_bytes
            + engine_cfg.max_slots * slot_bytes
            + PREFIX_CACHE_BYTES
            + SCRATCH_BUDGET_BYTES
            + RUNTIME_HEADROOM_BYTES;
        let available = ds_config::read_proc_meminfo_bytes()
            .and_then(|(bytes, _)| usize::try_from(bytes).ok())
            .unwrap_or(device.initial_free_bytes);
        ensure!(
            available >= required,
            "Qwen needs {required} bytes for weights, {} full-context slots, prefix cache, scratch, and headroom; GB10 has {available} bytes available",
            engine_cfg.max_slots
        );
        let stream = Q35Stream::new()?;
        let weights = ModelWeights::load(&gguf, &config, &stream)?;

        let mtp_mode = if weights.mtp.is_some() {
            MtpSlotMode::Enabled
        } else {
            MtpSlotMode::Disabled
        };
        let mut slots = Vec::with_capacity(engine_cfg.max_slots);
        for _ in 0..engine_cfg.max_slots {
            slots.push(SlotState::alloc(
                &config,
                weights.n_gdn_layers,
                weights.n_attn_layers,
                mtp_mode,
                engine_cfg.max_ctx,
                &stream,
            )?);
        }
        let max_chunk = engine_cfg.prefill_chunk.max(MAX_MTP_VERIFY_BATCH);
        let scratch = ScratchWorkspace::alloc(
            &config,
            max_chunk,
            weights.n_gdn_layers,
            engine_cfg.max_slots,
        )?;
        stream.sync()?;

        let boot_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            device,
            stream,
            config,
            engine_cfg,
            tokenizer,
            weights,
            slots,
            scratch,
            snapshots: Vec::new(),
            snap_tick: 0,
            boot_ms,
            im_end_id,
            newline_id,
        })
    }

    /// Return the active GB10 device info.
    pub fn device(&self) -> Q35Device {
        self.device
    }

    /// Return the loaded model configuration.
    pub fn config(&self) -> &Qwen35Config {
        &self.config
    }

    /// Return the engine runtime configuration.
    pub fn engine_config(&self) -> EngineConfig {
        self.engine_cfg
    }

    /// Return the loaded tokenizer.
    pub fn tokenizer(&self) -> Arc<Qwen35Tokenizer> {
        Arc::clone(&self.tokenizer)
    }

    /// Model load / warm-boot time in milliseconds.
    pub fn boot_ms(&self) -> f64 {
        self.boot_ms
    }

    /// Total GPU bytes occupied by model weights.
    pub fn weight_bytes(&self) -> usize {
        self.weights.total_gpu_bytes
    }

    /// Detect the end index of a leading `<|im_start|>system...<|im_end|>\n` prefix for
    /// shared-system-prompt caching across concurrent requests.
    fn find_system_prefix_boundary(&self, prompt: &[u32]) -> Option<usize> {
        let im_end = self.im_end_id?;
        // Find the first <|im_end|> in the prompt
        let end_idx = prompt.iter().position(|&t| t == im_end)?;
        let mut boundary = end_idx + 1;
        if let Some(nl) = self.newline_id
            && prompt.get(boundary) == Some(&nl)
        {
            boundary += 1;
        }
        // Only snapshot meaningful shared system prefixes (>= 32 tokens and strictly shorter than prompt)
        if boundary >= 32 && boundary + 4 < prompt.len() {
            Some(boundary)
        } else {
            None
        }
    }

    fn in_place_prefix_len(&self, slot_idx: usize, prompt: &[u32]) -> usize {
        let slot = &self.slots[slot_idx];
        if slot.pos > 0
            && slot.pos == slot.tokens.len()
            && slot.pos < prompt.len()
            && prompt[..slot.pos] == slot.tokens[..]
        {
            slot.pos
        } else {
            0
        }
    }

    fn find_best_snapshot(&self, prompt: &[u32]) -> Option<(usize, usize, bool)> {
        let mut best_match: Option<(usize, usize, bool)> = None;
        for (idx, snap) in self.snapshots.iter().enumerate() {
            let n = snap.tokens.len();
            let best_len = best_match.map_or(0, |(_, len, _)| len);
            if n > best_len && n < prompt.len() && prompt[..n] == snap.tokens[..] {
                best_match = Some((idx, n, snap.mtp_synced));
            }
        }
        best_match
    }

    fn save_snapshot_from_slot(&mut self, slot_idx: usize) -> Result<()> {
        if self.engine_cfg.max_prefix_snapshots == 0 {
            return Ok(());
        }
        let n_toks = self.slots[slot_idx].pos;
        if n_toks < 32 {
            return Ok(());
        }
        // Skip duplicate token sequence
        let cur_tokens = &self.slots[slot_idx].tokens[..n_toks];
        if let Some(existing) = self
            .snapshots
            .iter_mut()
            .find(|s| s.tokens.as_slice() == cur_tokens)
        {
            self.snap_tick += 1;
            existing.last_used = self.snap_tick;
            return Ok(());
        }
        self.snap_tick += 1;
        let bytes = slot_state_bytes(&self.config, n_toks);
        if bytes > PREFIX_CACHE_BYTES {
            return Ok(());
        }
        let mut retained_bytes: usize = self.snapshots.iter().map(|snap| snap.bytes).sum();
        while self.snapshots.len() >= self.engine_cfg.max_prefix_snapshots
            || retained_bytes + bytes > PREFIX_CACHE_BYTES
        {
            let Some((evict_idx, oldest)) = self
                .snapshots
                .iter()
                .enumerate()
                .min_by_key(|(_, snap)| snap.last_used)
            else {
                break;
            };
            retained_bytes -= oldest.bytes;
            self.snapshots.swap_remove(evict_idx);
        }
        let snap = PrefixSnapshot::capture_from_slot(
            &self.slots[slot_idx],
            &self.config,
            self.engine_cfg.max_ctx,
            self.snap_tick,
            bytes,
            &self.stream,
        )?;
        self.snapshots.push(snap);
        Ok(())
    }

    /// Run a forward pass for `tokens` into `slot_idx` (prefill path, supports any `m >= 1`).
    /// The final prompt chunk produces logits for its last token.
    #[expect(
        clippy::too_many_lines,
        reason = "Unrolled 64-layer GDN + Full GQA + FFN prefill forward pass"
    )]
    fn forward_prefill_chunk(
        &mut self,
        slot_idx: usize,
        tokens: &[u32],
        prompt_len: usize,
    ) -> Result<()> {
        let compute_last_logits = self.slots[slot_idx].pos + tokens.len() == prompt_len;
        let m = tokens.len();
        ensure!(m > 0, "prefill chunk cannot be empty");
        let start_pos = self.slots[slot_idx].pos;
        ensure!(
            start_pos + m <= self.engine_cfg.max_ctx,
            "context length {} exceeds max_ctx {}",
            start_pos + m,
            self.engine_cfg.max_ctx
        );

        let d = self.config.embedding_length;
        let ffn = self.config.feed_forward_length;
        let eps = self.config.rms_norm_eps;
        let nk = self.config.ssm_group_count;
        let nv = self.config.ssm_time_step_rank;
        let s_v = self.config.ssm_state_size;
        let d_inner = self.config.ssm_inner_size;
        let conv_dim = 2 * nk * s_v + d_inner;
        let nq = self.config.head_count;
        let nkv = self.config.head_count_kv;
        let hd = self.config.key_length;
        let q_dim = nq * hd;
        let kv_dim = nkv * hd;
        let attn_scale = 1.0f32 / 16.0f32; // 1 / sqrt(256)

        // Upload token IDs and embed
        let tok_i32: Vec<i32> = tokens
            .iter()
            .map(|&t| i32::try_from(t).context("token id overflow"))
            .collect::<Result<Vec<_>>>()?;
        self.scratch.token_ids.copy_from_host(&tok_i32, &self.stream)?;
        embed_q5k_f32(
            &self.weights.token_embd.buf,
            &self.scratch.token_ids,
            &mut self.scratch.hidden,
            m,
            d,
            &self.stream,
        )?;

        let start_pos_i32 = i32::try_from(start_pos).context("start_pos overflow")?;
        let slot = &mut self.slots[slot_idx];

        for layer in &self.weights.layers {
            rmsnorm_f32(
                &self.scratch.hidden,
                &layer.attn_norm,
                &mut self.scratch.norm_buf,
                m,
                d,
                eps,
                &self.stream,
            )?;

            match &layer.attn {
                LayerAttn::Gdn(gdn) => {
                    if m <= SMALL_PREFILL_Q8_MAX {
                        quantize_q8_1(
                            &self.scratch.norm_buf,
                            &mut self.scratch.q8_buf,
                            m,
                            d,
                            &self.stream,
                        )?;
                        gdn.attn_qkv.gemv_q8(
                            &self.scratch.q8_buf,
                            &mut self.scratch.qkv_buf,
                            m,
                            conv_dim,
                            d,
                            &self.stream,
                        )?;
                        gdn.attn_gate.gemv_q8(
                            &self.scratch.q8_buf,
                            &mut self.scratch.z_buf,
                            m,
                            d_inner,
                            d,
                            &self.stream,
                        )?;
                        gdn.ssm_alpha.gemv_q8(
                            &self.scratch.q8_buf,
                            &mut self.scratch.alpha_raw,
                            m,
                            nv,
                            d,
                            &self.stream,
                        )?;
                        gdn.ssm_beta.gemv_q8(
                            &self.scratch.q8_buf,
                            &mut self.scratch.beta_raw,
                            m,
                            nv,
                            d,
                            &self.stream,
                        )?;
                    } else {
                        f32_to_bf16(&self.scratch.norm_buf, &mut self.scratch.x_bf16, m * d, &self.stream)?;
                        gdn.attn_qkv.gemm_bf16_in(
                            &self.scratch.x_bf16,
                            &mut self.scratch.qkv_buf,
                            &mut self.scratch.gemm_scratch,
                            m,
                            conv_dim,
                            d,
                            &self.stream,
                        )?;
                        gdn.attn_gate.gemm_bf16_in(
                            &self.scratch.x_bf16,
                            &mut self.scratch.z_buf,
                            &mut self.scratch.gemm_scratch,
                            m,
                            d_inner,
                            d,
                            &self.stream,
                        )?;
                        gdn.ssm_alpha.gemm_bf16_in(
                            &self.scratch.x_bf16,
                            &mut self.scratch.alpha_raw,
                            &mut self.scratch.gemm_scratch,
                            m,
                            nv,
                            d,
                            &self.stream,
                        )?;
                        gdn.ssm_beta.gemm_bf16_in(
                            &self.scratch.x_bf16,
                            &mut self.scratch.beta_raw,
                            &mut self.scratch.gemm_scratch,
                            m,
                            nv,
                            d,
                            &self.stream,
                        )?;
                    }

                    causal_conv1d_silu_f32(
                        &self.scratch.qkv_buf,
                        &gdn.ssm_conv1d,
                        &mut slot.conv_states[gdn.gdn_idx],
                        &mut self.scratch.conv_out,
                        m,
                        conv_dim,
                        &self.stream,
                    )?;
                    gdn_prep_packed_f32(
                        &mut self.scratch.conv_out,
                        &self.scratch.alpha_raw,
                        &self.scratch.beta_raw,
                        &gdn.ssm_dt_bias,
                        &gdn.ssm_a,
                        &mut self.scratch.gdn_gate,
                        &mut self.scratch.gdn_beta,
                        m,
                        nk,
                        nv,
                        s_v,
                        eps,
                        &self.stream,
                    )?;
                    gated_delta_net_packed_f32(
                        &self.scratch.conv_out,
                        &self.scratch.gdn_gate,
                        &self.scratch.gdn_beta,
                        &mut slot.ssm_states[gdn.gdn_idx],
                        &mut self.scratch.gdn_out,
                        m,
                        nk,
                        nv,
                        s_v,
                        &self.stream,
                    )?;
                    gated_rmsnorm_silu_f32(
                        &self.scratch.gdn_out,
                        &gdn.ssm_norm,
                        &self.scratch.z_buf,
                        &mut self.scratch.gdn_norm_out,
                        m,
                        nv,
                        s_v,
                        eps,
                        &self.stream,
                    )?;
                    gdn.ssm_out.gemm_f32(
                        &self.scratch.gdn_norm_out,
                        &mut self.scratch.proj_out,
                        &mut self.scratch.gemm_scratch,
                        m,
                        d,
                        d_inner,
                        &self.stream,
                    )?;
                }
                LayerAttn::Full(fa) => {
                    if m <= SMALL_PREFILL_Q8_MAX {
                        quantize_q8_1(
                            &self.scratch.norm_buf,
                            &mut self.scratch.q8_buf,
                            m,
                            d,
                            &self.stream,
                        )?;
                        fa.q_proj.gemv_q8(
                            &self.scratch.q8_buf,
                            &mut self.scratch.q_gate_full,
                            m,
                            q_dim * 2,
                            d,
                            &self.stream,
                        )?;
                        fa.k_proj.gemv_q8(
                            &self.scratch.q8_buf,
                            &mut self.scratch.k_proj,
                            m,
                            kv_dim,
                            d,
                            &self.stream,
                        )?;
                        fa.v_proj.gemv_q8(
                            &self.scratch.q8_buf,
                            &mut self.scratch.v_proj,
                            m,
                            kv_dim,
                            d,
                            &self.stream,
                        )?;
                    } else {
                        f32_to_bf16(&self.scratch.norm_buf, &mut self.scratch.x_bf16, m * d, &self.stream)?;
                        fa.q_proj.gemm_bf16_in(
                            &self.scratch.x_bf16,
                            &mut self.scratch.q_gate_full,
                            &mut self.scratch.gemm_scratch,
                            m,
                            q_dim * 2,
                            d,
                            &self.stream,
                        )?;
                        fa.k_proj.gemm_bf16_in(
                            &self.scratch.x_bf16,
                            &mut self.scratch.k_proj,
                            &mut self.scratch.gemm_scratch,
                            m,
                            kv_dim,
                            d,
                            &self.stream,
                        )?;
                        fa.v_proj.gemm_bf16_in(
                            &self.scratch.x_bf16,
                            &mut self.scratch.v_proj,
                            &mut self.scratch.gemm_scratch,
                            m,
                            kv_dim,
                            d,
                            &self.stream,
                        )?;
                    }

                    split_q_gate_norm_rope_f32(
                        &self.scratch.q_gate_full,
                        &self.scratch.k_proj,
                        &self.scratch.v_proj,
                        &fa.q_norm,
                        &fa.k_norm,
                        &mut self.scratch.q_split,
                        &mut self.scratch.attn_gate,
                        &mut slot.k_caches[fa.slot_idx],
                        &mut slot.v_caches[fa.slot_idx],
                        None,
                        FullAttnRopeParams {
                            m,
                            start_pos_host: start_pos_i32,
                            n_q_heads: nq,
                            n_kv_heads: nkv,
                            head_dim: hd,
                            n_rot: self.config.rope_dimension_count,
                            max_ctx: self.engine_cfg.max_ctx,
                            eps,
                            freq_base: self.config.rope_freq_base,
                        },
                        &self.stream,
                    )?;
                    gqa_attn_prefill_f32(
                        &self.scratch.q_split,
                        &self.scratch.attn_gate,
                        &slot.k_caches[fa.slot_idx],
                        &slot.v_caches[fa.slot_idx],
                        &mut self.scratch.attn_out,
                        m,
                        start_pos,
                        nq,
                        nkv,
                        hd,
                        self.engine_cfg.max_ctx,
                        attn_scale,
                        &self.stream,
                    )?;
                    fa.o_proj.gemm_f32(
                        &self.scratch.attn_out,
                        &mut self.scratch.proj_out,
                        &mut self.scratch.gemm_scratch,
                        m,
                        d,
                        q_dim,
                        &self.stream,
                    )?;
                }
            }

            residual_add_inplace_f32(
                &mut self.scratch.hidden,
                &self.scratch.proj_out,
                m * d,
                &self.stream,
            )?;

            // FFN block
            rmsnorm_f32(
                &self.scratch.hidden,
                &layer.post_attn_norm,
                &mut self.scratch.norm_buf,
                m,
                d,
                eps,
                &self.stream,
            )?;

            if m <= MAX_DECODE_BATCH
                && layer.ffn_gate.qtype == GgmlType::Q5_K
                && layer.ffn_up.qtype == GgmlType::Q5_K
            {
                quantize_q8_1(
                    &self.scratch.norm_buf,
                    &mut self.scratch.q8_buf,
                    m,
                    d,
                    &self.stream,
                )?;
                gemv_q5k_gate_up_swiglu(
                    &layer.ffn_gate.buf,
                    &layer.ffn_up.buf,
                    &self.scratch.q8_buf,
                    &mut self.scratch.ffn_gate,
                    m,
                    ffn,
                    d,
                    &self.stream,
                )?;
            } else if m <= SMALL_PREFILL_Q8_MAX {
                quantize_q8_1(
                    &self.scratch.norm_buf,
                    &mut self.scratch.q8_buf,
                    m,
                    d,
                    &self.stream,
                )?;
                layer.ffn_gate.gemv_q8(
                    &self.scratch.q8_buf,
                    &mut self.scratch.ffn_gate,
                    m,
                    ffn,
                    d,
                    &self.stream,
                )?;
                layer.ffn_up.gemv_q8(
                    &self.scratch.q8_buf,
                    &mut self.scratch.ffn_up,
                    m,
                    ffn,
                    d,
                    &self.stream,
                )?;
                swiglu_f32(
                    &self.scratch.ffn_gate,
                    &self.scratch.ffn_up,
                    &mut self.scratch.ffn_swiglu,
                    m * ffn,
                    &self.stream,
                )?;
                quantize_q8_1(
                    &self.scratch.ffn_swiglu,
                    &mut self.scratch.q8_buf,
                    m,
                    ffn,
                    &self.stream,
                )?;
                layer.ffn_down.gemv_q8(
                    &self.scratch.q8_buf,
                    &mut self.scratch.proj_out,
                    m,
                    d,
                    ffn,
                    &self.stream,
                )?;
                residual_add_inplace_f32(
                    &mut self.scratch.hidden,
                    &self.scratch.proj_out,
                    m * d,
                    &self.stream,
                )?;
                continue;
            } else {
                f32_to_bf16(&self.scratch.norm_buf, &mut self.scratch.x_bf16, m * d, &self.stream)?;
                layer.ffn_gate.gemm_bf16_in(
                    &self.scratch.x_bf16,
                    &mut self.scratch.ffn_gate,
                    &mut self.scratch.gemm_scratch,
                    m,
                    ffn,
                    d,
                    &self.stream,
                )?;
                layer.ffn_up.gemm_bf16_in(
                    &self.scratch.x_bf16,
                    &mut self.scratch.ffn_up,
                    &mut self.scratch.gemm_scratch,
                    m,
                    ffn,
                    d,
                    &self.stream,
                )?;
                swiglu_to_bf16(
                    &self.scratch.ffn_gate,
                    &self.scratch.ffn_up,
                    &mut self.scratch.x_bf16,
                    m * ffn,
                    &self.stream,
                )?;
                layer.ffn_down.gemm_bf16_in(
                    &self.scratch.x_bf16,
                    &mut self.scratch.proj_out,
                    &mut self.scratch.gemm_scratch,
                    m,
                    d,
                    ffn,
                    &self.stream,
                )?;
                residual_add_inplace_f32(
                    &mut self.scratch.hidden,
                    &self.scratch.proj_out,
                    m * d,
                    &self.stream,
                )?;
                continue;
            }

            layer.ffn_down.gemm_f32(
                &self.scratch.ffn_gate,
                &mut self.scratch.proj_out,
                &mut self.scratch.gemm_scratch,
                m,
                d,
                ffn,
                &self.stream,
            )?;
            residual_add_inplace_f32(
                &mut self.scratch.hidden,
                &self.scratch.proj_out,
                m * d,
                &self.stream,
            )?;
        }

        slot.pos += m;
        slot.tokens.extend_from_slice(tokens);

        if compute_last_logits {
            self.scratch.last_hidden.copy_range_from_device(
                0,
                &self.scratch.hidden,
                (m - 1) * d,
                d,
                &self.stream,
            )?;
            rmsnorm_q8_1_f32(
                &self.scratch.last_hidden,
                &self.weights.output_norm,
                &mut self.scratch.q8_buf,
                1,
                d,
                eps,
                &self.stream,
            )?;
            self.weights.output.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.logits,
                1,
                self.config.vocab_size,
                d,
                &self.stream,
            )?;
        }
        if self.weights.mtp.is_some()
            && self.engine_cfg.enable_mtp
            && self.slots[slot_idx].mtp_synced
        {
            self.forward_mtp_prefill_catchup(slot_idx, m, start_pos)?;
        } else {
            self.slots[slot_idx].mtp_synced = false;
        }

        Ok(())
    }

    fn save_mtp_gdn_replay_inputs(
        &mut self,
        gdn_idx: usize,
        batch_len: usize,
        conv_dim: usize,
        n_v: usize,
    ) -> Result<()> {
        self.scratch.mtp_replay_qkv[gdn_idx].copy_from_device(
            &self.scratch.qkv_buf,
            batch_len * conv_dim,
            &self.stream,
        )?;
        self.scratch.mtp_replay_alpha[gdn_idx].copy_from_device(
            &self.scratch.alpha_raw,
            batch_len * n_v,
            &self.stream,
        )?;
        self.scratch.mtp_replay_beta[gdn_idx].copy_from_device(
            &self.scratch.beta_raw,
            batch_len * n_v,
            &self.stream,
        )
    }

    fn project_and_save_mtp_gdn_inputs(
        &mut self,
        layer_idx: usize,
        batch_len: usize,
        hidden_dim: usize,
        conv_dim: usize,
        inner_dim: usize,
        n_v: usize,
    ) -> Result<()> {
        let LayerAttn::Gdn(gdn) = &self.weights.layers[layer_idx].attn else {
            bail!("expected GDN layer at index {layer_idx}");
        };
        let gdn_idx = gdn.gdn_idx;
        gdn.attn_qkv.gemv_q8(
            &self.scratch.q8_buf,
            &mut self.scratch.qkv_buf,
            batch_len,
            conv_dim,
            hidden_dim,
            &self.stream,
        )?;
        gdn.attn_gate.gemv_q8(
            &self.scratch.q8_buf,
            &mut self.scratch.z_buf,
            batch_len,
            inner_dim,
            hidden_dim,
            &self.stream,
        )?;
        gdn.ssm_alpha.gemv_q8(
            &self.scratch.q8_buf,
            &mut self.scratch.alpha_raw,
            batch_len,
            n_v,
            hidden_dim,
            &self.stream,
        )?;
        gdn.ssm_beta.gemv_q8(
            &self.scratch.q8_buf,
            &mut self.scratch.beta_raw,
            batch_len,
            n_v,
            hidden_dim,
            &self.stream,
        )?;
        self.save_mtp_gdn_replay_inputs(gdn_idx, batch_len, conv_dim, n_v)
    }

    fn verify_mtp_gdn_layer(
        &mut self,
        slot_idx: usize,
        layer_idx: usize,
        batch_len: usize,
    ) -> Result<()> {
        let hidden_dim = self.config.embedding_length;
        let eps = self.config.rms_norm_eps;
        let n_k = self.config.ssm_group_count;
        let n_v = self.config.ssm_time_step_rank;
        let state_v = self.config.ssm_state_size;
        let inner_dim = self.config.ssm_inner_size;
        let conv_dim = 2 * n_k * state_v + inner_dim;

        self.project_and_save_mtp_gdn_inputs(
            layer_idx,
            batch_len,
            hidden_dim,
            conv_dim,
            inner_dim,
            n_v,
        )?;
        let LayerAttn::Gdn(gdn) = &self.weights.layers[layer_idx].attn else {
            bail!("expected GDN layer at index {layer_idx}");
        };

        let slot = &mut self.slots[slot_idx];
        causal_conv1d_silu_f32(
            &self.scratch.qkv_buf,
            &gdn.ssm_conv1d,
            &mut slot.conv_states[gdn.gdn_idx],
            &mut self.scratch.conv_out,
            batch_len,
            conv_dim,
            &self.stream,
        )?;
        gdn_prep_packed_f32(
            &mut self.scratch.conv_out,
            &self.scratch.alpha_raw,
            &self.scratch.beta_raw,
            &gdn.ssm_dt_bias,
            &gdn.ssm_a,
            &mut self.scratch.gdn_gate,
            &mut self.scratch.gdn_beta,
            batch_len,
            n_k,
            n_v,
            state_v,
            eps,
            &self.stream,
        )?;
        gated_delta_net_packed_f32(
            &self.scratch.conv_out,
            &self.scratch.gdn_gate,
            &self.scratch.gdn_beta,
            &mut slot.ssm_states[gdn.gdn_idx],
            &mut self.scratch.gdn_out,
            batch_len,
            n_k,
            n_v,
            state_v,
            &self.stream,
        )?;
        gated_rmsnorm_silu_q8_1_f32(
            &self.scratch.gdn_out,
            &gdn.ssm_norm,
            &self.scratch.z_buf,
            &mut self.scratch.q8_buf,
            batch_len,
            n_v,
            state_v,
            eps,
            &self.stream,
        )?;
        gdn.ssm_out.gemv_q8(
            &self.scratch.q8_buf,
            &mut self.scratch.proj_out,
            batch_len,
            hidden_dim,
            inner_dim,
            &self.stream,
        )
    }

    fn verify_mtp_full_attn_layer(
        &mut self,
        slot_idx: usize,
        layer_idx: usize,
        batch_len: usize,
        start_pos: usize,
        pos_mode: MtpVerifyPos,
    ) -> Result<()> {
        let LayerAttn::Full(fa) = &self.weights.layers[layer_idx].attn else {
            bail!("expected FullAttn layer at index {layer_idx}");
        };
        let hidden_dim = self.config.embedding_length;
        let eps = self.config.rms_norm_eps;
        let n_q = self.config.head_count;
        let n_kv = self.config.head_count_kv;
        let head_dim = self.config.key_length;
        let q_dim = n_q * head_dim;
        let kv_dim = n_kv * head_dim;
        let attn_scale = 1.0_f32 / 16.0_f32;
        let start_pos_i32 = i32::try_from(start_pos).context("start_pos overflow")?;

        fa.q_proj.gemv_q8(
            &self.scratch.q8_buf,
            &mut self.scratch.q_gate_full,
            batch_len,
            q_dim * 2,
            hidden_dim,
            &self.stream,
        )?;
        fa.k_proj.gemv_q8(
            &self.scratch.q8_buf,
            &mut self.scratch.k_proj,
            batch_len,
            kv_dim,
            hidden_dim,
            &self.stream,
        )?;
        fa.v_proj.gemv_q8(
            &self.scratch.q8_buf,
            &mut self.scratch.v_proj,
            batch_len,
            kv_dim,
            hidden_dim,
            &self.stream,
        )?;

        let slot = &mut self.slots[slot_idx];
        let d_pos_opt = match pos_mode {
            MtpVerifyPos::Host => None,
            MtpVerifyPos::Device => Some(&slot.d_pos),
        };
        split_q_gate_norm_rope_f32(
            &self.scratch.q_gate_full,
            &self.scratch.k_proj,
            &self.scratch.v_proj,
            &fa.q_norm,
            &fa.k_norm,
            &mut self.scratch.q_split,
            &mut self.scratch.attn_gate,
            &mut slot.k_caches[fa.slot_idx],
            &mut slot.v_caches[fa.slot_idx],
            d_pos_opt,
            FullAttnRopeParams {
                m: batch_len,
                start_pos_host: start_pos_i32,
                n_q_heads: n_q,
                n_kv_heads: n_kv,
                head_dim,
                n_rot: self.config.rope_dimension_count,
                max_ctx: self.engine_cfg.max_ctx,
                eps,
                freq_base: self.config.rope_freq_base,
            },
            &self.stream,
        )?;
        gqa_attn_decode_multi_f32(
            &self.scratch.q_split,
            &self.scratch.attn_gate,
            &slot.k_caches[fa.slot_idx],
            &slot.v_caches[fa.slot_idx],
            &mut self.scratch.attn_out,
            batch_len,
            d_pos_opt,
            start_pos_i32,
            n_q,
            n_kv,
            head_dim,
            self.engine_cfg.max_ctx,
            attn_scale,
            &self.stream,
        )?;
        quantize_q8_1(
            &self.scratch.attn_out,
            &mut self.scratch.q8_buf,
            batch_len,
            q_dim,
            &self.stream,
        )?;
        fa.o_proj.gemv_q8(
            &self.scratch.q8_buf,
            &mut self.scratch.proj_out,
            batch_len,
            hidden_dim,
            q_dim,
            &self.stream,
        )
    }

    fn verify_mtp_ffn_layer(&mut self, layer_idx: usize, batch_len: usize) -> Result<()> {
        let layer = &self.weights.layers[layer_idx];
        let hidden_dim = self.config.embedding_length;
        let ffn_dim = self.config.feed_forward_length;
        let eps = self.config.rms_norm_eps;

        residual_add_rmsnorm_q8_1_f32(
            &mut self.scratch.hidden,
            &self.scratch.proj_out,
            &layer.post_attn_norm,
            &mut self.scratch.q8_buf,
            batch_len,
            hidden_dim,
            eps,
            &self.stream,
        )?;
        let down_in_q8_src = if batch_len <= MAX_DECODE_BATCH {
            gemv_q5k_gate_up_swiglu(
                &layer.ffn_gate.buf,
                &layer.ffn_up.buf,
                &self.scratch.q8_buf,
                &mut self.scratch.ffn_gate,
                batch_len,
                ffn_dim,
                hidden_dim,
                &self.stream,
            )?;
            &self.scratch.ffn_gate
        } else {
            layer.ffn_gate.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.ffn_gate,
                batch_len,
                ffn_dim,
                hidden_dim,
                &self.stream,
            )?;
            layer.ffn_up.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.ffn_up,
                batch_len,
                ffn_dim,
                hidden_dim,
                &self.stream,
            )?;
            swiglu_f32(
                &self.scratch.ffn_gate,
                &self.scratch.ffn_up,
                &mut self.scratch.ffn_swiglu,
                batch_len * ffn_dim,
                &self.stream,
            )?;
            &self.scratch.ffn_swiglu
        };
        quantize_q8_1(
            down_in_q8_src,
            &mut self.scratch.q8_buf,
            batch_len,
            ffn_dim,
            &self.stream,
        )?;
        layer.ffn_down.gemv_q8(
            &self.scratch.q8_buf,
            &mut self.scratch.proj_out,
            batch_len,
            hidden_dim,
            ffn_dim,
            &self.stream,
        )?;

        if let Some(next_layer) = self.weights.layers.get(layer_idx + 1) {
            residual_add_rmsnorm_q8_1_f32(
                &mut self.scratch.hidden,
                &self.scratch.proj_out,
                &next_layer.attn_norm,
                &mut self.scratch.q8_buf,
                batch_len,
                hidden_dim,
                eps,
                &self.stream,
            )
        } else {
            residual_add_inplace_f32(
                &mut self.scratch.hidden,
                &self.scratch.proj_out,
                batch_len * hidden_dim,
                &self.stream,
            )
        }
    }

    fn run_trunk_mtp_verify_ops(
        &mut self,
        slot_idx: usize,
        batch_len: usize,
        start_pos: usize,
        pos_mode: MtpVerifyPos,
    ) -> Result<()> {
        let hidden_dim = self.config.embedding_length;
        let eps = self.config.rms_norm_eps;
        embed_q5k_f32(
            &self.weights.token_embd.buf,
            &self.scratch.token_ids,
            &mut self.scratch.hidden,
            batch_len,
            hidden_dim,
            &self.stream,
        )?;
        rmsnorm_q8_1_f32(
            &self.scratch.hidden,
            &self.weights.layers[0].attn_norm,
            &mut self.scratch.q8_buf,
            batch_len,
            hidden_dim,
            eps,
            &self.stream,
        )?;

        let num_layers = self.weights.layers.len();
        for layer_idx in 0..num_layers {
            match &self.weights.layers[layer_idx].attn {
                LayerAttn::Gdn(_) => {
                    self.verify_mtp_gdn_layer(slot_idx, layer_idx, batch_len)?;
                }
                LayerAttn::Full(_) => {
                    self.verify_mtp_full_attn_layer(
                        slot_idx,
                        layer_idx,
                        batch_len,
                        start_pos,
                        pos_mode,
                    )?;
                }
            }
            self.verify_mtp_ffn_layer(layer_idx, batch_len)?;
        }

        rmsnorm_f32(
            &self.scratch.hidden,
            &self.weights.output_norm,
            &mut self.scratch.mtp_h_trunk,
            batch_len,
            hidden_dim,
            eps,
            &self.stream,
        )?;
        quantize_q8_1(
            &self.scratch.mtp_h_trunk,
            &mut self.scratch.q8_buf,
            batch_len,
            hidden_dim,
            &self.stream,
        )?;
        self.weights.output.gemv_q8(
            &self.scratch.q8_buf,
            &mut self.scratch.logits,
            batch_len,
            self.config.vocab_size,
            hidden_dim,
            &self.stream,
        )
    }

    fn forward_trunk_mtp_verify(&mut self, slot_idx: usize, tokens: &[u32]) -> Result<()> {
        let batch_len = tokens.len();
        ensure!(
            (1..=MAX_DECODE_BATCH).contains(&batch_len),
            "MTP verify batch must be 1..={MAX_DECODE_BATCH}, got {batch_len}"
        );
        let start_pos = self.slots[slot_idx].pos;
        ensure!(
            start_pos + batch_len <= self.engine_cfg.max_ctx,
            "context length {} exceeds max_ctx {}",
            start_pos + batch_len,
            self.engine_cfg.max_ctx
        );
        let tok_i32: Vec<i32> = tokens
            .iter()
            .map(|&tok| i32::try_from(tok).context("token id overflow"))
            .collect::<Result<Vec<_>>>()?;
        self.scratch
            .token_ids
            .copy_from_host(&tok_i32, &self.stream)?;
        self.run_trunk_mtp_verify_ops(slot_idx, batch_len, start_pos, MtpVerifyPos::Host)?;
        let slot = &mut self.slots[slot_idx];
        slot.pos += batch_len;
        slot.tokens.extend_from_slice(tokens);
        Ok(())
    }

    fn capture_mtp_verify_graph_4(&mut self, slot_idx: usize) -> Result<()> {
        Q35Graph::begin_capture(&self.stream)?;
        let capture_res: Result<()> = (|| {
            self.backup_gdn_states(slot_idx, slot_idx)?;
            self.run_trunk_mtp_verify_ops(slot_idx, MAX_DECODE_BATCH, 0, MtpVerifyPos::Device)
        })();
        let graph = Q35Graph::end_capture(&self.stream)?;
        capture_res?;
        self.slots[slot_idx].mtp_verify_graph_4 = Some(graph);
        Ok(())
    }

    fn forward_mtp_prefill_catchup(
        &mut self,
        slot_idx: usize,
        m: usize,
        start_pos: usize,
    ) -> Result<()> {
        let d = self.config.embedding_length;
        let eps = self.config.rms_norm_eps;
        rmsnorm_f32(
            &self.scratch.hidden,
            &self.weights.output_norm,
            &mut self.scratch.mtp_h_trunk,
            m,
            d,
            eps,
            &self.stream,
        )?;
        if start_pos == 0 {
            self.scratch.norm_buf.zero_range(0, d, &self.stream)?;
        } else if let Some(pending) = &self.slots[slot_idx].mtp_pending_h {
            self.scratch
                .norm_buf
                .copy_range_from_device(0, pending, 0, d, &self.stream)?;
        }
        if m > 1 {
            self.scratch.norm_buf.copy_range_from_device(
                d,
                &self.scratch.mtp_h_trunk,
                0,
                (m - 1) * d,
                &self.stream,
            )?;
        }
        if let Some(pending) = &mut self.slots[slot_idx].mtp_pending_h {
            pending.copy_range_from_device(
                0,
                &self.scratch.mtp_h_trunk,
                (m - 1) * d,
                d,
                &self.stream,
            )?;
        }
        embed_q5k_f32(
            &self.weights.token_embd.buf,
            &self.scratch.token_ids,
            &mut self.scratch.hidden,
            m,
            d,
            &self.stream,
        )?;
        self.forward_mtp_block(
            slot_idx,
            m,
            start_pos,
            MtpHiddenSrc::NormBuf,
        )?;
        self.slots[slot_idx].mtp_pos = start_pos + m;
        self.slots[slot_idx].mtp_synced = true;
        Ok(())
    }

    fn forward_mtp_eh_proj(
        &mut self,
        batch_len: usize,
        h_src: MtpHiddenSrc,
    ) -> Result<()> {
        let Some(mtp) = self.weights.mtp.as_ref() else {
            bail!("MTP layer blk.64 is not loaded");
        };
        let hidden_dim = self.config.embedding_length;
        let two_d = 2 * hidden_dim;
        let eps = self.config.rms_norm_eps;

        let h_in = match h_src {
            MtpHiddenSrc::NormBuf => &self.scratch.norm_buf,
            MtpHiddenSrc::ScratchCur => &self.scratch.mtp_h_cur,
        };
        mtp_concat_norm_f32(
            &self.scratch.hidden,
            h_in,
            &mtp.enorm,
            &mtp.hnorm,
            &mut self.scratch.qkv_buf,
            batch_len,
            hidden_dim,
            eps,
            &self.stream,
        )?;
        if batch_len <= SMALL_PREFILL_Q8_MAX {
            quantize_q8_1(
                &self.scratch.qkv_buf,
                &mut self.scratch.q8_buf,
                batch_len,
                two_d,
                &self.stream,
            )?;
            mtp.eh_proj.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.hidden,
                batch_len,
                hidden_dim,
                two_d,
                &self.stream,
            )
        } else {
            f32_to_bf16(
                &self.scratch.qkv_buf,
                &mut self.scratch.x_bf16,
                batch_len * two_d,
                &self.stream,
            )?;
            mtp.eh_proj.gemm_bf16_in(
                &self.scratch.x_bf16,
                &mut self.scratch.hidden,
                &mut self.scratch.gemm_scratch,
                batch_len,
                hidden_dim,
                two_d,
                &self.stream,
            )
        }
    }

    fn project_mtp_qkv(&mut self, batch_len: usize) -> Result<()> {
        let Some(mtp) = self.weights.mtp.as_ref() else {
            bail!("MTP layer blk.64 is not loaded");
        };
        let hidden_dim = self.config.embedding_length;
        let eps = self.config.rms_norm_eps;
        let q_dim = self.config.head_count * self.config.key_length;
        let kv_dim = self.config.head_count_kv * self.config.key_length;

        if batch_len <= SMALL_PREFILL_Q8_MAX {
            rmsnorm_q8_1_f32(
                &self.scratch.hidden,
                &mtp.attn_norm,
                &mut self.scratch.q8_buf,
                batch_len,
                hidden_dim,
                eps,
                &self.stream,
            )?;
            mtp.attn.q_proj.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.q_gate_full,
                batch_len,
                q_dim * 2,
                hidden_dim,
                &self.stream,
            )?;
            mtp.attn.k_proj.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.k_proj,
                batch_len,
                kv_dim,
                hidden_dim,
                &self.stream,
            )?;
            mtp.attn.v_proj.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.v_proj,
                batch_len,
                kv_dim,
                hidden_dim,
                &self.stream,
            )
        } else {
            rmsnorm_f32(
                &self.scratch.hidden,
                &mtp.attn_norm,
                &mut self.scratch.norm_buf,
                batch_len,
                hidden_dim,
                eps,
                &self.stream,
            )?;
            f32_to_bf16(
                &self.scratch.norm_buf,
                &mut self.scratch.x_bf16,
                batch_len * hidden_dim,
                &self.stream,
            )?;
            mtp.attn.q_proj.gemm_bf16_in(
                &self.scratch.x_bf16,
                &mut self.scratch.q_gate_full,
                &mut self.scratch.gemm_scratch,
                batch_len,
                q_dim * 2,
                hidden_dim,
                &self.stream,
            )?;
            mtp.attn.k_proj.gemm_bf16_in(
                &self.scratch.x_bf16,
                &mut self.scratch.k_proj,
                &mut self.scratch.gemm_scratch,
                batch_len,
                kv_dim,
                hidden_dim,
                &self.stream,
            )?;
            mtp.attn.v_proj.gemm_bf16_in(
                &self.scratch.x_bf16,
                &mut self.scratch.v_proj,
                &mut self.scratch.gemm_scratch,
                batch_len,
                kv_dim,
                hidden_dim,
                &self.stream,
            )
        }
    }

    fn run_mtp_gqa_and_oproj(
        &mut self,
        slot_idx: usize,
        batch_len: usize,
        start_pos: usize,
    ) -> Result<()> {
        let Some(mtp) = self.weights.mtp.as_ref() else {
            bail!("MTP layer blk.64 is not loaded");
        };
        let hidden_dim = self.config.embedding_length;
        let eps = self.config.rms_norm_eps;
        let n_q = self.config.head_count;
        let n_kv = self.config.head_count_kv;
        let head_dim = self.config.key_length;
        let q_dim = n_q * head_dim;
        let attn_scale = 1.0_f32 / 16.0_f32;
        let start_pos_i32 = i32::try_from(start_pos).context("MTP start_pos overflow")?;

        let slot = &mut self.slots[slot_idx];
        let (Some(mtp_k), Some(mtp_v)) = (&mut slot.mtp_k_cache, &mut slot.mtp_v_cache) else {
            bail!("MTP slot KV caches missing");
        };
        split_q_gate_norm_rope_f32(
            &self.scratch.q_gate_full,
            &self.scratch.k_proj,
            &self.scratch.v_proj,
            &mtp.attn.q_norm,
            &mtp.attn.k_norm,
            &mut self.scratch.q_split,
            &mut self.scratch.attn_gate,
            mtp_k,
            mtp_v,
            None,
            FullAttnRopeParams {
                m: batch_len,
                start_pos_host: start_pos_i32,
                n_q_heads: n_q,
                n_kv_heads: n_kv,
                head_dim,
                n_rot: self.config.rope_dimension_count,
                max_ctx: self.engine_cfg.max_ctx,
                eps,
                freq_base: self.config.rope_freq_base,
            },
            &self.stream,
        )?;
        if batch_len == 1 {
            gqa_attn_decode_f32(
                &self.scratch.q_split,
                &self.scratch.attn_gate,
                mtp_k,
                mtp_v,
                &mut self.scratch.attn_out,
                None,
                start_pos_i32 + 1,
                n_q,
                n_kv,
                head_dim,
                self.engine_cfg.max_ctx,
                attn_scale,
                &self.stream,
            )?;
        } else {
            gqa_attn_prefill_f32(
                &self.scratch.q_split,
                &self.scratch.attn_gate,
                mtp_k,
                mtp_v,
                &mut self.scratch.attn_out,
                batch_len,
                start_pos,
                n_q,
                n_kv,
                head_dim,
                self.engine_cfg.max_ctx,
                attn_scale,
                &self.stream,
            )?;
        }
        self.project_mtp_attn_out(batch_len, hidden_dim, q_dim)
    }

    fn project_mtp_attn_out(
        &mut self,
        batch_len: usize,
        hidden_dim: usize,
        q_dim: usize,
    ) -> Result<()> {
        let Some(mtp) = self.weights.mtp.as_ref() else {
            bail!("MTP layer blk.64 is not loaded");
        };
        if batch_len <= SMALL_PREFILL_Q8_MAX {
            quantize_q8_1(
                &self.scratch.attn_out,
                &mut self.scratch.q8_buf,
                batch_len,
                q_dim,
                &self.stream,
            )?;
            mtp.attn.o_proj.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.proj_out,
                batch_len,
                hidden_dim,
                q_dim,
                &self.stream,
            )?;
        } else {
            mtp.attn.o_proj.gemm_f32(
                &self.scratch.attn_out,
                &mut self.scratch.proj_out,
                &mut self.scratch.gemm_scratch,
                batch_len,
                hidden_dim,
                q_dim,
                &self.stream,
            )?;
        }
        residual_add_inplace_f32(
            &mut self.scratch.hidden,
            &self.scratch.proj_out,
            batch_len * hidden_dim,
            &self.stream,
        )
    }

    fn forward_mtp_ffn_small(&mut self, batch_len: usize) -> Result<()> {
        let Some(mtp) = self.weights.mtp.as_ref() else {
            bail!("MTP layer blk.64 is not loaded");
        };
        let hidden_dim = self.config.embedding_length;
        let ffn_dim = self.config.feed_forward_length;
        let eps = self.config.rms_norm_eps;

        rmsnorm_q8_1_f32(
            &self.scratch.hidden,
            &mtp.post_attn_norm,
            &mut self.scratch.q8_buf,
            batch_len,
            hidden_dim,
            eps,
            &self.stream,
        )?;
        let down_in = if batch_len <= MAX_DECODE_BATCH {
            gemv_q5k_gate_up_swiglu(
                &mtp.ffn_gate.buf,
                &mtp.ffn_up.buf,
                &self.scratch.q8_buf,
                &mut self.scratch.ffn_gate,
                batch_len,
                ffn_dim,
                hidden_dim,
                &self.stream,
            )?;
            &self.scratch.ffn_gate
        } else {
            mtp.ffn_gate.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.ffn_gate,
                batch_len,
                ffn_dim,
                hidden_dim,
                &self.stream,
            )?;
            mtp.ffn_up.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.ffn_up,
                batch_len,
                ffn_dim,
                hidden_dim,
                &self.stream,
            )?;
            swiglu_f32(
                &self.scratch.ffn_gate,
                &self.scratch.ffn_up,
                &mut self.scratch.ffn_swiglu,
                batch_len * ffn_dim,
                &self.stream,
            )?;
            &self.scratch.ffn_swiglu
        };
        quantize_q8_1(
            down_in,
            &mut self.scratch.q8_buf,
            batch_len,
            ffn_dim,
            &self.stream,
        )?;
        mtp.ffn_down.gemv_q8(
            &self.scratch.q8_buf,
            &mut self.scratch.proj_out,
            batch_len,
            hidden_dim,
            ffn_dim,
            &self.stream,
        )?;
        residual_add_inplace_f32(
            &mut self.scratch.hidden,
            &self.scratch.proj_out,
            batch_len * hidden_dim,
            &self.stream,
        )
    }

    fn forward_mtp_ffn_prefill(&mut self, batch_len: usize) -> Result<()> {
        let Some(mtp) = self.weights.mtp.as_ref() else {
            bail!("MTP layer blk.64 is not loaded");
        };
        let hidden_dim = self.config.embedding_length;
        let ffn_dim = self.config.feed_forward_length;
        let eps = self.config.rms_norm_eps;

        rmsnorm_f32(
            &self.scratch.hidden,
            &mtp.post_attn_norm,
            &mut self.scratch.norm_buf,
            batch_len,
            hidden_dim,
            eps,
            &self.stream,
        )?;
        f32_to_bf16(
            &self.scratch.norm_buf,
            &mut self.scratch.x_bf16,
            batch_len * hidden_dim,
            &self.stream,
        )?;
        mtp.ffn_gate.gemm_bf16_in(
            &self.scratch.x_bf16,
            &mut self.scratch.ffn_gate,
            &mut self.scratch.gemm_scratch,
            batch_len,
            ffn_dim,
            hidden_dim,
            &self.stream,
        )?;
        mtp.ffn_up.gemm_bf16_in(
            &self.scratch.x_bf16,
            &mut self.scratch.ffn_up,
            &mut self.scratch.gemm_scratch,
            batch_len,
            ffn_dim,
            hidden_dim,
            &self.stream,
        )?;
        swiglu_to_bf16(
            &self.scratch.ffn_gate,
            &self.scratch.ffn_up,
            &mut self.scratch.x_bf16,
            batch_len * ffn_dim,
            &self.stream,
        )?;
        mtp.ffn_down.gemm_bf16_in(
            &self.scratch.x_bf16,
            &mut self.scratch.proj_out,
            &mut self.scratch.gemm_scratch,
            batch_len,
            hidden_dim,
            ffn_dim,
            &self.stream,
        )?;
        residual_add_inplace_f32(
            &mut self.scratch.hidden,
            &self.scratch.proj_out,
            batch_len * hidden_dim,
            &self.stream,
        )
    }

    fn forward_mtp_ffn(&mut self, batch_len: usize) -> Result<()> {
        if batch_len <= SMALL_PREFILL_Q8_MAX {
            self.forward_mtp_ffn_small(batch_len)
        } else {
            self.forward_mtp_ffn_prefill(batch_len)
        }
    }

    fn forward_mtp_block(
        &mut self,
        slot_idx: usize,
        batch_len: usize,
        start_pos: usize,
        h_src: MtpHiddenSrc,
    ) -> Result<()> {
        self.forward_mtp_eh_proj(batch_len, h_src)?;
        self.project_mtp_qkv(batch_len)?;
        self.run_mtp_gqa_and_oproj(slot_idx, batch_len, start_pos)?;
        self.forward_mtp_ffn(batch_len)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Captures the full single-token blk.64 MTP draft graph including norms, GQA, FFN, and LM head"
    )]
    fn capture_mtp_draft_graph(&mut self, slot_idx: usize) -> Result<()> {
        let Some(mtp) = self.weights.mtp.as_ref() else {
            bail!("MTP layer blk.64 is not loaded");
        };
        let hidden_dim = self.config.embedding_length;
        let ffn_dim = self.config.feed_forward_length;
        let two_d = 2 * hidden_dim;
        let eps = self.config.rms_norm_eps;
        let n_q = self.config.head_count;
        let n_kv = self.config.head_count_kv;
        let head_dim = self.config.key_length;
        let q_dim = n_q * head_dim;
        let kv_dim = n_kv * head_dim;
        let attn_scale = 1.0_f32 / 16.0_f32;

        let slot = &mut self.slots[slot_idx];
        let (Some(mtp_k), Some(mtp_v)) = (&mut slot.mtp_k_cache, &mut slot.mtp_v_cache) else {
            bail!("MTP slot KV caches missing");
        };

        Q35Graph::begin_capture(&self.stream)?;
        let capture_res: Result<()> = (|| {
            embed_q5k_f32(
                &self.weights.token_embd.buf,
                &slot.d_token_in,
                &mut self.scratch.hidden,
                1,
                hidden_dim,
                &self.stream,
            )?;
            mtp_concat_norm_f32(
                &self.scratch.hidden,
                &self.scratch.mtp_h_cur,
                &mtp.enorm,
                &mtp.hnorm,
                &mut self.scratch.qkv_buf,
                1,
                hidden_dim,
                eps,
                &self.stream,
            )?;
            quantize_q8_1(
                &self.scratch.qkv_buf,
                &mut self.scratch.q8_buf,
                1,
                two_d,
                &self.stream,
            )?;
            mtp.eh_proj.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.hidden,
                1,
                hidden_dim,
                two_d,
                &self.stream,
            )?;
            rmsnorm_q8_1_f32(
                &self.scratch.hidden,
                &mtp.attn_norm,
                &mut self.scratch.q8_buf,
                1,
                hidden_dim,
                eps,
                &self.stream,
            )?;
            mtp.attn.q_proj.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.q_gate_full,
                1,
                q_dim * 2,
                hidden_dim,
                &self.stream,
            )?;
            mtp.attn.k_proj.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.k_proj,
                1,
                kv_dim,
                hidden_dim,
                &self.stream,
            )?;
            mtp.attn.v_proj.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.v_proj,
                1,
                kv_dim,
                hidden_dim,
                &self.stream,
            )?;
            split_q_gate_norm_rope_f32(
                &self.scratch.q_gate_full,
                &self.scratch.k_proj,
                &self.scratch.v_proj,
                &mtp.attn.q_norm,
                &mtp.attn.k_norm,
                &mut self.scratch.q_split,
                &mut self.scratch.attn_gate,
                mtp_k,
                mtp_v,
                Some(&slot.d_pos),
                FullAttnRopeParams {
                    m: 1,
                    start_pos_host: 0,
                    n_q_heads: n_q,
                    n_kv_heads: n_kv,
                    head_dim,
                    n_rot: self.config.rope_dimension_count,
                    max_ctx: self.engine_cfg.max_ctx,
                    eps,
                    freq_base: self.config.rope_freq_base,
                },
                &self.stream,
            )?;
            gqa_attn_decode_f32(
                &self.scratch.q_split,
                &self.scratch.attn_gate,
                mtp_k,
                mtp_v,
                &mut self.scratch.attn_out,
                Some(&slot.d_seq_len),
                0,
                n_q,
                n_kv,
                head_dim,
                self.engine_cfg.max_ctx,
                attn_scale,
                &self.stream,
            )?;
            quantize_q8_1(
                &self.scratch.attn_out,
                &mut self.scratch.q8_buf,
                1,
                q_dim,
                &self.stream,
            )?;
            mtp.attn.o_proj.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.proj_out,
                1,
                hidden_dim,
                q_dim,
                &self.stream,
            )?;
            residual_add_rmsnorm_q8_1_f32(
                &mut self.scratch.hidden,
                &self.scratch.proj_out,
                &mtp.post_attn_norm,
                &mut self.scratch.q8_buf,
                1,
                hidden_dim,
                eps,
                &self.stream,
            )?;
            gemv_q5k_gate_up_swiglu(
                &mtp.ffn_gate.buf,
                &mtp.ffn_up.buf,
                &self.scratch.q8_buf,
                &mut self.scratch.ffn_gate,
                1,
                ffn_dim,
                hidden_dim,
                &self.stream,
            )?;
            quantize_q8_1(
                &self.scratch.ffn_gate,
                &mut self.scratch.q8_buf,
                1,
                ffn_dim,
                &self.stream,
            )?;
            mtp.ffn_down.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.proj_out,
                1,
                hidden_dim,
                ffn_dim,
                &self.stream,
            )?;
            residual_add_inplace_f32(
                &mut self.scratch.hidden,
                &self.scratch.proj_out,
                hidden_dim,
                &self.stream,
            )?;
            rmsnorm_f32(
                &self.scratch.hidden,
                &mtp.shared_head_norm,
                &mut self.scratch.mtp_h_next,
                1,
                hidden_dim,
                eps,
                &self.stream,
            )?;
            quantize_q8_1(
                &self.scratch.mtp_h_next,
                &mut self.scratch.q8_buf,
                1,
                hidden_dim,
                &self.stream,
            )?;
            self.weights.output.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.logits,
                1,
                self.config.vocab_size,
                hidden_dim,
                &self.stream,
            )
        })();
        let graph = Q35Graph::end_capture(&self.stream)?;
        capture_res?;
        slot.mtp_draft_graph = Some(graph);
        Ok(())
    }

    /// Capture a single-token (`B = 1`) CUDA Graph for `slot_idx` covering all 64 trunk layers
    /// plus `output_norm` and the `output.weight` LM head.
    #[expect(
        clippy::too_many_lines,
        reason = "Captures the entire 64-layer single-token decode graph in one stream sequence"
    )]
    fn capture_decode_graph(&mut self, slot_idx: usize) -> Result<()> {
        let d = self.config.embedding_length;
        let ffn = self.config.feed_forward_length;
        let eps = self.config.rms_norm_eps;
        let nk = self.config.ssm_group_count;
        let nv = self.config.ssm_time_step_rank;
        let s_v = self.config.ssm_state_size;
        let d_inner = self.config.ssm_inner_size;
        let conv_dim = 2 * nk * s_v + d_inner;
        let nq = self.config.head_count;
        let nkv = self.config.head_count_kv;
        let hd = self.config.key_length;
        let q_dim = nq * hd;
        let kv_dim = nkv * hd;
        let attn_scale = 1.0f32 / 16.0f32;

        let slot = &mut self.slots[slot_idx];
        Q35Graph::begin_capture(&self.stream)?;

        let capture_res: Result<()> = (|| {
            embed_q5k_f32(
                &self.weights.token_embd.buf,
                &slot.d_token_in,
                &mut self.scratch.hidden,
                1,
                d,
                &self.stream,
            )?;

            if let Some(first_layer) = self.weights.layers.first() {
                rmsnorm_q8_1_f32(
                    &self.scratch.hidden,
                    &first_layer.attn_norm,
                    &mut self.scratch.q8_buf,
                    1,
                    d,
                    eps,
                    &self.stream,
                )?;
            }

            for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
                match &layer.attn {
                    LayerAttn::Gdn(gdn) => {
                        gdn.attn_qkv.gemv_q8(
                            &self.scratch.q8_buf,
                            &mut self.scratch.qkv_buf,
                            1,
                            conv_dim,
                            d,
                            &self.stream,
                        )?;
                        gdn.attn_gate.gemv_q8(
                            &self.scratch.q8_buf,
                            &mut self.scratch.z_buf,
                            1,
                            d_inner,
                            d,
                            &self.stream,
                        )?;
                        gdn.ssm_alpha.gemv_q8(
                            &self.scratch.q8_buf,
                            &mut self.scratch.alpha_raw,
                            1,
                            nv,
                            d,
                            &self.stream,
                        )?;
                        gdn.ssm_beta.gemv_q8(
                            &self.scratch.q8_buf,
                            &mut self.scratch.beta_raw,
                            1,
                            nv,
                            d,
                            &self.stream,
                        )?;
                        causal_conv1d_silu_f32(
                            &self.scratch.qkv_buf,
                            &gdn.ssm_conv1d,
                            &mut slot.conv_states[gdn.gdn_idx],
                            &mut self.scratch.conv_out,
                            1,
                            conv_dim,
                            &self.stream,
                        )?;
                        gdn_prep_packed_f32(
                            &mut self.scratch.conv_out,
                            &self.scratch.alpha_raw,
                            &self.scratch.beta_raw,
                            &gdn.ssm_dt_bias,
                            &gdn.ssm_a,
                            &mut self.scratch.gdn_gate,
                            &mut self.scratch.gdn_beta,
                            1,
                            nk,
                            nv,
                            s_v,
                            eps,
                            &self.stream,
                        )?;
                        gated_delta_net_packed_f32(
                            &self.scratch.conv_out,
                            &self.scratch.gdn_gate,
                            &self.scratch.gdn_beta,
                            &mut slot.ssm_states[gdn.gdn_idx],
                            &mut self.scratch.gdn_out,
                            1,
                            nk,
                            nv,
                            s_v,
                            &self.stream,
                        )?;
                        gated_rmsnorm_silu_q8_1_f32(
                            &self.scratch.gdn_out,
                            &gdn.ssm_norm,
                            &self.scratch.z_buf,
                            &mut self.scratch.q8_buf,
                            1,
                            nv,
                            s_v,
                            eps,
                            &self.stream,
                        )?;
                        gdn.ssm_out.gemv_q8(
                            &self.scratch.q8_buf,
                            &mut self.scratch.proj_out,
                            1,
                            d,
                            d_inner,
                            &self.stream,
                        )?;
                    }
                    LayerAttn::Full(fa) => {
                        fa.q_proj.gemv_q8(
                            &self.scratch.q8_buf,
                            &mut self.scratch.q_gate_full,
                            1,
                            q_dim * 2,
                            d,
                            &self.stream,
                        )?;
                        fa.k_proj.gemv_q8(
                            &self.scratch.q8_buf,
                            &mut self.scratch.k_proj,
                            1,
                            kv_dim,
                            d,
                            &self.stream,
                        )?;
                        fa.v_proj.gemv_q8(
                            &self.scratch.q8_buf,
                            &mut self.scratch.v_proj,
                            1,
                            kv_dim,
                            d,
                            &self.stream,
                        )?;
                        split_q_gate_norm_rope_f32(
                            &self.scratch.q_gate_full,
                            &self.scratch.k_proj,
                            &self.scratch.v_proj,
                            &fa.q_norm,
                            &fa.k_norm,
                            &mut self.scratch.q_split,
                            &mut self.scratch.attn_gate,
                            &mut slot.k_caches[fa.slot_idx],
                            &mut slot.v_caches[fa.slot_idx],
                            Some(&slot.d_pos),
                            FullAttnRopeParams {
                                m: 1,
                                start_pos_host: 0,
                                n_q_heads: nq,
                                n_kv_heads: nkv,
                                head_dim: hd,
                                n_rot: self.config.rope_dimension_count,
                                max_ctx: self.engine_cfg.max_ctx,
                                eps,
                                freq_base: self.config.rope_freq_base,
                            },
                            &self.stream,
                        )?;
                        gqa_attn_decode_f32(
                            &self.scratch.q_split,
                            &self.scratch.attn_gate,
                            &slot.k_caches[fa.slot_idx],
                            &slot.v_caches[fa.slot_idx],
                            &mut self.scratch.attn_out,
                            Some(&slot.d_seq_len),
                            0,
                            nq,
                            nkv,
                            hd,
                            self.engine_cfg.max_ctx,
                            attn_scale,
                            &self.stream,
                        )?;
                        quantize_q8_1(
                            &self.scratch.attn_out,
                            &mut self.scratch.q8_buf,
                            1,
                            q_dim,
                            &self.stream,
                        )?;
                        fa.o_proj.gemv_q8(
                            &self.scratch.q8_buf,
                            &mut self.scratch.proj_out,
                            1,
                            d,
                            q_dim,
                            &self.stream,
                        )?;
                    }
                }

                residual_add_rmsnorm_q8_1_f32(
                    &mut self.scratch.hidden,
                    &self.scratch.proj_out,
                    &layer.post_attn_norm,
                    &mut self.scratch.q8_buf,
                    1,
                    d,
                    eps,
                    &self.stream,
                )?;
                gemv_q5k_gate_up_swiglu(
                    &layer.ffn_gate.buf,
                    &layer.ffn_up.buf,
                    &self.scratch.q8_buf,
                    &mut self.scratch.ffn_gate,
                    1,
                    ffn,
                    d,
                    &self.stream,
                )?;
                quantize_q8_1(
                    &self.scratch.ffn_gate,
                    &mut self.scratch.q8_buf,
                    1,
                    ffn,
                    &self.stream,
                )?;
                layer.ffn_down.gemv_q8(
                    &self.scratch.q8_buf,
                    &mut self.scratch.proj_out,
                    1,
                    d,
                    ffn,
                    &self.stream,
                )?;
                let next_norm = self
                    .weights
                    .layers
                    .get(layer_idx + 1)
                    .map_or(&self.weights.output_norm, |next| &next.attn_norm);
                residual_add_rmsnorm_q8_1_f32(
                    &mut self.scratch.hidden,
                    &self.scratch.proj_out,
                    next_norm,
                    &mut self.scratch.q8_buf,
                    1,
                    d,
                    eps,
                    &self.stream,
                )?;
            }

            self.weights.output.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.logits,
                1,
                self.config.vocab_size,
                d,
                &self.stream,
            )?;
            Ok(())
        })();

        let graph = Q35Graph::end_capture(&self.stream)?;
        capture_res?;
        slot.decode_graph = Some(graph);
        Ok(())
    }

    /// Execute one single-stream CUDA-graphed decode step for `slot_idx`.
    fn decode_step_single(
        &mut self,
        slot_idx: usize,
        token: u32,
        sampling: &SamplingParams,
        step_seed: u64,
    ) -> Result<u32> {
        let pos = self.slots[slot_idx].pos;
        ensure!(
            pos < self.engine_cfg.max_ctx,
            "context overflow in decode_step_single"
        );
        if self.slots[slot_idx].decode_graph.is_none() {
            self.capture_decode_graph(slot_idx)?;
        }

        let tok_i32 = i32::try_from(token).context("token overflow")?;
        let pos_i32 = i32::try_from(pos).context("pos overflow")?;
        let seq_len_i32 = pos_i32 + 1;

        let slot = &mut self.slots[slot_idx];
        slot.d_token_in.copy_from_host(&[tok_i32], &self.stream)?;
        slot.d_pos.copy_from_host(&[pos_i32], &self.stream)?;
        slot.d_seq_len.copy_from_host(&[seq_len_i32], &self.stream)?;

        if let Some(graph) = &slot.decode_graph {
            graph.launch(&self.stream)?;
        }

        slot.pos += 1;
        slot.tokens.push(token);
        slot.mtp_synced = false;

        self.sample_row(0, sampling, step_seed)?;
        let mut out = [0i32; 1];
        self.scratch
            .out_tokens
            .copy_to_host(&mut out, &self.stream)?;
        self.stream.sync()?;
        u32::try_from(out[0]).context("negative sampled token id")
    }

    fn can_run_mtp(&self, slot_idx: usize) -> bool {
        let slot = &self.slots[slot_idx];
        self.weights.mtp.is_some()
            && self.engine_cfg.enable_mtp
            && slot.mtp_synced
            && slot.mtp_pos == slot.pos
            && slot.pos + 1 + MTP_DRAFT_LEN < self.engine_cfg.max_ctx
    }

    fn backup_gdn_states(&mut self, slot_idx: usize, backup_idx: usize) -> Result<()> {
        let slot = &self.slots[slot_idx];
        for (dst, src) in self.scratch.mtp_backup_conv[backup_idx]
            .iter_mut()
            .zip(slot.conv_states.iter())
        {
            dst.copy_from_device(src, src.len(), &self.stream)?;
        }
        for (dst, src) in self.scratch.mtp_backup_ssm[backup_idx]
            .iter_mut()
            .zip(slot.ssm_states.iter())
        {
            dst.copy_from_device(src, src.len(), &self.stream)?;
        }
        Ok(())
    }

    fn restore_and_replay_gdn(
        &mut self,
        slot_idx: usize,
        backup_idx: usize,
        replay_offset: usize,
        n_valid: usize,
    ) -> Result<()> {
        let slot = &mut self.slots[slot_idx];
        for (dst, src) in slot
            .conv_states
            .iter_mut()
            .zip(self.scratch.mtp_backup_conv[backup_idx].iter())
        {
            dst.copy_from_device(src, src.len(), &self.stream)?;
        }
        for (dst, src) in slot
            .ssm_states
            .iter_mut()
            .zip(self.scratch.mtp_backup_ssm[backup_idx].iter())
        {
            dst.copy_from_device(src, src.len(), &self.stream)?;
        }

        let eps = self.config.rms_norm_eps;
        let nk = self.config.ssm_group_count;
        let nv = self.config.ssm_time_step_rank;
        let s_v = self.config.ssm_state_size;
        let conv_dim = 2 * nk * s_v + self.config.ssm_inner_size;

        for layer in &self.weights.layers {
            let LayerAttn::Gdn(gdn) = &layer.attn else {
                continue;
            };
            let (qkv_in, alpha_in, beta_in) = if replay_offset == 0 {
                (
                    &self.scratch.mtp_replay_qkv[gdn.gdn_idx],
                    &self.scratch.mtp_replay_alpha[gdn.gdn_idx],
                    &self.scratch.mtp_replay_beta[gdn.gdn_idx],
                )
            } else {
                self.scratch.qkv_buf.copy_range_from_device(
                    0,
                    &self.scratch.mtp_replay_qkv[gdn.gdn_idx],
                    replay_offset * conv_dim,
                    n_valid * conv_dim,
                    &self.stream,
                )?;
                self.scratch.alpha_raw.copy_range_from_device(
                    0,
                    &self.scratch.mtp_replay_alpha[gdn.gdn_idx],
                    replay_offset * nv,
                    n_valid * nv,
                    &self.stream,
                )?;
                self.scratch.beta_raw.copy_range_from_device(
                    0,
                    &self.scratch.mtp_replay_beta[gdn.gdn_idx],
                    replay_offset * nv,
                    n_valid * nv,
                    &self.stream,
                )?;
                (
                    &self.scratch.qkv_buf,
                    &self.scratch.alpha_raw,
                    &self.scratch.beta_raw,
                )
            };
            causal_conv1d_silu_f32(
                qkv_in,
                &gdn.ssm_conv1d,
                &mut slot.conv_states[gdn.gdn_idx],
                &mut self.scratch.conv_out,
                n_valid,
                conv_dim,
                &self.stream,
            )?;
            gdn_prep_packed_f32(
                &mut self.scratch.conv_out,
                alpha_in,
                beta_in,
                &gdn.ssm_dt_bias,
                &gdn.ssm_a,
                &mut self.scratch.gdn_gate,
                &mut self.scratch.gdn_beta,
                n_valid,
                nk,
                nv,
                s_v,
                eps,
                &self.stream,
            )?;
            gated_delta_net_packed_f32(
                &self.scratch.conv_out,
                &self.scratch.gdn_gate,
                &self.scratch.gdn_beta,
                &mut slot.ssm_states[gdn.gdn_idx],
                &mut self.scratch.gdn_out,
                n_valid,
                nk,
                nv,
                s_v,
                &self.stream,
            )?;
        }
        Ok(())
    }

    fn draft_mtp_tokens(
        &mut self,
        slot_idx: usize,
        first_token: u32,
        pos0: usize,
        k_limit: usize,
        sampling: &SamplingParams,
        step_seed: u64,
    ) -> Result<MtpDraftBatch> {
        if self.slots[slot_idx].mtp_draft_graph.is_none() {
            self.capture_mtp_draft_graph(slot_idx)?;
        }
        let d = self.config.embedding_length;
        let vocab_size = self.config.vocab_size;
        let is_greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        let k_eff = top_k_effective(sampling.top_k, vocab_size);

        if let Some(pending) = &self.slots[slot_idx].mtp_pending_h {
            self.scratch
                .mtp_h_cur
                .copy_from_device(pending, d, &self.stream)?;
        }

        let mut drafts = Vec::with_capacity(k_limit);
        let mut draft_dists = Vec::with_capacity(if is_greedy { 0 } else { k_limit });
        let mut cur_tok = first_token;
        let mut rng_state = step_seed ^ 0xA5A5_5A5A_1234_5678;
        let mut topk_vals = [0.0_f32; SAMPLE_TOP_K_CAP];
        let mut topk_idxs = [0_i32; SAMPLE_TOP_K_CAP];

        for step in 0..k_limit {
            let tok_i32 = i32::try_from(cur_tok).context("MTP draft token overflow")?;
            let pos_i32 = i32::try_from(pos0 + step).context("MTP draft pos overflow")?;
            {
                let slot = &mut self.slots[slot_idx];
                slot.d_token_in.copy_from_host(&[tok_i32], &self.stream)?;
                slot.d_pos.copy_from_host(&[pos_i32], &self.stream)?;
                slot.d_seq_len
                    .copy_from_host(&[pos_i32 + 1], &self.stream)?;
                if let Some(graph) = &slot.mtp_draft_graph {
                    graph.launch(&self.stream)?;
                }
            }

            let draft_tok = if is_greedy {
                argmax_row_f32(
                    &self.scratch.logits,
                    &mut self.scratch.out_tokens,
                    0,
                    vocab_size,
                    &self.stream,
                )?;
                let mut out = [0i32; 1];
                self.scratch
                    .out_tokens
                    .copy_to_host(&mut out, &self.stream)?;
                self.stream.sync()?;
                u32::try_from(out[0]).context("negative MTP draft token")?
            } else {
                extract_topk_row_f32(
                    &self.scratch.logits,
                    &mut self.scratch.mtp_topk_vals,
                    &mut self.scratch.mtp_topk_idxs,
                    0,
                    vocab_size,
                    k_eff,
                    SAMPLE_TOP_K_CAP,
                    &self.stream,
                )?;
                self.scratch
                    .mtp_topk_vals
                    .copy_to_host(&mut topk_vals, &self.stream)?;
                self.scratch
                    .mtp_topk_idxs
                    .copy_to_host(&mut topk_idxs, &self.stream)?;
                self.stream.sync()?;
                let dist = build_top_kp_from_topk(
                    &topk_vals[..k_eff],
                    &topk_idxs[..k_eff],
                    sampling.temperature,
                    sampling.top_p,
                );
                let tok = sample_from_dist(&dist, &mut rng_state);
                if self.tokenizer.is_eog(tok) {
                    break;
                }
                draft_dists.push(dist);
                tok
            };

            if self.tokenizer.is_eog(draft_tok) {
                break;
            }
            drafts.push(draft_tok);
            cur_tok = draft_tok;
            if step + 1 < k_limit {
                self.scratch.mtp_h_cur.copy_range_from_device(
                    0,
                    &self.scratch.mtp_h_next,
                    0,
                    d,
                    &self.stream,
                )?;
            }
        }

        Ok(MtpDraftBatch {
            drafts,
            dists: draft_dists,
        })
    }

    fn accept_mtp_slot_greedy(drafts: &[u32], verify_raw: &[i32]) -> Result<(usize, Vec<u32>)> {
        let mut verify_toks = Vec::with_capacity(verify_raw.len());
        for &raw in verify_raw {
            verify_toks.push(u32::try_from(raw).context("negative MTP verify token")?);
        }
        let mut accepted = 0usize;
        let mut emitted = Vec::with_capacity(verify_toks.len());
        for (idx, &draft_tok) in drafts.iter().enumerate() {
            if verify_toks[idx] == draft_tok {
                emitted.push(draft_tok);
                accepted += 1;
            } else {
                emitted.push(verify_toks[idx]);
                return Ok((accepted, emitted));
            }
        }
        emitted.push(verify_toks[drafts.len()]);
        Ok((accepted, emitted))
    }

    fn accept_mtp_slot_stochastic(
        draft_batch: &MtpDraftBatch,
        topk_vals: &[f32],
        topk_idxs: &[i32],
        sampling: &SamplingParams,
        k_eff: usize,
        step_seed: u64,
    ) -> (usize, Vec<u32>) {
        let drafts = &draft_batch.drafts;
        let mut rng_state = step_seed ^ 0x517C_C1B7_2722_0A95;
        let mut accepted = 0usize;
        let mut emitted = Vec::with_capacity(drafts.len() + 1);

        for (idx, &draft_tok) in drafts.iter().enumerate() {
            let base = idx * SAMPLE_TOP_K_CAP;
            let target_dist = build_top_kp_from_topk(
                &topk_vals[base..base + k_eff],
                &topk_idxs[base..base + k_eff],
                sampling.temperature,
                sampling.top_p,
            );
            let draft_idx = usize::try_from(draft_tok).unwrap_or(0);
            let q_d = lookup_dist_prob(&draft_batch.dists[idx], draft_idx);
            let p_d = lookup_dist_prob(&target_dist, draft_idx);
            let u = splitmix64_unit_f32(&mut rng_state);
            if q_d > 0.0_f32 && u * q_d <= p_d {
                emitted.push(draft_tok);
                accepted += 1;
            } else {
                let res_tok =
                    sample_residual_dist(&target_dist, &draft_batch.dists[idx], &mut rng_state);
                emitted.push(res_tok);
                return (accepted, emitted);
            }
        }

        let bonus_base = drafts.len() * SAMPLE_TOP_K_CAP;
        let bonus_dist = build_top_kp_from_topk(
            &topk_vals[bonus_base..bonus_base + k_eff],
            &topk_idxs[bonus_base..bonus_base + k_eff],
            sampling.temperature,
            sampling.top_p,
        );
        emitted.push(sample_from_dist(&bonus_dist, &mut rng_state));
        (accepted, emitted)
    }

    fn accept_mtp_tokens(
        &mut self,
        draft_batch: &MtpDraftBatch,
        sampling: &SamplingParams,
        step_seed: u64,
    ) -> Result<(usize, Vec<u32>)> {
        let drafts = &draft_batch.drafts;
        let b = drafts.len() + 1;
        let vocab_size = self.config.vocab_size;
        let is_greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;

        if is_greedy {
            for row in 0..b {
                argmax_row_f32(
                    &self.scratch.logits,
                    &mut self.scratch.out_tokens,
                    row,
                    vocab_size,
                    &self.stream,
                )?;
            }
            let mut verify_raw = [0i32; MAX_DECODE_BATCH];
            self.scratch
                .out_tokens
                .copy_to_host(&mut verify_raw[..b], &self.stream)?;
            self.stream.sync()?;
            return Self::accept_mtp_slot_greedy(drafts, &verify_raw[..b]);
        }

        let k_eff = top_k_effective(sampling.top_k, vocab_size);
        for row in 0..b {
            extract_topk_row_f32(
                &self.scratch.logits,
                &mut self.scratch.mtp_topk_vals,
                &mut self.scratch.mtp_topk_idxs,
                row,
                vocab_size,
                k_eff,
                SAMPLE_TOP_K_CAP,
                &self.stream,
            )?;
        }
        let mut topk_vals = [0.0_f32; MAX_DECODE_BATCH * SAMPLE_TOP_K_CAP];
        let mut topk_idxs = [0_i32; MAX_DECODE_BATCH * SAMPLE_TOP_K_CAP];
        let needed = b * SAMPLE_TOP_K_CAP;
        self.scratch
            .mtp_topk_vals
            .copy_to_host(&mut topk_vals[..needed], &self.stream)?;
        self.scratch
            .mtp_topk_idxs
            .copy_to_host(&mut topk_idxs[..needed], &self.stream)?;
        self.stream.sync()?;
        Ok(Self::accept_mtp_slot_stochastic(
            draft_batch,
            &topk_vals[..needed],
            &topk_idxs[..needed],
            sampling,
            k_eff,
            step_seed,
        ))
    }

    fn refresh_mtp_accepted_kv(
        &mut self,
        slot_idx: usize,
        drafts: &[u32],
        n_accepted: usize,
        pos0: usize,
    ) -> Result<()> {
        if n_accepted == 0 {
            return Ok(());
        }
        let hidden_dim = self.config.embedding_length;
        let acc_i32: Vec<i32> = drafts[..n_accepted]
            .iter()
            .map(|&tok| i32::try_from(tok).context("MTP accepted draft overflow"))
            .collect::<Result<Vec<_>>>()?;
        self.scratch
            .token_ids
            .copy_from_host(&acc_i32, &self.stream)?;
        embed_q5k_f32(
            &self.weights.token_embd.buf,
            &self.scratch.token_ids,
            &mut self.scratch.hidden,
            n_accepted,
            hidden_dim,
            &self.stream,
        )?;
        self.scratch.norm_buf.copy_range_from_device(
            0,
            &self.scratch.mtp_h_trunk,
            0,
            n_accepted * hidden_dim,
            &self.stream,
        )?;
        self.forward_mtp_block(
            slot_idx,
            n_accepted,
            pos0 + 1,
            MtpHiddenSrc::NormBuf,
        )
    }

    fn advance_mtp_one_synced(
        &mut self,
        slot_idx: usize,
        token: u32,
        sampling: &SamplingParams,
        step_seed: u64,
    ) -> Result<Vec<u32>> {
        let d = self.config.embedding_length;
        let pos0 = self.slots[slot_idx].pos;
        if let Some(pending) = &self.slots[slot_idx].mtp_pending_h {
            self.scratch
                .mtp_h_cur
                .copy_from_device(pending, d, &self.stream)?;
        }
        let tok_i32 = i32::try_from(token).context("MTP token overflow")?;
        self.scratch
            .token_ids
            .copy_from_host(&[tok_i32], &self.stream)?;
        embed_q5k_f32(
            &self.weights.token_embd.buf,
            &self.scratch.token_ids,
            &mut self.scratch.hidden,
            1,
            d,
            &self.stream,
        )?;
        self.forward_mtp_block(
            slot_idx,
            1,
            pos0,
            MtpHiddenSrc::ScratchCur,
        )?;
        self.forward_trunk_mtp_verify(slot_idx, &[token])?;
        let empty_batch = MtpDraftBatch {
            drafts: Vec::new(),
            dists: Vec::new(),
        };
        let (_, emitted) = self.accept_mtp_tokens(&empty_batch, sampling, step_seed)?;
        if let Some(pending) = &mut self.slots[slot_idx].mtp_pending_h {
            pending.copy_range_from_device(0, &self.scratch.mtp_h_trunk, 0, d, &self.stream)?;
        }
        self.slots[slot_idx].mtp_pos = pos0 + 1;
        self.slots[slot_idx].mtp_synced = true;
        Ok(emitted)
    }

    fn decode_step_mtp_single(
        &mut self,
        slot_idx: usize,
        token: u32,
        sampling: &SamplingParams,
        step_seed: u64,
        max_new_tokens: usize,
        metrics: Option<&EngineMetrics>,
    ) -> Result<Vec<u32>> {
        if max_new_tokens <= 1 || !self.can_run_mtp(slot_idx) {
            if self.can_run_mtp(slot_idx) && max_new_tokens == 1 {
                return self.advance_mtp_one_synced(slot_idx, token, sampling, step_seed);
            }
            return self
                .decode_step_single(slot_idx, token, sampling, step_seed)
                .map(|tok| vec![tok]);
        }

        let d = self.config.embedding_length;

        let pos0 = self.slots[slot_idx].pos;
        let k_limit = (max_new_tokens - 1).min(MTP_DRAFT_LEN);
        let draft_batch =
            self.draft_mtp_tokens(slot_idx, token, pos0, k_limit, sampling, step_seed)?;

        let mut verify_tokens = Vec::with_capacity(1 + draft_batch.drafts.len());
        verify_tokens.push(token);
        verify_tokens.extend_from_slice(&draft_batch.drafts);

        if verify_tokens.len() == MAX_DECODE_BATCH {
            ensure!(
                pos0 + MAX_DECODE_BATCH <= self.engine_cfg.max_ctx,
                "context length {} exceeds max_ctx {}",
                pos0 + MAX_DECODE_BATCH,
                self.engine_cfg.max_ctx
            );
            if self.slots[slot_idx].mtp_verify_graph_4.is_none() {
                self.capture_mtp_verify_graph_4(slot_idx)?;
            }
            let tok_i32: Vec<i32> = verify_tokens
                .iter()
                .map(|&tok| i32::try_from(tok).context("token id overflow"))
                .collect::<Result<Vec<_>>>()?;
            let pos_i32 = i32::try_from(pos0).context("pos overflow")?;
            self.scratch
                .token_ids
                .copy_from_host(&tok_i32, &self.stream)?;
            let slot = &mut self.slots[slot_idx];
            slot.d_pos.copy_from_host(&[pos_i32], &self.stream)?;
            if let Some(graph) = &slot.mtp_verify_graph_4 {
                graph.launch(&self.stream)?;
            }
            slot.pos += MAX_DECODE_BATCH;
            slot.tokens.extend_from_slice(&verify_tokens);
        } else {
            if verify_tokens.len() > 1 {
                self.backup_gdn_states(slot_idx, slot_idx)?;
            }
            self.forward_trunk_mtp_verify(slot_idx, &verify_tokens)?;
        }

        let (n_accepted, emitted) =
            self.accept_mtp_tokens(&draft_batch, sampling, step_seed)?;
        let n_valid = n_accepted + 1;
        if n_valid < verify_tokens.len() {
            self.restore_and_replay_gdn(slot_idx, slot_idx, 0, n_valid)?;
        }

        let hidden_dim = d;
        {
            let slot = &mut self.slots[slot_idx];
            slot.pos = pos0 + n_valid;
            slot.tokens.truncate(pos0);
            slot.tokens.extend_from_slice(&verify_tokens[..n_valid]);
            if let Some(pending) = &mut slot.mtp_pending_h {
                pending.copy_range_from_device(
                    0,
                    &self.scratch.mtp_h_trunk,
                    n_accepted * hidden_dim,
                    hidden_dim,
                    &self.stream,
                )?;
            }
        }

        self.refresh_mtp_accepted_kv(slot_idx, &draft_batch.drafts, n_accepted, pos0)?;
        self.slots[slot_idx].mtp_pos = pos0 + n_valid;
        self.slots[slot_idx].mtp_synced = true;

        if !draft_batch.drafts.is_empty()
            && let Some(metrics_ref) = metrics
        {
            metrics_ref.mtp_rounds_total.fetch_add(1, Ordering::Relaxed);
            metrics_ref.mtp_drafts_total.fetch_add(
                u64::try_from(draft_batch.drafts.len()).unwrap_or(0),
                Ordering::Relaxed,
            );
            metrics_ref.mtp_accepted_total.fetch_add(
                u64::try_from(n_accepted).unwrap_or(0),
                Ordering::Relaxed,
            );
        }

        Ok(emitted)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Batched blk.64 MTP drafting shares one weight read across all active slots per depth"
    )]
    fn draft_mtp_batch(
        &mut self,
        slot_indices: &[usize],
        tokens: &[u32],
        pos0: &[usize],
        samplings: &[&SamplingParams],
        step_seeds: &[u64],
        k_limits: &[usize],
    ) -> Result<Vec<MtpDraftBatch>> {
        let b = slot_indices.len();
        let d = self.config.embedding_length;
        let q_dim = self.config.head_count * self.config.key_length;
        let eps = self.config.rms_norm_eps;
        let vocab_size = self.config.vocab_size;

        let mut batches: Vec<MtpDraftBatch> = (0..b)
            .map(|i| MtpDraftBatch {
                drafts: Vec::with_capacity(k_limits[i]),
                dists: Vec::with_capacity(k_limits[i]),
            })
            .collect();
        let mut can_draft = vec![true; b];
        let mut prev_row: Vec<Option<usize>> = vec![None; b];
        let mut cur_toks = tokens.to_vec();
        let mut rng_states: Vec<u64> = step_seeds
            .iter()
            .map(|&s| s ^ 0xA5A5_5A5A_1234_5678)
            .collect();

        let max_k = k_limits.iter().copied().max().unwrap_or(0).max(1);
        let mut greedy_raw = [0_i32; MAX_DECODE_BATCH];
        let mut topk_vals = [0.0_f32; MAX_DECODE_BATCH * SAMPLE_TOP_K_CAP];
        let mut topk_idxs = [0_i32; MAX_DECODE_BATCH * SAMPLE_TOP_K_CAP];

        for step in 0..max_k {
            let lanes: Vec<usize> = (0..b)
                .filter(|&i| step == 0 || (can_draft[i] && step < k_limits[i]))
                .collect();
            if lanes.is_empty() {
                break;
            }
            let m_d = lanes.len();
            let tok_i32: Vec<i32> = lanes
                .iter()
                .map(|&i| i32::try_from(cur_toks[i]).context("MTP draft token overflow"))
                .collect::<Result<Vec<_>>>()?;
            self.scratch
                .token_ids
                .copy_from_host(&tok_i32, &self.stream)?;
            for (row, &i) in lanes.iter().enumerate() {
                if step == 0 {
                    if let Some(pending) = &self.slots[slot_indices[i]].mtp_pending_h {
                        self.scratch.norm_buf.copy_range_from_device(
                            row * d,
                            pending,
                            0,
                            d,
                            &self.stream,
                        )?;
                    }
                } else if let Some(prev) = prev_row[i] {
                    self.scratch.norm_buf.copy_range_from_device(
                        row * d,
                        &self.scratch.mtp_h_next,
                        prev * d,
                        d,
                        &self.stream,
                    )?;
                }
            }

            embed_q5k_f32(
                &self.weights.token_embd.buf,
                &self.scratch.token_ids,
                &mut self.scratch.hidden,
                m_d,
                d,
                &self.stream,
            )?;
            self.forward_mtp_eh_proj(m_d, MtpHiddenSrc::NormBuf)?;
            self.project_mtp_qkv(m_d)?;

            let n_q = self.config.head_count;
            let n_kv = self.config.head_count_kv;
            let head_dim = self.config.key_length;
            let attn_scale = 1.0_f32 / 16.0_f32;
            for (row, &i) in lanes.iter().enumerate() {
                let s_idx = slot_indices[i];
                let pos_i32 = i32::try_from(pos0[i] + step).context("MTP draft pos overflow")?;
                let slot = &mut self.slots[s_idx];
                let (Some(mtp_k), Some(mtp_v)) = (&mut slot.mtp_k_cache, &mut slot.mtp_v_cache)
                else {
                    bail!("MTP slot KV caches missing");
                };
                let Some(mtp) = self.weights.mtp.as_ref() else {
                    bail!("MTP layer blk.64 is not loaded");
                };
                split_q_gate_norm_rope_row_f32(
                    &self.scratch.q_gate_full,
                    &self.scratch.k_proj,
                    &self.scratch.v_proj,
                    &mtp.attn.q_norm,
                    &mtp.attn.k_norm,
                    &mut self.scratch.q_split,
                    &mut self.scratch.attn_gate,
                    mtp_k,
                    mtp_v,
                    row,
                    FullAttnRopeParams {
                        m: 1,
                        start_pos_host: pos_i32,
                        n_q_heads: n_q,
                        n_kv_heads: n_kv,
                        head_dim,
                        n_rot: self.config.rope_dimension_count,
                        max_ctx: self.engine_cfg.max_ctx,
                        eps,
                        freq_base: self.config.rope_freq_base,
                    },
                    &self.stream,
                )?;
                gqa_attn_decode_row_f32(
                    &self.scratch.q_split,
                    &self.scratch.attn_gate,
                    mtp_k,
                    mtp_v,
                    &mut self.scratch.attn_out,
                    row,
                    pos_i32 + 1,
                    n_q,
                    n_kv,
                    head_dim,
                    self.engine_cfg.max_ctx,
                    attn_scale,
                    &self.stream,
                )?;
            }

            self.project_mtp_attn_out(m_d, d, q_dim)?;
            self.forward_mtp_ffn(m_d)?;

            let sample_lanes: Vec<(usize, usize)> = lanes
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, i)| step < k_limits[i])
                .collect();
            if sample_lanes.is_empty() {
                continue;
            }

            let Some(mtp) = self.weights.mtp.as_ref() else {
                bail!("MTP layer blk.64 is not loaded");
            };
            rmsnorm_f32(
                &self.scratch.hidden,
                &mtp.shared_head_norm,
                &mut self.scratch.mtp_h_next,
                m_d,
                d,
                eps,
                &self.stream,
            )?;
            quantize_q8_1(
                &self.scratch.mtp_h_next,
                &mut self.scratch.q8_buf,
                m_d,
                d,
                &self.stream,
            )?;
            self.weights.output.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.logits,
                m_d,
                vocab_size,
                d,
                &self.stream,
            )?;

            let mut any_greedy = false;
            let mut any_stochastic = false;
            for &(row, i) in &sample_lanes {
                let s = samplings[i];
                if s.temperature <= 0.0 || s.top_k == 1 {
                    any_greedy = true;
                    argmax_row_f32(
                        &self.scratch.logits,
                        &mut self.scratch.out_tokens,
                        row,
                        vocab_size,
                        &self.stream,
                    )?;
                } else {
                    any_stochastic = true;
                    let k_eff = top_k_effective(s.top_k, vocab_size);
                    extract_topk_row_f32(
                        &self.scratch.logits,
                        &mut self.scratch.mtp_topk_vals,
                        &mut self.scratch.mtp_topk_idxs,
                        row,
                        vocab_size,
                        k_eff,
                        SAMPLE_TOP_K_CAP,
                        &self.stream,
                    )?;
                }
            }
            if any_greedy {
                self.scratch
                    .out_tokens
                    .copy_to_host(&mut greedy_raw[..m_d], &self.stream)?;
            }
            if any_stochastic {
                let needed = m_d * SAMPLE_TOP_K_CAP;
                self.scratch
                    .mtp_topk_vals
                    .copy_to_host(&mut topk_vals[..needed], &self.stream)?;
                self.scratch
                    .mtp_topk_idxs
                    .copy_to_host(&mut topk_idxs[..needed], &self.stream)?;
            }
            self.stream.sync()?;

            for &(row, i) in &sample_lanes {
                let s = samplings[i];
                if s.temperature <= 0.0 || s.top_k == 1 {
                    let tok = u32::try_from(greedy_raw[row]).context("negative MTP draft token")?;
                    if self.tokenizer.is_eog(tok) {
                        can_draft[i] = false;
                    } else {
                        batches[i].drafts.push(tok);
                        cur_toks[i] = tok;
                        prev_row[i] = Some(row);
                    }
                } else {
                    let k_eff = top_k_effective(s.top_k, vocab_size);
                    let base = row * SAMPLE_TOP_K_CAP;
                    let dist = build_top_kp_from_topk(
                        &topk_vals[base..base + k_eff],
                        &topk_idxs[base..base + k_eff],
                        s.temperature,
                        s.top_p,
                    );
                    let tok = sample_from_dist(&dist, &mut rng_states[i]);
                    if self.tokenizer.is_eog(tok) {
                        can_draft[i] = false;
                    } else {
                        batches[i].drafts.push(tok);
                        batches[i].dists.push(dist);
                        cur_toks[i] = tok;
                        prev_row[i] = Some(row);
                    }
                }
            }
        }

        Ok(batches)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Batched 64-layer trunk verify reads every weight once across up to 16 speculative tokens"
    )]
    fn forward_trunk_mtp_verify_batch(
        &mut self,
        slot_indices: &[usize],
        pos0: &[usize],
        slices: &[RowSlice],
        all_tokens: &[u32],
    ) -> Result<()> {
        let total_m = all_tokens.len();
        ensure!(
            (1..=MAX_MTP_VERIFY_BATCH).contains(&total_m),
            "batched MTP verify expects 1..={MAX_MTP_VERIFY_BATCH} tokens, got {total_m}"
        );
        for (i, &s_idx) in slot_indices.iter().enumerate() {
            ensure!(
                pos0[i] + slices[i].len <= self.engine_cfg.max_ctx,
                "context length {} exceeds max_ctx {}",
                pos0[i] + slices[i].len,
                self.engine_cfg.max_ctx
            );
            if slices[i].len > 1 {
                self.backup_gdn_states(s_idx, s_idx)?;
            }
        }

        let d = self.config.embedding_length;
        let eps = self.config.rms_norm_eps;
        let nk = self.config.ssm_group_count;
        let nv = self.config.ssm_time_step_rank;
        let s_v = self.config.ssm_state_size;
        let d_inner = self.config.ssm_inner_size;
        let conv_dim = 2 * nk * s_v + d_inner;
        let nq = self.config.head_count;
        let nkv = self.config.head_count_kv;
        let hd = self.config.key_length;
        let q_dim = nq * hd;
        let kv_dim = nkv * hd;
        let attn_scale = 1.0_f32 / 16.0_f32;

        let tok_i32: Vec<i32> = all_tokens
            .iter()
            .map(|&t| i32::try_from(t).context("token id overflow"))
            .collect::<Result<Vec<_>>>()?;
        self.scratch
            .token_ids
            .copy_from_host(&tok_i32, &self.stream)?;
        embed_q5k_f32(
            &self.weights.token_embd.buf,
            &self.scratch.token_ids,
            &mut self.scratch.hidden,
            total_m,
            d,
            &self.stream,
        )?;
        rmsnorm_q8_1_f32(
            &self.scratch.hidden,
            &self.weights.layers[0].attn_norm,
            &mut self.scratch.q8_buf,
            total_m,
            d,
            eps,
            &self.stream,
        )?;

        let num_layers = self.weights.layers.len();
        for layer_idx in 0..num_layers {
            let is_gdn = matches!(self.weights.layers[layer_idx].attn, LayerAttn::Gdn(_));
            if is_gdn {
                self.project_and_save_mtp_gdn_inputs(
                    layer_idx, total_m, d, conv_dim, d_inner, nv,
                )?;
                let LayerAttn::Gdn(gdn) = &self.weights.layers[layer_idx].attn else {
                    bail!("expected GDN layer at {layer_idx}");
                };
                for (i, &s_idx) in slot_indices.iter().enumerate() {
                    causal_conv1d_silu_slice_f32(
                        &self.scratch.qkv_buf,
                        &gdn.ssm_conv1d,
                        &mut self.slots[s_idx].conv_states[gdn.gdn_idx],
                        &mut self.scratch.conv_out,
                        slices[i],
                        conv_dim,
                        &self.stream,
                    )?;
                }
                gdn_prep_packed_f32(
                    &mut self.scratch.conv_out,
                    &self.scratch.alpha_raw,
                    &self.scratch.beta_raw,
                    &gdn.ssm_dt_bias,
                    &gdn.ssm_a,
                    &mut self.scratch.gdn_gate,
                    &mut self.scratch.gdn_beta,
                    total_m,
                    nk,
                    nv,
                    s_v,
                    eps,
                    &self.stream,
                )?;
                for (i, &s_idx) in slot_indices.iter().enumerate() {
                    gated_delta_net_packed_slice_f32(
                        &self.scratch.conv_out,
                        &self.scratch.gdn_gate,
                        &self.scratch.gdn_beta,
                        &mut self.slots[s_idx].ssm_states[gdn.gdn_idx],
                        &mut self.scratch.gdn_out,
                        slices[i],
                        nk,
                        nv,
                        s_v,
                        &self.stream,
                    )?;
                }
                gated_rmsnorm_silu_q8_1_f32(
                    &self.scratch.gdn_out,
                    &gdn.ssm_norm,
                    &self.scratch.z_buf,
                    &mut self.scratch.q8_buf,
                    total_m,
                    nv,
                    s_v,
                    eps,
                    &self.stream,
                )?;
                gdn.ssm_out.gemv_q8(
                    &self.scratch.q8_buf,
                    &mut self.scratch.proj_out,
                    total_m,
                    d,
                    d_inner,
                    &self.stream,
                )?;
            } else {
                let LayerAttn::Full(fa) = &self.weights.layers[layer_idx].attn else {
                    bail!("expected FullAttn layer at {layer_idx}");
                };
                fa.q_proj.gemv_q8(
                    &self.scratch.q8_buf,
                    &mut self.scratch.q_gate_full,
                    total_m,
                    q_dim * 2,
                    d,
                    &self.stream,
                )?;
                fa.k_proj.gemv_q8(
                    &self.scratch.q8_buf,
                    &mut self.scratch.k_proj,
                    total_m,
                    kv_dim,
                    d,
                    &self.stream,
                )?;
                fa.v_proj.gemv_q8(
                    &self.scratch.q8_buf,
                    &mut self.scratch.v_proj,
                    total_m,
                    kv_dim,
                    d,
                    &self.stream,
                )?;
                for (i, &s_idx) in slot_indices.iter().enumerate() {
                    let slot = &mut self.slots[s_idx];
                    let pos_i32 = i32::try_from(pos0[i]).context("pos0 overflow")?;
                    split_q_gate_norm_rope_slice_f32(
                        &self.scratch.q_gate_full,
                        &self.scratch.k_proj,
                        &self.scratch.v_proj,
                        &fa.q_norm,
                        &fa.k_norm,
                        &mut self.scratch.q_split,
                        &mut self.scratch.attn_gate,
                        &mut slot.k_caches[fa.slot_idx],
                        &mut slot.v_caches[fa.slot_idx],
                        slices[i].offset,
                        FullAttnRopeParams {
                            m: slices[i].len,
                            start_pos_host: pos_i32,
                            n_q_heads: nq,
                            n_kv_heads: nkv,
                            head_dim: hd,
                            n_rot: self.config.rope_dimension_count,
                            max_ctx: self.engine_cfg.max_ctx,
                            eps,
                            freq_base: self.config.rope_freq_base,
                        },
                        &self.stream,
                    )?;
                    gqa_attn_decode_multi_slice_f32(
                        &self.scratch.q_split,
                        &self.scratch.attn_gate,
                        &slot.k_caches[fa.slot_idx],
                        &slot.v_caches[fa.slot_idx],
                        &mut self.scratch.attn_out,
                        slices[i],
                        pos_i32,
                        nq,
                        nkv,
                        hd,
                        self.engine_cfg.max_ctx,
                        attn_scale,
                        &self.stream,
                    )?;
                }
                quantize_q8_1(
                    &self.scratch.attn_out,
                    &mut self.scratch.q8_buf,
                    total_m,
                    q_dim,
                    &self.stream,
                )?;
                fa.o_proj.gemv_q8(
                    &self.scratch.q8_buf,
                    &mut self.scratch.proj_out,
                    total_m,
                    d,
                    q_dim,
                    &self.stream,
                )?;
            }
            self.verify_mtp_ffn_layer(layer_idx, total_m)?;
        }

        rmsnorm_f32(
            &self.scratch.hidden,
            &self.weights.output_norm,
            &mut self.scratch.mtp_h_trunk,
            total_m,
            d,
            eps,
            &self.stream,
        )?;
        quantize_q8_1(
            &self.scratch.mtp_h_trunk,
            &mut self.scratch.q8_buf,
            total_m,
            d,
            &self.stream,
        )?;
        self.weights.output.gemv_q8(
            &self.scratch.q8_buf,
            &mut self.scratch.logits,
            total_m,
            self.config.vocab_size,
            d,
            &self.stream,
        )
    }

    fn refresh_mtp_accepted_kv_batch(
        &mut self,
        slot_indices: &[usize],
        pos0: &[usize],
        slices: &[RowSlice],
        draft_batches: &[MtpDraftBatch],
        n_accepted: &[usize],
    ) -> Result<()> {
        let d = self.config.embedding_length;
        let q_dim = self.config.head_count * self.config.key_length;
        let n_q = self.config.head_count;
        let n_kv = self.config.head_count_kv;
        let head_dim = self.config.key_length;
        let eps = self.config.rms_norm_eps;
        let attn_scale = 1.0_f32 / 16.0_f32;

        let mut refresh_toks: Vec<i32> = Vec::new();
        let mut refresh_meta: Vec<(usize, RowSlice, usize)> = Vec::new();
        for (i, &s_idx) in slot_indices.iter().enumerate() {
            let acc = n_accepted[i];
            if acc == 0 {
                continue;
            }
            let off = refresh_toks.len();
            for &tok in &draft_batches[i].drafts[..acc] {
                refresh_toks.push(i32::try_from(tok).context("MTP accepted draft overflow")?);
            }
            self.scratch.norm_buf.copy_range_from_device(
                off * d,
                &self.scratch.mtp_h_trunk,
                slices[i].offset * d,
                acc * d,
                &self.stream,
            )?;
            refresh_meta.push((s_idx, RowSlice { offset: off, len: acc }, pos0[i] + 1));
        }

        let total_refresh = refresh_toks.len();
        if total_refresh == 0 {
            return Ok(());
        }

        self.scratch
            .token_ids
            .copy_from_host(&refresh_toks, &self.stream)?;
        embed_q5k_f32(
            &self.weights.token_embd.buf,
            &self.scratch.token_ids,
            &mut self.scratch.hidden,
            total_refresh,
            d,
            &self.stream,
        )?;
        self.forward_mtp_eh_proj(total_refresh, MtpHiddenSrc::NormBuf)?;
        self.project_mtp_qkv(total_refresh)?;

        for &(s_idx, slice, start_pos) in &refresh_meta {
            let slot = &mut self.slots[s_idx];
            let (Some(mtp_k), Some(mtp_v)) = (&mut slot.mtp_k_cache, &mut slot.mtp_v_cache) else {
                bail!("MTP slot KV caches missing");
            };
            let Some(mtp) = self.weights.mtp.as_ref() else {
                bail!("MTP layer blk.64 is not loaded");
            };
            let pos_i32 = i32::try_from(start_pos).context("MTP refresh pos overflow")?;
            split_q_gate_norm_rope_slice_f32(
                &self.scratch.q_gate_full,
                &self.scratch.k_proj,
                &self.scratch.v_proj,
                &mtp.attn.q_norm,
                &mtp.attn.k_norm,
                &mut self.scratch.q_split,
                &mut self.scratch.attn_gate,
                mtp_k,
                mtp_v,
                slice.offset,
                FullAttnRopeParams {
                    m: slice.len,
                    start_pos_host: pos_i32,
                    n_q_heads: n_q,
                    n_kv_heads: n_kv,
                    head_dim,
                    n_rot: self.config.rope_dimension_count,
                    max_ctx: self.engine_cfg.max_ctx,
                    eps,
                    freq_base: self.config.rope_freq_base,
                },
                &self.stream,
            )?;
            gqa_attn_decode_multi_slice_f32(
                &self.scratch.q_split,
                &self.scratch.attn_gate,
                mtp_k,
                mtp_v,
                &mut self.scratch.attn_out,
                slice,
                pos_i32,
                n_q,
                n_kv,
                head_dim,
                self.engine_cfg.max_ctx,
                attn_scale,
                &self.stream,
            )?;
        }

        self.project_mtp_attn_out(total_refresh, d, q_dim)?;
        self.forward_mtp_ffn(total_refresh)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Batched multi-slot MTP step coordinates drafting, 16-row trunk verify, rollback, and KV refresh"
    )]
    fn decode_step_mtp_batch(
        &mut self,
        slot_indices: &[usize],
        tokens: &[u32],
        samplings: &[&SamplingParams],
        step_seeds: &[u64],
        max_new_tokens: &[usize],
        metrics: Option<&EngineMetrics>,
    ) -> Result<Vec<Vec<u32>>> {
        let b = slot_indices.len();
        ensure!(
            (2..=MAX_DECODE_BATCH).contains(&b),
            "decode_step_mtp_batch expects 2..=4 active slots, got {b}"
        );
        let pos0: Vec<usize> = slot_indices.iter().map(|&s| self.slots[s].pos).collect();
        let k_limits: Vec<usize> = max_new_tokens
            .iter()
            .map(|&m| m.saturating_sub(1).min(MTP_DRAFT_LEN))
            .collect();

        let draft_batches =
            self.draft_mtp_batch(slot_indices, tokens, &pos0, samplings, step_seeds, &k_limits)?;

        let mut all_verify: Vec<u32> = Vec::with_capacity(MAX_MTP_VERIFY_BATCH);
        let mut verify_per_slot: Vec<Vec<u32>> = Vec::with_capacity(b);
        let mut slices: Vec<RowSlice> = Vec::with_capacity(b);
        for (i, batch) in draft_batches.iter().enumerate() {
            let offset = all_verify.len();
            let mut slot_toks = Vec::with_capacity(1 + batch.drafts.len());
            slot_toks.push(tokens[i]);
            slot_toks.extend_from_slice(&batch.drafts);
            all_verify.extend_from_slice(&slot_toks);
            slices.push(RowSlice {
                offset,
                len: slot_toks.len(),
            });
            verify_per_slot.push(slot_toks);
        }

        self.forward_trunk_mtp_verify_batch(slot_indices, &pos0, &slices, &all_verify)?;

        let total_m = all_verify.len();
        let vocab_size = self.config.vocab_size;
        let mut any_greedy = false;
        let mut any_stochastic = false;
        for (i, slice) in slices.iter().enumerate() {
            let s = samplings[i];
            if s.temperature <= 0.0 || s.top_k == 1 {
                any_greedy = true;
                for row in slice.offset..slice.offset + slice.len {
                    argmax_row_f32(
                        &self.scratch.logits,
                        &mut self.scratch.out_tokens,
                        row,
                        vocab_size,
                        &self.stream,
                    )?;
                }
            } else {
                any_stochastic = true;
                let k_eff = top_k_effective(s.top_k, vocab_size);
                for row in slice.offset..slice.offset + slice.len {
                    extract_topk_row_f32(
                        &self.scratch.logits,
                        &mut self.scratch.mtp_topk_vals,
                        &mut self.scratch.mtp_topk_idxs,
                        row,
                        vocab_size,
                        k_eff,
                        SAMPLE_TOP_K_CAP,
                        &self.stream,
                    )?;
                }
            }
        }

        let mut greedy_raw = [0_i32; MAX_MTP_VERIFY_BATCH];
        let mut topk_vals = [0.0_f32; MAX_MTP_VERIFY_BATCH * SAMPLE_TOP_K_CAP];
        let mut topk_idxs = [0_i32; MAX_MTP_VERIFY_BATCH * SAMPLE_TOP_K_CAP];
        if any_greedy {
            self.scratch
                .out_tokens
                .copy_to_host(&mut greedy_raw[..total_m], &self.stream)?;
        }
        if any_stochastic {
            let needed = total_m * SAMPLE_TOP_K_CAP;
            self.scratch
                .mtp_topk_vals
                .copy_to_host(&mut topk_vals[..needed], &self.stream)?;
            self.scratch
                .mtp_topk_idxs
                .copy_to_host(&mut topk_idxs[..needed], &self.stream)?;
        }
        self.stream.sync()?;

        let d = self.config.embedding_length;
        let mut n_accepted = Vec::with_capacity(b);
        let mut emitted_all = Vec::with_capacity(b);
        for (i, slice) in slices.iter().enumerate() {
            let s = samplings[i];
            let (acc, emitted) = if s.temperature <= 0.0 || s.top_k == 1 {
                Self::accept_mtp_slot_greedy(
                    &draft_batches[i].drafts,
                    &greedy_raw[slice.offset..slice.offset + slice.len],
                )?
            } else {
                let k_eff = top_k_effective(s.top_k, vocab_size);
                let base = slice.offset * SAMPLE_TOP_K_CAP;
                let len = slice.len * SAMPLE_TOP_K_CAP;
                Self::accept_mtp_slot_stochastic(
                    &draft_batches[i],
                    &topk_vals[base..base + len],
                    &topk_idxs[base..base + len],
                    s,
                    k_eff,
                    step_seeds[i],
                )
            };
            n_accepted.push(acc);
            emitted_all.push(emitted);
        }

        for (i, &s_idx) in slot_indices.iter().enumerate() {
            let n_valid = n_accepted[i] + 1;
            if n_valid < slices[i].len {
                self.restore_and_replay_gdn(s_idx, s_idx, slices[i].offset, n_valid)?;
            }
            let slot = &mut self.slots[s_idx];
            slot.pos = pos0[i] + n_valid;
            slot.tokens.truncate(pos0[i]);
            slot.tokens.extend_from_slice(&verify_per_slot[i][..n_valid]);
            if let Some(pending) = &mut slot.mtp_pending_h {
                pending.copy_range_from_device(
                    0,
                    &self.scratch.mtp_h_trunk,
                    (slices[i].offset + n_accepted[i]) * d,
                    d,
                    &self.stream,
                )?;
            }
        }

        self.refresh_mtp_accepted_kv_batch(slot_indices, &pos0, &slices, &draft_batches, &n_accepted)?;
        for (i, &s_idx) in slot_indices.iter().enumerate() {
            let n_valid = n_accepted[i] + 1;
            self.slots[s_idx].mtp_pos = pos0[i] + n_valid;
            self.slots[s_idx].mtp_synced = true;
            if !draft_batches[i].drafts.is_empty()
                && let Some(metrics_ref) = metrics
            {
                metrics_ref.mtp_rounds_total.fetch_add(1, Ordering::Relaxed);
                metrics_ref.mtp_drafts_total.fetch_add(
                    u64::try_from(draft_batches[i].drafts.len()).unwrap_or(0),
                    Ordering::Relaxed,
                );
                metrics_ref.mtp_accepted_total.fetch_add(
                    u64::try_from(n_accepted[i]).unwrap_or(0),
                    Ordering::Relaxed,
                );
            }
        }

        Ok(emitted_all)
    }

    /// Execute one true batched decode step (`B = 2..=4`) across `slot_indices`, reading all
    /// 64 trunk layers + LM head weights ONCE for all active slots simultaneously.
    #[expect(
        clippy::too_many_lines,
        reason = "Batched multi-slot 64-layer decode step sharing weight reads across B=2..=4 slots"
    )]
    fn decode_step_batch(
        &mut self,
        slot_indices: &[usize],
        tokens: &[u32],
        samplings: &[&SamplingParams],
        step_seeds: &[u64],
    ) -> Result<Vec<u32>> {
        let b = slot_indices.len();
        ensure!(
            (2..=MAX_DECODE_BATCH).contains(&b),
            "decode_step_batch expects 2..=4 active slots, got {b}"
        );

        let d = self.config.embedding_length;
        let ffn = self.config.feed_forward_length;
        let eps = self.config.rms_norm_eps;
        let nk = self.config.ssm_group_count;
        let nv = self.config.ssm_time_step_rank;
        let s_v = self.config.ssm_state_size;
        let d_inner = self.config.ssm_inner_size;
        let conv_dim = 2 * nk * s_v + d_inner;
        let nq = self.config.head_count;
        let nkv = self.config.head_count_kv;
        let hd = self.config.key_length;
        let q_dim = nq * hd;
        let kv_dim = nkv * hd;
        let attn_scale = 1.0f32 / 16.0f32;

        let mut tok_i32 = Vec::with_capacity(b);
        let mut positions = Vec::with_capacity(b);
        for (&s_idx, &tok) in slot_indices.iter().zip(tokens.iter()) {
            let pos = self.slots[s_idx].pos;
            ensure!(
                pos < self.engine_cfg.max_ctx,
                "context overflow in slot {s_idx}"
            );
            tok_i32.push(i32::try_from(tok).context("token overflow")?);
            positions.push(i32::try_from(pos).context("pos overflow")?);
        }

        self.scratch.token_ids.copy_from_host(&tok_i32, &self.stream)?;
        embed_q5k_f32(
            &self.weights.token_embd.buf,
            &self.scratch.token_ids,
            &mut self.scratch.hidden,
            b,
            d,
            &self.stream,
        )?;

        if let Some(first_layer) = self.weights.layers.first() {
            rmsnorm_q8_1_f32(
                &self.scratch.hidden,
                &first_layer.attn_norm,
                &mut self.scratch.q8_buf,
                b,
                d,
                eps,
                &self.stream,
            )?;
        }

        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            match &layer.attn {
                LayerAttn::Gdn(gdn) => {
                    gdn.attn_qkv.gemv_q8(
                        &self.scratch.q8_buf,
                        &mut self.scratch.qkv_buf,
                        b,
                        conv_dim,
                        d,
                        &self.stream,
                    )?;
                    gdn.attn_gate.gemv_q8(
                        &self.scratch.q8_buf,
                        &mut self.scratch.z_buf,
                        b,
                        d_inner,
                        d,
                        &self.stream,
                    )?;
                    gdn.ssm_alpha.gemv_q8(
                        &self.scratch.q8_buf,
                        &mut self.scratch.alpha_raw,
                        b,
                        nv,
                        d,
                        &self.stream,
                    )?;
                    gdn.ssm_beta.gemv_q8(
                        &self.scratch.q8_buf,
                        &mut self.scratch.beta_raw,
                        b,
                        nv,
                        d,
                        &self.stream,
                    )?;

                    for (row, &s_idx) in slot_indices.iter().enumerate() {
                        causal_conv1d_silu_row_f32(
                            &self.scratch.qkv_buf,
                            &gdn.ssm_conv1d,
                            &mut self.slots[s_idx].conv_states[gdn.gdn_idx],
                            &mut self.scratch.conv_out,
                            row,
                            conv_dim,
                            &self.stream,
                        )?;
                    }
                    gdn_prep_packed_f32(
                        &mut self.scratch.conv_out,
                        &self.scratch.alpha_raw,
                        &self.scratch.beta_raw,
                        &gdn.ssm_dt_bias,
                        &gdn.ssm_a,
                        &mut self.scratch.gdn_gate,
                        &mut self.scratch.gdn_beta,
                        b,
                        nk,
                        nv,
                        s_v,
                        eps,
                        &self.stream,
                    )?;
                    for (row, &s_idx) in slot_indices.iter().enumerate() {
                        gated_delta_net_packed_row_f32(
                            &self.scratch.conv_out,
                            &self.scratch.gdn_gate,
                            &self.scratch.gdn_beta,
                            &mut self.slots[s_idx].ssm_states[gdn.gdn_idx],
                            &mut self.scratch.gdn_out,
                            row,
                            nk,
                            nv,
                            s_v,
                            &self.stream,
                        )?;
                    }
                    gated_rmsnorm_silu_q8_1_f32(
                        &self.scratch.gdn_out,
                        &gdn.ssm_norm,
                        &self.scratch.z_buf,
                        &mut self.scratch.q8_buf,
                        b,
                        nv,
                        s_v,
                        eps,
                        &self.stream,
                    )?;
                    gdn.ssm_out.gemv_q8(
                        &self.scratch.q8_buf,
                        &mut self.scratch.proj_out,
                        b,
                        d,
                        d_inner,
                        &self.stream,
                    )?;
                }
                LayerAttn::Full(fa) => {
                    fa.q_proj.gemv_q8(
                        &self.scratch.q8_buf,
                        &mut self.scratch.q_gate_full,
                        b,
                        q_dim * 2,
                        d,
                        &self.stream,
                    )?;
                    fa.k_proj.gemv_q8(
                        &self.scratch.q8_buf,
                        &mut self.scratch.k_proj,
                        b,
                        kv_dim,
                        d,
                        &self.stream,
                    )?;
                    fa.v_proj.gemv_q8(
                        &self.scratch.q8_buf,
                        &mut self.scratch.v_proj,
                        b,
                        kv_dim,
                        d,
                        &self.stream,
                    )?;
                    for (row, &s_idx) in slot_indices.iter().enumerate() {
                        let slot = &mut self.slots[s_idx];
                        split_q_gate_norm_rope_row_f32(
                            &self.scratch.q_gate_full,
                            &self.scratch.k_proj,
                            &self.scratch.v_proj,
                            &fa.q_norm,
                            &fa.k_norm,
                            &mut self.scratch.q_split,
                            &mut self.scratch.attn_gate,
                            &mut slot.k_caches[fa.slot_idx],
                            &mut slot.v_caches[fa.slot_idx],
                            row,
                            FullAttnRopeParams {
                                m: 1,
                                start_pos_host: positions[row],
                                n_q_heads: nq,
                                n_kv_heads: nkv,
                                head_dim: hd,
                                n_rot: self.config.rope_dimension_count,
                                max_ctx: self.engine_cfg.max_ctx,
                                eps,
                                freq_base: self.config.rope_freq_base,
                            },
                            &self.stream,
                        )?;
                        gqa_attn_decode_row_f32(
                            &self.scratch.q_split,
                            &self.scratch.attn_gate,
                            &slot.k_caches[fa.slot_idx],
                            &slot.v_caches[fa.slot_idx],
                            &mut self.scratch.attn_out,
                            row,
                            positions[row] + 1,
                            nq,
                            nkv,
                            hd,
                            self.engine_cfg.max_ctx,
                            attn_scale,
                            &self.stream,
                        )?;
                    }
                    quantize_q8_1(
                        &self.scratch.attn_out,
                        &mut self.scratch.q8_buf,
                        b,
                        q_dim,
                        &self.stream,
                    )?;
                    fa.o_proj.gemv_q8(
                        &self.scratch.q8_buf,
                        &mut self.scratch.proj_out,
                        b,
                        d,
                        q_dim,
                        &self.stream,
                    )?;
                }
            }

            residual_add_rmsnorm_q8_1_f32(
                &mut self.scratch.hidden,
                &self.scratch.proj_out,
                &layer.post_attn_norm,
                &mut self.scratch.q8_buf,
                b,
                d,
                eps,
                &self.stream,
            )?;
            gemv_q5k_gate_up_swiglu(
                &layer.ffn_gate.buf,
                &layer.ffn_up.buf,
                &self.scratch.q8_buf,
                &mut self.scratch.ffn_gate,
                b,
                ffn,
                d,
                &self.stream,
            )?;
            quantize_q8_1(
                &self.scratch.ffn_gate,
                &mut self.scratch.q8_buf,
                b,
                ffn,
                &self.stream,
            )?;
            layer.ffn_down.gemv_q8(
                &self.scratch.q8_buf,
                &mut self.scratch.proj_out,
                b,
                d,
                ffn,
                &self.stream,
            )?;
            let next_norm = self
                .weights
                .layers
                .get(layer_idx + 1)
                .map_or(&self.weights.output_norm, |next| &next.attn_norm);
            residual_add_rmsnorm_q8_1_f32(
                &mut self.scratch.hidden,
                &self.scratch.proj_out,
                next_norm,
                &mut self.scratch.q8_buf,
                b,
                d,
                eps,
                &self.stream,
            )?;
        }

        self.weights.output.gemv_q8(
            &self.scratch.q8_buf,
            &mut self.scratch.logits,
            b,
            self.config.vocab_size,
            d,
            &self.stream,
        )?;

        for row in 0..b {
            self.sample_row(row, samplings[row], step_seeds[row])?;
        }

        let mut out_host = [0i32; MAX_DECODE_BATCH];
        self.scratch
            .out_tokens
            .copy_to_host(&mut out_host[..b], &self.stream)?;
        self.stream.sync()?;

        for (&s_idx, &tok) in slot_indices.iter().zip(tokens.iter()) {
            self.slots[s_idx].pos += 1;
            self.slots[s_idx].tokens.push(tok);
            self.slots[s_idx].mtp_synced = false;
        }

        let mut next_toks = Vec::with_capacity(b);
        for &raw in &out_host[..b] {
            next_toks.push(u32::try_from(raw).context("negative sampled token id")?);
        }
        Ok(next_toks)
    }

    fn sample_row(&mut self, row: usize, sampling: &SamplingParams, seed: u64) -> Result<()> {
        if sampling.temperature <= 0.0 || sampling.top_k == 1 {
            argmax_row_f32(
                &self.scratch.logits,
                &mut self.scratch.out_tokens,
                row,
                self.config.vocab_size,
                &self.stream,
            )
        } else {
            sample_top_k_p_row_f32(
                &self.scratch.logits,
                &mut self.scratch.out_tokens,
                row,
                self.config.vocab_size,
                sampling.temperature,
                sampling.top_k,
                sampling.top_p,
                seed,
                &self.stream,
            )
        }
    }

    /// Prefill `prompt` into `slot_idx` (reusing any matching hybrid prefix snapshot and
    /// snapshotting the shared system-prompt boundary when newly encountered). Returns
    /// `(first_sampled_token, prompt_n, cache_n, prompt_ms)`.
    fn prefill_slot(
        &mut self,
        slot_idx: usize,
        prompt: &[u32],
        sampling: &SamplingParams,
    ) -> Result<(u32, usize, usize, f64)> {
        ensure!(!prompt.is_empty(), "prompt cannot be empty");
        ensure!(
            prompt.len().saturating_add(sampling.max_tokens.max(1)) <= self.engine_cfg.max_ctx,
            "prompt of {} tokens and output allowance of {} tokens exceed max_ctx {}",
            prompt.len(),
            sampling.max_tokens,
            self.engine_cfg.max_ctx
        );
        let t0 = Instant::now();

        let in_place_n = self.in_place_prefix_len(slot_idx, prompt);
        let mut snap_match = self.find_best_snapshot(prompt);
        let use_in_place = in_place_n > 0
            && snap_match.is_none_or(|(_, snap_len, snap_synced)| {
                in_place_n > snap_len
                    || (in_place_n == snap_len && (self.slots[slot_idx].mtp_synced || !snap_synced))
            });

        if !use_in_place {
            if let Some((snap_idx, _, _)) = snap_match {
                self.snap_tick += 1;
                self.snapshots[snap_idx].last_used = self.snap_tick;
            }
            let slot_pos = self.slots[slot_idx].pos;
            if slot_pos >= 32 {
                let slot_tokens = &self.slots[slot_idx].tokens[..slot_pos];
                let already_covered = self.snapshots.iter().any(|snap| {
                    slot_tokens.starts_with(&snap.tokens)
                        && slot_pos.saturating_sub(snap.tokens.len()) <= 512
                });
                if !already_covered {
                    let _ = self.save_snapshot_from_slot(slot_idx);
                    snap_match = self.find_best_snapshot(prompt);
                }
            }
        }

        let cache_n = if use_in_place {
            in_place_n
        } else if let Some((snap_idx, snap_len, _)) = snap_match {
            self.snap_tick += 1;
            self.snapshots[snap_idx].last_used = self.snap_tick;
            let snap = &self.snapshots[snap_idx];
            snap.restore_into_slot(
                &mut self.slots[slot_idx],
                &self.config,
                self.engine_cfg.max_ctx,
                &self.stream,
            )?;
            snap_len
        } else {
            self.slots[slot_idx].reset(&self.stream)?;
            0
        };

        let sys_boundary = self
            .find_system_prefix_boundary(prompt)
            .filter(|&b| b > cache_n);

        let mut cursor = cache_n;
        let chunk_lim = self.engine_cfg.prefill_chunk;
        while cursor < prompt.len() {
            let mut end = (cursor + chunk_lim).min(prompt.len());
            if let Some(sb) = sys_boundary
                && cursor < sb
                && end > sb
            {
                end = sb;
            }
            self.forward_prefill_chunk(slot_idx, &prompt[cursor..end], prompt.len())?;
            cursor = end;
            if Some(cursor) == sys_boundary {
                self.save_snapshot_from_slot(slot_idx)?;
            }
        }

        if prompt.len().saturating_sub(cache_n) >= 2048 {
            let _ = self.save_snapshot_from_slot(slot_idx);
        }

        self.sample_row(0, sampling, sampling.seed)?;
        let mut out = [0i32; 1];
        self.scratch
            .out_tokens
            .copy_to_host(&mut out, &self.stream)?;
        self.stream.sync()?;

        let first_tok = u32::try_from(out[0]).context("negative sampled token id")?;
        let prompt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let prompt_n = prompt.len() - cache_n;
        Ok((first_tok, prompt_n, cache_n, prompt_ms))
    }

    /// Synchronous single-request generation helper (used by `qwen35-spark query` and tests).
    ///
    /// # Errors
    /// Returns an error if prefill or decode fails.
    pub fn generate_blocking(
        &mut self,
        prompt: &[u32],
        sampling: &SamplingParams,
    ) -> Result<(Vec<u32>, FinishReason, RequestTimings)> {
        let (first_tok, prompt_n, cache_n, prompt_ms) = self.prefill_slot(0, prompt, sampling)?;
        let mut generated = Vec::with_capacity(sampling.max_tokens);
        let t_dec = Instant::now();
        let mut finish_reason = FinishReason::Length;

        if sampling.max_tokens > 0 {
            if self.tokenizer.is_eog(first_tok) {
                finish_reason = FinishReason::Stop;
            } else {
                generated.push(first_tok);
                let mut cur_tok = first_tok;
                'decode: while generated.len() < sampling.max_tokens {
                    if self.slots[0].pos + 1 >= self.engine_cfg.max_ctx {
                        finish_reason = FinishReason::Length;
                        break;
                    }
                    let remaining = sampling.max_tokens - generated.len();
                    let seed = sampling
                        .seed
                        .wrapping_add(u64::try_from(generated.len()).unwrap_or(0));
                    let next_toks = self.decode_step_mtp_single(
                        0,
                        cur_tok,
                        sampling,
                        seed,
                        remaining,
                        None,
                    )?;
                    for next_tok in next_toks {
                        if self.tokenizer.is_eog(next_tok) {
                            finish_reason = FinishReason::Stop;
                            break 'decode;
                        }
                        generated.push(next_tok);
                        cur_tok = next_tok;
                        if generated.len() >= sampling.max_tokens {
                            finish_reason = FinishReason::Length;
                            break 'decode;
                        }
                    }
                }
            }
        }

        let predicted_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let timings = RequestTimings {
            prompt_n,
            cache_n,
            prompt_ms,
            predicted_n: generated.len(),
            predicted_ms,
        };
        Ok((generated, finish_reason, timings))
    }

    /// Consume this engine and spawn a dedicated background continuous-batching scheduler thread.
    pub fn into_scheduler(self) -> EngineHandle {
        let config = self.config.clone();
        let tokenizer = Arc::clone(&self.tokenizer);
        let boot_ms = self.boot_ms;
        let weight_bytes = self.weights.total_gpu_bytes;
        let metrics = Arc::new(EngineMetrics::default());
        let metrics_bg = Arc::clone(&metrics);
        let (tx, rx) = mpsc::channel::<SchedulerMsg>();

        let worker = thread::spawn(move || {
            run_scheduler_loop(self, &rx, &metrics_bg);
        });

        EngineHandle {
            tx,
            config,
            tokenizer,
            metrics,
            boot_ms,
            weight_bytes,
            worker: Some(worker),
        }
    }
}

enum SchedulerMsg {
    Submit {
        prompt: Vec<u32>,
        sampling: SamplingParams,
        events: Sender<EngineEvent>,
    },
    Shutdown,
}

struct ActiveJob {
    slot_idx: usize,
    sampling: SamplingParams,
    events: Sender<EngineEvent>,
    pending_token: u32,
    generated: usize,
    prompt_n: usize,
    cache_n: usize,
    prompt_ms: f64,
    decode_start: Instant,
}

#[derive(Debug)]
enum SchedulerStepOutcome {
    SingleSlot(Vec<u32>),
    Batch(Vec<Vec<u32>>),
}

enum SlotEmissionStatus {
    Keep,
    Removed,
}

fn apply_slot_emitted_tokens(
    engine: &mut Qwen35Engine,
    active: &mut Vec<ActiveJob>,
    free_slots: &mut Vec<usize>,
    metrics: &EngineMetrics,
    idx: usize,
    next_toks: Vec<u32>,
) -> SlotEmissionStatus {
    for next_tok in next_toks {
        let is_eog = engine.tokenizer.is_eog(next_tok);
        let slot_pos = engine.slots[active[idx].slot_idx].pos;
        let hit_ctx = slot_pos + 1 >= engine.engine_cfg.max_ctx;

        if is_eog {
            let job = active.remove(idx);
            let predicted_ms = job.decode_start.elapsed().as_secs_f64() * 1000.0;
            let _ = job.events.send(EngineEvent::Done {
                finish_reason: FinishReason::Stop,
                timings: RequestTimings {
                    prompt_n: job.prompt_n,
                    cache_n: job.cache_n,
                    prompt_ms: job.prompt_ms,
                    predicted_n: job.generated,
                    predicted_ms,
                },
            });
            free_slots.push(job.slot_idx);
            return SlotEmissionStatus::Removed;
        }

        active[idx].generated += 1;
        active[idx].pending_token = next_tok;
        metrics
            .generated_tokens_total
            .fetch_add(1, Ordering::Relaxed);

        let client_gone = active[idx].events.send(EngineEvent::Token(next_tok)).is_err();
        let hit_len = active[idx].generated >= active[idx].sampling.max_tokens || hit_ctx;
        if client_gone || hit_len {
            let job = active.remove(idx);
            if !client_gone {
                let predicted_ms = job.decode_start.elapsed().as_secs_f64() * 1000.0;
                let _ = job.events.send(EngineEvent::Done {
                    finish_reason: FinishReason::Length,
                    timings: RequestTimings {
                        prompt_n: job.prompt_n,
                        cache_n: job.cache_n,
                        prompt_ms: job.prompt_ms,
                        predicted_n: job.generated,
                        predicted_ms,
                    },
                });
            }
            free_slots.push(job.slot_idx);
            return SlotEmissionStatus::Removed;
        }
    }
    SlotEmissionStatus::Keep
}

#[expect(
    clippy::too_many_lines,
    reason = "Continuous-batching scheduler event loop managing admission, prefill, and batched decode"
)]
fn run_scheduler_loop(
    mut engine: Qwen35Engine,
    rx: &Receiver<SchedulerMsg>,
    metrics: &EngineMetrics,
) {
    let max_slots = engine.engine_cfg.max_slots;
    let mut free_slots: Vec<usize> = (0..max_slots).rev().collect();
    let mut pending: Vec<(Vec<u32>, SamplingParams, Sender<EngineEvent>)> = Vec::new();
    let mut active: Vec<ActiveJob> = Vec::new();

    loop {
        // Block when completely idle; otherwise non-blocking drain between steps.
        if active.is_empty() && pending.is_empty() {
            match rx.recv() {
                Ok(SchedulerMsg::Submit {
                    prompt,
                    sampling,
                    events,
                }) => pending.push((prompt, sampling, events)),
                Ok(SchedulerMsg::Shutdown) | Err(_) => break,
            }
        }
        loop {
            match rx.try_recv() {
                Ok(SchedulerMsg::Submit {
                    prompt,
                    sampling,
                    events,
                }) => pending.push((prompt, sampling, events)),
                Ok(SchedulerMsg::Shutdown) | Err(TryRecvError::Disconnected) => return,
                Err(TryRecvError::Empty) => break,
            }
        }

        // Admit pending requests into free slots (preferring the slot with the longest
        // live in-place prefix match so warm turns skip D2D snapshot restores).
        while !pending.is_empty() && !free_slots.is_empty() {
            let (prompt, sampling, events) = pending.remove(0);
            let best_free_pos = free_slots
                .iter()
                .enumerate()
                .max_by_key(|&(_, &s_idx)| {
                    (
                        engine.in_place_prefix_len(s_idx, &prompt),
                        usize::from(engine.slots[s_idx].mtp_synced),
                    )
                })
                .filter(|&(_, &s_idx)| engine.in_place_prefix_len(s_idx, &prompt) > 0)
                .map(|(idx, _)| idx);
            let slot_idx = if let Some(pos) = best_free_pos {
                free_slots.swap_remove(pos)
            } else {
                let Some(s_idx) = free_slots.pop() else {
                    break;
                };
                s_idx
            };
            metrics.requests_total.fetch_add(1, Ordering::Relaxed);
            match engine.prefill_slot(slot_idx, &prompt, &sampling) {
                Ok((first_tok, prompt_n, cache_n, prompt_ms)) => {
                    metrics
                        .prompt_tokens_total
                        .fetch_add(u64::try_from(prompt_n).unwrap_or(0), Ordering::Relaxed);
                    metrics.prefix_cache_queries_total.fetch_add(
                        u64::try_from(prompt_n + cache_n).unwrap_or(0),
                        Ordering::Relaxed,
                    );
                    if cache_n > 0 {
                        metrics
                            .cached_tokens_total
                            .fetch_add(u64::try_from(cache_n).unwrap_or(0), Ordering::Relaxed);
                        metrics
                            .prefix_cache_hits_total
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    let _ = events.send(EngineEvent::PrefillDone {
                        prompt_n,
                        cache_n,
                        prompt_ms,
                    });

                    if sampling.max_tokens == 0 || engine.tokenizer.is_eog(first_tok) {
                        let reason = if sampling.max_tokens == 0 {
                            FinishReason::Length
                        } else {
                            FinishReason::Stop
                        };
                        let _ = events.send(EngineEvent::Done {
                            finish_reason: reason,
                            timings: RequestTimings {
                                prompt_n,
                                cache_n,
                                prompt_ms,
                                predicted_n: 0,
                                predicted_ms: 0.0,
                            },
                        });
                        free_slots.push(slot_idx);
                        continue;
                    }

                    metrics
                        .generated_tokens_total
                        .fetch_add(1, Ordering::Relaxed);
                    if events.send(EngineEvent::Token(first_tok)).is_err() {
                        free_slots.push(slot_idx);
                        continue;
                    }
                    if sampling.max_tokens == 1 {
                        let _ = events.send(EngineEvent::Done {
                            finish_reason: FinishReason::Length,
                            timings: RequestTimings {
                                prompt_n,
                                cache_n,
                                prompt_ms,
                                predicted_n: 1,
                                predicted_ms: 0.0,
                            },
                        });
                        free_slots.push(slot_idx);
                        continue;
                    }

                    active.push(ActiveJob {
                        slot_idx,
                        sampling,
                        events,
                        pending_token: first_tok,
                        generated: 1,
                        prompt_n,
                        cache_n,
                        prompt_ms,
                        decode_start: Instant::now(),
                    });
                }
                Err(err) => {
                    let _ = events.send(EngineEvent::Error(err.to_string()));
                    let _ = engine.slots[slot_idx].reset(&engine.stream);
                    free_slots.push(slot_idx);
                }
            }
        }

        metrics.active_slots.store(active.len(), Ordering::Relaxed);
        if active.is_empty() {
            continue;
        }

        // Run one decode step across all active slots (MTP when B==1 or all active slots are synced)
        let step_t0 = Instant::now();
        let step_outcome: Result<SchedulerStepOutcome> = if active.len() == 1 {
            let job = &active[0];
            let seed = job
                .sampling
                .seed
                .wrapping_add(u64::try_from(job.generated).unwrap_or(0));
            let remaining = job.sampling.max_tokens.saturating_sub(job.generated);
            engine
                .decode_step_mtp_single(
                    job.slot_idx,
                    job.pending_token,
                    &job.sampling,
                    seed,
                    remaining,
                    Some(metrics),
                )
                .map(SchedulerStepOutcome::SingleSlot)
        } else {
            let slot_indices: Vec<usize> = active.iter().map(|j| j.slot_idx).collect();
            let toks: Vec<u32> = active.iter().map(|j| j.pending_token).collect();
            let samps: Vec<&SamplingParams> = active.iter().map(|j| &j.sampling).collect();
            let seeds: Vec<u64> = active
                .iter()
                .map(|j| {
                    j.sampling
                        .seed
                        .wrapping_add(u64::try_from(j.generated).unwrap_or(0))
                })
                .collect();
            let all_mtp_ready = slot_indices.iter().all(|&s_idx| engine.can_run_mtp(s_idx));
            if all_mtp_ready {
                let remaining: Vec<usize> = active
                    .iter()
                    .map(|j| j.sampling.max_tokens.saturating_sub(j.generated))
                    .collect();
                engine
                    .decode_step_mtp_batch(
                        &slot_indices,
                        &toks,
                        &samps,
                        &seeds,
                        &remaining,
                        Some(metrics),
                    )
                    .map(SchedulerStepOutcome::Batch)
            } else {
                engine
                    .decode_step_batch(&slot_indices, &toks, &samps, &seeds)
                    .map(|next_toks| {
                        SchedulerStepOutcome::Batch(
                            next_toks.into_iter().map(|t| vec![t]).collect(),
                        )
                    })
            }
        };

        let step_secs = step_t0.elapsed().as_secs_f64();
        let produced_count: usize = match &step_outcome {
            Ok(SchedulerStepOutcome::SingleSlot(toks)) => toks.len().max(1),
            Ok(SchedulerStepOutcome::Batch(per_slot)) => {
                per_slot.iter().map(Vec::len).sum::<usize>().max(1)
            }
            Err(_) => active.len(),
        };
        if step_secs > 0.0 {
            let b_f = u32::try_from(produced_count).map_or(1.0, f64::from);
            let tps_x100 = ((b_f / step_secs) * 100.0).max(0.0);
            #[expect(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "Non-negative clamped fixed-point gauge metric for Prometheus display"
            )]
            let gauge = tps_x100 as u64;
            metrics.last_decode_tps_x100.store(gauge, Ordering::Relaxed);
        }

        match step_outcome {
            Ok(SchedulerStepOutcome::SingleSlot(next_toks)) => {
                let _ = apply_slot_emitted_tokens(
                    &mut engine,
                    &mut active,
                    &mut free_slots,
                    metrics,
                    0,
                    next_toks,
                );
            }
            Ok(SchedulerStepOutcome::Batch(per_slot_toks)) => {
                let mut idx = 0usize;
                for next_toks in per_slot_toks {
                    match apply_slot_emitted_tokens(
                        &mut engine,
                        &mut active,
                        &mut free_slots,
                        metrics,
                        idx,
                        next_toks,
                    ) {
                        SlotEmissionStatus::Keep => idx += 1,
                        SlotEmissionStatus::Removed => {}
                    }
                }
            }
            Err(err) => {
                let msg = err.to_string();
                for job in active.drain(..) {
                    let _ = job.events.send(EngineEvent::Error(msg.clone()));
                    let _ = engine.slots[job.slot_idx].reset(&engine.stream);
                    free_slots.push(job.slot_idx);
                }
            }
        }
        metrics.active_slots.store(active.len(), Ordering::Relaxed);
    }
}

/// Thread-safe handle to a running continuous-batching [`Qwen35Engine`] worker thread.
#[derive(Debug)]
pub struct EngineHandle {
    tx: Sender<SchedulerMsg>,
    config: Qwen35Config,
    tokenizer: Arc<Qwen35Tokenizer>,
    metrics: Arc<EngineMetrics>,
    boot_ms: f64,
    weight_bytes: usize,
    worker: Option<JoinHandle<()>>,
}

impl EngineHandle {
    /// Submit a tokenized prompt for execution and receive streaming [`EngineEvent`]s.
    ///
    /// # Errors
    /// Returns an error if the background scheduler thread has exited.
    pub fn submit(
        &self,
        prompt: Vec<u32>,
        sampling: SamplingParams,
    ) -> Result<Receiver<EngineEvent>> {
        let (events_tx, events_rx) = mpsc::channel();
        self.tx
            .send(SchedulerMsg::Submit {
                prompt,
                sampling,
                events: events_tx,
            })
            .map_err(|_| anyhow::anyhow!("engine scheduler thread is no longer running"))?;
        Ok(events_rx)
    }

    /// Return the model configuration.
    pub fn config(&self) -> &Qwen35Config {
        &self.config
    }

    /// Return the shared tokenizer.
    pub fn tokenizer(&self) -> Arc<Qwen35Tokenizer> {
        Arc::clone(&self.tokenizer)
    }

    /// Return live Prometheus metrics counters.
    pub fn metrics(&self) -> &EngineMetrics {
        &self.metrics
    }

    /// Warm boot duration in milliseconds.
    pub fn boot_ms(&self) -> f64 {
        self.boot_ms
    }

    /// GPU bytes used by loaded weights.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Signal the scheduler thread to stop and wait for clean GPU release.
    pub fn shutdown(&mut self) {
        let _ = self.tx.send(SchedulerMsg::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        let _ = self.tx.send(SchedulerMsg::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        // Brief pause not needed; thread join guarantees GPU teardown completes.
        let _ = Duration::ZERO;
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;

    #[test]
    fn everystate_conform_qwen35_mtp_scheduler_trace() {
        let trace = [
            r#"{"state":{"s1Active":false,"s1Pos":0,"s1MtpPos":0,"s1Synced":false,"s2Active":false,"s2Pos":0,"s2MtpPos":0,"s2Synced":false,"snapValid":false,"snapPos":0,"snapSynced":false}}"#,
            r#"{"action":"AdmitClean1","state":{"s1Active":true,"s1Pos":1,"s1MtpPos":1,"s1Synced":true,"s2Active":false,"s2Pos":0,"s2MtpPos":0,"s2Synced":false,"snapValid":false,"snapPos":0,"snapSynced":false}}"#,
            r#"{"action":"MtpSpecStep1","state":{"s1Active":true,"s1Pos":3,"s1MtpPos":3,"s1Synced":true,"s2Active":false,"s2Pos":0,"s2MtpPos":0,"s2Synced":false,"snapValid":false,"snapPos":0,"snapSynced":false}}"#,
            r#"{"action":"SaveSnap1","state":{"s1Active":true,"s1Pos":3,"s1MtpPos":3,"s1Synced":true,"s2Active":false,"s2Pos":0,"s2MtpPos":0,"s2Synced":false,"snapValid":true,"snapPos":3,"snapSynced":true}}"#,
            r#"{"action":"AdmitClean2","state":{"s1Active":true,"s1Pos":3,"s1MtpPos":3,"s1Synced":true,"s2Active":true,"s2Pos":1,"s2MtpPos":1,"s2Synced":true,"snapValid":true,"snapPos":3,"snapSynced":true}}"#,
            r#"{"action":"BatchedMtpSpecStep","state":{"s1Active":true,"s1Pos":5,"s1MtpPos":5,"s1Synced":true,"s2Active":true,"s2Pos":4,"s2MtpPos":4,"s2Synced":true,"snapValid":true,"snapPos":3,"snapSynced":true}}"#,
            r#"{"action":"BatchedDecodeStep","state":{"s1Active":true,"s1Pos":6,"s1MtpPos":5,"s1Synced":false,"s2Active":true,"s2Pos":5,"s2MtpPos":4,"s2Synced":false,"snapValid":true,"snapPos":3,"snapSynced":true}}"#,
            r#"{"action":"Finish1","state":{"s1Active":false,"s1Pos":0,"s1MtpPos":0,"s1Synced":false,"s2Active":true,"s2Pos":5,"s2MtpPos":4,"s2Synced":false,"snapValid":true,"snapPos":3,"snapSynced":true}}"#,
            r#"{"action":"FallbackSingleStep2","state":{"s1Active":false,"s1Pos":0,"s1MtpPos":0,"s1Synced":false,"s2Active":true,"s2Pos":6,"s2MtpPos":4,"s2Synced":false,"snapValid":true,"snapPos":3,"snapSynced":true}}"#,
            r#"{"action":"Finish2","state":{"s1Active":false,"s1Pos":0,"s1MtpPos":0,"s1Synced":false,"s2Active":false,"s2Pos":0,"s2MtpPos":0,"s2Synced":false,"snapValid":true,"snapPos":3,"snapSynced":true}}"#,
            r#"{"action":"AdmitSnap1","state":{"s1Active":true,"s1Pos":4,"s1MtpPos":4,"s1Synced":true,"s2Active":false,"s2Pos":0,"s2MtpPos":0,"s2Synced":false,"snapValid":true,"snapPos":3,"snapSynced":true}}"#,
            r#"{"action":"MtpSpecStep1","state":{"s1Active":true,"s1Pos":5,"s1MtpPos":5,"s1Synced":true,"s2Active":false,"s2Pos":0,"s2MtpPos":0,"s2Synced":false,"snapValid":true,"snapPos":3,"snapSynced":true}}"#,
        ];

        let tmp = std::env::temp_dir().join("qwen35_mtp_scheduler_conform.jsonl");
        let mut file = std::fs::File::create(&tmp).expect("create qwen35 conform trace");
        for line in &trace {
            writeln!(file, "{line}").expect("write qwen35 conform line");
        }
        drop(file);

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        if std::process::Command::new("everystate")
            .arg("--version")
            .output()
            .is_err()
        {
            let _ = std::fs::remove_file(&tmp);
            return;
        }

        let out = std::process::Command::new("everystate")
            .args([
                "conform",
                "-config",
                "specs/Qwen35MtpScheduler.cfg",
                "specs/Qwen35MtpScheduler.tla",
                tmp.to_str().expect("utf8 trace path"),
            ])
            .current_dir(&root)
            .output()
            .expect("invoke everystate conform for Qwen35MtpScheduler");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "everystate conform failed for Qwen35MtpScheduler: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
}
