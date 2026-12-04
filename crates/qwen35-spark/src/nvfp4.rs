//! Packed `ModelOpt` W4A4 projections from NVIDIA's Qwen3.8 snapshot on GB10.

use std::fs;

use anyhow::{Context, Result, ensure};
use ds_config::qwen35;
use ds_weights::{DType, SafetensorsStore, TensorMeta};
use serde::Deserialize;

use crate::{
    QWEN38_PREFILL_CHUNK_ROWS,
    cuda::{Q35Buf, Q35Stream, check_cuda, ffi::Qwen35Stream},
};

const K_TILE: usize = 64;
const OUTPUT_TILE: usize = 16;
const SCALE_GROUP: usize = 16;
const MAX_DECODE_ROWS: usize = 16;
pub(crate) const GREEDY_HEAD_TILE: usize = 128;

fn fused_gate_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("QWEN38_EXPERIMENT_FUSED_GATE").is_some_and(|value| value == "1")
    })
}

unsafe extern "C" {
    fn qwen38_nvfp4_pack_part(
        weight: *const u8,
        scales: *const u8,
        packed: *mut u8,
        n: i32,
        k: i32,
        output_rows: i32,
        first_row: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_nvfp4_quantize(
        input: *const u16,
        activation: *mut u8,
        scales: *mut u8,
        m: i32,
        k: i32,
        input_scale_inverse: f32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_nvfp4_swiglu_quant(
        gate_up: *const u16,
        activation: *mut u8,
        scales: *mut u8,
        m: i32,
        k: i32,
        input_scale_inverse: f32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_nvfp4_gate_quant(
        weight: *const u8,
        activation: *const u8,
        scales: *const u8,
        output: *mut u8,
        output_scales: *mut u8,
        m: i32,
        width: i32,
        k: i32,
        alpha: f32,
        inverse: f32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_nvfp4_greedy_head(
        weight: *const u8,
        activation: *const u8,
        scales: *const u8,
        tiles: *mut u32,
        ids: *mut i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_nvfp4_gemm(
        weight: *const u8,
        activation: *const u8,
        scales: *const u8,
        output: *mut u16,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        stream: Qwen35Stream,
    ) -> i32;
}

#[derive(Deserialize)]
struct SnapshotConfig {
    model_type: String,
    text_config: TextConfig,
    quantization_config: QuantizationConfig,
}

#[derive(Deserialize)]
struct TextConfig {
    dtype: String,
    hidden_size: usize,
    intermediate_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    max_position_embeddings: usize,
    head_dim: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    attention_bias: bool,
    attn_output_gate: bool,
    rope_parameters: RotaryConfig,
    layer_types: Vec<String>,
    linear_conv_kernel_dim: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    mamba_ssm_dtype: String,
    rms_norm_eps: f32,
}

#[derive(Deserialize)]
struct RotaryConfig {
    mrope_interleaved: bool,
    mrope_section: [usize; 3],
    partial_rotary_factor: f32,
    rope_theta: f32,
    rope_type: String,
}

#[derive(Deserialize)]
struct QuantizationConfig {
    quant_algo: String,
    quant_method: String,
    kv_cache_quant_algo: Option<String>,
}

/// Memory-mapped main checkpoint for NVIDIA Qwen3.8 27B on the Spark.
#[derive(Debug)]
pub struct Qwen38Checkpoint {
    store: SafetensorsStore,
}

impl Qwen38Checkpoint {
    /// Open the fixed symlink and validate the configuration and quantized projection descriptors.
    ///
    /// # Errors
    /// Returns an error for a missing, malformed, or incompatible checkpoint.
    pub fn open() -> Result<Self> {
        let dir = ds_config::require_qwen38_nvfp4()?;
        let config_path = dir.join("config.json");
        let config: SnapshotConfig = serde_json::from_slice(
            &fs::read(&config_path).with_context(|| format!("read {}", config_path.display()))?,
        )
        .with_context(|| format!("parse {}", config_path.display()))?;
        let text = config.text_config;
        ensure!(
            config.model_type == "qwen3_5"
                && config.quantization_config.quant_method == "modelopt"
                && config.quantization_config.quant_algo == "MIXED_PRECISION"
                && config.quantization_config.kv_cache_quant_algo.is_none()
                && text.dtype == "bfloat16"
                && text.hidden_size == qwen35::HIDDEN_SIZE
                && text.intermediate_size == qwen35::FFN_INTERMEDIATE_SIZE
                && text.vocab_size == qwen35::VOCAB_SIZE
                && text.num_hidden_layers == qwen35::NUM_TRUNK_LAYERS
                && text.max_position_embeddings == qwen35::CONTEXT_LENGTH
                && text.head_dim == qwen35::HEAD_DIM
                && text.num_attention_heads == qwen35::NUM_ATTENTION_HEADS
                && text.num_key_value_heads == qwen35::NUM_KEY_VALUE_HEADS
                && !text.attention_bias
                && text.attn_output_gate
                && text.rope_parameters.mrope_interleaved
                && text.rope_parameters.mrope_section == [11, 11, 10]
                && text.rope_parameters.partial_rotary_factor.to_bits() == 0.25_f32.to_bits()
                && text.rope_parameters.rope_theta.to_bits() == qwen35::ROPE_FREQ_BASE.to_bits()
                && text.rope_parameters.rope_type == "default"
                && text.linear_conv_kernel_dim == qwen35::SSM_CONV_KERNEL
                && text.linear_key_head_dim == qwen35::SSM_STATE_SIZE
                && text.linear_value_head_dim == qwen35::SSM_STATE_SIZE
                && text.linear_num_key_heads == qwen35::SSM_GROUP_COUNT
                && text.linear_num_value_heads == qwen35::SSM_TIME_STEP_RANK
                && text.mamba_ssm_dtype == "float32"
                && text.rms_norm_eps.to_bits() == qwen35::RMS_NORM_EPS.to_bits()
                && text.layer_types.len() == text.num_hidden_layers
                && text.layer_types.iter().enumerate().all(|(layer, kind)| {
                    let expected = if (layer + 1).is_multiple_of(qwen35::FULL_ATTENTION_INTERVAL) {
                        "full_attention"
                    } else {
                        "linear_attention"
                    };
                    kind == expected
                }),
            "{} is incompatible with NVIDIA Qwen3.8 27B mixed-precision inference",
            config_path.display()
        );
        // Residency tier metadata is unused by the GB10 projection path.
        let checkpoint = Self {
            store: SafetensorsStore::open(dir, 0)?,
        };
        for layer in 0..text.num_hidden_layers {
            checkpoint.attention_projections(layer)?;
            if text.layer_types[layer] == "linear_attention" {
                checkpoint.gdn_weights(layer)?;
            } else {
                checkpoint.attention_norms(layer)?;
            }
            for (projection, n, k) in [
                ("gate_proj", text.intermediate_size, text.hidden_size),
                ("up_proj", text.intermediate_size, text.hidden_size),
                ("down_proj", text.hidden_size, text.intermediate_size),
            ] {
                let name = format!("model.language_model.layers.{layer}.mlp.{projection}");
                checkpoint.projection(&name)?.require_shape(n, k, &name)?;
            }
        }
        checkpoint.projection("lm_head")?.require_shape(
            text.vocab_size,
            text.hidden_size,
            "lm_head",
        )?;
        Ok(checkpoint)
    }

    /// Borrow a W4A4 projection directly from the safetensors shards.
    ///
    /// # Errors
    /// Returns an error when the projection or its `ModelOpt` scale tensors are incompatible.
    pub fn projection(&self, name: &str) -> Result<Nvfp4Projection<'_>> {
        let weight_name = format!("{name}.weight");
        let w = self.tensor_meta(&weight_name, DType::U8)?;
        let &[n, packed_k] = w.shape.as_slice() else {
            anyhow::bail!("{weight_name} must be a matrix");
        };
        let k = packed_k
            .checked_mul(2)
            .context("packed NVFP4 width overflow")?;
        ensure!(
            n > 0 && n.is_multiple_of(OUTPUT_TILE) && k > 0 && k.is_multiple_of(K_TILE),
            "{weight_name} has unsupported NVFP4 shape [{n}, {k}]"
        );
        let scale_name = format!("{name}.weight_scale");
        let scales = self.tensor_meta(&scale_name, DType::F8E4M3)?;
        ensure!(
            scales.shape == [n, k / SCALE_GROUP],
            "{scale_name} must have one E4M3 scale per 16 values"
        );
        let input_scale = self.scalar(&format!("{name}.input_scale"))?;
        let weight_scale = self.scalar(&format!("{name}.weight_scale_2"))?;
        let input_scale_inverse = input_scale.recip();
        let alpha = input_scale * weight_scale;
        ensure!(
            input_scale_inverse.is_finite() && alpha.is_finite() && alpha > 0.0,
            "{name} has invalid combined scales"
        );
        Ok(Nvfp4Projection {
            n,
            k,
            weight: self.store.tensor_bytes(&weight_name)?,
            scales: self.store.tensor_bytes(&scale_name)?,
            input_scale,
            weight_scale,
        })
    }

    pub(crate) fn tensor_meta(&self, name: &str, dtype: DType) -> Result<&TensorMeta> {
        let tensor = self
            .store
            .get_meta(name)
            .with_context(|| format!("missing tensor {name}"))?;
        ensure!(
            tensor.dtype == dtype,
            "{name} must be {dtype:?}, found {:?}",
            tensor.dtype
        );
        Ok(tensor)
    }

    pub(crate) fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        self.store.tensor_bytes(name)
    }

    pub(crate) fn text_weight_bytes(&self) -> Result<usize> {
        self.store
            .iter_metas()
            .filter(|tensor| {
                tensor.name.starts_with("model.language_model.")
                    || tensor.name.starts_with("lm_head.")
            })
            .try_fold(0usize, |total, tensor| {
                total
                    .checked_add(tensor.byte_len)
                    .context("Qwen weight size overflow")
            })
    }

    pub(crate) fn bf16_tensor(&self, name: &str, shape: &[usize]) -> Result<&[u8]> {
        let tensor = self.tensor_meta(name, DType::BF16)?;
        ensure!(
            tensor.shape == shape,
            "{name} has shape {:?}, expected {shape:?}",
            tensor.shape
        );
        self.tensor_bytes(name)
    }

    pub(crate) fn scalar(&self, name: &str) -> Result<f32> {
        let tensor = self.tensor_meta(name, DType::F32)?;
        ensure!(tensor.shape.is_empty(), "{name} must be an F32 scalar");
        let bytes = self.store.tensor_bytes(name)?.try_into()?;
        let value = f32::from_le_bytes(bytes);
        ensure!(
            value.is_finite() && value > 0.0,
            "{name} must be finite and positive"
        );
        Ok(value)
    }
}

/// Borrowed UE4M3-scaled E2M1 weights and their checkpoint global scales.
#[derive(Debug)]
pub struct Nvfp4Projection<'a> {
    n: usize,
    k: usize,
    weight: &'a [u8],
    scales: &'a [u8],
    input_scale: f32,
    weight_scale: f32,
}

impl Nvfp4Projection<'_> {
    /// Output width and input width, in elements.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        (self.n, self.k)
    }

    fn require_shape(&self, n: usize, k: usize, name: &str) -> Result<()> {
        ensure!(
            self.shape() == (n, k),
            "{name} has shape {:?}, expected [{n}, {k}]",
            self.shape()
        );
        Ok(())
    }
}

/// One native block-scaled matrix, with values and scale bytes tiled together in GPU memory.
#[derive(Debug)]
pub struct Nvfp4Linear {
    packed: Q35Buf<u8>,
    n: usize,
    k: usize,
    input_scale_inverse: f32,
    alpha: f32,
}

impl Nvfp4Linear {
    /// Upload and tile a validated projection on an initialized GB10.
    ///
    /// # Errors
    /// Returns an error for a CUDA allocation, copy, or tiling failure.
    pub fn upload(weights: &Nvfp4Projection<'_>, stream: &Q35Stream) -> Result<Self> {
        Self::upload_parts(&[weights], stream)
    }

    fn upload_parts(parts: &[&Nvfp4Projection<'_>], stream: &Q35Stream) -> Result<Self> {
        let largest = parts
            .iter()
            .max_by_key(|part| part.n)
            .context("empty NVFP4 projection")?;
        let k = largest.k;
        ensure!(
            parts.iter().all(|part| part.k == k),
            "different NVFP4 input widths"
        );
        let n = parts
            .iter()
            .try_fold(0_usize, |n, part| n.checked_add(part.n))
            .context("NVFP4 output width overflow")?;
        let packed_bytes = n
            .checked_mul(k / 2 + k / SCALE_GROUP)
            .context("NVFP4 packed size overflow")?;
        let columns = i32::try_from(k)?;
        let output_rows = i32::try_from(n)?;
        // ModelOpt folds the gate and up shards with a shared global scale
        // while leaving each row's stored block-scale bytes intact.
        let input_scale = parts
            .iter()
            .map(|part| part.input_scale)
            .fold(0.0_f32, f32::max);
        let weight_scale = parts
            .iter()
            .map(|part| part.weight_scale)
            .fold(0.0_f32, f32::max);
        let alpha = input_scale * weight_scale;
        ensure!(
            alpha.is_finite() && alpha > 0.0,
            "invalid merged NVFP4 scales"
        );
        let mut raw = Q35Buf::alloc(largest.weight.len())?;
        let mut scales = Q35Buf::alloc(largest.scales.len())?;
        let mut packed = Q35Buf::<u8>::alloc(packed_bytes)?;
        let mut first_row = 0;
        for part in parts {
            let rows = i32::try_from(part.n)?;
            raw.copy_from_bytes_staged(part.weight, stream)?;
            scales.copy_from_bytes_staged(part.scales, stream)?;
            // SAFETY: Each validated partition owns these rows in the full
            // packed matrix. Upload and packing run in order on this stream.
            let code = unsafe {
                qwen38_nvfp4_pack_part(
                    raw.as_ptr(),
                    scales.as_ptr(),
                    packed.as_mut_ptr(),
                    rows,
                    columns,
                    output_rows,
                    first_row,
                    stream.raw(),
                )
            };
            check_cuda(code, "pack NVIDIA NVFP4 weights")?;
            first_row += rows;
        }
        stream.sync()?;
        Ok(Self {
            packed,
            n,
            k,
            input_scale_inverse: input_scale.recip(),
            alpha,
        })
    }

    /// Project one to sixteen BF16 rows into BF16, accumulating in FP32.
    ///
    /// # Errors
    /// Returns an error when a buffer is too small or a CUDA launch fails.
    pub fn decode(
        &self,
        input: &Q35Buf<u16>,
        output: &mut Q35Buf<u16>,
        rows: usize,
        scratch: &mut Nvfp4DecodeScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        ensure!(
            (1..=MAX_DECODE_ROWS).contains(&rows),
            "NVFP4 decode requires 1..={MAX_DECODE_ROWS} rows"
        );
        self.prefill(input, output, rows, scratch, stream)
    }

    /// Project a chunk of BF16 prompt rows using reusable packed activation scratch.
    ///
    /// # Errors
    /// Returns an error for an invalid chunk size, undersized buffers, or a CUDA launch failure.
    pub fn prefill(
        &self,
        input: &Q35Buf<u16>,
        output: &mut Q35Buf<u16>,
        rows: usize,
        scratch: &mut Nvfp4DecodeScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        self.check_buffers(input.len(), output.len(), rows, scratch)?;
        let m = i32::try_from(rows)?;
        let k = i32::try_from(self.k)?;
        self.quantize_rows(input, m, k, scratch, stream)?;
        self.project(output, m, k, scratch, stream)
    }

    fn quantize_rows(
        &self,
        input: &Q35Buf<u16>,
        m: i32,
        k: i32,
        scratch: &mut Nvfp4DecodeScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        // SAFETY: Both callers check aligned geometry and all buffers.
        let code = unsafe {
            qwen38_nvfp4_quantize(
                input.as_ptr(),
                scratch.activation.as_mut_ptr(),
                scratch.scales.as_mut_ptr(),
                m,
                k,
                self.input_scale_inverse,
                stream.raw(),
            )
        };
        check_cuda(code, "quantize NVIDIA NVFP4 activations")
    }

    pub(crate) fn greedy_head(
        &self,
        input: &Q35Buf<u16>,
        rows: usize,
        scratch: &mut Nvfp4DecodeScratch,
        peaks: &mut Q35Buf<u32>,
        tokens: &mut Q35Buf<i32>,
        stream: &Q35Stream,
    ) -> Result<()> {
        ensure!(
            (17..=64).contains(&rows)
                && self.n == qwen35::VOCAB_SIZE
                && self.k == qwen35::HIDDEN_SIZE
                && peaks.len() >= rows * (qwen35::VOCAB_SIZE / GREEDY_HEAD_TILE)
                && tokens.len() >= rows
                && input.len() >= rows * self.k
                && scratch.activation.len() >= rows * self.k / 2
                && scratch.scales.len() >= rows * self.k / SCALE_GROUP,
            "invalid NVFP4 greedy head geometry"
        );
        let m = i32::try_from(rows)?;
        let n = i32::try_from(self.n)?;
        let k = i32::try_from(self.k)?;
        self.quantize_rows(input, m, k, scratch, stream)?;
        // SAFETY: Geometry and buffer sizes were checked above. Both launches
        // use the packed activation rows produced on this stream.
        let code = unsafe {
            qwen38_nvfp4_greedy_head(
                self.packed.as_ptr(),
                scratch.activation.as_ptr(),
                scratch.scales.as_ptr(),
                peaks.as_mut_ptr(),
                tokens.as_mut_ptr(),
                m,
                n,
                k,
                self.alpha,
                stream.raw(),
            )
        };
        check_cuda(code, "select greedy NVIDIA Qwen vocabulary tokens")
    }

    fn check_buffers(
        &self,
        input_len: usize,
        output_len: usize,
        rows: usize,
        scratch: &Nvfp4DecodeScratch,
    ) -> Result<()> {
        ensure!(
            (1..=QWEN38_PREFILL_CHUNK_ROWS).contains(&rows),
            "NVFP4 projection requires 1..={QWEN38_PREFILL_CHUNK_ROWS} rows"
        );
        ensure!(
            input_len >= rows * self.k
                && output_len >= rows * self.n
                && scratch.activation.len() >= rows * self.k / 2
                && scratch.scales.len() >= rows * self.k / SCALE_GROUP,
            "NVFP4 buffer too small for {rows} rows of {} by {}",
            self.n,
            self.k
        );
        Ok(())
    }

    fn project(
        &self,
        output: &mut Q35Buf<u16>,
        m: i32,
        k: i32,
        scratch: &Nvfp4DecodeScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        let n = i32::try_from(self.n)?;
        // SAFETY: The preceding launch produces the exact packed activation range on this stream.
        let code = unsafe {
            qwen38_nvfp4_gemm(
                self.packed.as_ptr(),
                scratch.activation.as_ptr(),
                scratch.scales.as_ptr(),
                output.as_mut_ptr(),
                m,
                n,
                k,
                self.alpha,
                stream.raw(),
            )
        };
        check_cuda(code, "project NVIDIA NVFP4 activations")
    }
}

/// Reusable packed activation storage sized for the widest active projection.
#[derive(Debug)]
pub struct Nvfp4DecodeScratch {
    activation: Q35Buf<u8>,
    scales: Q35Buf<u8>,
}

impl Nvfp4DecodeScratch {
    /// Allocate activation scratch for a fixed number of prompt or decode rows.
    ///
    /// # Errors
    /// Returns an error for unsupported geometry or GPU allocation failure.
    pub fn alloc(rows: usize, input_width: usize) -> Result<Self> {
        ensure!(
            (1..=QWEN38_PREFILL_CHUNK_ROWS).contains(&rows)
                && input_width > 0
                && input_width.is_multiple_of(K_TILE),
            "invalid NVFP4 scratch geometry [{rows}, {input_width}]"
        );
        let elements = rows
            .checked_mul(input_width)
            .context("scratch size overflow")?;
        Ok(Self {
            activation: Q35Buf::alloc(elements / 2)?,
            scales: Q35Buf::alloc(elements / SCALE_GROUP)?,
        })
    }
}

/// Resident NVIDIA Qwen feed-forward block with a merged gate and up projection.
#[derive(Debug)]
pub struct Nvfp4Mlp {
    gate_up: Nvfp4Linear,
    down: Nvfp4Linear,
}

impl Nvfp4Mlp {
    /// Upload the three projections from a validated text layer to the initialized GB10.
    ///
    /// # Errors
    /// Returns an error for an invalid layer or a device allocation, copy, or tiling failure.
    pub fn upload(checkpoint: &Qwen38Checkpoint, layer: usize, stream: &Q35Stream) -> Result<Self> {
        ensure!(
            layer < qwen35::NUM_TRUNK_LAYERS,
            "invalid Qwen layer {layer}"
        );
        let prefix = format!("model.language_model.layers.{layer}.mlp");
        let gate = checkpoint.projection(&format!("{prefix}.gate_proj"))?;
        let up = checkpoint.projection(&format!("{prefix}.up_proj"))?;
        let down = checkpoint.projection(&format!("{prefix}.down_proj"))?;
        Ok(Self {
            gate_up: Nvfp4Linear::upload_parts(&[&gate, &up], stream)?,
            down: Nvfp4Linear::upload(&down, stream)?,
        })
    }

    /// Apply the full feed-forward block to one through sixteen BF16 rows.
    ///
    /// # Errors
    /// Returns an error for incompatible row or buffer sizes or a failed CUDA launch.
    pub fn decode(
        &self,
        input: &Q35Buf<u16>,
        output: &mut Q35Buf<u16>,
        rows: usize,
        scratch: &mut Nvfp4MlpScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        ensure!(
            (1..=MAX_DECODE_ROWS).contains(&rows),
            "NVFP4 feed-forward decode requires 1..={MAX_DECODE_ROWS} rows"
        );
        self.prefill(input, output, rows, scratch, stream)
    }

    /// Apply the full feed-forward block to a chunk of BF16 prompt rows.
    ///
    /// # Errors
    /// Returns an error for an invalid chunk size, undersized scratch, or a CUDA launch failure.
    pub fn prefill(
        &self,
        input: &Q35Buf<u16>,
        output: &mut Q35Buf<u16>,
        rows: usize,
        scratch: &mut Nvfp4MlpScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        self.down.check_buffers(
            scratch.gate_up.len() / 2,
            output.len(),
            rows,
            &scratch.projection,
        )?;
        self.gate_up.prefill(
            input,
            &mut scratch.gate_up,
            rows,
            &mut scratch.projection,
            stream,
        )?;
        let m = i32::try_from(rows)?;
        let k = i32::try_from(self.down.k)?;
        // SAFETY: The checked buffers span the two BF16 inputs per output.
        // The merged gate/up projection precedes this quantizer on the same stream.
        let code = unsafe {
            qwen38_nvfp4_swiglu_quant(
                scratch.gate_up.as_ptr(),
                scratch.projection.activation.as_mut_ptr(),
                scratch.projection.scales.as_mut_ptr(),
                m,
                k,
                self.down.input_scale_inverse,
                stream.raw(),
            )
        };
        check_cuda(
            code,
            "activate and quantize NVIDIA NVFP4 feed-forward inputs",
        )?;
        self.down.project(output, m, k, &scratch.projection, stream)
    }

    pub(crate) fn verify(
        &self,
        input: &Q35Buf<u16>,
        output: &mut Q35Buf<u16>,
        rows: usize,
        scratch: &mut Nvfp4MlpScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        let Some(down) = scratch
            .fused_down
            .as_mut()
            .filter(|_| (17..=64).contains(&rows))
        else {
            return self.prefill(input, output, rows, scratch, stream);
        };
        let gate = &self.gate_up;
        let width = self.down.k;
        ensure!(
            gate.k == qwen35::HIDDEN_SIZE
                && width == qwen35::FFN_INTERMEDIATE_SIZE
                && gate.n == 2 * width
                && input.len() >= rows * gate.k
                && scratch.projection.activation.len() >= rows * gate.k / 2
                && scratch.projection.scales.len() >= rows * gate.k / SCALE_GROUP,
            "invalid fused gate projection buffers"
        );
        self.down
            .check_buffers(rows * width, output.len(), rows, down)?;
        let m = i32::try_from(rows)?;
        let w = i32::try_from(width)?;
        let k = i32::try_from(gate.k)?;
        gate.quantize_rows(input, m, k, &mut scratch.projection, stream)?;
        // SAFETY: The gate input and the down input have separate allocations,
        // and all checked row ranges fit the correctly aligned buffers.
        let code = unsafe {
            qwen38_nvfp4_gate_quant(
                gate.packed.as_ptr(),
                scratch.projection.activation.as_ptr(),
                scratch.projection.scales.as_ptr(),
                down.activation.as_mut_ptr(),
                down.scales.as_mut_ptr(),
                m,
                w,
                k,
                gate.alpha,
                self.down.input_scale_inverse,
                stream.raw(),
            )
        };
        check_cuda(
            code,
            "project, activate and quantize NVIDIA NVFP4 feed-forward inputs",
        )?;
        self.down.project(output, m, w, down, stream)
    }
}

/// Reusable merged BF16 projections and packed activation buffers for the feed-forward block.
#[derive(Debug)]
pub struct Nvfp4MlpScratch {
    gate_up: Q35Buf<u16>,
    projection: Nvfp4DecodeScratch,
    fused_down: Option<Nvfp4DecodeScratch>,
}

impl Nvfp4MlpScratch {
    /// Allocate scratch for up to the specified number of prompt or decode rows.
    ///
    /// # Errors
    /// Returns an error for an invalid row count or a device allocation failure.
    pub fn alloc(rows: usize) -> Result<Self> {
        let width = qwen35::FFN_INTERMEDIATE_SIZE;
        let projection = Nvfp4DecodeScratch::alloc(rows, width)?;
        Ok(Self {
            gate_up: Q35Buf::alloc(rows * 2 * width)?,
            projection,
            fused_down: (fused_gate_enabled() && (17..=64).contains(&rows))
                .then(|| Nvfp4DecodeScratch::alloc(rows, width))
                .transpose()?,
        })
    }
}
