//! Packed `ModelOpt` W4A4 projections from NVIDIA's Qwen3.8 snapshot on GB10.

use std::fs;

use anyhow::{Context, Result, ensure};
use ds_config::qwen35;
use ds_weights::{DType, SafetensorsStore, TensorMeta};
use serde::Deserialize;

use crate::cuda::{Q35Buf, Q35Stream, check_cuda, ffi::Qwen35Stream};

const K_TILE: usize = 64;
const OUTPUT_TILE: usize = 16;
const SCALE_GROUP: usize = 16;
const MAX_DECODE_ROWS: usize = 16;

unsafe extern "C" {
    fn qwen38_nvfp4_pack(
        weight: *const u8,
        scales: *const u8,
        packed: *mut u8,
        n: i32,
        k: i32,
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
    hidden_size: usize,
    intermediate_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    max_position_embeddings: usize,
    layer_types: Vec<String>,
}

#[derive(Deserialize)]
struct QuantizationConfig {
    quant_algo: String,
    quant_method: String,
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
                && text.hidden_size == qwen35::HIDDEN_SIZE
                && text.intermediate_size == qwen35::FFN_INTERMEDIATE_SIZE
                && text.vocab_size == qwen35::VOCAB_SIZE
                && text.num_hidden_layers == qwen35::NUM_TRUNK_LAYERS
                && text.max_position_embeddings == qwen35::CONTEXT_LENGTH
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
            input_scale_inverse,
            alpha,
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
    input_scale_inverse: f32,
    alpha: f32,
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
        let mut raw = Q35Buf::alloc(weights.weight.len())?;
        let mut scales = Q35Buf::alloc(weights.scales.len())?;
        let packed_bytes = raw
            .len()
            .checked_add(scales.len())
            .context("NVFP4 packed size overflow")?;
        let mut packed = Q35Buf::alloc(packed_bytes)?;
        let n = i32::try_from(weights.n)?;
        let k = i32::try_from(weights.k)?;
        raw.copy_from_bytes_staged(weights.weight, stream)?;
        scales.copy_from_bytes_staged(weights.scales, stream)?;
        // SAFETY: Projection metadata guarantees CUDA tile alignment and buffer sizes.
        let code = unsafe {
            qwen38_nvfp4_pack(
                raw.as_ptr(),
                scales.as_ptr(),
                packed.as_mut_ptr(),
                n,
                k,
                stream.raw(),
            )
        };
        check_cuda(code, "pack NVIDIA NVFP4 weights")?;
        stream.sync()?;
        Ok(Self {
            packed,
            n: weights.n,
            k: weights.k,
            input_scale_inverse: weights.input_scale_inverse,
            alpha: weights.alpha,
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
        ensure!(
            input.len() >= rows * self.k
                && output.len() >= rows * self.n
                && scratch.activation.len() >= rows * self.k / 2
                && scratch.scales.len() >= rows * self.k / SCALE_GROUP,
            "NVFP4 decode buffer too small for {rows} rows of {} by {}",
            self.n,
            self.k
        );
        let m = i32::try_from(rows)?;
        let n = i32::try_from(self.n)?;
        let k = i32::try_from(self.k)?;
        // SAFETY: All checked buffers belong to the initialized device; the
        // projection dimensions are aligned to the CUDA fragment geometry.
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
        check_cuda(code, "quantize NVIDIA NVFP4 activations")?;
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
            (1..=MAX_DECODE_ROWS).contains(&rows)
                && input_width > 0
                && input_width.is_multiple_of(K_TILE),
            "invalid NVFP4 decode scratch geometry [{rows}, {input_width}]"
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
