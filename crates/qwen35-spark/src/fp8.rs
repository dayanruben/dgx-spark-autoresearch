//! Static-scaled E4M3 attention projections for NVIDIA Qwen3.8.

use anyhow::{Context, Result, ensure};
use ds_config::qwen35;
use ds_weights::DType;

use crate::{
    QWEN38_PREFILL_CHUNK_ROWS,
    cuda::{Q35Buf, Q35Stream, check_cuda, ffi::Qwen35Stream},
    nvfp4::Qwen38Checkpoint,
};

const K_TILE: usize = 32;
const OUTPUT_TILE: usize = 16;
const MAX_DECODE_ROWS: usize = 16;

unsafe extern "C" {
    fn qwen38_fp8_pack(
        weight: *const u8,
        packed: *mut u8,
        n: i32,
        k: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_fp8_pack_normalized(
        weight: *const u8,
        packed: *mut u8,
        n: i32,
        k: i32,
        weight_scale: f32,
        inverse_target_scale: f32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_fp8_quantize(
        input: *const u16,
        activation: *mut u8,
        m: i32,
        k: i32,
        input_scale_inverse: f32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_fp8_gemm(
        weight: *const u8,
        activation: *const u8,
        output: *mut u16,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        stream: Qwen35Stream,
    ) -> i32;
}

#[derive(Debug)]
struct Fp8Part<'a> {
    bytes: &'a [u8],
    rows: usize,
    weight_scale: f32,
}

/// Borrowed E4M3 weights and scales for a single or merged attention projection.
#[derive(Debug)]
pub struct Fp8Projection<'a> {
    parts: Vec<Fp8Part<'a>>,
    n: usize,
    k: usize,
    input_scale_inverse: f32,
    weight_scale: f32,
    alpha: f32,
}

impl<'a> Fp8Projection<'a> {
    fn load(
        checkpoint: &'a Qwen38Checkpoint,
        prefix: &str,
        parts: &[(&str, usize)],
        k: usize,
    ) -> Result<Self> {
        let mut weights = Vec::with_capacity(parts.len());
        let mut input_scale = 0.0_f32;
        let mut weight_scale = 0.0_f32;
        let mut n = 0_usize;
        ensure!(
            k.is_multiple_of(K_TILE),
            "{prefix} has unaligned FP8 inputs"
        );
        for &(part, rows) in parts {
            let name = format!("{prefix}.{part}");
            let weight_name = format!("{name}.weight");
            let tensor = checkpoint.tensor_meta(&weight_name, DType::F8E4M3)?;
            ensure!(
                tensor.shape == [rows, k] && rows.is_multiple_of(OUTPUT_TILE),
                "{weight_name} has shape {:?}, expected [{rows}, {k}]",
                tensor.shape
            );
            input_scale = input_scale.max(checkpoint.scalar(&format!("{name}.input_scale"))?);
            let part_scale = checkpoint.scalar(&format!("{name}.weight_scale"))?;
            weight_scale = weight_scale.max(part_scale);
            weights.push(Fp8Part {
                bytes: checkpoint.tensor_bytes(&weight_name)?,
                rows,
                weight_scale: part_scale,
            });
            n += rows;
        }
        let input_scale_inverse = input_scale.recip();
        let alpha = input_scale * weight_scale;
        ensure!(
            input_scale_inverse.is_finite()
                && weight_scale.recip().is_finite()
                && alpha.is_finite()
                && alpha > 0.0,
            "{prefix} has invalid combined FP8 scales"
        );
        Ok(Self {
            parts: weights,
            n,
            k,
            input_scale_inverse,
            weight_scale,
            alpha,
        })
    }

    /// Output width and input width, in elements.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        (self.n, self.k)
    }
}

/// Attention inputs and output for one validated transformer layer.
#[derive(Debug)]
pub struct Fp8AttentionProjections<'a> {
    /// Merged QKVZ for Gated `DeltaNet`, or QKV including the query gate for full attention.
    pub input: Fp8Projection<'a>,
    /// Attention output projection from the inner width into the residual stream.
    pub output: Fp8Projection<'a>,
}

impl Qwen38Checkpoint {
    /// Borrow the layer's FP8 weights in the reference projection order.
    ///
    /// # Errors
    /// Returns an error for an out-of-range layer or incompatible weights or scales.
    pub fn attention_projections(&self, layer: usize) -> Result<Fp8AttentionProjections<'_>> {
        const Q: usize = qwen35::NUM_ATTENTION_HEADS * qwen35::HEAD_DIM;
        const KV: usize = qwen35::NUM_KEY_VALUE_HEADS * qwen35::HEAD_DIM;
        const GDN_K: usize = qwen35::SSM_GROUP_COUNT * qwen35::SSM_STATE_SIZE;
        const GDN_V: usize = qwen35::SSM_INNER_SIZE;
        ensure!(
            layer < qwen35::NUM_TRUNK_LAYERS,
            "invalid Qwen layer {layer}"
        );
        let (attention, inputs, output_proj, inner): (_, &[_], _, _) =
            if (layer + 1).is_multiple_of(qwen35::FULL_ATTENTION_INTERVAL) {
                (
                    "self_attn",
                    &[("q_proj", 2 * Q), ("k_proj", KV), ("v_proj", KV)],
                    "o_proj",
                    Q,
                )
            } else {
                (
                    "linear_attn",
                    &[("in_proj_qkv", 2 * GDN_K + GDN_V), ("in_proj_z", GDN_V)],
                    "out_proj",
                    GDN_V,
                )
            };
        let prefix = format!("model.language_model.layers.{layer}.{attention}");
        Ok(Fp8AttentionProjections {
            input: Fp8Projection::load(self, &prefix, inputs, qwen35::HIDDEN_SIZE)?,
            output: Fp8Projection::load(
                self,
                &prefix,
                &[(output_proj, qwen35::HIDDEN_SIZE)],
                inner,
            )?,
        })
    }
}

/// Device-resident attention matrix packed in Tensor Core tiles.
#[derive(Debug)]
pub struct Fp8Linear {
    packed: Q35Buf<u8>,
    n: usize,
    k: usize,
    input_scale_inverse: f32,
    alpha: f32,
}

impl Fp8Linear {
    /// Upload and pack the matrix on the initialized GB10.
    ///
    /// # Errors
    /// Returns an error for a CUDA allocation, copy, or tiling failure.
    pub fn upload(projection: &Fp8Projection<'_>, stream: &Q35Stream) -> Result<Self> {
        let k = i32::try_from(projection.k)?;
        let packed_bytes = projection
            .n
            .checked_mul(projection.k)
            .context("FP8 packed size overflow")?;
        let mut packed = Q35Buf::<u8>::alloc(packed_bytes)?;
        let largest_part = projection
            .parts
            .iter()
            .map(|part| part.bytes.len())
            .max()
            .context("empty FP8 projection")?;
        let mut raw = Q35Buf::alloc(largest_part)?;
        let inverse_target_scale = projection.weight_scale.recip();
        // The pinned ModelOpt loader normalizes every partition when the
        // group has distinct weight scales, including the maximum-scale part.
        let normalize = projection
            .parts
            .iter()
            .any(|part| part.weight_scale.to_bits() != projection.weight_scale.to_bits());
        let mut offset = 0;
        for part in &projection.parts {
            let n = i32::try_from(part.rows)?;
            raw.copy_from_bytes_staged(part.bytes, stream)?;
            let destination = packed.as_mut_ptr().wrapping_add(offset);
            let code = if normalize {
                // SAFETY: The checked partition spans this tile-aligned region of
                // the packed allocation and the source copy precedes this launch.
                unsafe {
                    qwen38_fp8_pack_normalized(
                        raw.as_ptr(),
                        destination,
                        n,
                        k,
                        part.weight_scale,
                        inverse_target_scale,
                        stream.raw(),
                    )
                }
            } else {
                // SAFETY: The checked partition and preceding copy cover both ranges.
                unsafe { qwen38_fp8_pack(raw.as_ptr(), destination, n, k, stream.raw()) }
            };
            check_cuda(code, "pack NVIDIA FP8 attention weights")?;
            offset += part.bytes.len();
        }
        stream.sync()?;
        Ok(Self {
            packed,
            n: projection.n,
            k: projection.k,
            input_scale_inverse: projection.input_scale_inverse,
            alpha: projection.alpha,
        })
    }

    /// Project one to sixteen BF16 rows using reusable E4M3 activation scratch.
    ///
    /// # Errors
    /// Returns an error when a buffer is too small or a CUDA launch fails.
    pub fn decode(
        &self,
        input: &Q35Buf<u16>,
        output: &mut Q35Buf<u16>,
        rows: usize,
        activation: &mut Q35Buf<u8>,
        stream: &Q35Stream,
    ) -> Result<()> {
        ensure!(
            (1..=MAX_DECODE_ROWS).contains(&rows),
            "FP8 decode requires 1..={MAX_DECODE_ROWS} rows"
        );
        self.prefill(input, output, rows, activation, stream)
    }

    /// Project a chunk of BF16 prompt rows using the same E4M3 activation scratch.
    ///
    /// # Errors
    /// Returns an error for an invalid chunk size, undersized buffers, or a CUDA launch failure.
    pub fn prefill(
        &self,
        input: &Q35Buf<u16>,
        output: &mut Q35Buf<u16>,
        rows: usize,
        activation: &mut Q35Buf<u8>,
        stream: &Q35Stream,
    ) -> Result<()> {
        ensure!(
            (1..=QWEN38_PREFILL_CHUNK_ROWS).contains(&rows),
            "FP8 projection requires 1..={QWEN38_PREFILL_CHUNK_ROWS} rows"
        );
        ensure!(
            input.len() >= rows * self.k
                && output.len() >= rows * self.n
                && activation.len() >= rows * self.k,
            "FP8 buffer too small for {rows} rows of {} by {}",
            self.n,
            self.k
        );
        let m = i32::try_from(rows)?;
        let n = i32::try_from(self.n)?;
        let k = i32::try_from(self.k)?;
        // SAFETY: Input and activation buffers span these tile-aligned rows.
        let code = unsafe {
            qwen38_fp8_quantize(
                input.as_ptr(),
                activation.as_mut_ptr(),
                m,
                k,
                self.input_scale_inverse,
                stream.raw(),
            )
        };
        check_cuda(code, "quantize NVIDIA FP8 attention inputs")?;
        // SAFETY: The packed matrix and outputs have been size-checked and the
        // activation bytes are produced by the preceding operation on this stream.
        let code = unsafe {
            qwen38_fp8_gemm(
                self.packed.as_ptr(),
                activation.as_ptr(),
                output.as_mut_ptr(),
                m,
                n,
                k,
                self.alpha,
                stream.raw(),
            )
        };
        check_cuda(code, "project NVIDIA FP8 attention activations")
    }
}
