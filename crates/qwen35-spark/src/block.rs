//! NVIDIA Qwen3.8 recurrent and full-attention decoder blocks on GB10.

use std::{
    ffi::c_void,
    ops::Range,
    ptr::{NonNull, null_mut},
};

use anyhow::{Context, Result, ensure};
use ds_config::qwen35::{HIDDEN_SIZE, SSM_INNER_SIZE, SSM_TIME_STEP_RANK, VOCAB_SIZE};

use crate::{
    QWEN38_PREFILL_CHUNK_ROWS, QWEN38_VERIFICATION_ROWS,
    attention::{
        ATTENTION_WIDTH, AttentionBatch, AttentionCache, AttentionChunk, AttentionPrefillScratch,
        AttentionRope, AttentionScratch, PagedAttention, QKV_WIDTH, VerificationPlan,
    },
    cuda::{Q35Buf, Q35Stream, check_cuda, ffi::Qwen35Stream},
    fp8::Fp8Linear,
    gdn::{
        BA_WIDTH, GdnFork, GdnLayer, GdnPrefillInput, GdnPrefillScratch, GdnScratch, GdnState,
        GdnStep, GdnVerification, GdnVerificationRows, QKVZ_WIDTH,
    },
    nvfp4::{Nvfp4Mlp, Nvfp4MlpScratch, Qwen38Checkpoint},
};

pub(crate) const MAX_ROWS: usize = 16;
// The pinned PyTorch handle uses 32 MiB on GB10. A smaller workspace changes
// the selected BA GEMM and can change the rounded gates.
pub(crate) const PREFILL_BLAS_WORKSPACE: usize = 32 * 1024 * 1024;

unsafe extern "C" {
    fn qwen38_embed(
        table: *const u16,
        tokens: *const u32,
        output: *mut u16,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_gemma_norm(
        input: *const u16,
        residual: *mut u16,
        weights: *const u16,
        output: *mut u16,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_gemma_norm_verify(
        input: *const u16,
        residual: *mut u16,
        weights: *const u16,
        output: *mut u16,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_gemma_norm_last(
        input: *const u16,
        residual: *mut u16,
        weights: *const u16,
        output: *mut u16,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_blas_create(out: *mut *mut c_void) -> i32;
    fn qwen38_blas_destroy(handle: *mut c_void);
    fn qwen38_blas_supports_validated_reductions() -> bool;
    fn qwen38_gdn_ba(
        handle: *mut c_void,
        weights: *const u16,
        input: *const u16,
        output: *mut u16,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_gdn_ba_verify(
        handle: *mut c_void,
        weights: *const u16,
        input: *const u16,
        output: *mut u16,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_gdn_ba_prefill(
        handle: *mut c_void,
        weights: *const u16,
        input: *const u16,
        output: *mut u16,
        rows: i32,
        workspace: *mut u8,
        workspace_bytes: usize,
        stream: Qwen35Stream,
    ) -> i32;
}

type NormKernel = unsafe extern "C" fn(
    *const u16, *mut u16, *const u16, *mut u16, i32, Qwen35Stream,
) -> i32;

#[derive(Clone, Copy)]
enum BlockRows {
    Standard(usize),
    Verification(usize),
}

impl BlockRows {
    const fn rows(self) -> usize {
        match self {
            Self::Standard(rows) | Self::Verification(rows) => rows,
        }
    }

    const fn norm(self) -> NormKernel {
        match self {
            Self::Standard(_) => qwen38_gemma_norm,
            Self::Verification(_) => qwen38_gemma_norm_verify,
        }
    }
}

#[derive(Debug)]
pub(crate) struct BlasHandle(NonNull<c_void>);

impl BlasHandle {
    pub(crate) fn new() -> Result<Self> {
        let mut raw = null_mut();
        // SAFETY: The caller initialized the fixed CUDA device. This out pointer is writable.
        let status = unsafe { qwen38_blas_create(&raw mut raw) };
        ensure!(
            status == 0,
            "initialize Qwen cuBLAS handle, status {status}"
        );
        Ok(Self(
            NonNull::new(raw).context("cuBLAS returned a null handle")?,
        ))
    }

    pub(crate) fn raw(&self) -> *mut c_void {
        self.0.as_ptr()
    }

    pub(crate) fn supports_validated_reductions() -> bool {
        // SAFETY: This queries the loaded libraries and does not require a handle.
        unsafe { qwen38_blas_supports_validated_reductions() }
    }
}

impl Drop for BlasHandle {
    fn drop(&mut self) {
        // SAFETY: This wrapper uniquely owns the handle.
        unsafe { qwen38_blas_destroy(self.0.as_ptr()) };
    }
}

/// BF16 hidden and residual outputs passed between decoder blocks.
#[derive(Debug)]
pub struct DecodeActivations {
    hidden: Q35Buf<u16>,
    residual: Q35Buf<u16>,
}

impl DecodeActivations {
    /// Allocate space for decode rows or one prompt chunk on the initialized GB10.
    ///
    /// # Errors
    /// Returns an error for incompatible dimensions or a failed CUDA allocation.
    pub fn alloc(rows: usize, stream: &Q35Stream) -> Result<Self> {
        ensure!(
            (1..=QWEN38_PREFILL_CHUNK_ROWS).contains(&rows),
            "invalid decoder row capacity {rows}"
        );
        Ok(Self {
            hidden: Q35Buf::alloc_zeroed(rows * HIDDEN_SIZE, stream)?,
            residual: Q35Buf::alloc_zeroed(rows * HIDDEN_SIZE, stream)?,
        })
    }

    /// Initialize the residual with new BF16 embeddings before layer zero.
    ///
    /// # Errors
    /// Returns an error if either buffer is too small or the copy fails.
    pub fn begin(
        &mut self,
        embeddings: &Q35Buf<u16>,
        rows: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        ensure!(
            rows > 0 && rows <= self.residual.len() / HIDDEN_SIZE,
            "invalid decoder rows {rows}"
        );
        self.residual
            .copy_from_device(embeddings, rows * HIDDEN_SIZE, stream)
    }

    pub(crate) fn begin_tokens(
        &mut self,
        embeddings: &Q35Buf<u16>,
        ids: &Q35Buf<u32>,
        rows: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        gather_tokens(embeddings, ids, &mut self.residual, rows, stream)
    }

    pub(crate) fn normalize_final(
        &mut self,
        weights: &Q35Buf<u16>,
        output: &mut Q35Buf<u16>,
        rows: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        self.normalize(weights, output, BlockRows::Standard(rows), stream)
    }

    pub(crate) fn normalize_verification(
        &mut self,
        weights: &Q35Buf<u16>,
        output: &mut Q35Buf<u16>,
        rows: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        self.normalize(weights, output, BlockRows::Verification(rows), stream)
    }

    fn normalize(
        &mut self,
        weights: &Q35Buf<u16>,
        output: &mut Q35Buf<u16>,
        shape: BlockRows,
        stream: &Q35Stream,
    ) -> Result<()> {
        let rows = shape.rows();
        let capacity = match shape {
            BlockRows::Standard(_) => MAX_ROWS,
            BlockRows::Verification(_) => QWEN38_VERIFICATION_ROWS,
        };
        ensure!(
            (1..=capacity).contains(&rows)
                && self.hidden.len() >= rows * HIDDEN_SIZE
                && output.len() >= rows * HIDDEN_SIZE
                && weights.len() == HIDDEN_SIZE,
            "invalid Qwen final normalization geometry"
        );
        // SAFETY: The activation, weights and normalized output all fit these rows.
        let code = unsafe {
            (shape.norm())(
                self.hidden.as_ptr(),
                self.residual.as_mut_ptr(),
                weights.as_ptr(),
                output.as_mut_ptr(),
                i32::try_from(rows)?,
                stream.raw(),
            )
        };
        check_cuda(code, "normalize NVIDIA Qwen output before logits")
    }

    pub(crate) fn normalize_last(
        &mut self,
        weights: &Q35Buf<u16>,
        output: &mut Q35Buf<u16>,
        rows: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        self.normalize_last_at(weights, output, 0..rows, stream)
    }

    pub(crate) fn normalize_last_at(
        &mut self,
        weights: &Q35Buf<u16>,
        output: &mut Q35Buf<u16>,
        rows: Range<usize>,
        stream: &Q35Stream,
    ) -> Result<()> {
        ensure!(
            (1..=QWEN38_PREFILL_CHUNK_ROWS).contains(&rows.len())
                && self.hidden.len() / HIDDEN_SIZE >= rows.end
                && self.residual.len() / HIDDEN_SIZE >= rows.end
                && output.len() >= HIDDEN_SIZE
                && weights.len() == HIDDEN_SIZE,
            "invalid Qwen prompt output normalization geometry"
        );
        let start = rows.start * HIDDEN_SIZE;
        // SAFETY: This span and the normalized output fit their allocations.
        let code = unsafe {
            qwen38_gemma_norm_last(
                self.hidden.as_ptr().wrapping_add(start),
                self.residual.as_mut_ptr().wrapping_add(start),
                weights.as_ptr(),
                output.as_mut_ptr(),
                i32::try_from(rows.len())?,
                stream.raw(),
            )
        };
        check_cuda(code, "normalize the last NVIDIA Qwen prompt token")
    }

    /// Latest feed-forward output, used as the next block's hidden input.
    #[must_use]
    pub fn hidden(&self) -> &Q35Buf<u16> {
        &self.hidden
    }

    /// Latest rounded BF16 residual.
    #[must_use]
    pub fn residual(&self) -> &Q35Buf<u16> {
        &self.residual
    }
}

pub(crate) fn gather_tokens(
    embeddings: &Q35Buf<u16>,
    ids: &Q35Buf<u32>,
    output: &mut Q35Buf<u16>,
    rows: usize,
    stream: &Q35Stream,
) -> Result<()> {
    ensure!(
        embeddings.len() == VOCAB_SIZE * HIDDEN_SIZE
            && (1..=QWEN38_PREFILL_CHUNK_ROWS).contains(&rows)
            && ids.len() >= rows
            && output.len() >= rows * HIDDEN_SIZE,
        "invalid Qwen token embedding geometry"
    );
    // SAFETY: The decoder uploads only validated IDs. The table and destination
    // span the complete vector loads for each selected row.
    let code = unsafe {
        qwen38_embed(
            embeddings.as_ptr(),
            ids.as_ptr(),
            output.as_mut_ptr(),
            i32::try_from(rows)?,
            stream.raw(),
        )
    };
    check_cuda(code, "gather NVIDIA Qwen token embeddings")
}

#[derive(Debug)]
struct DecoderProjections {
    first: bool,
    pre_norm: Q35Buf<u16>,
    post_norm: Q35Buf<u16>,
    input: Fp8Linear,
    output: Fp8Linear,
    mlp: Nvfp4Mlp,
}

impl DecoderProjections {
    fn upload(checkpoint: &Qwen38Checkpoint, layer: usize, stream: &Q35Stream) -> Result<Self> {
        let attention = checkpoint.attention_projections(layer)?;
        let prefix = format!("model.language_model.layers.{layer}");
        let mut pre_norm = Q35Buf::alloc(HIDDEN_SIZE)?;
        let mut post_norm = Q35Buf::alloc(HIDDEN_SIZE)?;
        pre_norm.copy_from_bytes(
            checkpoint.bf16_tensor(&format!("{prefix}.input_layernorm.weight"), &[HIDDEN_SIZE])?,
            stream,
        )?;
        post_norm.copy_from_bytes(
            checkpoint.bf16_tensor(
                &format!("{prefix}.post_attention_layernorm.weight"),
                &[HIDDEN_SIZE],
            )?,
            stream,
        )?;
        Ok(Self {
            first: layer == 0,
            pre_norm,
            post_norm,
            input: Fp8Linear::upload(&attention.input, stream)?,
            output: Fp8Linear::upload(&attention.output, stream)?,
            mlp: Nvfp4Mlp::upload(checkpoint, layer, stream)?,
        })
    }

    fn prepare(
        &self,
        activations: &mut DecodeActivations,
        scratch: &mut ProjectionScratch,
        shape: BlockRows,
        stream: &Q35Stream,
    ) -> Result<()> {
        let rows = shape.rows();
        ensure!(
            rows > 0 && rows <= scratch.rows && rows <= activations.residual.len() / HIDDEN_SIZE,
            "Qwen decoder block cannot advance {rows} rows"
        );
        let (input, residual) = if self.first {
            (activations.residual.as_ptr(), null_mut())
        } else {
            (
                activations.hidden.as_ptr(),
                activations.residual.as_mut_ptr(),
            )
        };
        // SAFETY: All rows fit the activation and scratch buffers. Layer zero
        // reads the embeddings and leaves the initial residual intact.
        let code = unsafe {
            (shape.norm())(
                input,
                residual,
                self.pre_norm.as_ptr(),
                scratch.normed.as_mut_ptr(),
                i32::try_from(rows)?,
                stream.raw(),
            )
        };
        check_cuda(code, "normalize NVIDIA Qwen block input")?;
        self.input.prefill(
            &scratch.normed,
            &mut scratch.qkv,
            rows,
            &mut scratch.fp8,
            stream,
        )
    }

    fn finish(
        &self,
        attention: &Q35Buf<u16>,
        activations: &mut DecodeActivations,
        scratch: &mut ProjectionScratch,
        shape: BlockRows,
        stream: &Q35Stream,
    ) -> Result<()> {
        let rows = shape.rows();
        self.output.prefill(
            attention,
            &mut scratch.projected,
            rows,
            &mut scratch.fp8,
            stream,
        )?;
        // SAFETY: Preparation checked the row bounds. The projection, residual,
        // and normalized feed-forward input are distinct allocations.
        let code = unsafe {
            (shape.norm())(
                scratch.projected.as_ptr(),
                activations.residual.as_mut_ptr(),
                self.post_norm.as_ptr(),
                scratch.normed.as_mut_ptr(),
                i32::try_from(rows)?,
                stream.raw(),
            )
        };
        check_cuda(code, "add NVIDIA Qwen attention residual and normalize")?;
        if matches!(shape, BlockRows::Verification(_)) {
            return self.mlp.verify(
                &scratch.normed,
                &mut activations.hidden,
                rows,
                &mut scratch.mlp,
                stream,
            );
        }
        self.mlp.prefill(
            &scratch.normed,
            &mut activations.hidden,
            rows,
            &mut scratch.mlp,
            stream,
        )
    }
}

#[derive(Debug)]
struct ProjectionScratch {
    normed: Q35Buf<u16>,
    qkv: Q35Buf<u16>,
    projected: Q35Buf<u16>,
    fp8: Q35Buf<u8>,
    mlp: Nvfp4MlpScratch,
    rows: usize,
}

impl ProjectionScratch {
    fn alloc(rows: usize, qkv_width: usize) -> Result<Self> {
        ensure!(
            (1..=QWEN38_PREFILL_CHUNK_ROWS).contains(&rows),
            "invalid decoder scratch capacity {rows}"
        );
        Ok(Self {
            normed: Q35Buf::alloc(rows * HIDDEN_SIZE)?,
            qkv: Q35Buf::alloc(rows * qkv_width)?,
            projected: Q35Buf::alloc(rows * HIDDEN_SIZE)?,
            fp8: Q35Buf::alloc(rows * SSM_INNER_SIZE.max(HIDDEN_SIZE))?,
            mlp: Nvfp4MlpScratch::alloc(rows)?,
            rows,
        })
    }
}

/// Packed activations and projections shared by independent cached prompt tails.
pub(crate) struct PromptProjectionGroup {
    pub(crate) activations: DecodeActivations,
    projections: ProjectionScratch,
    attended: Q35Buf<u16>,
}

impl PromptProjectionGroup {
    pub(crate) fn alloc(rows: usize, stream: &Q35Stream) -> Result<Self> {
        Ok(Self {
            activations: DecodeActivations::alloc(rows, stream)?,
            projections: ProjectionScratch::alloc(rows, QKVZ_WIDTH.max(QKV_WIDTH))?,
            attended: Q35Buf::alloc(rows * SSM_INNER_SIZE.max(ATTENTION_WIDTH))?,
        })
    }

    fn stage_attention(
        &self,
        rows: &Range<usize>,
        qkv_width: usize,
        scratch: &mut ProjectionScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        scratch.qkv.copy_range_from_device(
            0,
            &self.projections.qkv,
            rows.start * qkv_width,
            rows.len() * qkv_width,
            stream,
        )
    }

    fn collect_attention(
        &mut self,
        rows: Range<usize>,
        width: usize,
        source: &Q35Buf<u16>,
        stream: &Q35Stream,
    ) -> Result<()> {
        self.attended.copy_range_from_device(
            rows.start * width,
            source,
            0,
            rows.len() * width,
            stream,
        )
    }
}

/// FP8 attention projections, recurrent weights, and NVFP4 feed-forward weights for one block.
#[derive(Debug)]
pub struct GdnBlock {
    projections: DecoderProjections,
    ba: Q35Buf<u16>,
    recurrent: GdnLayer,
}

impl GdnBlock {
    /// Pack and upload one valid recurrent layer from the retained checkpoint.
    ///
    /// # Errors
    /// Returns an error for incompatible tensors or a failed CUDA operation.
    pub fn upload(checkpoint: &Qwen38Checkpoint, layer: usize, stream: &Q35Stream) -> Result<Self> {
        let recurrent = GdnLayer::upload(checkpoint, layer, stream)?;
        let prefix = format!("model.language_model.layers.{layer}.linear_attn");
        let shape = [SSM_TIME_STEP_RANK, HIDDEN_SIZE];
        let b = checkpoint.bf16_tensor(&format!("{prefix}.in_proj_b.weight"), &shape)?;
        let a = checkpoint.bf16_tensor(&format!("{prefix}.in_proj_a.weight"), &shape)?;
        let ba_host = [b, a].concat();
        let mut ba = Q35Buf::alloc(BA_WIDTH * HIDDEN_SIZE)?;
        ba.copy_from_bytes(&ba_host, stream)?;
        stream.sync()?;
        Ok(Self {
            projections: DecoderProjections::upload(checkpoint, layer, stream)?,
            ba,
            recurrent,
        })
    }

    /// Advance one token per active slot and update the hidden and residual buffers.
    /// Supply embeddings with `begin` at layer zero and the preceding block's
    /// outputs in deeper layers. Use the same stream for related state updates.
    ///
    /// # Errors
    /// Returns an error for invalid rows or a failed device operation.
    pub fn decode(
        &self,
        activations: &mut DecodeActivations,
        state: &mut GdnState,
        scratch: &mut GdnBlockScratch,
        rows: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        self.decode_step(activations, state, scratch, GdnStep { rows, slots: None }, stream)
    }

    pub(crate) fn decode_step(
        &self,
        activations: &mut DecodeActivations,
        state: &mut GdnState,
        scratch: &mut GdnBlockScratch,
        step: GdnStep<'_>,
        stream: &Q35Stream,
    ) -> Result<()> {
        let rows = step.rows;
        ensure!(
            rows <= state.capacity(),
            "Gated DeltaNet block cannot advance {rows} decode rows"
        );
        let shape = BlockRows::Standard(rows);
        self.projections
            .prepare(activations, &mut scratch.input.projections, shape, stream)?;
        self.project_ba(&mut scratch.input, None, shape, stream)?;
        self.recurrent.decode_step(
            &scratch.input.projections.qkv,
            &scratch.input.ba,
            step,
            state,
            &mut scratch.gdn,
            stream,
        )?;
        self.projections.finish(
            scratch.gdn.output(),
            activations,
            &mut scratch.input.projections,
            shape,
            stream,
        )
    }

    pub(crate) fn verify(
        &self,
        activations: &mut DecodeActivations,
        state: &GdnState,
        verified: &mut GdnVerification,
        scratch: &mut GdnBlockScratch,
        plan: &VerificationPlan<'_, '_>,
        stream: &Q35Stream,
    ) -> Result<()> {
        let layout = plan.layout;
        let shape = BlockRows::Verification(layout.rows);
        self.projections
            .prepare(activations, &mut scratch.input.projections, shape, stream)?;
        self.project_ba(&mut scratch.input, None, shape, stream)?;
        for (request, span) in layout.spans().iter().enumerate() {
            let input = GdnPrefillInput {
                qkvz: &scratch.input.projections.qkv,
                ba: &scratch.input.ba,
                rows: span.rows,
                slot: span.slot,
            };
            let source = GdnVerificationRows {
                offset: span.offset,
                fork: (layout.fork_rows != 0).then_some(GdnFork {
                    rows: layout.fork_rows,
                    request,
                    ancestors: plan.ancestors,
                }),
                lineage: plan.tree.map(|tree| tree.lineage),
            };
            self.recurrent
                .verify(&input, state, verified, &mut scratch.gdn, source, stream)?;
        }
        self.projections.finish(
            scratch.gdn.output(),
            activations,
            &mut scratch.input.projections,
            shape,
            stream,
        )
    }

    /// Advance the recurrent state for one request's prompt chunk.
    /// At layer zero, initialize the activations with the chunk's BF16 embeddings.
    /// Reuse the same slot and stream for later chunks or decode.
    ///
    /// # Errors
    /// Returns an error for invalid chunk geometry, insufficient workspace, or a device failure.
    pub fn prefill(
        &self,
        activations: &mut DecodeActivations,
        state: &mut GdnState,
        scratch: &mut GdnPrefillBlockScratch,
        chunk: PrefillChunk,
        stream: &Q35Stream,
    ) -> Result<()> {
        self.prefill_with_checkpoint(
            activations,
            state,
            scratch,
            (chunk, chunk.rows),
            None,
            stream,
        )
    }

    pub(crate) fn prefill_with_checkpoint(
        &self,
        activations: &mut DecodeActivations,
        state: &mut GdnState,
        scratch: &mut GdnPrefillBlockScratch,
        shape: (PrefillChunk, usize),
        checkpoint: Option<(&mut GdnState, usize)>,
        stream: &Q35Stream,
    ) -> Result<()> {
        let (PrefillChunk { rows, slot }, ba_rows) = shape;
        ensure!(
            slot < state.capacity(),
            "invalid recurrent prompt state slot {slot}"
        );
        let shape = BlockRows::Standard(rows);
        self.projections
            .prepare(activations, &mut scratch.input.projections, shape, stream)?;
        self.prefill_attention(
            state,
            scratch,
            (PrefillChunk { rows, slot }, ba_rows),
            checkpoint,
            stream,
        )?;
        self.projections.finish(
            scratch.gdn.output(),
            activations,
            &mut scratch.input.projections,
            shape,
            stream,
        )
    }

    fn prefill_attention(
        &self,
        state: &mut GdnState,
        scratch: &mut GdnPrefillBlockScratch,
        shape: (PrefillChunk, usize),
        checkpoint: Option<(&mut GdnState, usize)>,
        stream: &Q35Stream,
    ) -> Result<()> {
        let (PrefillChunk { rows, slot }, ba_rows) = shape;
        ensure!(
            (rows..=scratch.input.projections.rows).contains(&ba_rows),
            "invalid reference BA projection shape"
        );
        if ba_rows > rows {
            // Keep the cuBLAS reduction geometry of the full prompt chunk.
            scratch.input.projections.normed.zero_range(
                rows * HIDDEN_SIZE,
                (ba_rows - rows) * HIDDEN_SIZE,
                stream,
            )?;
        }
        self.project_ba(
            &mut scratch.input,
            Some(&mut scratch.blas_workspace),
            BlockRows::Standard(ba_rows),
            stream,
        )?;
        let input = GdnPrefillInput {
            qkvz: &scratch.input.projections.qkv,
            ba: &scratch.input.ba,
            rows,
            slot,
        };
        self.recurrent
            .prefill_with_checkpoint(&input, state, &mut scratch.gdn, checkpoint, stream)
    }

    pub(crate) fn prefill_group(
        &self,
        group: &mut PromptProjectionGroup,
        state: &mut GdnState,
        scratch: &mut GdnPrefillBlockScratch,
        chunks: &[AttentionChunk<'_>],
        rows: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        let shape = BlockRows::Standard(rows);
        self.projections.prepare(
            &mut group.activations,
            &mut group.projections,
            shape,
            stream,
        )?;
        let mut offset = 0;
        for chunk in chunks {
            let count = chunk.rows();
            let span = offset..offset + count;
            group.stage_attention(&span, QKVZ_WIDTH, &mut scratch.input.projections, stream)?;
            scratch.input.projections.normed.copy_range_from_device(
                0,
                &group.projections.normed,
                offset * HIDDEN_SIZE,
                count * HIDDEN_SIZE,
                stream,
            )?;
            let step = PrefillChunk {
                rows: count,
                slot: chunk.slot(),
            };
            self.prefill_attention(state, scratch, (step, chunk.reference_rows()), None, stream)?;
            group.collect_attention(span, SSM_INNER_SIZE, scratch.gdn.output(), stream)?;
            offset += count;
        }
        self.projections.finish(
            &group.attended,
            &mut group.activations,
            &mut group.projections,
            shape,
            stream,
        )
    }

    fn project_ba(
        &self,
        scratch: &mut GdnInputScratch,
        workspace: Option<&mut Q35Buf<u8>>,
        shape: BlockRows,
        stream: &Q35Stream,
    ) -> Result<()> {
        let handle = scratch.blas.0.as_ptr();
        let weights = self.ba.as_ptr();
        let input = scratch.projections.normed.as_ptr();
        let output = scratch.ba.as_mut_ptr();
        let rows = i32::try_from(shape.rows())?;
        let stream = stream.raw();
        let status = if let Some(workspace) = workspace {
            // SAFETY: Preparation validated the matrix geometry. The device
            // workspace is CUDA-aligned and belongs to this stream's scratch.
            unsafe {
                qwen38_gdn_ba_prefill(
                    handle,
                    weights,
                    input,
                    output,
                    rows,
                    workspace.as_mut_ptr(),
                    workspace.len(),
                    stream,
                )
            }
        } else {
            let kernel = match shape {
                BlockRows::Standard(_) => qwen38_gdn_ba,
                BlockRows::Verification(_) => qwen38_gdn_ba_verify,
            };
            // SAFETY: Preparation validated the geometry. The handle and buffers
            // belong to this stream's decode or verification scratch.
            unsafe { kernel(handle, weights, input, output, rows, stream) }
        };
        ensure!(
            status == 0,
            "NVIDIA Qwen BA projection failed, cuBLAS status {status}"
        );
        Ok(())
    }
}

#[derive(Debug)]
struct GdnInputScratch {
    projections: ProjectionScratch,
    blas: BlasHandle,
    ba: Q35Buf<u16>,
}

impl GdnInputScratch {
    fn alloc(rows: usize) -> Result<Self> {
        Ok(Self {
            projections: ProjectionScratch::alloc(rows, QKVZ_WIDTH)?,
            blas: BlasHandle::new()?,
            ba: Q35Buf::alloc(rows * BA_WIDTH)?,
        })
    }
}

/// Scratch for recurrent decoder blocks on one stream.
#[derive(Debug)]
pub struct GdnBlockScratch {
    input: GdnInputScratch,
    gdn: GdnScratch,
}

impl GdnBlockScratch {
    /// Allocate scratch and a cuBLAS handle on the initialized GB10, before graph capture.
    ///
    /// # Errors
    /// Returns an error for an unsupported capacity or a failed CUDA operation.
    pub fn alloc(rows: usize) -> Result<Self> {
        Ok(Self {
            gdn: GdnScratch::alloc(rows)?,
            input: GdnInputScratch::alloc(rows)?,
        })
    }

    pub(crate) fn alloc_verification(rows: usize) -> Result<Self> {
        Ok(Self { gdn: GdnScratch::alloc_verification(rows)?, input: GdnInputScratch::alloc(rows)? })
    }
}

/// Chronological prompt rows belonging to one state slot.
#[derive(Clone, Copy, Debug)]
pub struct PrefillChunk {
    /// Number of prompt rows to consume.
    pub rows: usize,
    /// Request slot to advance in this block.
    pub slot: usize,
}

/// Workspace for one prompt chunk, shared by the recurrent blocks on a stream.
#[derive(Debug)]
pub struct GdnPrefillBlockScratch {
    input: GdnInputScratch,
    gdn: GdnPrefillScratch,
    blas_workspace: Q35Buf<u8>,
}

impl GdnPrefillBlockScratch {
    /// Allocate the prompt workspace and cuBLAS handle on the initialized GB10.
    ///
    /// # Errors
    /// Returns an error for unsupported capacity or a failed CUDA operation.
    pub fn alloc(rows: usize) -> Result<Self> {
        Ok(Self {
            input: GdnInputScratch::alloc(rows)?,
            gdn: GdnPrefillScratch::alloc(rows)?,
            blas_workspace: Q35Buf::alloc(PREFILL_BLAS_WORKSPACE)?,
        })
    }
}

/// Full-attention decoder block with BF16 queries, E4M3 KV, and an NVFP4 feed-forward path.
#[derive(Debug)]
pub struct FullAttentionBlock {
    projections: DecoderProjections,
    attention: PagedAttention,
}

impl FullAttentionBlock {
    /// Pack and upload one full-attention layer.
    ///
    /// # Errors
    /// Returns an error for an incompatible layer or a failed CUDA operation.
    pub fn upload(checkpoint: &Qwen38Checkpoint, layer: usize, stream: &Q35Stream) -> Result<Self> {
        let attention = PagedAttention::upload(checkpoint, layer, stream)?;
        Ok(Self {
            attention,
            projections: DecoderProjections::upload(checkpoint, layer, stream)?,
        })
    }

    /// Append the current token to each row's cache and advance the decoder block.
    ///
    /// # Errors
    /// Returns an error for incompatible state or a failed device operation.
    pub fn decode(
        &self,
        activations: &mut DecodeActivations,
        batch: &AttentionBatch,
        rope: &AttentionRope,
        cache: &mut AttentionCache,
        scratch: &mut FullAttentionBlockScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        let rows = batch.rows();
        let shape = BlockRows::Standard(rows);
        batch.validate_buffers(&scratch.projections.qkv, rope, cache, &scratch.attention)?;
        self.projections
            .prepare(activations, &mut scratch.projections, shape, stream)?;
        self.attention.decode(
            &scratch.projections.qkv,
            batch,
            rope,
            cache,
            &mut scratch.attention,
            stream,
        )?;
        self.projections.finish(
            scratch.attention.output(),
            activations,
            &mut scratch.projections,
            shape,
            stream,
        )
    }

    pub(crate) fn verify(
        &self,
        activations: &mut DecodeActivations,
        plan: &VerificationPlan<'_, '_>,
        rope: &AttentionRope,
        cache: &mut AttentionCache,
        scratch: &mut FullAttentionBlockScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        let shape = BlockRows::Verification(plan.layout.rows);
        self.projections
            .prepare(activations, &mut scratch.projections, shape, stream)?;
        self.attention.verify(
            &scratch.projections.qkv,
            plan,
            rope,
            cache,
            &mut scratch.attention,
            stream,
        )?;
        self.projections.finish(
            scratch.attention.output(),
            activations,
            &mut scratch.projections,
            shape,
            stream,
        )
    }

    /// Advance a prompt chunk using the same paged cache as decode.
    ///
    /// # Errors
    /// Returns an error for incompatible buffers or a failed CUDA operation.
    pub fn prefill(
        &self,
        activations: &mut DecodeActivations,
        chunk: &AttentionChunk<'_>,
        rope: &AttentionRope,
        cache: &mut AttentionCache,
        scratch: &mut FullAttentionPrefillBlockScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        let shape = BlockRows::Standard(chunk.rows());
        chunk.validate_buffers(&scratch.projections.qkv, rope, cache, &scratch.attention)?;
        self.projections
            .prepare(activations, &mut scratch.projections, shape, stream)?;
        self.attention.prefill(
            &scratch.projections.qkv,
            chunk,
            rope,
            cache,
            &mut scratch.attention,
            stream,
        )?;
        self.projections.finish(
            scratch.attention.output(),
            activations,
            &mut scratch.projections,
            shape,
            stream,
        )
    }

    pub(crate) fn prefill_group(
        &self,
        group: &mut PromptProjectionGroup,
        chunks: &[AttentionChunk<'_>],
        rope: &AttentionRope,
        cache: &mut AttentionCache,
        scratch: &mut FullAttentionPrefillBlockScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        let shape = BlockRows::Standard(chunks.iter().map(AttentionChunk::rows).sum());
        self.projections.prepare(
            &mut group.activations,
            &mut group.projections,
            shape,
            stream,
        )?;
        let mut offset = 0;
        for chunk in chunks {
            let count = chunk.rows();
            let span = offset..offset + count;
            group.stage_attention(&span, QKV_WIDTH, &mut scratch.projections, stream)?;
            self.attention.prefill(
                &scratch.projections.qkv,
                chunk,
                rope,
                cache,
                &mut scratch.attention,
                stream,
            )?;
            group.collect_attention(span, ATTENTION_WIDTH, scratch.attention.output(), stream)?;
            offset += count;
        }
        self.projections.finish(
            &group.attended,
            &mut group.activations,
            &mut group.projections,
            shape,
            stream,
        )
    }
}

/// Scratch shared by full-attention layers during prompt processing.
#[derive(Debug)]
pub struct FullAttentionPrefillBlockScratch {
    projections: ProjectionScratch,
    attention: AttentionPrefillScratch,
}

impl FullAttentionPrefillBlockScratch {
    /// Allocate scratch for one prompt chunk on the initialized GB10.
    ///
    /// # Errors
    /// Returns an error for unsupported dimensions or a failed allocation.
    pub fn alloc(rows: usize) -> Result<Self> {
        Ok(Self {
            attention: AttentionPrefillScratch::alloc(rows)?,
            projections: ProjectionScratch::alloc(rows, QKV_WIDTH)?,
        })
    }
}

/// Scratch for full-attention blocks on one stream.
#[derive(Debug)]
pub struct FullAttentionBlockScratch {
    projections: ProjectionScratch,
    attention: AttentionScratch,
}

impl FullAttentionBlockScratch {
    /// Allocate scratch for the active decode row capacity before graph capture.
    ///
    /// # Errors
    /// Returns an error for unsupported dimensions or a failed allocation.
    pub fn alloc(rows: usize) -> Result<Self> {
        Ok(Self {
            attention: AttentionScratch::alloc(rows)?,
            projections: ProjectionScratch::alloc(rows, QKV_WIDTH)?,
        })
    }

    pub(crate) fn alloc_verification(rows: usize, mode: crate::attention::VerificationMode) -> Result<Self> {
        Ok(Self {
            attention: AttentionScratch::alloc_verification(rows, mode)?,
            projections: ProjectionScratch::alloc(rows, QKV_WIDTH)?,
        })
    }
}
