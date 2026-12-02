//! Complete NVIDIA Qwen3.8 Gated `DeltaNet` decoder block on GB10.

use std::{
    ffi::c_void,
    ptr::{NonNull, null_mut},
};

use anyhow::{Context, Result, ensure};
use ds_config::qwen35::{HIDDEN_SIZE, SSM_INNER_SIZE, SSM_TIME_STEP_RANK};

use crate::{
    cuda::{Q35Buf, Q35Stream, check_cuda, ffi::Qwen35Stream},
    fp8::Fp8Linear,
    gdn::{BA_WIDTH, GdnLayer, GdnScratch, GdnState, QKVZ_WIDTH},
    nvfp4::{Nvfp4Mlp, Nvfp4MlpScratch, Qwen38Checkpoint},
};

const MAX_ROWS: usize = 16;

unsafe extern "C" {
    fn qwen38_gemma_norm(
        input: *const u16,
        residual: *mut u16,
        weights: *const u16,
        output: *mut u16,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_blas_create(out: *mut *mut c_void) -> i32;
    fn qwen38_blas_destroy(handle: *mut c_void);
    fn qwen38_gdn_ba(
        handle: *mut c_void,
        weights: *const u16,
        input: *const u16,
        output: *mut u16,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
}

#[derive(Debug)]
struct BlasHandle(NonNull<c_void>);

impl BlasHandle {
    fn new() -> Result<Self> {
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
    /// Allocate space for up to `rows` decode tokens on the initialized GB10.
    ///
    /// # Errors
    /// Returns an error for incompatible dimensions or a failed CUDA allocation.
    pub fn alloc(rows: usize, stream: &Q35Stream) -> Result<Self> {
        ensure!(
            (1..=MAX_ROWS).contains(&rows),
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
            (1..=MAX_ROWS).contains(&rows),
            "invalid decoder rows {rows}"
        );
        self.residual
            .copy_from_device(embeddings, rows * HIDDEN_SIZE, stream)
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

/// FP8 attention projections, recurrent weights, and NVFP4 feed-forward weights for one block.
#[derive(Debug)]
pub struct GdnBlock {
    first: bool,
    pre_norm: Q35Buf<u16>,
    post_norm: Q35Buf<u16>,
    input: Fp8Linear,
    ba: Q35Buf<u16>,
    recurrent: GdnLayer,
    output: Fp8Linear,
    mlp: Nvfp4Mlp,
}

impl GdnBlock {
    /// Pack and upload one valid recurrent layer from the retained checkpoint.
    ///
    /// # Errors
    /// Returns an error for incompatible tensors or a failed CUDA operation.
    pub fn upload(checkpoint: &Qwen38Checkpoint, layer: usize, stream: &Q35Stream) -> Result<Self> {
        let recurrent = GdnLayer::upload(checkpoint, layer, stream)?;
        let attention = checkpoint.attention_projections(layer)?;
        let prefix = format!("model.language_model.layers.{layer}");
        let projection_shape = [SSM_TIME_STEP_RANK, HIDDEN_SIZE];
        let b = checkpoint.bf16_tensor(
            &format!("{prefix}.linear_attn.in_proj_b.weight"),
            &projection_shape,
        )?;
        let a = checkpoint.bf16_tensor(
            &format!("{prefix}.linear_attn.in_proj_a.weight"),
            &projection_shape,
        )?;
        let ba_host = [b, a].concat();
        let mut ba = Q35Buf::alloc(BA_WIDTH * HIDDEN_SIZE)?;
        let mut pre_norm = Q35Buf::alloc(HIDDEN_SIZE)?;
        let mut post_norm = Q35Buf::alloc(HIDDEN_SIZE)?;
        ba.copy_from_bytes(&ba_host, stream)?;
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
        stream.sync()?;
        Ok(Self {
            first: layer == 0,
            pre_norm,
            post_norm,
            input: Fp8Linear::upload(&attention.input, stream)?,
            ba,
            recurrent,
            output: Fp8Linear::upload(&attention.output, stream)?,
            mlp: Nvfp4Mlp::upload(checkpoint, layer, stream)?,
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
        ensure!(
            rows > 0
                && rows <= state.capacity()
                && rows <= scratch.rows
                && rows <= activations.residual.len() / HIDDEN_SIZE,
            "Gated DeltaNet block cannot advance {rows} decode rows"
        );
        let m = i32::try_from(rows)?;
        let (input, residual) = if self.first {
            (activations.residual.as_ptr(), null_mut())
        } else {
            (
                activations.hidden.as_ptr(),
                activations.residual.as_mut_ptr(),
            )
        };
        // SAFETY: All rows fit the activation and scratch buffers. For layer
        // zero the kernel reads only the embeddings, with no residual write.
        let code = unsafe {
            qwen38_gemma_norm(
                input,
                residual,
                self.pre_norm.as_ptr(),
                scratch.normed.as_mut_ptr(),
                m,
                stream.raw(),
            )
        };
        check_cuda(code, "normalize NVIDIA Qwen block input")?;
        self.input.decode(
            &scratch.normed,
            &mut scratch.qkvz,
            rows,
            &mut scratch.fp8,
            stream,
        )?;
        // SAFETY: The cuBLAS handle belongs to the exclusively borrowed
        // workspace and all input/output dimensions are fixed by the loader.
        let status = unsafe {
            qwen38_gdn_ba(
                scratch.blas.0.as_ptr(),
                self.ba.as_ptr(),
                scratch.normed.as_ptr(),
                scratch.ba.as_mut_ptr(),
                m,
                stream.raw(),
            )
        };
        ensure!(
            status == 0,
            "NVIDIA Qwen BA projection failed, cuBLAS status {status}"
        );
        self.recurrent.decode(
            &scratch.qkvz,
            &scratch.ba,
            rows,
            state,
            &mut scratch.gdn,
            stream,
        )?;
        self.output.decode(
            scratch.gdn.output(),
            &mut scratch.projected,
            rows,
            &mut scratch.fp8,
            stream,
        )?;
        // SAFETY: The input, residual and output are disjoint allocations
        // with enough BF16 elements for m rows at the fixed hidden width.
        let code = unsafe {
            qwen38_gemma_norm(
                scratch.projected.as_ptr(),
                activations.residual.as_mut_ptr(),
                self.post_norm.as_ptr(),
                scratch.normed.as_mut_ptr(),
                m,
                stream.raw(),
            )
        };
        check_cuda(code, "add NVIDIA Qwen attention residual and normalize")?;
        self.mlp.decode(
            &scratch.normed,
            &mut activations.hidden,
            rows,
            &mut scratch.mlp,
            stream,
        )
    }
}

/// Reusable projection scratch for decoder blocks on one stream.
#[derive(Debug)]
pub struct GdnBlockScratch {
    blas: BlasHandle,
    normed: Q35Buf<u16>,
    qkvz: Q35Buf<u16>,
    ba: Q35Buf<u16>,
    gdn: GdnScratch,
    projected: Q35Buf<u16>,
    fp8: Q35Buf<u8>,
    mlp: Nvfp4MlpScratch,
    rows: usize,
}

impl GdnBlockScratch {
    /// Allocate scratch and a cuBLAS handle on the initialized GB10, before graph capture.
    ///
    /// # Errors
    /// Returns an error for an unsupported capacity or a failed CUDA operation.
    pub fn alloc(rows: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_ROWS).contains(&rows),
            "invalid decoder scratch capacity {rows}"
        );
        Ok(Self {
            blas: BlasHandle::new()?,
            normed: Q35Buf::alloc(rows * HIDDEN_SIZE)?,
            qkvz: Q35Buf::alloc(rows * QKVZ_WIDTH)?,
            ba: Q35Buf::alloc(rows * BA_WIDTH)?,
            gdn: GdnScratch::alloc(rows)?,
            projected: Q35Buf::alloc(rows * HIDDEN_SIZE)?,
            fp8: Q35Buf::alloc(rows * SSM_INNER_SIZE.max(HIDDEN_SIZE))?,
            mlp: Nvfp4MlpScratch::alloc(rows)?,
            rows,
        })
    }
}
