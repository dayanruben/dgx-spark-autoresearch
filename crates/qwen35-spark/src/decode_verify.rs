//! Verify a chronological suffix while reusing each layer's weight reads.

use crate::dflash2::DFlash2Features;
use anyhow::{Context, Result, ensure};

use super::{
    AttentionChunk, DecodeActivations, FullAttentionBlockScratch, GdnBlockScratch, GdnState,
    HIDDEN_SIZE, Layer, MAX_ROWS, Nvfp4DecodeScratch, PrefillChunk, Q35Buf, Q35Stream,
    Qwen38Decode, RECURRENT_LAYERS, RUNTIME_HEADROOM_BYTES, SCRATCH_BUDGET_BYTES, VOCAB_SIZE,
    read_proc_meminfo_bytes,
};

/// CUDA buffers for one speculative branch. Each row of recurrent snapshots
/// represents the state after accepting the suffix through that row.
#[derive(Debug)]
pub struct Qwen38VerificationScratch {
    tokens: Q35Buf<u32>,
    lengths: Q35Buf<i32>,
    activations: DecodeActivations,
    recurrent: GdnBlockScratch,
    attention: FullAttentionBlockScratch,
    snapshots: Vec<GdnState>,
    normalized: Q35Buf<u16>,
    head: Nvfp4DecodeScratch,
    logits: Q35Buf<u16>,
}

/// An evaluated suffix. Recurrent state stays live at the original position
/// until [`Self::commit`] selects how many verified input tokens to retain.
#[derive(Debug)]
pub struct Qwen38VerifiedSuffix<'a> {
    model: &'a mut Qwen38Decode,
    scratch: &'a Qwen38VerificationScratch,
    slot: usize,
    rows: usize,
}

#[cfg(test)]
#[path = "decode_verify_test.rs"]
mod tests;

#[path = "decode_speculation.rs"]
mod speculation;
pub(crate) use speculation::{DraftPrefix, Qwen38Speculation};

impl Qwen38VerifiedSuffix<'_> {
    /// Next-token BF16 logits for each evaluated token, in chronological order.
    /// The first `rows * VOCAB_SIZE` elements hold the result.
    #[must_use]
    pub fn logits(&self) -> &Q35Buf<u16> {
        &self.scratch.logits
    }

    /// Number of rows of logits in this branch.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Stream for reading the verified logits before selecting a prefix.
    #[must_use]
    pub fn stream(&self) -> &Q35Stream {
        self.model.stream()
    }

    /// Retain the first `accepted` evaluated inputs in the request's state.
    /// A zero acceptance leaves the original recurrent state in place.
    /// Advance the caller's logical KV length by exactly `accepted`. Future
    /// appends overwrite any rejected tail positions before making them visible.
    /// # Errors
    /// Returns an error for an invalid count or a failed device copy.
    pub fn commit(self, accepted: usize) -> Result<()> {
        ensure!(
            accepted <= self.rows,
            "cannot commit {accepted} of {} verified tokens",
            self.rows
        );
        if let Some(row) = accepted.checked_sub(1) {
            self.model
                .commit_verified_state(self.slot, row, &self.scratch.snapshots)?;
        }
        Ok(())
    }
}

impl Qwen38Decode {
    /// Reserve reusable scratch for up to sixteen chronological verification tokens.
    /// # Errors
    /// Returns an error for invalid capacity, insufficient unified memory, or a failed allocation.
    pub fn verification_scratch(&self, capacity: usize) -> Result<Qwen38VerificationScratch> {
        ensure!(
            (1..=MAX_ROWS).contains(&capacity),
            "invalid Qwen verification capacity {capacity}"
        );
        let required = RECURRENT_LAYERS * GdnState::bytes(capacity)
            + RUNTIME_HEADROOM_BYTES
            + SCRATCH_BUDGET_BYTES;
        let (available, _) =
            read_proc_meminfo_bytes().context("read GB10 unified memory from /proc/meminfo")?;
        ensure!(
            available >= u64::try_from(required)?,
            "insufficient memory for Qwen verification"
        );
        let stream = self.stream();
        Ok(Qwen38VerificationScratch {
            tokens: Q35Buf::alloc(capacity)?,
            lengths: Q35Buf::alloc(capacity)?,
            activations: DecodeActivations::alloc(capacity, stream)?,
            recurrent: GdnBlockScratch::alloc(capacity)?,
            attention: FullAttentionBlockScratch::alloc_verification(capacity)?,
            snapshots: (0..RECURRENT_LAYERS)
                .map(|_| GdnState::alloc(capacity, RECURRENT_LAYERS, stream))
                .collect::<Result<_>>()?,
            normalized: Q35Buf::alloc(capacity * HIDDEN_SIZE)?,
            head: Nvfp4DecodeScratch::alloc(capacity, HIDDEN_SIZE)?,
            logits: Q35Buf::alloc(capacity * VOCAB_SIZE)?,
        })
    }

    /// Score input tokens following an existing prefix in one causal pass.
    /// This uses the single-stream decode arithmetic, with packed weight
    /// projections across the independent rows of each layer. Only the suffix
    /// positions may be overwritten. Dropping the result discards all of them.
    /// # Errors
    /// Returns an error for invalid tokens, insufficient scratch or cache capacity,
    /// or a failed CUDA operation.
    pub fn verify_suffix<'a>(
        &'a mut self,
        chunk: &AttentionChunk<'_>,
        scratch: &'a mut Qwen38VerificationScratch,
        tokens: &[u32],
    ) -> Result<Qwen38VerifiedSuffix<'a>> {
        self.stage_verification(chunk, scratch, tokens)?;
        self.forward_verification(chunk, scratch, None)?;
        Ok(Qwen38VerifiedSuffix {
            model: self,
            scratch,
            slot: chunk.slot(),
            rows: chunk.rows(),
        })
    }

    /// Score the suffix and collect auxiliary features for its draft context update.
    /// # Errors
    /// Returns an error for incompatible inputs or failed target operations.
    pub fn verify_suffix_with_draft_features<'a>(
        &'a mut self,
        chunk: &AttentionChunk<'_>,
        scratch: &'a mut Qwen38VerificationScratch,
        features: &mut DFlash2Features,
        tokens: &[u32],
    ) -> Result<Qwen38VerifiedSuffix<'a>> {
        self.stage_verification(chunk, scratch, tokens)?;
        self.forward_verification(chunk, scratch, Some(features))?;
        Ok(Qwen38VerifiedSuffix {
            model: self,
            scratch,
            slot: chunk.slot(),
            rows: chunk.rows(),
        })
    }

    fn stage_verification(
        &self,
        chunk: &AttentionChunk<'_>,
        scratch: &mut Qwen38VerificationScratch,
        tokens: &[u32],
    ) -> Result<()> {
        chunk.validate_arena(self.rows, self.pages, self.positions)?;
        let vocab = u32::try_from(VOCAB_SIZE)?;
        ensure!(
            tokens.len() == chunk.rows()
                && tokens.len() <= scratch.tokens.len()
                && tokens.iter().all(|&id| id < vocab),
            "invalid Qwen verification suffix"
        );
        chunk.stage_verification(&mut scratch.lengths, self.stream())?;
        scratch.tokens.copy_from_host(tokens, self.stream())
    }

    fn forward_verification(
        &mut self,
        chunk: &AttentionChunk<'_>,
        scratch: &mut Qwen38VerificationScratch,
        mut features: Option<&mut DFlash2Features>,
    ) -> Result<()> {
        let stream = &self.stream;
        let rows = chunk.rows();
        if let Some(features) = &features {
            features.require_rows(rows)?;
        }
        let gdn = PrefillChunk {
            rows,
            slot: chunk.slot(),
        };
        let plan = chunk.verification(&scratch.lengths);
        scratch
            .activations
            .begin_tokens(&self.embeddings, &scratch.tokens, rows, stream)?;
        let mut snapshots = scratch.snapshots.iter_mut();
        for (index, layer) in self.layers.iter_mut().enumerate() {
            match layer {
                Layer::Recurrent(block, state) => block.verify(
                    &mut scratch.activations,
                    state,
                    snapshots
                        .next()
                        .context("missing GDN verification snapshots")?,
                    &mut scratch.recurrent,
                    gdn,
                    stream,
                )?,
                Layer::Attention(block, cache) => block.verify(
                    &mut scratch.activations,
                    &plan,
                    &self.rope,
                    cache,
                    &mut scratch.attention,
                    stream,
                )?,
            }
            if let Some(features) = features.as_deref_mut() {
                features.capture(index, &scratch.activations, rows, stream)?;
            }
        }
        scratch.activations.normalize_verification(
            &self.final_norm,
            &mut scratch.normalized,
            rows,
            stream,
        )?;
        self.head.decode(
            &scratch.normalized,
            &mut scratch.logits,
            rows,
            &mut scratch.head,
            stream,
        )
    }

    fn commit_verified_state(
        &mut self,
        slot: usize,
        row: usize,
        snapshots: &[GdnState],
    ) -> Result<()> {
        let states = self.layers.iter_mut().filter_map(|layer| match layer {
            Layer::Recurrent(_, state) => Some(state),
            Layer::Attention(..) => None,
        });
        for (state, snapshot) in states.zip(snapshots) {
            state.copy_slot_from(slot, snapshot, row, &self.stream)?;
        }
        Ok(())
    }
}
