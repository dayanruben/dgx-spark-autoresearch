//! Verify a chronological suffix while reusing each layer's weight reads.

use std::ops::Range;

use crate::{
    QWEN38_MAX_SLOTS, QWEN38_VERIFICATION_ROWS,
    attention::{PAGE_TOKENS, TREE_NODES, TreeMetadata, VerificationMode, VerificationLayout},
    dflash2::DFlash2Features,
    gdn::{GdnCommitPath, GdnVerification},
};
use anyhow::{Context, Result, ensure};

use super::{
    AttentionChunk, DecodeActivations, FullAttentionBlockScratch, GdnBlockScratch,
    HIDDEN_SIZE, Layer, Nvfp4DecodeScratch, Q35Buf, Q35Stream, Qwen38Decode, RECURRENT_LAYERS,
    RUNTIME_HEADROOM_BYTES, SCRATCH_BUDGET_BYTES, VOCAB_SIZE, read_proc_meminfo_bytes,
};

/// CUDA buffers for packed speculative branches and their verified FP32 updates.
#[derive(Debug)]
pub struct Qwen38VerificationScratch {
    tokens: Q35Buf<u32>,
    lengths: Q35Buf<i32>,
    ancestors: Q35Buf<i32>,
    shadow: Q35Buf<i32>,
    activations: DecodeActivations,
    recurrent: GdnBlockScratch,
    attention: FullAttentionBlockScratch,
    updates: Vec<GdnVerification>,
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

/// Evaluated suffixes in request order with independent recurrent updates.
#[derive(Debug)]
pub struct Qwen38VerifiedBatch<'a, 'batch> {
    model: &'a mut Qwen38Decode,
    scratch: &'a Qwen38VerificationScratch,
    layout: VerificationLayout<'batch>,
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
    /// Returns an error for an invalid count or a failed device launch.
    pub fn commit(self, accepted: usize) -> Result<()> {
        ensure!(
            accepted <= self.rows,
            "cannot commit {accepted} of {} verified tokens",
            self.rows
        );
        if accepted != 0 {
            self.model.commit_verified_state(
                self.slot,
                0..accepted,
                0..0,
                &self.scratch.updates,
            )?;
        }
        Ok(())
    }
}

impl Qwen38VerifiedBatch<'_, '_> {
    /// Next-token BF16 logits in packed suffix order.
    #[must_use]
    pub fn logits(&self) -> &Q35Buf<u16> {
        &self.scratch.logits
    }

    /// Number of active rows of logits.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.layout.rows
    }

    /// Stream for reading the verified logits before selecting accepted prefixes.
    #[must_use]
    pub fn stream(&self) -> &Q35Stream {
        self.model.stream()
    }

    /// Retain one evaluated prefix per suffix in input order. Advance each
    /// logical cache length by the corresponding count.
    /// # Errors
    /// Returns an error for invalid counts or a failed device launch.
    pub fn commit(self, accepted: &[usize]) -> Result<()> {
        self.model
            .commit_verifications(&self.layout, accepted, &self.scratch.updates)
    }
}

impl Qwen38Decode {
    /// Reserve reusable scratch for up to 36 packed verification tokens.
    /// # Errors
    /// Returns an error for invalid capacity, insufficient unified memory, or a failed allocation.
    pub fn verification_scratch(&self, capacity: usize) -> Result<Qwen38VerificationScratch> {
        ensure!(
            (1..=QWEN38_VERIFICATION_ROWS).contains(&capacity),
            "invalid Qwen verification capacity {capacity}"
        );
        let required = RECURRENT_LAYERS * GdnVerification::bytes(capacity)
            + RUNTIME_HEADROOM_BYTES
            + SCRATCH_BUDGET_BYTES;
        let (available, _) =
            read_proc_meminfo_bytes().context("read GB10 unified memory from /proc/meminfo")?;
        ensure!(
            available >= u64::try_from(required)?,
            "insufficient memory for Qwen verification"
        );
        let stream = self.stream();
        let shadow_rows = if self.verification_mode == VerificationMode::Tree {
            self.rows.max(TREE_NODES)
        } else {
            self.rows
        };
        Ok(Qwen38VerificationScratch {
            tokens: Q35Buf::alloc(capacity)?,
            lengths: Q35Buf::alloc(capacity)?,
            ancestors: Q35Buf::alloc(QWEN38_MAX_SLOTS)?,
            shadow: Q35Buf::alloc(shadow_rows * self.positions.div_ceil(PAGE_TOKENS))?,
            activations: DecodeActivations::alloc(capacity, stream)?,
            recurrent: GdnBlockScratch::alloc_verification(capacity)?,
            attention: FullAttentionBlockScratch::alloc_verification(capacity, self.verification_mode)?,
            updates: (0..RECURRENT_LAYERS)
                .map(|_| GdnVerification::alloc(capacity))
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

    /// Score independent chronological suffixes in one packed projection pass.
    /// Supply their tokens consecutively in the order of `chunks`.
    /// # Errors
    /// Returns an error for incompatible slots, suffixes or buffer capacity, or a CUDA failure.
    pub fn verify_suffixes<'a, 'batch>(
        &'a mut self,
        chunks: &[AttentionChunk<'batch>],
        scratch: &'a mut Qwen38VerificationScratch,
        tokens: &[u32],
    ) -> Result<Qwen38VerifiedBatch<'a, 'batch>> {
        let layout = VerificationLayout::new(chunks)?;
        self.stage_verifications(&layout, scratch, tokens)?;
        self.forward_verifications(&layout, scratch, None)?;
        Ok(Qwen38VerifiedBatch {
            model: self,
            scratch,
            layout,
        })
    }

    fn stage_verification(
        &self,
        chunk: &AttentionChunk<'_>,
        scratch: &mut Qwen38VerificationScratch,
        tokens: &[u32],
    ) -> Result<()> {
        let layout = VerificationLayout::new(std::slice::from_ref(chunk))?;
        self.stage_verifications(&layout, scratch, tokens)
    }

    fn stage_verifications(
        &self,
        layout: &VerificationLayout<'_>,
        scratch: &mut Qwen38VerificationScratch,
        tokens: &[u32],
    ) -> Result<()> {
        layout.validate_arena(self.rows, self.pages, self.positions)?;
        let vocab = u32::try_from(VOCAB_SIZE)?;
        ensure!(
            tokens.len() == layout.rows
                && tokens.len() <= scratch.tokens.len()
                && tokens.iter().all(|&id| id < vocab),
            "invalid Qwen verification suffix"
        );
        layout.stage(&mut scratch.lengths, self.stream())?;
        scratch.tokens.copy_from_host(tokens, self.stream())
    }

    fn forward_verification(
        &mut self,
        chunk: &AttentionChunk<'_>,
        scratch: &mut Qwen38VerificationScratch,
        features: Option<&mut DFlash2Features>,
    ) -> Result<()> {
        let layout = VerificationLayout::new(std::slice::from_ref(chunk))?;
        self.forward_verifications(&layout, scratch, features)
    }

    fn forward_verifications(
        &mut self,
        layout: &VerificationLayout<'_>,
        scratch: &mut Qwen38VerificationScratch,
        features: Option<&mut DFlash2Features>,
    ) -> Result<()> {
        self.forward_verifications_with_tree(layout, scratch, features, None)
    }

    fn forward_verifications_with_tree(
        &mut self,
        layout: &VerificationLayout<'_>,
        scratch: &mut Qwen38VerificationScratch,
        features: Option<&mut DFlash2Features>,
        tree: Option<TreeMetadata<'_>>,
    ) -> Result<()> {
        self.forward_verifications_to(layout, scratch, features, tree, None)
    }

    fn forward_verifications_to(
        &mut self,
        layout: &VerificationLayout<'_>,
        scratch: &mut Qwen38VerificationScratch,
        mut features: Option<&mut DFlash2Features>,
        tree: Option<TreeMetadata<'_>>,
        greedy: Option<(&mut Q35Buf<u32>, &mut Q35Buf<i32>)>,
    ) -> Result<()> {
        ensure!(
            tree.is_none() || self.verification_mode == VerificationMode::Tree,
            "Qwen tree workspace was not reserved"
        );
        let stream = &self.stream;
        let rows = layout.rows;
        if let Some(features) = &features {
            features.require_rows(rows)?;
        }
        let plan = if let Some(tree) = tree {
            layout.prepare_tree(
                &scratch.lengths,
                &scratch.ancestors,
                &mut scratch.shadow,
                tree,
                stream,
            )?
        } else {
            layout.prepare(
                &scratch.lengths,
                &scratch.ancestors,
                &mut scratch.shadow,
                stream,
            )?
        };
        scratch
            .activations
            .begin_tokens(&self.embeddings, &scratch.tokens, rows, stream)?;
        let mut updates = scratch.updates.iter_mut();
        for (index, layer) in self.layers.iter_mut().enumerate() {
            match layer {
                Layer::Recurrent(block, state) => block.verify(
                    &mut scratch.activations,
                    state,
                    updates
                        .next()
                        .context("missing verified GDN updates")?,
                    &mut scratch.recurrent,
                    &plan,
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
        if let Some((peaks, tokens)) = greedy {
            return self.head.greedy_head(
                &scratch.normalized,
                rows,
                &mut scratch.head,
                peaks,
                tokens,
                stream,
            );
        }
        self.head.prefill(
            &scratch.normalized,
            &mut scratch.logits,
            rows,
            &mut scratch.head,
            stream,
        )
    }

    fn commit_verifications(
        &mut self,
        layout: &VerificationLayout<'_>,
        accepted: &[usize],
        updates: &[GdnVerification],
    ) -> Result<()> {
        let spans = layout.spans();
        ensure!(
            spans.len() == accepted.len()
                && spans.iter().zip(accepted).all(|(span, &n)| n <= span.rows),
            "invalid packed verification prefix counts"
        );
        for (span, &count) in spans.iter().zip(accepted) {
            if count != 0 {
                self.commit_verified_state(
                    span.slot,
                    span.offset..span.offset + count,
                    0..0,
                    updates,
                )?;
            }
        }
        Ok(())
    }

    fn commit_forks(
        &mut self,
        layout: &VerificationLayout<'_>,
        accepted: &[usize],
        shared: &[usize],
        updates: &[GdnVerification],
    ) -> Result<()> {
        let spans = layout.spans();
        ensure!(
            layout.fork_rows != 0
                && spans.len() == accepted.len()
                && shared.len() >= accepted.len()
        );
        let mut paths = [GdnCommitPath::default(); QWEN38_MAX_SLOTS];
        let mut active = 0;
        for (index, (span, &count)) in spans.iter().zip(accepted).enumerate() {
            if count == 0 {
                continue;
            }
            let ancestor = shared[index];
            ensure!(
                if ancestor == 0 {
                    count <= span.rows
                } else {
                    ancestor < span.rows && count > ancestor && count - ancestor <= layout.fork_rows
                },
                "invalid forked verification acceptance"
            );
            let (primary, fork) = if ancestor == 0 {
                (span.offset..span.offset + count, 0..0)
            } else {
                let start = span.offset + span.rows;
                (
                    span.offset..span.offset + ancestor,
                    start..start + (count - ancestor),
                )
            };
            paths[active] = GdnCommitPath::new(span.slot, primary, fork)?;
            active += 1;
        }
        if active == 0 {
            return Ok(());
        }
        let states = self.layers.iter_mut().filter_map(|layer| match layer {
            Layer::Recurrent(_, state) => Some(state),
            Layer::Attention(..) => None,
        });
        GdnVerification::commit_batch(states.zip(updates), &paths[..active], &self.stream)?;
        for (index, &count) in accepted.iter().enumerate() {
            let ancestor = shared[index];
            if count != 0 && ancestor != 0 {
                let branch = count - ancestor;
                for layer in &mut self.layers {
                    if let Layer::Attention(_, cache) = layer {
                        cache.commit_fork(layout, index, ancestor, branch, &self.stream)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn commit_tree(
        &mut self,
        layout: &VerificationLayout<'_>,
        path: &[usize],
        updates: &[GdnVerification],
    ) -> Result<()> {
        ensure!(self.verification_mode == VerificationMode::Tree, "Qwen tree workspace was not reserved");
        if path.is_empty() {
            return Ok(());
        }
        ensure!(
            layout.spans().len() == 1
                && layout.rows == TREE_NODES
                && layout.fork_rows == 0
                && path.first() == Some(&0)
                && path.windows(2).all(|pair| pair[0] < pair[1])
                && path.last().is_some_and(|&row| row < TREE_NODES),
            "invalid accepted Qwen tree path"
        );
        let mut nodes = [0; TREE_NODES];
        for (row, &node) in nodes.iter_mut().zip(path) {
            *row = i32::try_from(node)?;
        }
        let nodes = &nodes[..path.len()];
        let states = self.layers.iter_mut().filter_map(|layer| match layer {
            Layer::Recurrent(_, state) => Some(state),
            Layer::Attention(..) => None,
        });
        let slot = layout.spans()[0].slot;
        GdnVerification::commit_tree(states.zip(updates), slot, nodes, &self.stream)?;
        for layer in &mut self.layers {
            if let Layer::Attention(_, cache) = layer {
                cache.commit_tree(layout, nodes, &self.stream)?;
            }
        }
        Ok(())
    }

    fn commit_verified_state(
        &mut self,
        slot: usize,
        primary: Range<usize>,
        fork: Range<usize>,
        updates: &[GdnVerification],
    ) -> Result<()> {
        let states = self.layers.iter_mut().filter_map(|layer| match layer {
            Layer::Recurrent(_, state) => Some(state),
            Layer::Attention(..) => None,
        });
        for (state, verified) in states.zip(updates) {
            verified.commit(state, slot, primary.clone(), fork.clone(), &self.stream)?;
        }
        Ok(())
    }
}
