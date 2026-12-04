//! Native NVIDIA Qwen3.8 text prefill and decode with BF16 vocabulary logits.

use anyhow::{Context, Result, ensure};
use ds_config::{
    qwen35::{CONTEXT_LENGTH, FULL_ATTENTION_INTERVAL, HIDDEN_SIZE, NUM_TRUNK_LAYERS, VOCAB_SIZE},
    read_proc_meminfo_bytes,
};

use crate::{
    QWEN38_PREFILL_CHUNK_ROWS,
    attention::{
        AttentionBatch, AttentionCache, AttentionChunk, AttentionRope, MAX_PAGES, PAGE_BYTES,
        PAGE_TOKENS, VerificationMode,
    },
    block::{
        DecodeActivations, FullAttentionBlock, FullAttentionBlockScratch,
        FullAttentionPrefillBlockScratch, GdnBlock, GdnBlockScratch, GdnPrefillBlockScratch,
        MAX_ROWS, PrefillChunk, PromptProjectionGroup,
    },
    cuda::{Q35Buf, Q35Device, Q35Stream},
    dflash2::DFlash2Features,
    engine::{RUNTIME_HEADROOM_BYTES, SCRATCH_BUDGET_BYTES},
    gdn::{GdnSlotMap, GdnState, GdnStep},
    nvfp4::{Nvfp4DecodeScratch, Nvfp4Linear, Qwen38Checkpoint},
};

#[path = "decode_verify.rs"]
mod verification;
pub(crate) use verification::{DraftPrefix, Qwen38Speculation};
pub use verification::{Qwen38VerificationScratch, Qwen38VerifiedBatch, Qwen38VerifiedSuffix};

const ATTENTION_LAYERS: usize = NUM_TRUNK_LAYERS / FULL_ATTENTION_INTERVAL;
const RECURRENT_LAYERS: usize = NUM_TRUNK_LAYERS - ATTENTION_LAYERS;

#[derive(Debug)]
enum Layer {
    Recurrent(GdnBlock, GdnState),
    Attention(FullAttentionBlock, AttentionCache),
}

/// Resident NVIDIA Qwen3.8 weights and request state for a fixed batch.
///
/// The caller supplies one token ID per row and the corresponding page table.
/// Keeping the buffers and page table at stable addresses allows graph replay
/// with new token IDs and lengths.
#[derive(Debug)]
pub struct Qwen38Decode {
    rows: usize,
    verification_mode: VerificationMode,
    pages: usize,
    positions: usize,
    embeddings: Q35Buf<u16>,
    tokens: Q35Buf<u32>,
    token_rows: usize,
    layers: Vec<Layer>,
    rope: AttentionRope,
    activations: DecodeActivations,
    recurrent: GdnBlockScratch,
    attention: FullAttentionBlockScratch,
    final_norm: Q35Buf<u16>,
    normalized: Q35Buf<u16>,
    head: Nvfp4Linear,
    head_scratch: Nvfp4DecodeScratch,
    logits: Q35Buf<u16>,
    stream: Q35Stream,
}

/// Recurrent snapshots for completed prompt chunks, indexed by arena slot.
#[derive(Debug)]
pub(crate) struct Qwen38PrefixState(Vec<GdnState>);

pub(crate) struct PrefillCheckpoint<'a> {
    pub(crate) state: &'a mut Qwen38PrefixState,
    pub(crate) rows: usize,
}

/// Buffers reused across all prompt chunks on the decoder's stream.
#[derive(Debug)]
pub struct Qwen38PromptScratch {
    tokens: Q35Buf<u32>,
    rows: usize,
    activations: DecodeActivations,
    recurrent: GdnPrefillBlockScratch,
    attention: FullAttentionPrefillBlockScratch,
    normalized: Q35Buf<u16>,
    logits: Q35Buf<u16>,
}

pub(crate) const MAX_GROUPED_TAILS: usize = 3;
// The ordinary GEMM and Gemma norm dispatch share their prompt arithmetic
// for these row counts. Up to 16 rows, FP8 uses a different projection path.
pub(crate) const MIN_GROUPED_TAIL_ROWS: usize = 17;
pub(crate) const MAX_GROUPED_TAIL_ROWS: usize = 128;

pub(crate) struct GroupedPromptScratch {
    projections: PromptProjectionGroup,
    tokens: Q35Buf<u32>,
    logits: Q35Buf<u16>,
}

impl GroupedPromptScratch {
    pub(crate) fn select_logits(
        &self,
        index: usize,
        single: &mut Qwen38PromptScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        single.logits.copy_range_from_device(
            0,
            &self.logits,
            index * VOCAB_SIZE,
            VOCAB_SIZE,
            stream,
        )
    }
}

impl Qwen38PromptScratch {
    /// Latest logits from a scored prompt chunk, indexed by vocabulary ID.
    #[must_use]
    pub fn logits(&self) -> &Q35Buf<u16> {
        &self.logits
    }
}

/// Output requested from a prompt chunk.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum PromptOutput {
    /// Advance the request's caches for a later chunk.
    CacheOnly,
    /// Write next-token logits for the final prompt row.
    LastTokenLogits,
}

impl Qwen38Decode {
    /// Load the fixed checkpoint and reserve the decode arena on the Spark.
    ///
    /// `pages` is the number of physical pages per attention layer. A page
    /// may be shared by rows that use the same completed prefix.
    ///
    /// # Errors
    /// Returns an error for invalid geometry, unavailable weights, insufficient
    /// unified memory, or a failed device operation.
    pub fn load(rows: usize, pages: usize, positions: usize) -> Result<Self> {
        Self::load_with_verifier(rows, pages, positions, VerificationMode::Fork)
    }

    pub(crate) fn load_with_verifier(
        rows: usize,
        pages: usize,
        positions: usize,
        verification_mode: VerificationMode,
    ) -> Result<Self> {
        ensure!(
            (1..=MAX_ROWS).contains(&rows)
                && (rows..=MAX_PAGES).contains(&pages)
                && (1..=CONTEXT_LENGTH).contains(&positions),
            "invalid Qwen decode capacity: {rows} rows, {pages} pages, {positions} positions"
        );
        let checkpoint = Qwen38Checkpoint::open()?;
        let embedding_weights = checkpoint.bf16_tensor(
            "model.language_model.embed_tokens.weight",
            &[VOCAB_SIZE, HIDDEN_SIZE],
        )?;
        let final_weights =
            checkpoint.bf16_tensor("model.language_model.norm.weight", &[HIDDEN_SIZE])?;
        let shadow_pages = verification_mode.shadow_pages();
        let state_bytes = ATTENTION_LAYERS * (pages + shadow_pages) * PAGE_BYTES
            + RECURRENT_LAYERS * GdnState::bytes(rows);
        let required = checkpoint
            .text_weight_bytes()?
            .checked_add(state_bytes + RUNTIME_HEADROOM_BYTES + SCRATCH_BUDGET_BYTES)
            .context("Qwen decode arena size overflow")?;
        let (available, _) =
            read_proc_meminfo_bytes().context("read GB10 unified memory from /proc/meminfo")?;
        ensure!(
            available >= u64::try_from(required)?,
            "Qwen decode requires {required} bytes including headroom, GB10 has {available}"
        );

        Q35Device::init()?;
        let stream = Q35Stream::new()?;
        let mut embeddings = Q35Buf::alloc(VOCAB_SIZE * HIDDEN_SIZE)?;
        embeddings.copy_from_bytes_staged(embedding_weights, &stream)?;
        let mut final_norm = Q35Buf::alloc(HIDDEN_SIZE)?;
        final_norm.copy_from_bytes(final_weights, &stream)?;
        let mut layers = Vec::with_capacity(NUM_TRUNK_LAYERS);
        for layer in 0..NUM_TRUNK_LAYERS {
            if (layer + 1).is_multiple_of(FULL_ATTENTION_INTERVAL) {
                let weights = FullAttentionBlock::upload(&checkpoint, layer, &stream)?;
                layers.push(Layer::Attention(
                    weights,
                    AttentionCache::alloc_with_shadow(pages, shadow_pages, &stream)?,
                ));
            } else {
                let weights = GdnBlock::upload(&checkpoint, layer, &stream)?;
                let state = GdnState::alloc(rows, RECURRENT_LAYERS, &stream)?;
                layers.push(Layer::Recurrent(weights, state));
            }
        }
        let decoder = Self {
            rows,
            verification_mode,
            pages,
            positions,
            embeddings,
            tokens: Q35Buf::alloc_zeroed(rows, &stream)?,
            token_rows: rows,
            layers,
            rope: AttentionRope::alloc(positions, &stream)?,
            activations: DecodeActivations::alloc(rows, &stream)?,
            recurrent: GdnBlockScratch::alloc(rows)?,
            attention: FullAttentionBlockScratch::alloc(rows)?,
            final_norm,
            normalized: Q35Buf::alloc(rows * HIDDEN_SIZE)?,
            head: Nvfp4Linear::upload(&checkpoint.projection("lm_head")?, &stream)?,
            head_scratch: Nvfp4DecodeScratch::alloc(rows, HIDDEN_SIZE)?,
            logits: Q35Buf::alloc(rows * VOCAB_SIZE)?,
            stream,
        };
        decoder.stream.sync()?;
        Ok(decoder)
    }

    /// Reserve reusable workspace for one prompt chunk before graph capture.
    ///
    /// # Errors
    /// Returns an error for invalid capacity, insufficient memory or a failed allocation.
    pub fn prompt_scratch(&self, capacity: usize) -> Result<Qwen38PromptScratch> {
        ensure!(
            (1..=QWEN38_PREFILL_CHUNK_ROWS).contains(&capacity),
            "invalid Qwen prompt scratch capacity {capacity}"
        );
        let required = RUNTIME_HEADROOM_BYTES + SCRATCH_BUDGET_BYTES;
        let (available, _) =
            read_proc_meminfo_bytes().context("read GB10 unified memory from /proc/meminfo")?;
        ensure!(
            available >= u64::try_from(required)?,
            "Qwen prompt workspace requires {required} bytes including headroom, GB10 has {available}"
        );
        Ok(Qwen38PromptScratch {
            tokens: Q35Buf::alloc(capacity)?,
            rows: 0,
            activations: DecodeActivations::alloc(capacity, &self.stream)?,
            recurrent: GdnPrefillBlockScratch::alloc(capacity)?,
            attention: FullAttentionPrefillBlockScratch::alloc(capacity)?,
            normalized: Q35Buf::alloc(HIDDEN_SIZE)?,
            logits: Q35Buf::alloc(VOCAB_SIZE)?,
        })
    }

    pub(crate) fn grouped_prompt_scratch(&self) -> Result<GroupedPromptScratch> {
        let required = RUNTIME_HEADROOM_BYTES + SCRATCH_BUDGET_BYTES;
        let (available, _) =
            read_proc_meminfo_bytes().context("read GB10 unified memory from /proc/meminfo")?;
        ensure!(
            available >= u64::try_from(required)?,
            "insufficient Qwen grouped prompt memory"
        );
        let rows = MAX_GROUPED_TAILS * MAX_GROUPED_TAIL_ROWS;
        Ok(GroupedPromptScratch {
            projections: PromptProjectionGroup::alloc(rows, &self.stream)?,
            tokens: Q35Buf::alloc(rows)?,
            logits: Q35Buf::alloc(MAX_GROUPED_TAILS * VOCAB_SIZE)?,
        })
    }

    pub(crate) fn prefill_group(
        &mut self,
        chunks: &[AttentionChunk<'_>],
        tokens: &[u32],
        single: &mut Qwen38PromptScratch,
        group: &mut GroupedPromptScratch,
        mut features: Option<&mut DFlash2Features>,
    ) -> Result<()> {
        ensure!(
            (2..=MAX_GROUPED_TAILS).contains(&chunks.len()),
            "invalid Qwen prompt group size"
        );
        let mut rows = 0;
        let mut seen = [false; MAX_ROWS];
        for chunk in chunks {
            chunk.validate_arena(self.rows, self.pages, self.positions)?;
            ensure!(
                chunk.shares_batch(&chunks[0])
                    && chunk.prefix() > 0
                    && (MIN_GROUPED_TAIL_ROWS..=MAX_GROUPED_TAIL_ROWS).contains(&chunk.rows())
                    && chunk.reference_rows() <= single.tokens.len()
                    && !seen[chunk.slot()],
                "invalid grouped Qwen cached tail"
            );
            seen[chunk.slot()] = true;
            rows += chunk.rows();
        }
        let vocab = u32::try_from(VOCAB_SIZE)?;
        ensure!(
            rows == tokens.len() && tokens.iter().all(|&id| id < vocab),
            "invalid grouped Qwen prompt tokens"
        );
        if let Some(features) = features.as_ref() {
            features.require_rows(rows)?;
        }
        let stream = &self.stream;
        group.tokens.copy_from_host(tokens, stream)?;
        group.projections.activations.begin_tokens(
            &self.embeddings,
            &group.tokens,
            rows,
            stream,
        )?;
        for (index, layer) in self.layers.iter_mut().enumerate() {
            match layer {
                Layer::Recurrent(block, state) => block.prefill_group(
                    &mut group.projections,
                    state,
                    &mut single.recurrent,
                    chunks,
                    rows,
                    stream,
                )?,
                Layer::Attention(block, cache) => block.prefill_group(
                    &mut group.projections,
                    chunks,
                    &self.rope,
                    cache,
                    &mut single.attention,
                    stream,
                )?,
            }
            if let Some(features) = features.as_deref_mut() {
                features.capture(index, &group.projections.activations, rows, stream)?;
            }
        }
        let mut start = 0;
        for (i, chunk) in chunks.iter().enumerate() {
            let end = start + chunk.rows();
            group.projections.activations.normalize_last_at(
                &self.final_norm,
                &mut single.normalized,
                start..end,
                stream,
            )?;
            start = end;
            self.head.decode(
                &single.normalized,
                &mut single.logits,
                1,
                &mut self.head_scratch,
                stream,
            )?;
            group.logits.copy_range_from_device(
                i * VOCAB_SIZE,
                &single.logits,
                0,
                VOCAB_SIZE,
                stream,
            )?;
        }
        Ok(())
    }

    /// Upload chronological prompt IDs before running or capturing a chunk.
    ///
    /// # Errors
    /// Returns an error for an empty or oversized chunk, an invalid ID, or a failed copy.
    pub fn set_prompt_tokens(
        &self,
        scratch: &mut Qwen38PromptScratch,
        tokens: &[u32],
    ) -> Result<()> {
        let vocab = u32::try_from(VOCAB_SIZE)?;
        ensure!(
            (1..=scratch.tokens.len()).contains(&tokens.len())
                && tokens.iter().all(|&id| id < vocab),
            "Qwen prompt requires 1..={} valid vocabulary IDs",
            scratch.tokens.len()
        );
        scratch.tokens.copy_from_host(tokens, &self.stream)?;
        scratch.rows = tokens.len();
        Ok(())
    }

    /// Append a prompt chunk to the recurrent and paged caches used by decode.
    ///
    /// Reset a new request's recurrent slot before its first chunk. The selected
    /// slot must already contain the stated prefix. Stage the IDs before this call.
    ///
    /// # Errors
    /// Returns an error for incompatible tokens or pages, or a failed device operation.
    pub fn prefill(
        &mut self,
        chunk: &AttentionChunk<'_>,
        scratch: &mut Qwen38PromptScratch,
        output: PromptOutput,
    ) -> Result<()> {
        self.prefill_chunk(chunk, scratch, output, None, None)
    }

    /// Prefill a prompt chunk and collect the auxiliary features used by the draft.
    /// # Errors
    /// Returns an error for incompatible inputs or failed target operations.
    pub fn prefill_with_draft_features(
        &mut self,
        chunk: &AttentionChunk<'_>,
        scratch: &mut Qwen38PromptScratch,
        output: PromptOutput,
        features: &mut DFlash2Features,
    ) -> Result<()> {
        self.prefill_chunk(chunk, scratch, output, Some(features), None)
    }

    pub(crate) fn prefill_chunk(
        &mut self,
        chunk: &AttentionChunk<'_>,
        scratch: &mut Qwen38PromptScratch,
        output: PromptOutput,
        mut features: Option<&mut DFlash2Features>,
        checkpoint: Option<PrefillCheckpoint<'_>>,
    ) -> Result<()> {
        chunk.validate_arena(self.rows, self.pages, self.positions)?;
        let rows = chunk.rows();
        ensure!(scratch.rows == rows, "stage {rows} Qwen prompt IDs first");
        let stream = &self.stream;
        scratch
            .activations
            .begin_tokens(&self.embeddings, &scratch.tokens, rows, stream)?;
        let step = PrefillChunk {
            rows,
            slot: chunk.slot(),
        };
        if let Some(features) = features.as_ref() {
            features.require_rows(rows)?;
        }
        let (mut checkpoints, checkpoint_rows) = if let Some(checkpoint) = checkpoint {
            (Some(checkpoint.state.0.iter_mut()), checkpoint.rows)
        } else {
            (None, 0)
        };
        for (index, layer) in self.layers.iter_mut().enumerate() {
            match layer {
                Layer::Recurrent(block, state) => block.prefill_with_checkpoint(
                    &mut scratch.activations,
                    state,
                    &mut scratch.recurrent,
                    (step, chunk.reference_rows()),
                    checkpoints
                        .as_mut()
                        .and_then(Iterator::next)
                        .map(|state| (state, checkpoint_rows)),
                    stream,
                )?,
                Layer::Attention(block, cache) => block.prefill(
                    &mut scratch.activations,
                    chunk,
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
        if matches!(output, PromptOutput::LastTokenLogits) {
            scratch.activations.normalize_last(
                &self.final_norm,
                &mut scratch.normalized,
                rows,
                stream,
            )?;
            self.head.decode(
                &scratch.normalized,
                &mut scratch.logits,
                1,
                &mut self.head_scratch,
                stream,
            )?;
        }
        Ok(())
    }

    /// Upload one validated vocabulary ID per row in stream order.
    ///
    /// # Errors
    /// Returns an error for an incompatible token batch or a failed copy.
    pub fn set_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        ensure!(tokens.len() == self.rows, "Qwen decode requires {} token IDs", self.rows);
        self.set_packed_tokens(tokens)
    }

    /// Upload the token IDs for a packed subset of the arena's rows.
    ///
    /// # Errors
    /// Returns an error for an invalid token count, ID, or device operation.
    pub fn set_packed_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        let vocab = u32::try_from(VOCAB_SIZE)?;
        ensure!(
            (1..=self.rows).contains(&tokens.len()) && tokens.iter().all(|&id| id < vocab),
            "Qwen decode requires up to {} valid vocabulary IDs",
            self.rows
        );
        self.tokens.copy_from_host(tokens, &self.stream)?;
        self.token_rows = tokens.len();
        Ok(())
    }

    /// Advance one token in each row and write the next-token logits.
    ///
    /// Upload token IDs and new lengths before running this step. Prior visible
    /// cache tokens must already be populated for every row.
    ///
    /// # Errors
    /// Returns an error for an incompatible page table or a failed device operation.
    pub fn forward(&mut self, batch: &AttentionBatch) -> Result<()> {
        self.forward_step(batch, GdnStep { rows: self.rows, slots: None })
    }

    /// Advance packed rows whose page assignments and recurrent slots are in the same order.
    ///
    /// # Errors
    /// Returns an error for incompatible staging, slot maps, or device operations.
    pub fn forward_indexed(&mut self, batch: &AttentionBatch, slots: &GdnSlotMap) -> Result<()> {
        let rows = batch.rows();
        ensure!(slots.matches(rows, self.rows), "invalid Qwen packed decode slots");
        self.forward_step(batch, GdnStep { rows, slots: Some(slots) })
    }

    fn forward_step(&mut self, batch: &AttentionBatch, step: GdnStep<'_>) -> Result<()> {
        let rows = step.rows;
        batch.validate_arena(rows, self.pages, self.positions)?;
        ensure!(self.token_rows == rows, "stage {rows} Qwen decode IDs first");
        let stream = &self.stream;
        self.activations
            .begin_tokens(&self.embeddings, &self.tokens, rows, stream)?;
        for layer in &mut self.layers {
            match layer {
                Layer::Recurrent(block, state) => block.decode_step(
                    &mut self.activations,
                    state,
                    &mut self.recurrent,
                    step,
                    stream,
                )?,
                Layer::Attention(block, cache) => block.decode(
                    &mut self.activations,
                    batch,
                    &self.rope,
                    cache,
                    &mut self.attention,
                    stream,
                )?,
            }
        }
        self.activations.normalize_final(
            &self.final_norm,
            &mut self.normalized,
            rows,
            stream,
        )?;
        self.head.decode(
            &self.normalized,
            &mut self.logits,
            rows,
            &mut self.head_scratch,
            stream,
        )
    }

    /// Reset the row's recurrent state before replaying a new sequence from position zero.
    ///
    /// # Errors
    /// Returns an error for an invalid row or a failed device operation.
    pub fn reset_row(&mut self, row: usize) -> Result<()> {
        ensure!(row < self.rows, "invalid Qwen decode row {row}");
        for layer in &mut self.layers {
            if let Layer::Recurrent(_, state) = layer {
                state.reset(row, &self.stream)?;
            }
        }
        Ok(())
    }

    pub(crate) fn prefix_state(&self) -> Result<Qwen38PrefixState> {
        let required = self.prefix_state_bytes() + RUNTIME_HEADROOM_BYTES;
        let (available, _) =
            read_proc_meminfo_bytes().context("read GB10 unified memory from /proc/meminfo")?;
        ensure!(available >= u64::try_from(required)?, "insufficient memory for Qwen prefix state");
        let states = (0..RECURRENT_LAYERS)
            .map(|_| GdnState::alloc(self.rows, RECURRENT_LAYERS, &self.stream))
            .collect::<Result<_>>()?;
        Ok(Qwen38PrefixState(states))
    }

    pub(crate) fn prompt_checkpoint_state(
        &self,
        draft_bytes: usize,
    ) -> Result<Option<Qwen38PrefixState>> {
        if !crate::block::BlasHandle::supports_validated_reductions() {
            return Ok(None);
        }
        let required = self.prefix_state_bytes() + draft_bytes + RUNTIME_HEADROOM_BYTES;
        let (available, _) =
            read_proc_meminfo_bytes().context("read GB10 unified memory from /proc/meminfo")?;
        if available < u64::try_from(required)? {
            return Ok(None);
        }
        self.prefix_state().map(Some)
    }

    fn prefix_state_bytes(&self) -> usize {
        RECURRENT_LAYERS * GdnState::bytes(self.rows)
    }

    pub(crate) fn save_prefix(&self, row: usize, prefix: &mut Qwen38PrefixState) -> Result<()> {
        for (layer, snapshot) in self.layers.iter().filter_map(recurrent_state).zip(&mut prefix.0) {
            snapshot.copy_slot_from(row, layer, row, &self.stream)?;
        }
        Ok(())
    }

    pub(crate) fn restore_prefix(&mut self, row: usize, prefix: &Qwen38PrefixState) -> Result<()> {
        let states = self.layers.iter_mut().filter_map(|layer| match layer {
            Layer::Recurrent(_, state) => Some(state),
            Layer::Attention(..) => None,
        });
        for (layer, snapshot) in states.zip(&prefix.0) {
            layer.copy_slot_from(row, snapshot, row, &self.stream)?;
        }
        Ok(())
    }

    pub(crate) fn copy_prompt_prefix(
        &mut self,
        src: usize,
        dst: usize,
        tokens: std::ops::Range<usize>,
        saved: Option<&Qwen38PrefixState>,
    ) -> Result<()> {
        let stride = self.positions.div_ceil(PAGE_TOKENS);
        ensure!(
            src < self.rows && dst < self.rows && src != dst
                && self.pages == self.rows * stride + 1
                && tokens.start < tokens.end && tokens.end <= self.positions
                && tokens.start.is_multiple_of(PAGE_TOKENS) && tokens.end.is_multiple_of(PAGE_TOKENS),
            "invalid NVIDIA Qwen prefix copy"
        );
        let start = tokens.start / PAGE_TOKENS;
        let end = tokens.end / PAGE_TOKENS;
        let from = (src * stride + 1 + start)..(src * stride + 1 + end);
        let into = dst * stride + 1 + start;
        let mut snapshots = saved.map(|saved| saved.0.iter());
        for layer in &mut self.layers {
            match layer {
                Layer::Attention(_, cache) => cache.copy_pages(from.clone(), into, &self.stream)?,
                Layer::Recurrent(_, state) => {
                    if let Some(snapshots) = &mut snapshots {
                        let snapshot = snapshots.next().context("missing recurrent prefix snapshot")?;
                        state.copy_slot_from(dst, snapshot, src, &self.stream)?;
                    } else {
                        state.copy_slot(src, dst, &self.stream)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Stream used for page table updates, inference, and logit reads.
    #[must_use]
    pub fn stream(&self) -> &Q35Stream {
        &self.stream
    }

    /// Latest BF16 logits, indexed by row and vocabulary ID.
    #[must_use]
    pub fn logits(&self) -> &Q35Buf<u16> {
        &self.logits
    }
    pub(crate) fn embed_draft(
        &self,
        tokens: &Q35Buf<u32>,
        output: &mut Q35Buf<u16>,
        rows: usize,
    ) -> Result<()> {
        crate::block::gather_tokens(&self.embeddings, tokens, output, rows, self.stream())
    }

    pub(crate) fn score_draft(
        &self,
        hidden: &Q35Buf<u16>,
        logits: &mut Q35Buf<u16>,
        scratch: &mut Nvfp4DecodeScratch,
        rows: usize,
    ) -> Result<()> {
        self.head.prefill(hidden, logits, rows, scratch, self.stream())
    }
}

fn recurrent_state(layer: &Layer) -> Option<&GdnState> {
    match layer {
        Layer::Recurrent(_, state) => Some(state),
        Layer::Attention(..) => None,
    }
}

#[cfg(test)]
#[path = "decode_prefix_test.rs"]
mod prefix_tests;
