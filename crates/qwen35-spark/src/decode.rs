//! Native text decode from NVIDIA Qwen3.8 token IDs to BF16 vocabulary logits.

use anyhow::{Context, Result, ensure};
use ds_config::{
    qwen35::{CONTEXT_LENGTH, FULL_ATTENTION_INTERVAL, HIDDEN_SIZE, NUM_TRUNK_LAYERS, VOCAB_SIZE},
    read_proc_meminfo_bytes,
};

use crate::{
    attention::{AttentionBatch, AttentionCache, AttentionRope, MAX_PAGES, PAGE_BYTES},
    block::{
        DecodeActivations, FullAttentionBlock, FullAttentionBlockScratch, GdnBlock,
        GdnBlockScratch, MAX_ROWS,
    },
    cuda::{Q35Buf, Q35Device, Q35Stream},
    engine::{RUNTIME_HEADROOM_BYTES, SCRATCH_BUDGET_BYTES},
    gdn::GdnState,
    nvfp4::{Nvfp4DecodeScratch, Nvfp4Linear, Qwen38Checkpoint},
};

const ATTENTION_LAYERS: usize = NUM_TRUNK_LAYERS / FULL_ATTENTION_INTERVAL;
const RECURRENT_LAYERS: usize = NUM_TRUNK_LAYERS - ATTENTION_LAYERS;

#[derive(Debug)]
enum Layer {
    Recurrent(GdnBlock, GdnState),
    Attention(FullAttentionBlock, AttentionCache),
}

/// Resident NVIDIA Qwen3.8 text weights and decode state for a fixed batch.
///
/// The caller supplies one token ID per row and the corresponding page table.
/// Keeping the buffers and page table at stable addresses allows graph replay
/// with new token IDs and lengths.
#[derive(Debug)]
pub struct Qwen38Decode {
    rows: usize,
    pages: usize,
    positions: usize,
    embeddings: Q35Buf<u16>,
    tokens: Q35Buf<u32>,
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
        let state_bytes =
            ATTENTION_LAYERS * pages * PAGE_BYTES + RECURRENT_LAYERS * GdnState::bytes(rows);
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
                    AttentionCache::alloc(pages, &stream)?,
                ));
            } else {
                let weights = GdnBlock::upload(&checkpoint, layer, &stream)?;
                let state = GdnState::alloc(rows, RECURRENT_LAYERS, &stream)?;
                layers.push(Layer::Recurrent(weights, state));
            }
        }
        let decoder = Self {
            rows,
            pages,
            positions,
            embeddings,
            tokens: Q35Buf::alloc_zeroed(rows, &stream)?,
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

    /// Upload one validated vocabulary ID per row in stream order.
    ///
    /// # Errors
    /// Returns an error for an incompatible token batch or a failed copy.
    pub fn set_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        let vocab = u32::try_from(VOCAB_SIZE)?;
        ensure!(
            tokens.len() == self.rows && tokens.iter().all(|&id| id < vocab),
            "Qwen decode requires {} valid vocabulary IDs",
            self.rows
        );
        self.tokens.copy_from_host(tokens, &self.stream)
    }

    /// Advance one token in each row and write the next-token logits.
    ///
    /// Upload token IDs and new lengths before running this step. Prior visible
    /// cache tokens must already be populated for every row.
    ///
    /// # Errors
    /// Returns an error for an incompatible page table or a failed device operation.
    pub fn forward(&mut self, batch: &AttentionBatch) -> Result<()> {
        batch.validate_arena(self.rows, self.pages, self.positions)?;
        let stream = &self.stream;
        self.activations
            .begin_tokens(&self.embeddings, &self.tokens, self.rows, stream)?;
        for layer in &mut self.layers {
            match layer {
                Layer::Recurrent(block, state) => block.decode(
                    &mut self.activations,
                    state,
                    &mut self.recurrent,
                    self.rows,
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
            self.rows,
            stream,
        )?;
        self.head.decode(
            &self.normalized,
            &mut self.logits,
            self.rows,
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
}
