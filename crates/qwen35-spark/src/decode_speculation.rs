//! Greedy draft and target replay over one live slot at a time.

use ds_config::qwen35::CONTEXT_LENGTH;

use super::{
    AttentionChunk, Context, DFlash2Features, Q35Buf, Q35Stream, Qwen38Decode,
    Qwen38VerificationScratch, Result, VOCAB_SIZE, ensure,
};
use crate::{
    QWEN38_PREFILL_CHUNK_ROWS,
    cuda::{Q35Graph, check_cuda, ffi},
    decode::{PromptOutput, Qwen38PromptScratch},
    dflash2::{DFlash2Context, DFlash2Draft, DRAFT_TOKENS},
};

const WIDTH: usize = DRAFT_TOKENS + 1;

#[derive(Clone, Copy)]
pub(crate) enum DraftPrefix {
    Live(usize),
    Saved(usize),
}

pub(crate) struct Qwen38Speculation {
    graphs: Vec<Option<Q35Graph>>,
    draft: DFlash2Draft,
    live: Vec<DFlash2Context>,
    saved: Vec<DFlash2Context>,
    features: DFlash2Features,
    scratch: Qwen38VerificationScratch,
    sampled: Q35Buf<i32>,
}

impl Qwen38Speculation {
    pub(crate) fn load(model: &Qwen38Decode, slots: usize) -> Result<Self> {
        let draft = DFlash2Draft::load(model, QWEN38_PREFILL_CHUNK_ROWS)?;
        let contexts = || {
            (0..slots)
                .map(|_| draft.context())
                .collect::<Result<Vec<_>>>()
        };
        Ok(Self {
            graphs: (0..slots).map(|_| None).collect(),
            live: contexts()?,
            saved: contexts()?,
            draft,
            features: DFlash2Features::alloc(QWEN38_PREFILL_CHUNK_ROWS)?,
            scratch: model.verification_scratch(WIDTH)?,
            sampled: Q35Buf::alloc(WIDTH)?,
        })
    }

    pub(crate) fn restore(
        &mut self,
        slot: usize,
        position: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        if position == 0 {
            self.live[slot].reset(0)
        } else {
            ensure!(
                self.saved[slot].position() == position,
                "draft prefix position differs"
            );
            self.live[slot].copy_from(&self.saved[slot], stream)
        }
    }

    pub(crate) fn save(&mut self, slot: usize, stream: &Q35Stream) -> Result<()> {
        self.saved[slot].copy_from(&self.live[slot], stream)
    }

    pub(crate) fn import(
        &mut self,
        prefix: DraftPrefix,
        dst: usize,
        position: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        match prefix {
            DraftPrefix::Saved(src) => {
                ensure!(
                    self.saved[src].position() == position,
                    "saved draft prefix position differs"
                );
                self.live[dst].copy_from(&self.saved[src], stream)
            }
            DraftPrefix::Live(src) => {
                let [source, target] = self.live.get_disjoint_mut([src, dst])?;
                ensure!(
                    source.position() == position,
                    "live draft prefix position differs"
                );
                target.copy_from(source, stream)
            }
        }
    }

    pub(crate) fn prefill(
        &mut self,
        model: &mut Qwen38Decode,
        chunk: &AttentionChunk<'_>,
        scratch: &mut Qwen38PromptScratch,
        output: PromptOutput,
    ) -> Result<()> {
        model.prefill_with_draft_features(chunk, scratch, output, &mut self.features)?;
        self.append(model, chunk, chunk.rows())
    }

    fn append(
        &mut self,
        model: &Qwen38Decode,
        chunk: &AttentionChunk<'_>,
        accepted: usize,
    ) -> Result<()> {
        self.draft.append_context(
            &mut self.live[chunk.slot()],
            model,
            chunk.prefix(),
            self.features.data(),
            chunk.rows(),
            accepted,
        )
    }

    pub(crate) fn ready(&self, slot: usize, position: usize) -> bool {
        self.live[slot].position() == position && position <= CONTEXT_LENGTH - WIDTH
    }

    fn record(&mut self, model: &mut Qwen38Decode, chunk: &AttentionChunk<'_>) -> Result<Q35Graph> {
        // Warm the cuBLAS handle before graph capture. Only the draft cache's
        // unconfirmed positions are written during this warmup.
        self.draft.forward(&mut self.live[chunk.slot()], model)?;
        model.stream().sync()?;
        Q35Graph::begin_capture(model.stream())?;
        let forward = self.forward(model, chunk);
        let graph = Q35Graph::end_capture(model.stream());
        forward?;
        graph
    }

    fn forward(&mut self, model: &mut Qwen38Decode, chunk: &AttentionChunk<'_>) -> Result<()> {
        self.draft.forward(&mut self.live[chunk.slot()], model)?;
        self.draft
            .copy_suffix(&mut self.scratch.tokens, model.stream())?;
        model.forward_verification(chunk, &mut self.scratch, Some(&mut self.features))?;
        for row in 0..WIDTH {
            // SAFETY: Each logits row and output ID are within the fixed verifier allocations.
            let code = unsafe {
                ffi::qwen38_sample_top_k_p_bf16(
                    self.scratch.logits.as_ptr().wrapping_add(row * VOCAB_SIZE),
                    self.sampled.as_mut_ptr().wrapping_add(row),
                    i32::try_from(VOCAB_SIZE)?,
                    0.0,
                    1,
                    1.0,
                    0,
                    model.stream().raw(),
                )
            };
            check_cuda(code, "sample target verification")?;
        }
        Ok(())
    }

    /// Verify a block using the worker's stable full-context page table. The
    /// returned prefix contains the accepted proposals and one target sample.
    pub(crate) fn score(
        &mut self,
        model: &mut Qwen38Decode,
        chunk: &AttentionChunk<'_>,
        anchor: u32,
    ) -> Result<([u32; WIDTH], usize)> {
        let slot = chunk.slot();
        ensure!(
            chunk.rows() == WIDTH && self.ready(slot, chunk.prefix()),
            "invalid draft verification position"
        );
        chunk.validate_arena(model.rows, model.pages, model.positions)?;
        self.draft.stage(&self.live[slot], model, anchor)?;
        chunk.stage_verification(&mut self.scratch.lengths, model.stream())?;
        if self.graphs[slot].is_none() {
            self.graphs[slot] = Some(self.record(model, chunk)?);
        }
        self.graphs[slot]
            .as_ref()
            .context("missing draft replay graph")?
            .launch(model.stream())?;
        let mut samples = [0_i32; WIDTH];
        self.sampled.copy_to_host(&mut samples, model.stream())?;
        let proposed = self.draft.read_proposals(model)?;
        ensure!(
            samples.iter().all(|&id| id >= 0),
            "negative verified sample ID"
        );
        let emitted = samples.map(i32::cast_unsigned);
        let accepted = proposed
            .iter()
            .zip(emitted)
            .take_while(|&(a, b)| *a == b)
            .count();
        Ok((emitted, accepted + 1))
    }

    pub(crate) fn commit(
        &mut self,
        model: &mut Qwen38Decode,
        chunk: &AttentionChunk<'_>,
        tokens: usize,
    ) -> Result<()> {
        ensure!(
            (1..=WIDTH).contains(&tokens),
            "invalid committed draft length"
        );
        model.commit_verified_state(chunk.slot(), tokens - 1, &self.scratch.snapshots)?;
        self.append(model, chunk, tokens)
    }
}
