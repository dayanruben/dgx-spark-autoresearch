//! Greedy drafts with shared target verification across ready requests.

use std::{collections::HashMap, ops::Range};

use ds_config::hw::SM_COUNT;

use super::{
    AttentionChunk, Context, DFlash2Features, Q35Buf, Q35Stream, Qwen38Decode,
    Qwen38VerificationScratch, Result, VOCAB_SIZE, VerificationLayout, ensure,
};
use crate::{
    QWEN38_MAX_SLOTS, QWEN38_PREFILL_CHUNK_ROWS, QWEN38_VERIFICATION_ROWS,
    cuda::{Q35Graph, check_cuda, ffi},
    decode::{PrefillCheckpoint, PromptOutput, Qwen38PromptScratch},
    dflash2::{DFlash2Context, DFlash2ContextUpdate, DFlash2Draft, DFlashForkOutput, DRAFT_TOKENS},
};

const WIDTH: usize = DRAFT_TOKENS + 1;
const FORK_ROWS: usize = 2;
const PRIMARY_ROWS: usize = WIDTH - FORK_ROWS;
const SPECULATIVE_GRAPH: u16 = 1 << QWEN38_MAX_SLOTS;
const OVERLAP_GRAPH: u16 = SPECULATIVE_GRAPH << 1;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Replay {
    TargetStep,
    Draft,
}

fn slot_mask(layout: &VerificationLayout<'_>) -> u16 {
    layout
        .spans()
        .iter()
        .fold(0, |mask, span| mask | 1 << span.slot)
}

#[derive(Clone, Copy)]
pub(crate) enum DraftPrefix {
    Live(usize),
    Saved(usize),
    Checkpoint(usize),
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ScoredSuffix {
    ids: [u32; WIDTH],
    count: usize,
}

impl ScoredSuffix {
    pub(crate) fn tokens(&self) -> &[u32] {
        &self.ids[..self.count]
    }
}

pub(crate) struct Qwen38Speculation {
    graphs: HashMap<u16, Q35Graph>,
    warmed_draft_widths: u16,
    draft: DFlash2Draft,
    live: Vec<DFlash2Context>,
    saved: Vec<DFlash2Context>,
    saved_prompt: Vec<DFlash2Context>,
    features: DFlash2Features,
    scratch: Qwen38VerificationScratch,
    anchors: Q35Buf<u32>,
    positions: Q35Buf<i32>,
    sampled: Q35Buf<i32>,
    sample_stripe_values: Q35Buf<f32>,
    sample_stripe_ids: Q35Buf<i32>,
    committed_features: DFlash2Features,
    selected_ancestors: [usize; QWEN38_MAX_SLOTS],
}

impl Qwen38Speculation {
    pub(crate) fn load(model: &Qwen38Decode, slots: usize) -> Result<Self> {
        ensure!(
            (1..=QWEN38_MAX_SLOTS).contains(&slots),
            "invalid draft slot count"
        );
        let draft = DFlash2Draft::load_with_requests(model, QWEN38_PREFILL_CHUNK_ROWS, slots)?;
        let contexts = || {
            (0..slots)
                .map(|_| draft.context())
                .collect::<Result<Vec<_>>>()
        };
        Ok(Self {
            graphs: HashMap::new(),
            warmed_draft_widths: 0,
            live: contexts()?,
            saved: contexts()?,
            saved_prompt: Vec::new(),
            draft,
            features: DFlash2Features::alloc(QWEN38_PREFILL_CHUNK_ROWS)?,
            scratch: model.verification_scratch(WIDTH * slots)?,
            anchors: Q35Buf::alloc(slots)?,
            positions: Q35Buf::alloc(slots)?,
            sampled: Q35Buf::alloc(WIDTH * slots)?,
            sample_stripe_values: Q35Buf::alloc(WIDTH * slots * SM_COUNT)?,
            sample_stripe_ids: Q35Buf::alloc(WIDTH * slots * SM_COUNT)?,
            committed_features: DFlash2Features::alloc(WIDTH * slots)?,
            selected_ancestors: [0; QWEN38_MAX_SLOTS],
        })
    }

    pub(crate) fn prompt_checkpoint_bytes(&self) -> usize {
        self.live.len() * DFlash2Context::BYTES
    }

    pub(crate) fn enable_prompt_checkpoints(&mut self) -> Result<()> {
        self.saved_prompt = (0..self.live.len())
            .map(|_| self.draft.context())
            .collect::<Result<_>>()?;
        Ok(())
    }

    pub(crate) fn reset(&mut self, slot: usize) -> Result<()> {
        self.live[slot].reset(0)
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
            DraftPrefix::Checkpoint(src) => {
                let source = self.saved_prompt.get(src)
                    .context("draft checkpoint cache is disabled")?;
                ensure!(source.position() == position, "draft checkpoint position differs");
                self.live[dst].copy_from(source, stream)?;
                if src != dst {
                    self.saved_prompt[dst].copy_from(&self.live[dst], stream)?;
                }
                Ok(())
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
        checkpoint: Option<PrefillCheckpoint<'_>>,
    ) -> Result<()> {
        let slot = chunk.slot();
        let snapshot_end = checkpoint.as_ref().map(|entry| chunk.prefix() + entry.rows);
        model.prefill_chunk(chunk, scratch, output, Some(&mut self.features), checkpoint)?;
        self.append(model, slot, chunk.prefix(), 0..chunk.rows(), chunk.rows())?;
        if let Some(end) = snapshot_end {
            self.saved_prompt
                .get_mut(slot)
                .context("draft checkpoint cache is disabled")?
                .copy_prefix_from(&self.live[slot], end, model.stream())?;
        }
        Ok(())
    }

    pub(crate) fn refresh(
        &mut self,
        model: &Qwen38Decode,
        slot: usize,
        position: usize,
        row: usize,
    ) -> Result<()> {
        if self.ready(slot, position) {
            self.append(model, slot, position, row..row + 1, 1)?;
        }
        Ok(())
    }

    fn append(
        &mut self,
        model: &Qwen38Decode,
        slot: usize,
        position: usize,
        source: Range<usize>,
        accepted: usize,
    ) -> Result<()> {
        self.draft.append_context_rows(
            &mut self.live[slot],
            model,
            position,
            self.features.data(),
            source,
            accepted,
        )
    }

    pub(crate) fn ready(&self, slot: usize, position: usize) -> bool {
        self.live
            .get(slot)
            .is_some_and(|context| context.ready(position))
    }

    fn record(
        &mut self,
        model: &mut Qwen38Decode,
        layout: &VerificationLayout<'_>,
        replay: Replay,
    ) -> Result<Q35Graph> {
        let draft_width = if replay == Replay::Draft {
            1_u16 << layout.spans().len()
        } else {
            0
        };
        if draft_width & !self.warmed_draft_widths != 0 {
            // Masks of the same width use the same draft GEMM dimensions,
            // cuBLAS workspace, and stream. Warm them once before capture.
            self.propose(model, layout)?;
        }
        model.stream().sync()?;
        self.warmed_draft_widths |= draft_width;
        Q35Graph::begin_capture(model.stream())?;
        let forward = match replay {
            Replay::Draft => self.forward(model, layout),
            Replay::TargetStep => {
                model.forward_verifications(layout, &mut self.scratch, Some(&mut self.features))
            }
        };
        let graph = Q35Graph::end_capture(model.stream());
        forward?;
        graph
    }

    fn launch(
        &mut self,
        model: &mut Qwen38Decode,
        layout: &VerificationLayout<'_>,
        replay: Replay,
    ) -> Result<()> {
        ensure!(
            layout
                .spans()
                .last()
                .is_some_and(|span| span.slot < self.live.len())
                && layout
                    .spans()
                    .windows(2)
                    .all(|pair| pair[0].slot < pair[1].slot),
            "Qwen replay requires live slots in ascending order"
        );
        let mut key = slot_mask(layout);
        if replay == Replay::Draft {
            key |= SPECULATIVE_GRAPH;
        }
        if layout.uses_overlap() {
            key |= OVERLAP_GRAPH;
        }
        if !self.graphs.contains_key(&key) {
            let graph = self.record(model, layout, replay)?;
            self.graphs.insert(key, graph);
        }
        self.graphs
            .get(&key)
            .context("missing Qwen replay graph")?
            .launch(model.stream())
    }

    /// Advance one input per slot with the same arithmetic as the speculative verifier.
    pub(crate) fn target_step(
        &mut self,
        model: &mut Qwen38Decode,
        chunks: &[AttentionChunk<'_>],
        tokens: &[u32],
    ) -> Result<&Q35Buf<u16>> {
        let layout = VerificationLayout::new(chunks)?;
        ensure!(
            chunks.iter().all(|chunk| chunk.rows() == 1),
            "invalid target step"
        );
        model.stage_verifications(&layout, &mut self.scratch, tokens)?;
        self.launch(model, &layout, Replay::TargetStep)?;
        model.commit_verifications(
            &layout,
            &[1; QWEN38_MAX_SLOTS][..chunks.len()],
            &self.scratch.updates,
        )?;
        Ok(&self.scratch.logits)
    }

    fn propose(&mut self, model: &Qwen38Decode, layout: &VerificationLayout<'_>) -> Result<()> {
        for row in 0..layout.spans().len() {
            self.draft
                .stage_device(&self.anchors, &self.positions, row, model.stream())?;
        }
        let mask = slot_mask(layout);
        let mut contexts = self
            .live
            .iter_mut()
            .enumerate()
            .filter_map(|(slot, context)| (mask & (1 << slot) != 0).then_some(context))
            .collect::<Vec<_>>();
        self.draft.forward_requests(&mut contexts, model)
    }

    fn forward(&mut self, model: &mut Qwen38Decode, layout: &VerificationLayout<'_>) -> Result<()> {
        self.propose(model, layout)?;
        self.draft.plan_forks(
            &self.positions,
            layout.spans().len(),
            PRIMARY_ROWS,
            DFlashForkOutput {
                tokens: &mut self.scratch.tokens,
                lengths: &mut self.scratch.lengths,
                ancestors: &mut self.scratch.ancestors,
            },
            model.stream(),
        )?;
        model.forward_verifications(layout, &mut self.scratch, Some(&mut self.features))?;
        // SAFETY: The validated layout fits the verifier's logits and sampling buffers.
        // Each row has a disjoint output word and scratch for all SMs.
        let code = unsafe {
            ffi::qwen38_argmax_bf16_rows(
                self.scratch.logits.as_ptr(),
                self.sample_stripe_values.as_mut_ptr(),
                self.sample_stripe_ids.as_mut_ptr(),
                self.sampled.as_mut_ptr(),
                i32::try_from(VOCAB_SIZE)?,
                i32::try_from(layout.rows)?,
                model.stream().raw(),
            )
        };
        check_cuda(code, "sample target verification")
    }

    /// Verify one block per slot using the worker's stable full-context page table.
    /// Supply chunks in slot order for graph reuse.
    pub(crate) fn score(
        &mut self,
        model: &mut Qwen38Decode,
        chunks: &[AttentionChunk<'_>],
        anchors: &[u32],
    ) -> Result<[ScoredSuffix; QWEN38_MAX_SLOTS]> {
        let layout = VerificationLayout::new(chunks)?.with_forks(PRIMARY_ROWS, FORK_ROWS)?;
        ensure!(
            chunks.len() == anchors.len() && layout.rows <= self.scratch.tokens.len(),
            "invalid draft verification batch"
        );
        layout.validate_arena(model.rows, model.pages, model.positions)?;
        let vocab = u32::try_from(VOCAB_SIZE)?;
        let mut positions = [0; QWEN38_MAX_SLOTS];
        for ((word, chunk), &anchor) in positions.iter_mut().zip(chunks).zip(anchors) {
            ensure!(
                chunk.rows() == WIDTH && self.ready(chunk.slot(), chunk.prefix()) && anchor < vocab,
                "invalid draft anchor or verification position"
            );
            *word = i32::try_from(chunk.prefix())?;
        }
        let stream = model.stream();
        self.anchors.copy_from_host(anchors, stream)?;
        self.positions
            .copy_from_host(&positions[..chunks.len()], stream)?;
        layout.stage(&mut self.scratch.lengths, stream)?;
        self.launch(model, &layout, Replay::Draft)?;
        self.read_scores(&layout, model.stream())
    }

    fn read_scores(
        &mut self,
        layout: &VerificationLayout<'_>,
        stream: &Q35Stream,
    ) -> Result<[ScoredSuffix; QWEN38_MAX_SLOTS]> {
        let mut samples = [0_i32; QWEN38_VERIFICATION_ROWS];
        let mut drafted = [0_u32; QWEN38_VERIFICATION_ROWS];
        let mut ancestors = [0_i32; QWEN38_MAX_SLOTS];
        let rows = layout.rows;
        self.scratch
            .ancestors
            .copy_to_host(&mut ancestors[..layout.spans().len()], stream)?;
        self.sampled.copy_to_host(&mut samples[..rows], stream)?;
        self.scratch
            .tokens
            .copy_to_host(&mut drafted[..rows], stream)?;
        stream.sync()?;
        ensure!(
            samples[..rows].iter().all(|&id| id >= 0),
            "negative verified sample ID"
        );
        let mut result = [ScoredSuffix::default(); QWEN38_MAX_SLOTS];
        self.selected_ancestors.fill(0);
        for (index, ((result, sample), proposals)) in result
            .iter_mut()
            .zip(samples[..rows].as_chunks::<WIDTH>().0)
            .zip(drafted[..rows].as_chunks::<WIDTH>().0)
            .enumerate()
        {
            let ids = sample.map(i32::cast_unsigned);
            *result = score_path(&ids[..PRIMARY_ROWS], &proposals[..PRIMARY_ROWS]);
            let shared = usize::try_from(ancestors[index])?;
            ensure!(
                (1..PRIMARY_ROWS).contains(&shared),
                "invalid DFlash2 ancestor count"
            );
            if result.count < shared {
                continue;
            }
            let end = shared + FORK_ROWS;
            let mut fork_ids = ids;
            let mut fork_inputs = *proposals;
            fork_ids[shared..end].copy_from_slice(&ids[PRIMARY_ROWS..]);
            fork_inputs[shared..end].copy_from_slice(&proposals[PRIMARY_ROWS..]);
            let alternate = score_path(&fork_ids[..end], &fork_inputs[..end]);
            if alternate.count > result.count {
                self.selected_ancestors[index] = shared;
                *result = alternate;
            }
        }
        Ok(result)
    }

    pub(crate) fn commit(
        &mut self,
        model: &mut Qwen38Decode,
        chunks: &[AttentionChunk<'_>],
        counts: &[usize],
    ) -> Result<()> {
        let layout = VerificationLayout::new(chunks)?.with_forks(PRIMARY_ROWS, FORK_ROWS)?;
        model.commit_forks(
            &layout,
            counts,
            &self.selected_ancestors,
            &self.scratch.updates,
        )?;
        let batch = self.draft.can_batch_contexts()
            && counts.iter().filter(|&&count| count != 0).count() > 1;
        let mut updates = [DFlash2ContextUpdate::default(); QWEN38_MAX_SLOTS];
        let mut pending = 0;
        let mut offset = 0;
        let stream = model.stream();
        for (request, ((chunk, span), &count)) in
            chunks.iter().zip(layout.spans()).zip(counts).enumerate()
        {
            if count == 0 {
                continue;
            }
            let ancestor = self.selected_ancestors[request];
            if !batch && ancestor == 0 {
                self.append(
                    model,
                    span.slot,
                    chunk.prefix(),
                    span.offset..span.offset + span.rows,
                    count,
                )?;
                continue;
            }
            let features = &mut self.committed_features;
            let rows = if ancestor == 0 { span.rows } else { count };
            let primary = if ancestor == 0 { rows } else { ancestor };
            features.copy_rows(&self.features, span.offset, primary, offset, stream)?;
            if ancestor != 0 {
                features.copy_rows(
                    &self.features,
                    span.offset + span.rows,
                    count - ancestor,
                    offset + ancestor,
                    stream,
                )?;
            }
            if batch {
                updates[pending] = DFlash2ContextUpdate {
                    slot: span.slot,
                    position: chunk.prefix(),
                    rows,
                    accepted: count,
                };
                pending += 1;
                offset += rows;
            } else {
                self.draft.append_context_rows(
                    &mut self.live[span.slot],
                    model,
                    chunk.prefix(),
                    features.data(),
                    0..rows,
                    count,
                )?;
            }
        }
        if batch {
            self.draft.append_context_batch(
                &mut self.live,
                self.committed_features.data(),
                &updates[..pending],
                model,
            )?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn captured_graphs(&self) -> usize {
        self.graphs.len()
    }

    #[cfg(test)]
    pub(super) fn selected_ancestor(&self) -> usize {
        self.selected_ancestors[0]
    }
}

fn score_path(samples: &[u32], proposals: &[u32]) -> ScoredSuffix {
    let count = 1 + proposals[1..]
        .iter()
        .zip(samples)
        .take_while(|&(a, b)| a == b)
        .count();
    let mut ids = [0; WIDTH];
    ids[..samples.len()].copy_from_slice(samples);
    ScoredSuffix { ids, count }
}
