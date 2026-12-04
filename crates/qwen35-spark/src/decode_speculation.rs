//! Greedy drafts with shared target verification across ready requests.

use std::{collections::HashMap, ops::Range};

use ds_config::hw::SM_COUNT;

use super::{
    AttentionChunk, Context, DFlash2Features, Q35Buf, Q35Stream, Qwen38Decode,
    Qwen38VerificationScratch, Result, VOCAB_SIZE, VerificationLayout, ensure,
};
use crate::{
    QWEN38_MAX_SLOTS, QWEN38_PREFILL_CHUNK_ROWS, QWEN38_VERIFICATION_ROWS,
    attention::{AttentionBatch, TREE_NODES, TreeMetadata, VerificationMode},
    cuda::{Q35Graph, check_cuda, ffi},
    decode::{GroupedPromptScratch, PrefillCheckpoint, PromptOutput, Qwen38PromptScratch},
    dflash2::{DFlash2Context, DFlash2ContextUpdate, DFlash2Draft, DFlashForkOutput, DRAFT_TOKENS},
};

const WIDTH: usize = DRAFT_TOKENS + 1;
const FORK_ROWS: usize = 2;
const PRIMARY_ROWS: usize = WIDTH - FORK_ROWS;
const SPECULATIVE_GRAPH: u16 = 1 << QWEN38_MAX_SLOTS;
const OVERLAP_GRAPH: u16 = SPECULATIVE_GRAPH << 1;
const TREE_GRAPH: u16 = OVERLAP_GRAPH << 1;
const STARTUP_GRAPH_SLOTS: usize = 4;
const INTERLEAVED_GRAPH: u16 = TREE_GRAPH << 1;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Replay {
    TargetStep,
    Draft,
    Tree,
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
    startup_graphs: HashMap<u16, Q35Graph>,
    peak_demand: usize,
    pub(crate) startup_replays: u64,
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
    greedy_head_peaks: Option<Q35Buf<u32>>,
    committed_features: DFlash2Features,
    selected_ancestors: [usize; QWEN38_MAX_SLOTS],
    tree: Option<TreeWorkspace>,
}

struct TreeWorkspace {
    parents: Q35Buf<i32>,
    lineage: Q35Buf<i32>,
    path: [usize; WIDTH],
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
        let tree = (model.verification_mode == VerificationMode::Tree)
            .then(|| -> Result<TreeWorkspace> {
                Ok(TreeWorkspace {
                    parents: Q35Buf::alloc(TREE_NODES)?,
                    lineage: Q35Buf::alloc(TREE_NODES * crate::attention::MAX_TREE_LINEAGE)?,
                    path: [0; WIDTH],
                })
            })
            .transpose()?;
        let capacity = (WIDTH * slots).max(if tree.is_some() { TREE_NODES } else { 0 });
        Ok(Self {
            graphs: HashMap::new(),
            startup_graphs: HashMap::new(),
            peak_demand: 0,
            startup_replays: 0,
            warmed_draft_widths: 0,
            live: contexts()?,
            saved: contexts()?,
            saved_prompt: Vec::new(),
            draft,
            features: DFlash2Features::alloc(QWEN38_PREFILL_CHUNK_ROWS)?,
            scratch: model.verification_scratch(capacity)?,
            anchors: Q35Buf::alloc(slots)?,
            positions: Q35Buf::alloc(slots)?,
            sampled: Q35Buf::alloc(capacity)?,
            sample_stripe_values: Q35Buf::alloc(capacity * SM_COUNT)?,
            sample_stripe_ids: Q35Buf::alloc(capacity * SM_COUNT)?,
            greedy_head_peaks: std::env::var_os("QWEN38_EXPERIMENT_GREEDY_HEAD")
                .is_some_and(|value| value == "1")
                .then(|| Q35Buf::alloc(capacity * (VOCAB_SIZE / crate::nvfp4::GREEDY_HEAD_TILE)))
                .transpose()?,
            committed_features: DFlash2Features::alloc(WIDTH * slots)?,
            selected_ancestors: [0; QWEN38_MAX_SLOTS],
            tree,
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

    pub(crate) fn prefill_group(
        &mut self,
        model: &mut Qwen38Decode,
        chunks: &[AttentionChunk<'_>],
        tokens: &[u32],
        single: &mut Qwen38PromptScratch,
        group: &mut GroupedPromptScratch,
    ) -> Result<()> {
        model.prefill_group(chunks, tokens, single, group, Some(&mut self.features))?;
        let mut start = 0;
        for chunk in chunks {
            let end = start + chunk.rows();
            self.append(
                model,
                chunk.slot(),
                chunk.prefix(),
                start..end,
                chunk.rows(),
            )?;
            start = end;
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

    pub(crate) fn observe_demand(&mut self, demand: usize) {
        self.peak_demand = if demand == 0 { 0 } else { self.peak_demand.max(demand) };
    }

    pub(crate) fn four_request_burst(&self) -> bool {
        self.peak_demand == STARTUP_GRAPH_SLOTS
    }

    pub(crate) fn prepare_startup_graphs(
        &mut self,
        model: &mut Qwen38Decode,
        batch: &AttentionBatch,
    ) -> Result<()> {
        if self.live.len() < STARTUP_GRAPH_SLOTS {
            return Ok(());
        }
        for mask in 1_u16..(1_u16 << STARTUP_GRAPH_SLOTS) {
            let chunks = (0..STARTUP_GRAPH_SLOTS)
                .filter(|&slot| mask & (1 << slot) != 0)
                .map(|slot| AttentionChunk::new(batch, slot, 0, WIDTH))
                .collect::<Result<Vec<_>>>()?;
            let layout = VerificationLayout::new(&chunks)?.with_forks(PRIMARY_ROWS, FORK_ROWS)?;
            ensure!(layout.uses_overlap(), "startup forks require short-context verification");
            let count = chunks.len();
            if batch.interleaved_verification && !layout.uses_interleaving() {
                continue;
            }
            let stream = model.stream();
            // Warm the draft GEMM with empty contexts. Capture records the
            // state-changing target nodes without executing them.
            self.anchors.copy_from_host(&[0; STARTUP_GRAPH_SLOTS][..count], stream)?;
            self.positions.copy_from_host(&[0; STARTUP_GRAPH_SLOTS][..count], stream)?;
            layout.stage(&mut self.scratch.lengths, stream)?;
            let graph = self.record(model, &layout, Replay::Draft)?;
            let mut key = mask | SPECULATIVE_GRAPH | OVERLAP_GRAPH;
            if layout.uses_interleaving() {
                key |= INTERLEAVED_GRAPH;
            }
            self.startup_graphs.insert(key, graph);
        }
        // Retain first-use warm-up for bursts that use lazy capture.
        self.warmed_draft_widths = 0;
        Ok(())
    }

    fn record(
        &mut self,
        model: &mut Qwen38Decode,
        layout: &VerificationLayout<'_>,
        replay: Replay,
    ) -> Result<Q35Graph> {
        let draft_width = if replay == Replay::TargetStep {
            0
        } else {
            1_u16 << layout.spans().len()
        };
        if draft_width & !self.warmed_draft_widths != 0 {
            self.propose(model, layout)?;
        }
        model.stream().sync()?;
        self.warmed_draft_widths |= draft_width;
        Q35Graph::begin_capture(model.stream())?;
        let forward = match replay {
            Replay::Draft => self.forward(model, layout),
            Replay::Tree => self.forward_tree(model, layout),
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
        match replay {
            Replay::Draft => key |= SPECULATIVE_GRAPH,
            Replay::Tree => key |= TREE_GRAPH,
            Replay::TargetStep => (),
        }
        if replay != Replay::Tree && layout.uses_overlap() {
            key |= OVERLAP_GRAPH;
        }
        if replay == Replay::Draft && layout.uses_interleaving() {
            key |= INTERLEAVED_GRAPH;
        }
        if self.four_request_burst()
            && !self.graphs.contains_key(&key)
            && let Some(graph) = self.startup_graphs.get(&key)
        {
            graph.launch(model.stream())?;
            self.warmed_draft_widths |= 1_u16 << layout.spans().len();
            self.startup_replays += 1;
            return Ok(());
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
        self.verify_and_sample(model, layout, Replay::Draft)
    }

    fn forward_tree(
        &mut self,
        model: &mut Qwen38Decode,
        layout: &VerificationLayout<'_>,
    ) -> Result<()> {
        self.propose(model, layout)?;
        let tree = self.tree.as_mut().context("missing tree workspace")?;
        self.draft.plan_tree(
            &self.positions,
            &mut self.scratch.tokens,
            &mut self.scratch.lengths,
            &mut tree.parents,
            &mut tree.lineage,
            model.stream(),
        )?;
        self.verify_and_sample(model, layout, Replay::Tree)
    }

    fn verify_and_sample(
        &mut self,
        model: &mut Qwen38Decode,
        layout: &VerificationLayout<'_>,
        replay: Replay,
    ) -> Result<()> {
        let tree = if replay == Replay::Tree {
            let tree = self.tree.as_ref().context("missing tree workspace")?;
            Some(TreeMetadata {
                parents: &tree.parents,
                lineage: &tree.lineage,
            })
        } else {
            None
        };
        if let Some(peaks) = &mut self.greedy_head_peaks
            && (17..=64).contains(&layout.rows)
        {
            return model.forward_verifications_to(
                layout,
                &mut self.scratch,
                Some(&mut self.features),
                tree,
                Some((peaks, &mut self.sampled)),
            );
        }
        model.forward_verifications_with_tree(
            layout,
            &mut self.scratch,
            Some(&mut self.features),
            tree,
        )?;
        self.sample_layout(model, layout)
    }

    fn sample_layout(
        &mut self,
        model: &Qwen38Decode,
        layout: &VerificationLayout<'_>,
    ) -> Result<()> {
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

    pub(crate) fn score_tree(
        &mut self,
        model: &mut Qwen38Decode,
        chunks: &[AttentionChunk<'_>],
        anchor: u32,
    ) -> Result<[ScoredSuffix; QWEN38_MAX_SLOTS]> {
        let layout = VerificationLayout::new_tree(chunks)?;
        layout.validate_arena(model.rows, model.pages, model.positions)?;
        ensure!(
            chunks.len() == 1
                && chunks[0].rows() == TREE_NODES
                && self.ready(chunks[0].slot(), chunks[0].prefix())
                && usize::try_from(anchor)? < VOCAB_SIZE,
            "invalid single-request DFlash2 tree"
        );
        let stream = model.stream();
        self.anchors.copy_from_host(&[anchor], stream)?;
        self.positions
            .copy_from_host(&[i32::try_from(chunks[0].prefix())?], stream)?;
        self.launch(model, &layout, Replay::Tree)?;
        let mut samples = [0i32; TREE_NODES];
        let mut tokens = [0u32; TREE_NODES];
        let mut parents = [0i32; TREE_NODES];
        let stream = model.stream();
        self.sampled.copy_to_host(&mut samples, stream)?;
        self.scratch.tokens.copy_to_host(&mut tokens, stream)?;
        let tree = self.tree.as_mut().context("missing tree workspace")?;
        tree.parents.copy_to_host(&mut parents, stream)?;
        stream.sync()?;
        ensure!(
            parents[0] == -1
                && parents
                    .iter()
                    .enumerate()
                    .skip(1)
                    .all(|(row, &parent)| usize::try_from(parent).is_ok_and(|parent| parent < row))
                && samples.iter().all(|&sample| sample >= 0),
            "invalid verified DFlash2 tree ancestry"
        );
        let mut row = 0;
        let mut out = [ScoredSuffix::default(); QWEN38_MAX_SLOTS];
        let result = &mut out[0];
        for step in 0..WIDTH {
            tree.path[step] = row;
            let sample = samples[row].cast_unsigned();
            result.ids[step] = sample;
            result.count = step + 1;
            let Some(next) = (row + 1..TREE_NODES).find(|&child| {
                usize::try_from(parents[child]).ok() == Some(row) && tokens[child] == sample
            }) else {
                break;
            };
            row = next;
        }
        Ok(out)
    }

    pub(crate) fn commit_tree(
        &mut self,
        model: &mut Qwen38Decode,
        chunks: &[AttentionChunk<'_>],
        count: usize,
    ) -> Result<()> {
        let layout = VerificationLayout::new_tree(chunks)?;
        let tree = self.tree.as_ref().context("missing tree workspace")?;
        let path = tree
            .path
            .get(..count)
            .context("invalid accepted tree path")?;
        model.commit_tree(&layout, path, &self.scratch.updates)?;
        if count != 0 {
            for (position, &row) in path.iter().enumerate() {
                self.committed_features.copy_rows(
                    &self.features,
                    row,
                    1,
                    position,
                    model.stream(),
                )?;
            }
            let span = &layout.spans()[0];
            self.draft.append_context_rows(
                &mut self.live[span.slot],
                model,
                chunks[0].prefix(),
                self.committed_features.data(),
                0..count,
                count,
            )?;
        }
        Ok(())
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
