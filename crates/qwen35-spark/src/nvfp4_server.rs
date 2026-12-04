//! Chunked prompt execution and packed decode for the NVIDIA Qwen checkpoint.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use ds_config::qwen35::{CONTEXT_LENGTH, VOCAB_SIZE};

use crate::attention::{
    AttentionBatch, AttentionChunk, AttentionRow, PAGE_TOKENS, VerificationMode, same_prefill_partition,
};
use crate::cuda::{Q35Buf, Q35Graph, Q35Stream, check_cuda, ffi};
use crate::decode::{
    DraftPrefix, GroupedPromptScratch, MAX_GROUPED_TAIL_ROWS, MAX_GROUPED_TAILS,
    MIN_GROUPED_TAIL_ROWS, PrefillCheckpoint, PromptOutput, Qwen38Decode, Qwen38PrefixState,
    Qwen38PromptScratch, Qwen38Speculation,
};
use crate::dflash2::DRAFT_TOKENS;
use crate::engine::{
    EngineEvent, EngineMetrics, FinishReason, RequestTimings, SamplingParams,
    build_top_kp_from_topk, sample_from_dist,
};
use crate::gdn::{GdnSlotMap, PREFILL_TILE_ROWS};
use crate::server::{self, GenerationEvents, ServerConfig, ServingConfig, ServingEngine};
use crate::tokenizer::Qwen35Tokenizer;
use crate::{QWEN38_MAX_SLOTS, QWEN38_PREFILL_CHUNK_ROWS};

/// Advertised ID for the fixed NVIDIA checkpoint.
pub const MODEL_ID: &str = "nvidia/Qwen3.8-27B-NVFP4";
/// Full-context slots used by the `DFlash2` CLI when no count is specified.
pub const DEFAULT_DFLASH2_SLOTS: usize = QWEN38_MAX_SLOTS;
const CHUNK: usize = QWEN38_PREFILL_CHUNK_ROWS;
// Keep the packed projection path and the 32-thread RMS reduction of a full tile.
const MIN_CHECKPOINT_SUFFIX: usize = 17;
const VERIFICATION_WIDTH: usize = DRAFT_TOKENS + 1;
// Restrict the wider verifier to the short-context region. Beyond it the
// normal fork continues to serve the full configured context.
const TREE_PREFIX_LIMIT: usize = 32_768;
const TREE_IDLE_COOLDOWN: Duration = Duration::from_secs(2);
const PAGES_PER_SLOT: usize = CONTEXT_LENGTH.div_ceil(PAGE_TOKENS);
const GPU_TOP_K: i32 = 64;

/// Serve the fixed NVIDIA Qwen checkpoint with its full text context per slot.
///
/// # Errors
/// Returns an error if the port cannot bind, the checkpoint or allocation is
/// incompatible, or the worker cannot start.
pub fn run_server(config: ServerConfig, max_slots: usize) -> Result<()> {
    serve(config, max_slots, DecodeMode::Packed)
}

/// Serve with the pinned `DFlash2` draft for eligible greedy requests.
/// # Errors
/// Returns an error if either checkpoint cannot load or the server cannot start.
pub fn run_server_with_dflash2(config: ServerConfig, max_slots: usize) -> Result<()> {
    serve(config, max_slots, DecodeMode::Speculative { tree: false })
}

/// Serve with the experimental single-request `DFlash2` verification tree.
///
/// # Errors
/// Returns an error if either checkpoint cannot load or the server cannot start.
pub fn run_server_with_dflash2_tree(config: ServerConfig, max_slots: usize) -> Result<()> {
    serve(config, max_slots, DecodeMode::Speculative { tree: true })
}

#[derive(Clone, Copy)]
enum DecodeMode {
    Packed,
    Speculative { tree: bool },
}

fn serve(mut config: ServerConfig, max_slots: usize, mode: DecodeMode) -> Result<()> {
    let listener = server::bind(&config)?;
    config.model_id = MODEL_ID.to_string();
    server::serve(
        &listener,
        Box::new(Handle::load(max_slots, mode)?),
        config.model_id,
    );
    Ok(())
}

struct Request {
    prompt: Vec<u32>,
    sampling: SamplingParams,
    events: Sender<EngineEvent>,
    cancelled: Arc<AtomicBool>,
}

enum Command {
    Submit(Request),
    Shutdown,
}

struct Handle {
    command: Sender<Command>,
    tokenizer: Arc<Qwen35Tokenizer>,
    metrics: Arc<EngineMetrics>,
    mode: DecodeMode,
    boot_ms: f64,
    thread: Option<JoinHandle<()>>,
}

impl Handle {
    fn load(max_slots: usize, mode: DecodeMode) -> Result<Self> {
        let limit = match mode {
            DecodeMode::Packed => crate::engine::MAX_DECODE_BATCH,
            DecodeMode::Speculative { .. } => QWEN38_MAX_SLOTS,
        };
        ensure!(
            (1..=limit).contains(&max_slots),
            "NVIDIA Qwen needs 1..={limit} request slots"
        );
        let started = Instant::now();
        let model = ds_config::require_qwen38_nvfp4()?;
        let tokenizer = Arc::new(Qwen35Tokenizer::from_hf_checkpoint(&model)?);
        let worker_tokenizer = Arc::clone(&tokenizer);
        let metrics = Arc::new(EngineMetrics::default());
        let worker_metrics = Arc::clone(&metrics);
        let (command, receiver) = mpsc::channel();
        let (ready, startup) = mpsc::sync_channel(1);
        let thread = thread::Builder::new()
            .name("qwen38-nvfp4".into())
            .spawn(move || {
                // Keep the CUDA stream and its cuBLAS handles on their owning thread.
                let mut worker = match Worker::load(max_slots, worker_tokenizer, mode) {
                    Ok(worker) => worker,
                    Err(err) => {
                        let _ = ready.send(Err(err));
                        return;
                    }
                };
                if ready.send(Ok(())).is_err() {
                    return;
                }
                if let Err(err) = worker.run(&receiver, &worker_metrics) {
                    worker.fail_requests(&receiver, &format!("{err:#}"));
                }
            })?;
        startup
            .recv()
            .context("NVIDIA Qwen worker exited during startup")??;
        Ok(Self {
            command,
            tokenizer,
            metrics,
            mode,
            boot_ms: milliseconds(started),
            thread: Some(thread),
        })
    }
}

impl ServingEngine for Handle {
    fn serving_config(&self) -> ServingConfig {
        ServingConfig {
            mode: match self.mode {
                DecodeMode::Packed => "qwen38_nvfp4",
                DecodeMode::Speculative { tree: false } => "qwen38_nvfp4_dflash2",
                DecodeMode::Speculative { tree: true } => "qwen38_nvfp4_dflash2_tree",
            },
            context_length: CONTEXT_LENGTH,
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            default_effort: "xhigh",
            reject_over_context: true,
        }
    }

    fn tokenizer(&self) -> Arc<Qwen35Tokenizer> {
        Arc::clone(&self.tokenizer)
    }

    fn metrics(&self) -> &EngineMetrics {
        &self.metrics
    }

    fn boot_ms(&self) -> f64 {
        self.boot_ms
    }

    fn submit(&self, prompt: Vec<u32>, sampling: SamplingParams) -> Result<GenerationEvents> {
        ensure!(
            !prompt.is_empty()
                && sampling.max_tokens > 0
                && prompt.len().saturating_add(sampling.max_tokens) <= CONTEXT_LENGTH,
            "NVIDIA Qwen request exceeds its {CONTEXT_LENGTH}-token context or has no tokens"
        );
        ensure!(
            sampling.temperature.is_finite()
                && sampling.top_p.is_finite()
                && sampling.top_p > 0.0
                && sampling.top_p <= 1.0,
            "invalid NVIDIA Qwen sampling parameters"
        );
        let (events, receiver) = mpsc::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        self.command
            .send(Command::Submit(Request {
                prompt,
                sampling,
                events,
                cancelled: Arc::clone(&cancelled),
            }))
            .context("NVIDIA Qwen scheduler stopped")?;
        Ok(GenerationEvents::new(receiver, Some(cancelled)))
    }

    fn alive(&self) -> bool {
        self.thread
            .as_ref()
            .is_some_and(|thread| !thread.is_finished())
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        let _ = self.command.send(Command::Shutdown);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

struct Job {
    request: Request,
    position: usize,
    cached: usize,
    started: Instant,
    prompt_ms: f64,
    decode_started: Option<Instant>,
    next: Option<u32>,
    emitted: usize,
}

#[derive(Clone, Copy)]
enum SnapshotAction {
    Keep,
    Replace,
}

impl Job {
    fn can_group_tail(&self, position: usize) -> bool {
        let end = self.request.prompt.len();
        self.next.is_none()
            && !self.request.cancelled.load(Ordering::Relaxed)
            && position > 0
            && end / PREFILL_TILE_ROWS * PREFILL_TILE_ROWS <= position
            && (MIN_GROUPED_TAIL_ROWS..=MAX_GROUPED_TAIL_ROWS)
                .contains(&end.saturating_sub(position))
    }

    fn can_verify_draft(&self) -> bool {
        self.position <= CONTEXT_LENGTH - VERIFICATION_WIDTH
            && self.request.sampling.temperature == 0.0
            && self.request.sampling.max_tokens.saturating_sub(self.emitted) > 1
    }

    fn chunk_end(&self) -> usize {
        ((self.position / CHUNK + 1) * CHUNK).min(self.request.prompt.len())
    }

    fn snapshot_action(&self, end: usize) -> SnapshotAction {
        let remaining = self.request.prompt.len() - end;
        if end.is_multiple_of(PAGE_TOKENS) && (1..=CHUNK).contains(&remaining) {
            SnapshotAction::Replace
        } else {
            SnapshotAction::Keep
        }
    }

    fn send(&self, event: EngineEvent) -> bool {
        self.request.events.send(event).is_ok()
    }

    fn accept(&mut self, token: u32, tokenizer: &Qwen35Tokenizer, metrics: &EngineMetrics) -> bool {
        if tokenizer.is_eog(token) {
            self.finish(FinishReason::Stop);
            return false;
        }
        if !self.send(EngineEvent::Token(token)) {
            return false;
        }
        let keep = self.record_token(token);
        metrics
            .generated_tokens_total
            .fetch_add(1, Ordering::Relaxed);
        if !keep {
            self.finish(FinishReason::Length);
        }
        keep
    }

    fn record_token(&mut self, token: u32) -> bool {
        self.emitted += 1;
        self.next = Some(token);
        self.emitted < self.request.sampling.max_tokens
    }

    fn finish(&self, finish_reason: FinishReason) {
        let _ = self.send(EngineEvent::Done {
            finish_reason,
            timings: RequestTimings {
                prompt_n: self.request.prompt.len() - self.cached,
                cache_n: self.cached,
                prompt_ms: self.prompt_ms,
                predicted_n: self.emitted,
                predicted_ms: self.decode_started.map_or(0.0, milliseconds),
            },
        });
    }

    fn sample_parameters(&self) -> (&SamplingParams, u64) {
        let sampling = &self.request.sampling;
        (
            sampling,
            sampling
                .seed
                .wrapping_add(u64::try_from(self.emitted).unwrap_or(0)),
        )
    }
}

// Reduction classes measured on the fixed GB10 with the pinned cuBLAS build.
fn ba_reduction_class(rows: usize) -> Option<u8> {
    Some(match rows {
        64..=114 => 0,
        115..=160 => 1,
        161..=320 => 2,
        321..=352 => 3,
        353..=424 => 4,
        425..=457 | 555..=896 => 5,
        458..=554 => 6,
        897..=1696 => 7,
        1697..=2048 => 8,
        _ => return None,
    })
}

pub(crate) fn can_resume_prompt_checkpoint(
    checkpoint: usize,
    previous_end: usize,
    next_prompt_end: usize,
) -> bool {
    if previous_end == 0
        || checkpoint > previous_end
        || !checkpoint.is_multiple_of(PREFILL_TILE_ROWS)
    {
        return false;
    }
    let start = (previous_end - 1) / CHUNK * CHUNK;
    let next_end = next_prompt_end.min(start + CHUNK);
    if checkpoint <= start || next_end.saturating_sub(checkpoint) < MIN_CHECKPOINT_SUFFIX {
        return false;
    }
    ba_reduction_class(previous_end - start).is_some_and(|class| {
        ba_reduction_class(next_end - start) == Some(class)
            && same_prefill_partition(start, previous_end, next_end)
    })
}

#[derive(Default)]
struct PromptCheckpoint {
    tokens: Vec<u32>,
    shape_end: usize,
}

impl PromptCheckpoint {
    fn record(&mut self, tokens: &[u32], shape_end: usize) {
        self.tokens.clear();
        self.tokens.extend_from_slice(tokens);
        self.shape_end = shape_end;
    }

    fn reusable_for(&self, prompt: &[u32]) -> bool {
        can_resume_prompt_checkpoint(self.tokens.len(), self.shape_end, prompt.len())
            && prompt.starts_with(&self.tokens)
    }
}

#[derive(Default)]
struct Slot {
    prefix: Vec<u32>,
    checkpoint: PromptCheckpoint,
    job: Option<Job>,
}

impl Slot {
    fn reusable(&self, prompt: &[u32]) -> usize {
        let checkpoint = self.checkpoint.tokens.len();
        if checkpoint > self.prefix.len() && self.checkpoint.reusable_for(prompt) {
            checkpoint
        } else if self.prefix.len() < prompt.len() && prompt.starts_with(&self.prefix) {
            self.prefix.len()
        } else {
            0
        }
    }

    fn start(&mut self, request: Request) -> usize {
        let cached = self.reusable(&request.prompt);
        if cached != self.checkpoint.tokens.len() {
            self.checkpoint.record(&[], 0);
        }
        if cached == 0 {
            self.prefix.clear();
        }
        self.job = Some(Job {
            request,
            position: cached,
            cached,
            started: Instant::now(),
            prompt_ms: 0.0,
            decode_started: None,
            next: None,
            emitted: 0,
        });
        cached
    }

    fn commit_chunk(&mut self, end: usize, snapshot: SnapshotAction) -> Result<&mut Job> {
        let job = self.job.as_mut().context("selected prefill job")?;
        job.position = end;
        if matches!(snapshot, SnapshotAction::Replace) {
            self.prefix.clear();
            self.prefix.extend_from_slice(&job.request.prompt[..end]);
        }
        Ok(job)
    }

    fn commit_import(&mut self, end: usize, snapshot: SnapshotAction) -> Result<()> {
        let begin = self
            .job
            .as_ref()
            .context("prefix destination job")?
            .position;
        let job = self.commit_chunk(end, snapshot)?;
        job.cached += end - begin;
        Ok(())
    }
}

fn select_shared_prompt_boundary<'a>(
    slot: &Slot,
    job: &Job,
    peers: impl Iterator<Item = (&'a [u32], bool)>,
) -> Option<usize> {
    let prompt = &job.request.prompt;
    let end = job.chunk_end();
    if end != prompt.len() {
        return None;
    }
    let mut best = None;
    for (peer, is_queued) in peers {
        if is_queued
            && job.position == slot.checkpoint.tokens.len()
            && slot.checkpoint.reusable_for(peer)
        {
            // Prefill only writes the suffix from this boundary, so keep the
            // snapshot and its original reduction shape for the waiting peer.
            return Some(job.position);
        }
        let shared = prompt.iter().zip(peer).take_while(|(a, b)| a == b).count();
        let checkpoint = shared.min(end.saturating_sub(MIN_CHECKPOINT_SUFFIX))
            / PREFILL_TILE_ROWS
            * PREFILL_TILE_ROWS;
        if checkpoint > job.position && can_resume_prompt_checkpoint(checkpoint, end, peer.len()) {
            best = best.max(Some(checkpoint));
        }
    }
    best
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum PrefixState {
    Live,
    Coarse,
    Checkpoint(usize),
}

#[derive(Clone, Copy)]
struct PrefixImport {
    slot: usize,
    end: usize,
    state: PrefixState,
}

fn best_import(slots: &[Slot], index: usize) -> Option<PrefixImport> {
    let job = slots[index].job.as_ref()?;
    if !job.position.is_multiple_of(PAGE_TOKENS) {
        return None;
    }
    let mut best = None;
    let mut longest = job.position;
    for (slot, source) in slots.iter().enumerate() {
        if slot == index {
            continue;
        }
        let mut consider = |candidate: &[u32], state| {
            if candidate.len() > longest
                && candidate.len() < job.request.prompt.len()
                && job.request.prompt.starts_with(candidate)
            {
                longest = candidate.len();
                best = Some(PrefixImport {
                    slot,
                    end: longest,
                    state,
                });
            }
        };
        consider(&source.prefix, PrefixState::Coarse);
        let candidate = &source.checkpoint.tokens;
        let shape_end = source.checkpoint.shape_end;
        if job.position == shape_end.saturating_sub(1) / CHUNK * CHUNK
            && can_resume_prompt_checkpoint(candidate.len(), shape_end, job.request.prompt.len())
        {
            consider(candidate, PrefixState::Checkpoint(shape_end));
        }
        if let Some(active) = &source.job
            && active.next.is_none()
            && active.position < active.request.prompt.len()
            && active.position.is_multiple_of(CHUNK)
        {
            consider(&active.request.prompt[..active.position], PrefixState::Live);
        }
    }
    best
}

fn first_checkpoint_group_tail(
    slots: &[Slot],
    donor: usize,
    next_prefill: usize,
) -> Option<(usize, PrefixImport)> {
    let mut decoders = slots
        .iter()
        .enumerate()
        .filter_map(|(index, slot)| slot.job.as_ref()?.next.map(|_| index));
    if decoders.next() != Some(donor) || decoders.next().is_some() {
        return None;
    }
    let mut tails = (0..slots.len())
        .map(|index| (index + next_prefill) % slots.len())
        .filter_map(|index| {
            let job = slots[index].job.as_ref()?;
            let import = best_import(slots, index)?;
            (import.slot == donor
                && matches!(import.state, PrefixState::Checkpoint(_))
                && job.can_group_tail(import.end))
            .then_some((index, import))
        });
    let first = tails.next()?;
    tails.next().map(|_| first)
}

struct DecodeGraph {
    graph: Q35Graph,
    batch: AttentionBatch,
    _slots: GdnSlotMap,
}

#[derive(Clone, Copy)]
struct MirroredPrefix {
    source: usize,
    end: usize,
}

struct SharedVerifier {
    batch: AttentionBatch,
    prefixes: [Option<MirroredPrefix>; QWEN38_MAX_SLOTS],
}

impl SharedVerifier {
    fn use_interleaving(&self, slots: &[usize], lengths: &[usize]) -> bool {
        if slots.len() != 4 {
            return false;
        }
        let common_minimum = lengths.iter().copied().min().unwrap_or(0) / 2;
        let mut readers = [0; QWEN38_MAX_SLOTS];
        for &slot in slots {
            if let Some(prefix) = self.prefixes[slot]
                && prefix.end >= common_minimum
            {
                readers[prefix.source] += 1;
            }
        }
        readers.iter().enumerate().any(|(source, &count)| {
            count + usize::from(slots.contains(&source)) > slots.len() / 2
        })
    }

    fn invalidate_writes(
        &mut self,
        private: &AttentionBatch,
        slot: usize,
        start: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        for (destination, prefix) in self.prefixes.iter_mut().enumerate() {
            if let Some(saved) = *prefix
                && start < saved.end
                && (destination == slot || saved.source == slot)
            {
                self.batch.mirror_prefix_pages(private, destination, destination, saved.end / PAGE_TOKENS, stream)?;
                *prefix = None;
            }
        }
        Ok(())
    }

    fn mirror_import(
        &mut self,
        private: &AttentionBatch,
        destination: usize,
        source: usize,
        start: usize,
        end: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        let continues_copy = match self.prefixes[destination] {
            Some(saved) => saved.source == source && saved.end == start,
            None => start == 0,
        };
        if !continues_copy {
            return Ok(());
        }
        self.batch.mirror_prefix_pages(private, destination, source, end / PAGE_TOKENS, stream)?;
        self.prefixes[destination] = Some(MirroredPrefix { source, end });
        Ok(())
    }
}

struct Worker {
    // Drop the graphs before releasing the allocations they reference.
    graphs: HashMap<u16, DecodeGraph>,
    speculation: Option<Qwen38Speculation>,
    model: Qwen38Decode,
    prefill: AttentionBatch,
    shared_verifier: Option<SharedVerifier>,
    scratch: Qwen38PromptScratch,
    grouped_prompt: Option<GroupedPromptScratch>,
    snapshots: Qwen38PrefixState,
    prompt_snapshots: Option<Qwen38PrefixState>,
    slots: Vec<Slot>,
    pages: Vec<Vec<usize>>,
    arena_pages: usize,
    tokenizer: Arc<Qwen35Tokenizer>,
    sampler: Sampler,
    queue: VecDeque<Request>,
    next_prefill: usize,
    tree_admission: Option<TreeAdmission>,
}

#[derive(Default)]
struct TreeAdmission {
    overlapped: bool,
    last_overlap_end: Option<Instant>,
}

impl TreeAdmission {
    fn idle(&mut self, now: Instant) {
        if self.overlapped {
            self.last_overlap_end = Some(now);
        }
        self.overlapped = false;
    }

    fn observe(&mut self, active_or_queued: usize) {
        self.overlapped |= active_or_queued > 1;
    }

    fn allows_tree(&self, now: Instant, ready: usize, active: usize, prefix: usize) -> bool {
        ready == 1
            && active == 1
            && prefix <= TREE_PREFIX_LIMIT
            && !self.overlapped
            && self
                .last_overlap_end
                .is_none_or(|end| now.saturating_duration_since(end) >= TREE_IDLE_COOLDOWN)
    }
}

impl Worker {
    fn load(count: usize, tokenizer: Arc<Qwen35Tokenizer>, mode: DecodeMode) -> Result<Self> {
        let arena_pages = count * PAGES_PER_SLOT + 1;
        let tree = matches!(mode, DecodeMode::Speculative { tree: true });
        let verifier = if tree { VerificationMode::Tree } else { VerificationMode::Fork };
        let mut model = Qwen38Decode::load_with_verifier(count, arena_pages, CONTEXT_LENGTH, verifier)?;
        let pages: Vec<Vec<_>> = (0..count)
            .map(|slot| (slot * PAGES_PER_SLOT + 1..=(slot + 1) * PAGES_PER_SLOT).collect())
            .collect();
        let prefill = AttentionBatch::upload(
            &pages
                .iter()
                .map(|pages| page_row(pages))
                .collect::<Vec<_>>(),
            arena_pages,
            CONTEXT_LENGTH,
            model.stream(),
        )?;
        let scratch = model.prompt_scratch(CHUNK)?;
        let grouped_prompt = (count > 1
            && matches!(mode, DecodeMode::Speculative { .. })
            && std::env::var("QWEN38_EXPERIMENT_GROUPED_PREFILL").is_ok_and(|value| value == "1"))
        .then(|| model.grouped_prompt_scratch())
        .transpose()?;
        let snapshots = model.prefix_state()?;
        let sampler = Sampler::new(count)?;
        let mut speculation = match mode {
            DecodeMode::Packed => None,
            DecodeMode::Speculative { .. } => Some(Qwen38Speculation::load(&model, count)?),
        };
        let shared_verifier = if speculation.is_some()
            && count >= 4
            && std::env::var_os("QWEN38_TRIAL_SHARED_VERIFIER").is_some_and(|flag| flag == "1")
        {
            let mut batch = AttentionBatch::upload(
                &pages.iter().map(|pages| page_row(pages)).collect::<Vec<_>>(),
                arena_pages,
                CONTEXT_LENGTH,
                model.stream(),
            )?;
            batch.interleaved_verification = true;
            Some(SharedVerifier {
                batch,
                prefixes: [None; QWEN38_MAX_SLOTS],
            })
        } else {
            None
        };
        if std::env::var_os("QWEN38_EXPERIMENT_PRECAPTURE").is_some_and(|value| value == "1")
            && let Some(draft) = &mut speculation
        {
            draft.prepare_startup_graphs(&mut model, &prefill)?;
            if let Some(shared) = &shared_verifier {
                draft.prepare_startup_graphs(&mut model, &shared.batch)?;
            }
        }
        let draft_bytes = speculation
            .as_ref()
            .map_or(0, Qwen38Speculation::prompt_checkpoint_bytes);
        let prompt_snapshots = model.prompt_checkpoint_state(draft_bytes)?;
        if prompt_snapshots.is_some()
            && let Some(draft) = &mut speculation
        {
            draft.enable_prompt_checkpoints()?;
        }
        model.stream().sync()?;
        Ok(Self {
            graphs: HashMap::new(),
            speculation,
            model,
            prefill,
            shared_verifier,
            scratch,
            grouped_prompt,
            snapshots,
            prompt_snapshots,
            slots: (0..count).map(|_| Slot::default()).collect(),
            pages,
            arena_pages,
            tokenizer,
            sampler,
            queue: VecDeque::new(),
            next_prefill: 0,
            tree_admission: tree.then(TreeAdmission::default),
        })
    }

    fn run(&mut self, rx: &Receiver<Command>, metrics: &EngineMetrics) -> Result<()> {
        loop {
            if self.slots.iter().all(|slot| slot.job.is_none()) && self.queue.is_empty() {
                if let Some(admission) = &mut self.tree_admission {
                    admission.idle(Instant::now());
                }
                if let Some(draft) = &mut self.speculation {
                    draft.observe_demand(0);
                }
                match rx.recv() {
                    Ok(Command::Submit(request)) => self.queue.push_back(request),
                    Ok(Command::Shutdown) | Err(_) => return Ok(()),
                }
            }
            for command in rx.try_iter().take(self.slots.len()) {
                match command {
                    Command::Submit(request) => self.queue.push_back(request),
                    Command::Shutdown => return Ok(()),
                }
            }
            for slot in &mut self.slots {
                if slot
                    .job
                    .as_ref()
                    .is_some_and(|job| job.request.cancelled.load(Ordering::Relaxed))
                {
                    slot.job = None;
                }
            }
            self.admit(metrics)?;
            let active_slots = self.slots.iter().filter(|slot| slot.job.is_some()).count();
            let demand = active_slots + self.queue.len();
            if let Some(admission) = &mut self.tree_admission {
                admission.observe(demand);
            }
            if let Some(draft) = &mut self.speculation {
                draft.observe_demand(demand);
            }
            metrics.active_slots.store(active_slots, Ordering::Relaxed);
            self.advance_prefill(metrics)?;
            self.advance_decode(metrics)?;
        }
    }

    fn admit(&mut self, metrics: &EngineMetrics) -> Result<()> {
        while let Some(request) = self.queue.front() {
            let Some((slot, _)) = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, slot)| slot.job.is_none())
                .map(|(index, slot)| (index, slot.reusable(&request.prompt)))
                .max_by_key(|&(index, cached)| (cached, std::cmp::Reverse(index)))
            else {
                break;
            };
            let request = self.queue.pop_front().context("request queue head")?;
            if request.cancelled.load(Ordering::Relaxed) {
                continue;
            }
            let position = self.slots[slot].start(request);
            // A newly admitted job may overwrite an older slot's cached KV.
            // Restore all affected read mappings before any such writes.
            if let Some(shared) = &mut self.shared_verifier {
                shared.invalidate_writes(&self.prefill, slot, position, self.model.stream())?;
            }
            let prompt_snapshot =
                position != 0 && self.slots[slot].checkpoint.tokens.len() == position;
            if position == 0 {
                self.model.reset_row(slot)?;
            } else {
                let state = if prompt_snapshot {
                    self.prompt_snapshots
                        .as_ref()
                        .context("prompt checkpoint cache is disabled")?
                } else {
                    &self.snapshots
                };
                self.model.restore_prefix(slot, state)?;
            }
            if let Some(draft) = &mut self.speculation {
                if position == 0 {
                    draft.reset(slot)?;
                } else {
                    let prefix = if prompt_snapshot {
                        DraftPrefix::Checkpoint(slot)
                    } else {
                        DraftPrefix::Saved(slot)
                    };
                    draft.import(prefix, slot, position, self.model.stream())?;
                }
            }
            metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    fn advance_prefill(&mut self, metrics: &EngineMetrics) -> Result<()> {
        let count = self.slots.len();
        let Some(index) = (0..count)
            .map(|i| (i + self.next_prefill) % count)
            .find(|&i| {
                self.slots[i]
                    .job
                    .as_ref()
                    .is_some_and(|job| job.next.is_none())
            })
        else {
            return Ok(());
        };
        self.next_prefill = (index + 1) % count;
        if let Some(import) = best_import(&self.slots, index) {
            self.import_prefix(index, import)?;
            if !matches!(import.state, PrefixState::Checkpoint(_)) {
                return Ok(());
            }
        }
        if self.grouped_prompt.is_some() && self.advance_grouped_prompt(index, metrics)? {
            return Ok(());
        }
        let shared_checkpoint = self
            .prompt_snapshots
            .as_ref()
            .and_then(|_| self.shared_prompt_boundary(index));
        let slot = &mut self.slots[index];
        let job = slot.job.as_mut().context("selected prefill job")?;
        let prompt = &job.request.prompt;
        let begin = job.position;
        let end = job.chunk_end();
        let aligned_end = shared_checkpoint.unwrap_or(end / PREFILL_TILE_ROWS * PREFILL_TILE_ROWS);
        let final_chunk = end == prompt.len();
        let checkpoint = self
            .prompt_snapshots
            .as_mut()
            .filter(|_| {
                final_chunk
                    && aligned_end > begin
                    && aligned_end >= CHUNK
                    && !aligned_end.is_multiple_of(CHUNK)
            })
            .map(|state| PrefillCheckpoint {
                state,
                rows: aligned_end - begin,
            });
        let local_snapshot = checkpoint.is_some();
        let snapshot = job.snapshot_action(end);
        let output = if final_chunk {
            PromptOutput::LastTokenLogits
        } else {
            PromptOutput::CacheOnly
        };
        self.model
            .set_prompt_tokens(&mut self.scratch, &prompt[begin..end])?;
        let mut chunk = AttentionChunk::new(&self.prefill, index, begin, end - begin)?;
        if !begin.is_multiple_of(CHUNK) {
            chunk = chunk.use_unsplit_prompt_shape(begin / CHUNK * CHUNK, end)?;
        }
        if let Some(draft) = &mut self.speculation {
            draft.prefill(
                &mut self.model,
                &chunk,
                &mut self.scratch,
                output,
                checkpoint,
            )?;
        } else {
            self.model
                .prefill_chunk(&chunk, &mut self.scratch, output, None, checkpoint)?;
        }
        if local_snapshot {
            slot.checkpoint.record(&prompt[..aligned_end], end);
        }
        if final_chunk {
            self.finish_prefill(index, end, metrics)?;
            // Let a fresh checkpoint serve compatible tails in the same
            // pass before the donor takes its first decode step.
            if local_snapshot
                && self.grouped_prompt.is_some()
                && self.queue.is_empty()
                && let Some((first, import)) =
                    first_checkpoint_group_tail(&self.slots, index, self.next_prefill)
            {
                self.import_prefix(first, import)?;
                if self.advance_grouped_prompt(first, metrics)? {
                    self.next_prefill = (first + 1) % count;
                    eprintln!("grouped_prefill_before_first_decode donor={index}");
                }
            }
            return Ok(());
        }
        // Save only the last completed chunk before scoring the prompt. Its
        // KV pages stay in this slot and the recurrent state can be restored
        // after decoding a different continuation.
        if matches!(snapshot, SnapshotAction::Replace) {
            slot.prefix.clear();
            self.model.save_prefix(index, &mut self.snapshots)?;
            if let Some(draft) = &mut self.speculation {
                draft.save(index, self.model.stream())?;
            }
        }
        self.model.stream().sync()?;
        slot.commit_chunk(end, snapshot)?;
        Ok(())
    }

    fn advance_grouped_prompt(&mut self, first: usize, metrics: &EngineMetrics) -> Result<bool> {
        if !self.slots[first]
            .job
            .as_ref()
            .is_some_and(|job| job.can_group_tail(job.position))
        {
            return Ok(false);
        }
        let count = self.slots.len();
        let mut group = vec![first];
        for offset in 1..count {
            let slot = (first + offset) % count;
            let Some(job) = self.slots[slot].job.as_ref() else {
                continue;
            };
            if let Some(import) = best_import(&self.slots, slot) {
                if matches!(import.state, PrefixState::Checkpoint(_))
                    && job.can_group_tail(import.end)
                {
                    self.import_prefix(slot, import)?;
                } else {
                    continue;
                }
            } else if !job.can_group_tail(job.position) {
                continue;
            }
            group.push(slot);
            if group.len() == MAX_GROUPED_TAILS {
                break;
            }
        }
        if group.len() < 2 {
            return Ok(false);
        }

        let mut chunks = Vec::with_capacity(group.len());
        let mut tokens = Vec::new();
        for &slot in &group {
            let job = self.slots[slot]
                .job
                .as_ref()
                .context("selected grouped prompt")?;
            let begin = job.position;
            let end = job.request.prompt.len();
            let mut chunk = AttentionChunk::new(&self.prefill, slot, begin, end - begin)?;
            if !begin.is_multiple_of(CHUNK) {
                chunk = chunk.use_unsplit_prompt_shape(begin / CHUNK * CHUNK, end)?;
            }
            chunks.push(chunk);
            tokens.extend_from_slice(&job.request.prompt[begin..end]);
        }
        let scratch = self
            .grouped_prompt
            .as_mut()
            .context("grouped prompt scratch")?;
        let draft = self.speculation.as_mut().context("grouped prompt draft")?;
        let start = Instant::now();
        draft.prefill_group(
            &mut self.model,
            &chunks,
            &tokens,
            &mut self.scratch,
            scratch,
        )?;
        let ends = chunks
            .iter()
            .map(|chunk| chunk.prefix() + chunk.rows())
            .collect::<Vec<_>>();
        for (row, (&slot, end)) in group.iter().zip(ends).enumerate() {
            self.grouped_prompt
                .as_ref()
                .context("grouped prompt scratch")?
                .select_logits(row, &mut self.scratch, self.model.stream())?;
            self.finish_prefill(slot, end, metrics)?;
        }
        eprintln!(
            "grouped_prefill requests={} tokens={} duration_us={}",
            group.len(),
            tokens.len(),
            start.elapsed().as_micros()
        );
        Ok(true)
    }

    fn finish_prefill(&mut self, index: usize, end: usize, metrics: &EngineMetrics) -> Result<()> {
        let slot = &mut self.slots[index];
        let job = slot.job.as_ref().context("selected prefill job")?;
        let [token, ..] = self.sampler.sample(
            self.scratch.logits(),
            std::iter::once(job.sample_parameters()),
            self.model.stream(),
        )?;
        let job = slot.commit_chunk(end, SnapshotAction::Keep)?;
        job.prompt_ms = milliseconds(job.started);
        let prompt_n = end - job.cached;
        metrics
            .prompt_tokens_total
            .fetch_add(u64::try_from(prompt_n)?, Ordering::Relaxed);
        metrics
            .prefix_cache_queries_total
            .fetch_add(u64::try_from(end)?, Ordering::Relaxed);
        if job.cached != 0 {
            metrics
                .cached_tokens_total
                .fetch_add(u64::try_from(job.cached)?, Ordering::Relaxed);
            metrics
                .prefix_cache_hits_total
                .fetch_add(1, Ordering::Relaxed);
        }
        let live = job.send(EngineEvent::PrefillDone {
            prompt_n,
            cache_n: job.cached,
            prompt_ms: job.prompt_ms,
        });
        job.decode_started = Some(Instant::now());
        if !live || !job.accept(token, &self.tokenizer, metrics) {
            slot.job = None;
        }
        Ok(())
    }

    fn shared_prompt_boundary(&self, index: usize) -> Option<usize> {
        let slot = &self.slots[index];
        let job = slot.job.as_ref()?;
        let prefilling = self.slots.iter().enumerate().filter_map(|(other, slot)| {
            let sibling = slot.job.as_ref()?;
            (index != other && sibling.next.is_none()).then_some(&sibling.request)
        });
        let queued = self
            .queue
            .iter()
            .filter(|request| !request.cancelled.load(Ordering::Relaxed))
            .take(self.slots.len());
        let peers = prefilling
            .map(|peer| (peer.prompt.as_slice(), false))
            .chain(queued.map(|peer| (peer.prompt.as_slice(), true)));
        select_shared_prompt_boundary(slot, job, peers)
    }

    fn import_prefix(&mut self, index: usize, import: PrefixImport) -> Result<()> {
        let slot = &mut self.slots[index];
        let job = slot.job.as_ref().context("prefix destination job")?;
        let state = match import.state {
            PrefixState::Live => None,
            PrefixState::Coarse => Some(&self.snapshots),
            PrefixState::Checkpoint(_) => Some(
                self.prompt_snapshots
                    .as_ref()
                    .context("prompt checkpoint cache is disabled")?,
            ),
        };
        self.model
            .copy_prompt_prefix(import.slot, index, job.position..import.end, state)?;
        // Actual E4M3 bytes were copied from the source's private arena.
        // Keep the writable layout private and remap only the verifier's reads.
        if let Some(shared) = &mut self.shared_verifier {
            shared.mirror_import(&self.prefill, index, import.slot, job.position, import.end, self.model.stream())?;
        }
        if let Some(draft) = &mut self.speculation {
            let prefix = match import.state {
                PrefixState::Live => DraftPrefix::Live(import.slot),
                PrefixState::Coarse => DraftPrefix::Saved(import.slot),
                PrefixState::Checkpoint(_) => DraftPrefix::Checkpoint(import.slot),
            };
            draft.import(prefix, index, import.end, self.model.stream())?;
        }
        if let PrefixState::Checkpoint(shape_end) = import.state {
            let checkpoints = self
                .prompt_snapshots
                .as_mut()
                .context("prompt checkpoint cache is disabled")?;
            self.model.save_prefix(index, checkpoints)?;
            self.model.stream().sync()?;
            slot.checkpoint
                .record(&job.request.prompt[..import.end], shape_end);
            return slot.commit_import(import.end, SnapshotAction::Keep);
        }
        let snapshot = job.snapshot_action(import.end);
        if matches!(snapshot, SnapshotAction::Replace) {
            self.model.save_prefix(index, &mut self.snapshots)?;
            if let Some(draft) = &mut self.speculation {
                draft.save(index, self.model.stream())?;
            }
        }
        self.model.stream().sync()?;
        slot.commit_import(import.end, snapshot)
    }

    fn advance_decode(&mut self, metrics: &EngineMetrics) -> Result<()> {
        let mut indices = [0; QWEN38_MAX_SLOTS];
        let mut tokens = [0; QWEN38_MAX_SLOTS];
        let mut lengths = [0; QWEN38_MAX_SLOTS];
        let mut count = 0;
        let mut mask = 0_u16;
        for (slot, state) in self.slots.iter().enumerate() {
            if let Some(job) = &state.job
                && let Some(token) = job.next
            {
                mask |= 1 << slot;
                indices[count] = slot;
                tokens[count] = token;
                lengths[count] = job.position + 1;
                count += 1;
            }
        }
        if count == 0 {
            return Ok(());
        }
        let started = Instant::now();
        let indices = &indices[..count];
        let tokens = &tokens[..count];
        let lengths = &lengths[..count];
        if self.can_speculate(indices) {
            return self.advance_speculative(indices, tokens, lengths, metrics);
        }
        let logits = if let Some(draft) = &mut self.speculation {
            let chunks = verification_chunks(&self.prefill, indices, lengths, 1)?;
            draft.target_step(&mut self.model, &chunks, tokens)?
        } else {
            self.model.set_packed_tokens(tokens)?;
            let graph = match self.graphs.entry(mask) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => entry.insert(Self::capture(
                    &mut self.model,
                    indices,
                    &self.pages,
                    self.arena_pages,
                )?),
            };
            graph.batch.set_lengths(lengths, self.model.stream())?;
            graph.graph.launch(self.model.stream())?;
            self.model.logits()
        };
        let samples = self.sampler.sample(
            logits,
            indices.iter()
                .filter_map(|&i| self.slots[i].job.as_ref().map(Job::sample_parameters)),
            self.model.stream(),
        )?;
        for (row, (&index, token)) in indices.iter().zip(samples).enumerate() {
            let slot = &mut self.slots[index];
            let job = slot.job.as_mut().context("selected decode job")?;
            job.position += 1;
            if !job.accept(token, &self.tokenizer, metrics) {
                slot.job = None;
            } else if job.request.sampling.temperature == 0.0
                && let Some(draft) = &mut self.speculation
            {
                draft.refresh(&self.model, index, job.position - 1, row)?;
            }
        }
        record_decode_rate(count, started, metrics)
    }

    fn can_speculate(&self, ready: &[usize]) -> bool {
        let Some(draft) = &self.speculation else {
            return false;
        };
        // Prefill advances before decode, and queued requests wait for a slot.
        // Only ready slots enter the verifier and commit state.
        ready.iter().all(|&slot| {
            self.slots[slot]
                .job
                .as_ref()
                .is_some_and(|job| job.can_verify_draft() && draft.ready(slot, job.position))
        })
    }

    fn advance_speculative(
        &mut self,
        indices: &[usize],
        anchors: &[u32],
        lengths: &[usize],
        metrics: &EngineMetrics,
    ) -> Result<()> {
        let start = Instant::now();
        let tree = self.tree_admission.as_ref().is_some_and(|admission| {
            let active = self.slots.iter().filter(|slot| slot.job.is_some()).count();
            admission.allows_tree(start, indices.len(), active, lengths[0] - 1)
        });
        let draft = self
            .speculation
            .as_mut()
            .context("missing speculative workspace")?;
        let batch = self
            .shared_verifier
            .as_ref()
            .filter(|shared| !tree && draft.four_request_burst() && shared.use_interleaving(indices, lengths))
            .map_or(&self.prefill, |shared| &shared.batch);
        let width = if tree {
            crate::attention::TREE_NODES
        } else {
            VERIFICATION_WIDTH
        };
        let chunks = verification_chunks(batch, indices, lengths, width)?;
        let scores = if tree {
            draft.score_tree(&mut self.model, &chunks, anchors[0])?
        } else {
            draft.score(&mut self.model, &chunks, anchors)?
        };
        let mut committed = [0; QWEN38_MAX_SLOTS];
        let mut produced = 0;
        for ((&index, score), count) in indices.iter().zip(&scores).zip(&mut committed) {
            let slot = &mut self.slots[index];
            let job = slot.job.as_mut().context("selected speculative job")?;
            let before = job.emitted;
            let active = score.tokens().iter().all(|&token| {
                !job.request.cancelled.load(Ordering::Relaxed)
                    && job.accept(token, &self.tokenizer, metrics)
            });
            produced += job.emitted - before;
            if active {
                *count = score.tokens().len();
                job.position += *count;
            } else {
                slot.job = None;
            }
        }
        if tree {
            draft.commit_tree(&mut self.model, &chunks, committed[0])?;
            metrics.dflash2_tree_rounds.fetch_add(1, Ordering::Relaxed);
        } else {
            draft.commit(&mut self.model, &chunks, &committed[..chunks.len()])?;
        }
        if batch.interleaved_verification {
            metrics.dflash2_interleaved_rounds.fetch_add(1, Ordering::Relaxed);
        }
        metrics.dflash2_precaptured_rounds.store(draft.startup_replays, Ordering::Relaxed);
        metrics.dflash2_batches[chunks.len() - 1].fetch_add(1, Ordering::Relaxed);
        metrics.dflash2_proposed_total.fetch_add(
            u64::try_from(chunks.len() * DRAFT_TOKENS)?,
            Ordering::Relaxed,
        );
        let matched: usize = scores[..chunks.len()]
            .iter()
            .map(|score| score.tokens().len() - 1)
            .sum();
        metrics
            .dflash2_matched_total
            .fetch_add(u64::try_from(matched)?, Ordering::Relaxed);
        record_decode_rate(produced, start, metrics)
    }

    fn capture(
        model: &mut Qwen38Decode,
        indices: &[usize],
        pages: &[Vec<usize>],
        arena_pages: usize,
    ) -> Result<DecodeGraph> {
        let rows: Vec<_> = indices
            .iter()
            .map(|&index| page_row(&pages[index]))
            .collect();
        let batch = AttentionBatch::upload(&rows, arena_pages, CONTEXT_LENGTH, model.stream())?;
        let slots = GdnSlotMap::upload(indices, pages.len(), model.stream())?;
        Q35Graph::begin_capture(model.stream())?;
        let launch = model.forward_indexed(&batch, &slots);
        let graph = Q35Graph::end_capture(model.stream());
        launch?;
        Ok(DecodeGraph {
            batch,
            graph: graph?,
            _slots: slots,
        })
    }

    fn fail_requests(&mut self, rx: &Receiver<Command>, error: &str) {
        for slot in &mut self.slots {
            if let Some(job) = slot.job.take() {
                let _ = job.send(EngineEvent::Error(error.to_string()));
            }
        }
        for request in
            self.queue
                .drain(..)
                .chain(rx.try_iter().filter_map(|command| match command {
                    Command::Submit(request) => Some(request),
                    Command::Shutdown => None,
                }))
        {
            let _ = request.events.send(EngineEvent::Error(error.to_string()));
        }
    }
}

fn verification_chunks<'a>(
    batch: &'a AttentionBatch,
    indices: &[usize],
    lengths: &[usize],
    rows: usize,
) -> Result<Vec<AttentionChunk<'a>>> {
    indices
        .iter()
        .zip(lengths)
        .map(|(&index, &length)| AttentionChunk::new(batch, index, length - 1, rows))
        .collect()
}

fn page_row(pages: &[usize]) -> AttentionRow<'_> {
    AttentionRow {
        pages,
        shared_prefix_pages: 0,
        length: 1,
    }
}

fn milliseconds(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn record_decode_rate(count: usize, started: Instant, metrics: &EngineMetrics) -> Result<()> {
    let sample_count = f64::from(u32::try_from(count)?);
    #[expect(
        clippy::as_conversions,
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        reason = "nonnegative throughput in fixed-point telemetry"
    )]
    let throughput = (sample_count * 100.0 / started.elapsed().as_secs_f64().max(1e-9)) as u64;
    metrics
        .last_decode_tps_x100
        .store(throughput, Ordering::Relaxed);
    Ok(())
}

struct Sampler {
    tokens: Q35Buf<i32>,
    host_logits: Vec<u16>,
}

impl Sampler {
    fn new(rows: usize) -> Result<Self> {
        Ok(Self {
            tokens: Q35Buf::alloc(rows)?,
            host_logits: Vec::new(),
        })
    }

    fn sample<'a>(
        &mut self,
        logits: &Q35Buf<u16>,
        requests: impl IntoIterator<Item = (&'a SamplingParams, u64)>,
        stream: &Q35Stream,
    ) -> Result<[u32; QWEN38_MAX_SLOTS]> {
        let mut fallback = [None; QWEN38_MAX_SLOTS];
        let mut count = 0;
        let mut full_read = false;
        for (row, (params, seed)) in requests.into_iter().enumerate() {
            count += 1;
            ensure!(
                row < self.tokens.len() && row < logits.len() / VOCAB_SIZE,
                "NVIDIA Qwen sampling output shape"
            );
            if params.temperature > 0.0 && !(1..=GPU_TOP_K).contains(&params.top_k) {
                fallback[row] = Some((params, seed));
                full_read = true;
                continue;
            }
            // SAFETY: The packed logits have VOCAB_SIZE words per row, and row
            // has a reserved output position. The buffers outlive stream sync.
            let rc = unsafe {
                ffi::qwen38_sample_top_k_p_bf16(
                    logits.as_ptr().wrapping_add(row * VOCAB_SIZE),
                    self.tokens.as_mut_ptr().wrapping_add(row),
                    i32::try_from(VOCAB_SIZE)?,
                    params.temperature,
                    params.top_k,
                    params.top_p,
                    seed,
                    stream.raw(),
                )
            };
            check_cuda(rc, "sample NVIDIA Qwen BF16 logits")?;
        }
        let mut sampled = [0_i32; QWEN38_MAX_SLOTS];
        self.tokens.copy_to_host(&mut sampled[..count], stream)?;
        if full_read {
            self.host_logits.resize(count * VOCAB_SIZE, 0);
            logits.copy_to_host(&mut self.host_logits, stream)?;
        }
        stream.sync()?;
        let mut result = [0; QWEN38_MAX_SLOTS];
        for row in 0..count {
            result[row] = if let Some((params, seed)) = fallback[row] {
                sample_full(
                    &self.host_logits[row * VOCAB_SIZE..(row + 1) * VOCAB_SIZE],
                    params,
                    seed,
                )?
            } else {
                u32::try_from(sampled[row]).context("negative NVIDIA Qwen sample ID")?
            };
        }
        Ok(result)
    }
}

fn sample_full(logits: &[u16], params: &SamplingParams, mut seed: u64) -> Result<u32> {
    let mut ranked = logits
        .iter()
        .enumerate()
        .map(|(id, &bits)| Ok((f32::from_bits(u32::from(bits) << 16), i32::try_from(id)?)))
        .collect::<Result<Vec<_>>>()?;
    ranked.sort_unstable_by(|&(a, i), &(b, j)| b.total_cmp(&a).then_with(|| i.cmp(&j)));
    if let Ok(k) = usize::try_from(params.top_k)
        && k != 0
    {
        ranked.truncate(k);
    }
    let (values, ids): (Vec<_>, Vec<_>) = ranked.into_iter().unzip();
    Ok(sample_from_dist(
        &build_top_kp_from_topk(&values, &ids, params.temperature, params.top_p),
        &mut seed,
    ))
}

#[cfg(test)]
mod tests {

    #[test]
    fn tree_admission_requires_a_quiet_single_request() {
        let mut admission = super::TreeAdmission::default();
        let start = super::Instant::now();
        let limit = super::TREE_PREFIX_LIMIT;
        assert!(admission.allows_tree(start, 1, 1, limit));
        assert!(!admission.allows_tree(start, 1, 1, limit + 1));
        assert!(!admission.allows_tree(start, 1, 2, limit));
        admission.observe(2);
        admission.observe(1);
        assert!(!admission.allows_tree(start, 1, 1, limit));
        admission.idle(start);
        assert!(!admission.allows_tree(start, 1, 1, limit));
        let recovered = start + super::TREE_IDLE_COOLDOWN;
        assert!(admission.allows_tree(recovered, 1, 1, limit));
    }
    use std::io::Write as _;
    use std::path::Path;
    use std::process::Command;

    use serde_json::{Value, json};

    use super::*;

    fn request(key: u32, len: usize) -> Request {
        let (events, _) = mpsc::channel();
        Request {
            prompt: vec![key; len],
            sampling: SamplingParams::default(),
            events,
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    fn prefill(slot: &mut Slot) -> Result<()> {
        let job = slot.job.as_ref().context("live prompt")?;
        let end = job.chunk_end();
        let last = end == job.request.prompt.len();
        let snapshot = job.snapshot_action(end);
        let job = slot.commit_chunk(end, snapshot)?;
        if last {
            ensure!(
                job.record_token(12),
                "first token should leave output capacity"
            );
        }
        Ok(())
    }

    #[test]
    fn first_checkpoint_group_requires_two_compatible_tails_and_a_single_decoder() -> Result<()> {
        let prefix = CHUNK + 896;
        let end = CHUNK + 930;
        let mut slots: [Slot; 4] = std::array::from_fn(|_| Slot::default());
        for slot in &mut slots[..3] {
            slot.start(request(1, end));
            prefill(slot)?;
        }
        prefill(&mut slots[0])?;
        slots[0].checkpoint.record(&vec![1; prefix], end);
        let (first, import) = first_checkpoint_group_tail(&slots, 0, 2)
            .context("expected a checkpoint cohort in round-robin order")?;
        assert_eq!(first, 2);
        assert_eq!(import.slot, 0);
        assert_eq!(import.end, prefix);

        let cancel = &slots[2].job.as_ref().context("second tail")?.request.cancelled;
        cancel.store(true, Ordering::Relaxed);
        assert!(first_checkpoint_group_tail(&slots, 0, 2).is_none());
        cancel.store(false, Ordering::Relaxed);
        slots[3].start(request(2, 33));
        prefill(&mut slots[3])?;
        assert!(first_checkpoint_group_tail(&slots, 0, 2).is_none());
        Ok(())
    }

    #[test]
    fn greedy_verification_stays_inside_native_context() -> Result<()> {
        let mut slot = Slot::default();
        let mut request = request(1, CHUNK + 3);
        request.sampling.temperature = 0.0;
        request.sampling.max_tokens = 16;
        slot.start(request);
        let job = slot.job.as_mut().context("live decode job")?;
        job.position = CONTEXT_LENGTH - VERIFICATION_WIDTH;
        ensure!(job.can_verify_draft(), "a full verification block fits");
        job.position += 1;
        ensure!(!job.can_verify_draft(), "partial space requires one-token decode");
        Ok(())
    }

    fn state(slots: &[Slot]) -> Value {
        state_with_resumes(slots, &[None, None])
    }

    fn checkpoint_state(checkpoint: &PromptCheckpoint) -> Value {
        json!({
            "pos": checkpoint.tokens.len(),
            "key": checkpoint.tokens.first().copied().unwrap_or(0),
            "shape": checkpoint.shape_end,
        })
    }

    fn state_with_resumes(slots: &[Slot], resumes: &[Option<&Value>]) -> Value {
        let arena: Vec<_> = slots
            .iter()
            .zip(resumes)
            .map(|(slot, resumed)| {
                let saved_key = slot.prefix.first().copied().unwrap_or(0);
                let mut state = match &slot.job {
                    Some(job) => json!({
                        "stage": if job.next.is_some() { "decode" } else { "prefill" },
                        "key": job.request.prompt[0],
                        "pos": job.position,
                        "len": job.request.prompt.len(),
                        "saved": slot.prefix.len(),
                        "savedKey": saved_key,
                        "restoredKey": if job.cached != 0 { job.request.prompt[0] } else { 0 },
                    }),
                    None => json!({
                        "stage": "idle", "key": 0, "pos": 0, "len": 0,
                        "saved": slot.prefix.len(), "savedKey": saved_key, "restoredKey": 0,
                    }),
                };
                state["checkpoint"] = checkpoint_state(&slot.checkpoint);
                state["resumed"] = resumed.map_or_else(
                    || checkpoint_state(&PromptCheckpoint::default()),
                    Value::clone,
                );
                state
            })
            .collect();
        json!({"state": {"arena": arena}})
    }

    fn commit_tokens(slot: &mut Slot, tokens: std::ops::Range<u32>) -> Result<()> {
        let count = tokens.len();
        let job = slot.job.as_mut().context("live speculative job")?;
        for token in tokens {
            ensure!(
                job.record_token(token),
                "speculative block should leave output capacity"
            );
        }
        job.position += count;
        Ok(())
    }

    #[test]
    fn everystate_conform_qwen38_slot_transitions() -> Result<()> {
        let mut slots = [Slot::default(), Slot::default()];
        let mut trace = vec![state(&slots)];
        ensure!(
            slots[0].start(request(1, 2 * CHUNK + 3)) == 0,
            "new slot reused a prefix"
        );
        trace.push(state(&slots));
        prefill(&mut slots[0])?;
        trace.push(state(&slots));
        ensure!(
            slots[1].start(request(2, CHUNK + 3)) == 0,
            "new slot reused a prefix"
        );
        trace.push(state(&slots));
        ensure!(
            best_import(&slots, 1).is_none(),
            "a foreign prefix was eligible"
        );
        slots[1].job = None;
        trace.push(state(&slots));
        ensure!(
            slots[1].start(request(1, CHUNK + 3)) == 0,
            "idle slot unexpectedly reused a prefix"
        );
        trace.push(state(&slots));
        let import = best_import(&slots, 1).context("live shared prefix")?;
        ensure!(
            (import.slot, import.end, import.state) == (0, CHUNK, PrefixState::Live),
            "expected the source's completed live chunk"
        );
        slots[1].commit_import(import.end, SnapshotAction::Replace)?;
        trace.push(state(&slots));
        slots[1].job = None;
        trace.push(state(&slots));
        slots[0].job = None;
        trace.push(state(&slots));

        for (slot, key) in [(0, 1), (1, 2)] {
            ensure!(
                slots[slot].start(request(key, CHUNK + 3)) == 0,
                "new prompt reused a prefix"
            );
            trace.push(state(&slots));
            if slot == 1 {
                commit_tokens(&mut slots[0], 13..15)?;
                trace.push(state(&slots));
            }
            for _ in 0..2 {
                prefill(&mut slots[slot])?;
                trace.push(state(&slots));
            }
        }
        for slot in &mut slots {
            let job = slot.job.as_mut().context("live decode job")?;
            job.position += 1;
            ensure!(
                job.record_token(13),
                "packed decode should leave output capacity"
            );
        }
        trace.push(state(&slots));

        for (slot, tokens) in slots.iter_mut().zip([14..17, 14..16]) {
            commit_tokens(slot, tokens)?;
        }
        trace.push(state(&slots));

        slots[0].job = None;
        trace.push(state(&slots));
        ensure!(
            slots[0].start(request(1, CHUNK + 4)) == CHUNK,
            "lost reusable prefix"
        );
        trace.push(state(&slots));
        prefill(&mut slots[0])?;
        trace.push(state(&slots));

        slots[1].job = None;
        trace.push(state(&slots));
        commit_tokens(&mut slots[0], 14..17)?;
        trace.push(state(&slots));
        ensure!(
            slots[1].start(request(1, CHUNK + 3)) == 0,
            "retained a foreign prefix"
        );
        trace.push(state(&slots));
        check_conformance("slots", &trace)
    }

    #[test]
    fn everystate_conform_qwen38_checkpoint_transitions() -> Result<()> {
        const BEFORE: usize = CHUNK + 930;
        const AFTER: usize = CHUNK + 996;
        const CHECKPOINT: usize = CHUNK + 896;
        let mut slots = [Slot::default(), Slot::default()];
        let mut trace = vec![state(&slots)];
        ensure!(slots[0].start(request(1, BEFORE)) == 0);
        trace.push(state(&slots));
        prefill(&mut slots[0])?;
        trace.push(state(&slots));
        prefill(&mut slots[0])?;
        slots[0].checkpoint.record(&vec![1; CHECKPOINT], BEFORE);
        trace.push(state(&slots));

        let mut foreign = request(1, BEFORE);
        foreign.prompt[CHECKPOINT - 1] = 2;
        ensure!(slots[0].reusable(&foreign.prompt) == CHUNK);
        ensure!(slots[1].start(request(1, AFTER)) == 0);
        trace.push(state(&slots));
        let coarse = best_import(&slots, 1).context("missing coarse restore")?;
        ensure!(coarse.state == PrefixState::Coarse && coarse.end == CHUNK);
        slots[1].commit_import(coarse.end, SnapshotAction::Replace)?;
        trace.push(state(&slots));
        let fine = best_import(&slots, 1).context("missing compatible cross-slot checkpoint")?;
        ensure!(fine.state == PrefixState::Checkpoint(BEFORE) && fine.end == CHECKPOINT);
        let resume = checkpoint_state(&slots[0].checkpoint);
        slots[1].checkpoint.record(&vec![1; CHECKPOINT], BEFORE);
        slots[1].commit_import(fine.end, SnapshotAction::Keep)?;
        let reused = [None, Some(&resume)];
        trace.push(state_with_resumes(&slots, &reused));
        let waiting = request(1, BEFORE);
        let job = slots[1].job.as_ref().context("checkpoint consumer")?;
        ensure!(
            select_shared_prompt_boundary(
                &slots[1],
                job,
                [(waiting.prompt.as_slice(), true)].into_iter(),
            ) == Some(CHECKPOINT),
            "a compatible waiting prompt should keep the original checkpoint"
        );
        ensure!(
            select_shared_prompt_boundary(
                &slots[1],
                job,
                [(foreign.prompt.as_slice(), true)].into_iter(),
            )
            .is_none(),
            "a foreign prefix should not keep the checkpoint"
        );
        ensure!(
            select_shared_prompt_boundary(
                &slots[1],
                job,
                [(waiting.prompt.as_slice(), false)].into_iter(),
            )
            .is_none(),
            "an admitted peer should not pin an existing checkpoint"
        );
        prefill(&mut slots[1])?;
        trace.push(state_with_resumes(&slots, &reused));
        slots[1].job = None;
        trace.push(state(&slots));

        ensure!(slots[1].start(request(1, AFTER)) == CHECKPOINT);
        trace.push(state_with_resumes(&slots, &reused));
        slots[0].job = None;
        trace.push(state_with_resumes(&slots, &reused));
        ensure!(slots[0].start(request(1, CHUNK + 1760)) == CHUNK);
        trace.push(state_with_resumes(&slots, &reused));
        check_conformance("checkpoints", &trace)
    }

    #[test]
    #[ignore = "requires the idle fixed GB10 and everystate"]
    fn everystate_conform_shared_kv_reuse() -> Result<()> {
        let _device = crate::cuda::Q35Device::init()?;
        let stream = Q35Stream::new()?;
        let mut position = [0, 0];
        let mut words = [[0, 0], [0, 0]];
        let rows = [page_row(&[1, 2, 3]), page_row(&[4, 5, 6])];
        let private = AttentionBatch::upload(&rows, 7, 3 * PAGE_TOKENS, &stream)?;
        let mut shared = SharedVerifier {
            batch: AttentionBatch::upload(&rows, 7, 3 * PAGE_TOKENS, &stream)?,
            prefixes: [None; QWEN38_MAX_SLOTS],
        };
        let step = |shared: &SharedVerifier, position, words| {
            let aliases = shared.prefixes[..2].iter().map(|entry| {
                entry.map_or_else(|| json!({"source": 0, "end": 0}), |alias| {
                    json!({"source": alias.source + 1, "end": alias.end / PAGE_TOKENS})
                })
            }).collect::<Vec<_>>();
            json!({"state": {"cache": {"position": position, "words": words, "aliases": aliases}}})
        };
        let mut trace = vec![step(&shared, position, words)];
        words[0][0] = 1;
        position[0] = 1;
        trace.push(step(&shared, position, words));
        shared.mirror_import(&private, 1, 0, 0, PAGE_TOKENS, &stream)?;
        words[1][0] = words[0][0];
        position[1] = 1;
        trace.push(step(&shared, position, words));
        ensure!(shared.batch.read_test_pages(&stream)? == [1, 2, 3, 1, 5, 6]);

        words[0][1] = 1;
        position[0] = 2;
        trace.push(step(&shared, position, words));
        shared.mirror_import(&private, 1, 0, PAGE_TOKENS, 2 * PAGE_TOKENS, &stream)?;
        words[1][1] = words[0][1];
        position[1] = 2;
        trace.push(step(&shared, position, words));
        ensure!(shared.batch.read_test_pages(&stream)? == [1, 2, 3, 1, 2, 6]);

        shared.invalidate_writes(&private, 0, PAGE_TOKENS, &stream)?;
        position[0] = 1;
        trace.push(step(&shared, position, words));
        ensure!(shared.batch.read_test_pages(&stream)? == [1, 2, 3, 4, 5, 6]);
        words[0][1] = 2;
        position[0] = 2;
        trace.push(step(&shared, position, words));

        shared.invalidate_writes(&private, 1, 0, &stream)?;
        position[1] = 0;
        trace.push(step(&shared, position, words));
        shared.mirror_import(&private, 1, 0, 0, 2 * PAGE_TOKENS, &stream)?;
        words[1] = words[0];
        position[1] = 2;
        trace.push(step(&shared, position, words));
        ensure!(shared.batch.read_test_pages(&stream)? == [1, 2, 3, 1, 2, 6]);
        shared.invalidate_writes(&private, 1, PAGE_TOKENS, &stream)?;
        position[1] = 1;
        trace.push(step(&shared, position, words));
        ensure!(shared.batch.read_test_pages(&stream)? == [1, 2, 3, 4, 5, 6]);
        words[1][1] = 1;
        position[1] = 2;
        trace.push(step(&shared, position, words));

        check_trace("shared-kv", "Qwen38SharedKv", "Qwen38SharedKv", &trace)
    }

    fn check_conformance(name: &str, trace: &[Value]) -> Result<()> {
        check_trace(name, "Qwen38SchedulerConform", "Qwen38Scheduler", trace)
    }

    fn check_trace(name: &str, cfg: &str, spec: &str, trace: &[Value]) -> Result<()> {
        if Command::new("everystate")
            .arg("--version")
            .output()
            .is_err()
        {
            return Ok(());
        }
        let file = std::env::temp_dir()
            .join(format!("qwen38-scheduler-{name}-{}.jsonl", std::process::id()));
        let mut writer = std::fs::File::create(&file)?;
        for step in trace {
            writeln!(writer, "{step}")?;
        }
        drop(writer);
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let output = Command::new("everystate")
            .args(["conform", "-config"])
            .arg(format!("specs/{cfg}.cfg"))
            .arg(format!("specs/{spec}.tla"))
            .arg(&file)
            .current_dir(root)
            .output()?;
        std::fs::remove_file(file)?;
        ensure!(
            output.status.success(),
            "scheduler conformance failed: {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }
}
