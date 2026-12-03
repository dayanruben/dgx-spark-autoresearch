//! Whole-model prompt logits and decode handoff on the fixed GB10.

use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use ds_config::qwen35::{CONTEXT_LENGTH, NUM_TRUNK_LAYERS, VOCAB_SIZE};
use qwen35_spark::{
    QWEN38_PREFILL_CHUNK_ROWS,
    attention::{AttentionBatch, AttentionChunk, AttentionRow, PAGE_TOKENS},
    cuda::{Q35Buf, Q35Graph, Q35Stream},
    decode::{PromptOutput, Qwen38Decode, Qwen38PromptScratch},
    gdn::GdnSlotMap,
};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Reference {
    checkpoint: String,
    vllm: String,
    layers: usize,
    context: usize,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    chunks: Vec<usize>,
    tokens: Vec<u32>,
    handoff: Vec<u32>,
    logits: String,
    decode_logits: Vec<String>,
    samples_ms: Vec<f64>,
    median_ms: f64,
}

fn check_logits(actual: &Q35Buf<u16>, name: &str, dir: &Path, stream: &Q35Stream) -> Result<()> {
    let mut got = vec![0; VOCAB_SIZE];
    actual.copy_to_host(&mut got, stream)?;
    stream.sync()?;
    compare_logits(&got, name, dir)
}

fn compare_logits(got: &[u16], name: &str, dir: &Path) -> Result<()> {
    let file = dir.join(name);
    let bytes = fs::read(&file).with_context(|| format!("read {}", file.display()))?;
    ensure!(
        bytes.len() == VOCAB_SIZE * 2 && got.len() == VOCAB_SIZE,
        "invalid fixture {name}"
    );
    let mut count = 0;
    let mut first = None;
    for (i, (&word, expected)) in got.iter().zip(bytes.as_chunks::<2>().0).enumerate() {
        let expected = u16::from_le_bytes(*expected);
        if word != expected {
            count += 1;
            first.get_or_insert((i, word, expected));
        }
    }
    ensure!(
        count == 0,
        "{name} differs in {count} logits, first (index, actual, expected) {first:?}"
    );
    Ok(())
}

fn prepare_prefix(
    decoder: &mut Qwen38Decode,
    scratch: &mut Qwen38PromptScratch,
    case: &Case,
    batch: &AttentionBatch,
) -> Result<()> {
    decoder.reset_row(0)?;
    let mut start = 0;
    for &rows in &case.chunks[..case.chunks.len() - 1] {
        decoder.set_prompt_tokens(scratch, &case.tokens[start..start + rows])?;
        let chunk = AttentionChunk::new(batch, 0, start, rows)?;
        decoder.prefill(&chunk, scratch, PromptOutput::CacheOnly)?;
        start += rows;
    }
    decoder.set_prompt_tokens(scratch, &case.tokens[start..])?;
    decoder.stream().sync()
}

fn check_handoff(
    decoder: &mut Qwen38Decode,
    batch: &mut AttentionBatch,
    case: &Case,
    dir: &Path,
) -> Result<()> {
    for (offset, (&id, file)) in case.handoff.iter().zip(&case.decode_logits).enumerate() {
        decoder.set_tokens(&[id])?;
        batch.set_lengths(&[case.tokens.len() + offset + 1], decoder.stream())?;
        decoder.forward(batch)?;
        check_logits(decoder.logits(), file, dir, decoder.stream())?;
    }
    Ok(())
}

fn run_case(
    decoder: &mut Qwen38Decode,
    scratch: &mut Qwen38PromptScratch,
    batch: &mut AttentionBatch,
    case: &Case,
    dir: &Path,
) -> Result<serde_json::Value> {
    let rows = *case.chunks.last().context("missing final prompt chunk")?;
    let start = case.tokens.len() - rows;
    prepare_prefix(decoder, scratch, case, batch)?;
    decoder.prefill(
        &AttentionChunk::new(batch, 0, start, rows)?,
        scratch,
        PromptOutput::LastTokenLogits,
    )?;
    check_logits(scratch.logits(), &case.logits, dir, decoder.stream()).context("eager prompt")?;
    check_handoff(decoder, batch, case, dir).context("eager prompt handoff")?;

    prepare_prefix(decoder, scratch, case, batch)?;
    let chunk = AttentionChunk::new(batch, 0, start, rows)?;
    Q35Graph::begin_capture(decoder.stream())?;
    decoder.prefill(&chunk, scratch, PromptOutput::LastTokenLogits)?;
    let graph = Q35Graph::end_capture(decoder.stream())?;
    let mut samples = Vec::with_capacity(case.samples_ms.len());
    for i in 0..=case.samples_ms.len() {
        prepare_prefix(decoder, scratch, case, batch)?;
        let now = Instant::now();
        graph.launch(decoder.stream())?;
        decoder.stream().sync()?;
        if i != 0 {
            samples.push(now.elapsed().as_secs_f64() * 1000.0);
        }
    }
    check_logits(scratch.logits(), &case.logits, dir, decoder.stream())
        .context("captured prompt")?;
    check_handoff(decoder, batch, case, dir).context("captured prompt handoff")?;

    let mut sorted = samples.clone();
    sorted.sort_unstable_by(f64::total_cmp);
    let native_ms = f64::midpoint(sorted[(sorted.len() - 1) / 2], sorted[sorted.len() / 2]);
    Ok(json!({
        "chunks": case.chunks,
        "prefix_tokens": start,
        "native_ms": native_ms,
        "vllm_ms": case.median_ms,
        "native_samples_ms": samples,
        "vllm_samples_ms": case.samples_ms,
        "logits_compared": 2 * VOCAB_SIZE * (1 + case.handoff.len()),
    }))
}

fn load_reference() -> Result<(PathBuf, Reference)> {
    let dir = PathBuf::from(
        std::env::var_os("QWEN38_FULL_PREFILL_REFERENCE_DIR")
            .context("set the reference from capture_qwen38_layer3.py --layers 64 --prefill")?,
    )
    .canonicalize()?;
    let reference: Reference = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    std::env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
    let checkpoint = ds_config::require_qwen38_nvfp4()?.canonicalize()?;
    ensure!(
        checkpoint.file_name().and_then(|x| x.to_str()) == Some(reference.checkpoint.as_str())
            && reference.layers == NUM_TRUNK_LAYERS
            && (1..=CONTEXT_LENGTH).contains(&reference.context)
            && !reference.cases.is_empty(),
        "expected fixtures for the full NVIDIA checkpoint"
    );
    for case in &reference.cases {
        ensure!(
            !case.chunks.is_empty()
                && case
                    .chunks
                    .iter()
                    .all(|n| (1..=QWEN38_PREFILL_CHUNK_ROWS).contains(n))
                && case.chunks.iter().sum::<usize>() == case.tokens.len()
                && case.tokens.len() + case.handoff.len() <= reference.context
                && !case.handoff.is_empty()
                && case.handoff.len() == case.decode_logits.len()
                && !case.samples_ms.is_empty(),
            "invalid prompt case geometry"
        );
    }
    Ok((dir, reference))
}

#[test]
#[ignore = "requires the idle fixed GB10 and QWEN38_FULL_PREFILL_REFERENCE_DIR"]
fn whole_model_prompt_logits_and_decode_match_vllm() -> Result<()> {
    let (dir, reference) = load_reference()?;
    let context = reference.context;
    let pages = (1..=context.div_ceil(PAGE_TOKENS)).collect::<Vec<_>>();
    let count = pages.len() + 1;
    let mut decoder = Qwen38Decode::load(1, count, context)?;
    let width = reference
        .cases
        .iter()
        .flat_map(|case| &case.chunks)
        .copied()
        .max()
        .context("missing prompt workspace shape")?;
    let mut scratch = decoder.prompt_scratch(width)?;
    let mut batch = AttentionBatch::upload(
        &[AttentionRow {
            pages: &pages,
            shared_prefix_pages: 0,
            length: 1,
        }],
        count,
        context,
        decoder.stream(),
    )?;
    ensure!(
        decoder.set_prompt_tokens(&mut scratch, &[]).is_err()
            && decoder
                .set_prompt_tokens(&mut scratch, &[u32::MAX])
                .is_err(),
        "accepted invalid prompt IDs"
    );
    let mut results = Vec::new();
    for case in &reference.cases {
        results.push(
            run_case(&mut decoder, &mut scratch, &mut batch, case, &dir)
                .with_context(|| format!("prompt schedule {:?}", case.chunks))?,
        );
    }
    if let Some(path) = std::env::var_os("QWEN38_FULL_PREFILL_TIMINGS") {
        fs::write(
            path,
            serde_json::to_vec_pretty(&json!({
                "checkpoint": reference.checkpoint,
                "vllm": reference.vllm,
                "context": context,
                "concurrency": 1,
                "mode": "warm CUDA graph, final chunk through vocabulary logits",
                "results": results,
            }))?,
        )?;
    }
    Ok(())
}

struct CapturedRows {
    graph: Q35Graph,
    batch: AttentionBatch,
    _slots: GdnSlotMap,
}

impl CapturedRows {
    fn capture(
        decoder: &mut Qwen38Decode,
        batch: AttentionBatch,
        indices: &[usize],
    ) -> Result<Self> {
        let slots = GdnSlotMap::upload(indices, 4, decoder.stream())?;
        decoder.set_packed_tokens(&vec![0; batch.rows()])?;
        decoder.stream().sync()?;
        Q35Graph::begin_capture(decoder.stream())?;
        decoder.forward_indexed(&batch, &slots)?;
        let graph = Q35Graph::end_capture(decoder.stream())?;
        Ok(Self {
            graph,
            batch,
            _slots: slots,
        })
    }
}

#[test]
#[ignore = "requires the idle fixed GB10 and the short QWEN38_FULL_PREFILL_REFERENCE_DIR cases"]
fn packed_decode_preserves_independent_gdn_and_kv_slots() -> Result<()> {
    let (dir, reference) = load_reference()?;
    let short = reference
        .cases
        .iter()
        .find(|case| case.chunks == [17])
        .context("17-token case")?;
    let long = reference
        .cases
        .iter()
        .find(|case| case.chunks == [65])
        .context("65-token case")?;
    ensure!(
        short.handoff.len() >= 2 && long.handoff.len() >= 3,
        "missing decode steps"
    );
    let context = reference.context;
    let pages_per_slot = context.div_ceil(PAGE_TOKENS);
    let pages: Vec<Vec<_>> = (0..4)
        .map(|i| ((i * pages_per_slot + 1)..=(i + 1) * pages_per_slot).collect())
        .collect();
    let row = |slot: usize| AttentionRow {
        pages: &pages[slot],
        shared_prefix_pages: 0,
        length: 1,
    };
    let rows: Vec<_> = (0..pages.len()).map(row).collect();
    let capacity = pages_per_slot * pages.len() + 1;
    let mut decoder = Qwen38Decode::load(pages.len(), capacity, context)?;
    let mut scratch = decoder.prompt_scratch(long.tokens.len())?;
    let prompt_batch = AttentionBatch::upload(&rows, capacity, context, decoder.stream())?;
    for (index, case) in [(0, short), (1, long), (2, long), (3, short)] {
        decoder.set_prompt_tokens(&mut scratch, &case.tokens)?;
        decoder.prefill(
            &AttentionChunk::new(&prompt_batch, index, 0, case.tokens.len())?,
            &mut scratch,
            PromptOutput::LastTokenLogits,
        )?;
        check_logits(scratch.logits(), &case.logits, &dir, decoder.stream())?;
    }
    ensure!(
        GdnSlotMap::upload(&[1, 1], 4, decoder.stream()).is_err(),
        "duplicate GDN slots"
    );
    let capture = |decoder: &mut Qwen38Decode, indices: &[usize]| -> Result<_> {
        let rows: Vec<_> = indices.iter().copied().map(row).collect();
        let batch = AttentionBatch::upload(&rows, capacity, context, decoder.stream())?;
        CapturedRows::capture(decoder, batch, indices)
    };
    let mut pair = capture(&mut decoder, &[3, 1])?;
    let mut single = capture(&mut decoder, &[1])?;
    let mut control_pair = capture(&mut decoder, &[0, 2])?;
    let mut control_single = capture(&mut decoder, &[2])?;
    let mut run = |step: &mut CapturedRows, plan: &[(&Case, usize)]| -> Result<Vec<u16>> {
        let tokens: Vec<_> = plan
            .iter()
            .map(|(case, step)| case.handoff[*step])
            .collect();
        let lengths: Vec<_> = plan
            .iter()
            .map(|(case, step)| case.tokens.len() + step + 1)
            .collect();
        decoder.set_packed_tokens(&tokens)?;
        step.batch.set_lengths(&lengths, decoder.stream())?;
        step.graph.launch(decoder.stream())?;
        let mut output = vec![0; VOCAB_SIZE * plan.len()];
        decoder
            .logits()
            .copy_to_host(&mut output, decoder.stream())?;
        decoder.stream().sync()?;
        Ok(output)
    };
    let plan = [(short, 0), (long, 0)];
    ensure!(
        run(&mut pair, &plan)? == run(&mut control_pair, &plan)?,
        "first packed decode depended on the physical slot order"
    );
    let plan = [(long, 1)];
    ensure!(
        run(&mut single, &plan)? == run(&mut control_single, &plan)?,
        "single decode changed across the same slot history"
    );
    let plan = [(short, 1), (long, 2)];
    ensure!(
        run(&mut pair, &plan)? == run(&mut control_pair, &plan)?,
        "packed decode changed after one row temporarily left the batch"
    );
    Ok(())
}
