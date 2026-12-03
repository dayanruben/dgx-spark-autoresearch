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
    let file = dir.join(name);
    let bytes = fs::read(&file).with_context(|| format!("read {}", file.display()))?;
    ensure!(bytes.len() == VOCAB_SIZE * 2, "invalid fixture {name}");
    let mut got = vec![0; VOCAB_SIZE];
    actual.copy_to_host(&mut got, stream)?;
    stream.sync()?;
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

#[test]
#[ignore = "requires the idle fixed GB10 and QWEN38_FULL_PREFILL_REFERENCE_DIR"]
fn whole_model_prompt_logits_and_decode_match_vllm() -> Result<()> {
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
