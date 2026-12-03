//! Verify speculative scoring and rollback against the native single-stream decoder.

use std::{fs, path::Path, time::Instant};

use serde::Deserialize;
use serde_json::json;

use super::*;
use crate::{
    QWEN38_PREFILL_CHUNK_ROWS,
    attention::{AttentionBatch, AttentionRow, PAGE_TOKENS},
    cuda::Q35Graph,
    decode::{PromptOutput, Qwen38PrefixState, Qwen38PromptScratch},
    gdn::GdnSlotMap,
};

#[path = "decode_speculation_test.rs"]
mod speculation;

#[path = "decode_verify_batch_test.rs"]
mod batch;

const SHAPES: &[(usize, usize)] = &[(1, 0), (2, 1), (4, 2), (7, 7), (8, 3), (9, 9)];
const SAVED_PREFIX: usize = 8192;
// Most shapes cross the next page boundary during verification.
const PREFIX: usize = SAVED_PREFIX + 13;
const CAPACITY: usize = 9;
const SAMPLES: usize = 5;
const CONTROL: usize = 1;
const TARGET: usize = 2;

#[derive(Deserialize)]
struct Reference {
    checkpoint: String,
    context: usize,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    chunks: Vec<usize>,
    tokens: Vec<u32>,
}

struct Serial {
    graph: Q35Graph,
    batch: AttentionBatch,
    _slots: GdnSlotMap,
}

impl Serial {
    fn capture(model: &mut Qwen38Decode, row: AttentionRow<'_>, slot: usize) -> Result<Self> {
        let batch = AttentionBatch::upload(&[row], model.pages, model.positions, model.stream())?;
        let slots = GdnSlotMap::upload(&[slot], model.rows, model.stream())?;
        model.set_packed_tokens(&[0])?;
        model.forward_indexed(&batch, &slots)?;
        model.stream().sync()?;
        Q35Graph::begin_capture(model.stream())?;
        let forward = model.forward_indexed(&batch, &slots);
        let graph = Q35Graph::end_capture(model.stream());
        forward?;
        Ok(Self {
            graph: graph?,
            batch,
            _slots: slots,
        })
    }

    fn step(&mut self, model: &mut Qwen38Decode, token: u32, length: usize) -> Result<f64> {
        let start = Instant::now();
        model.set_packed_tokens(&[token])?;
        self.batch.set_lengths(&[length], model.stream())?;
        self.graph.launch(model.stream())?;
        model.stream().sync()?;
        Ok(start.elapsed().as_secs_f64() * 1000.0)
    }
}

fn load_reference() -> Result<Reference> {
    let path = std::env::var_os("QWEN38_FULL_PREFILL_REFERENCE_DIR")
        .context("set QWEN38_FULL_PREFILL_REFERENCE_DIR to the long-prompt reference")?;
    let dir = Path::new(&path).canonicalize()?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    std::env::set_current_dir(root)?;
    let reference: Reference = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    let model = ds_config::require_qwen38_nvfp4()?.canonicalize()?;
    ensure!(
        model.file_name().and_then(|s| s.to_str()) == Some(reference.checkpoint.as_str()),
        "reference checkpoint differs from loaded checkpoint"
    );
    Ok(reference)
}

fn read_logits(buffer: &Q35Buf<u16>, stream: &Q35Stream, count: usize) -> Result<Vec<u16>> {
    let mut host = vec![0; count];
    buffer.copy_to_host(&mut host, stream)?;
    stream.sync()?;
    Ok(host)
}

fn compare(actual: &[u16], expected: &[u16], step: &str) -> Result<()> {
    ensure!(
        actual.len() == expected.len(),
        "incompatible logit lengths for {step}"
    );
    let count = actual.iter().zip(expected).filter(|(a, b)| a != b).count();
    let first = actual.iter().zip(expected).position(|(a, b)| a != b);
    ensure!(
        count == 0,
        "{step} differs in {count} logits, first difference at {first:?}"
    );
    Ok(())
}

fn append_prompt(
    model: &mut Qwen38Decode,
    prepared: &AttentionBatch,
    scratch: &mut Qwen38PromptScratch,
    slot: usize,
    start: usize,
    tokens: &[u32],
) -> Result<()> {
    model.set_prompt_tokens(scratch, tokens)?;
    let chunk = AttentionChunk::new(prepared, slot, start, tokens.len())?;
    model.prefill(&chunk, scratch, PromptOutput::CacheOnly)
}

fn verify_and_commit(
    model: &mut Qwen38Decode,
    scratch: &mut Qwen38VerificationScratch,
    chunk: &AttentionChunk<'_>,
    tokens: &[u32],
    accepted: usize,
) -> Result<(Vec<u16>, Vec<f64>, f64)> {
    let eager = model.verify_suffix(chunk, scratch, tokens)?;
    let eager_logits = read_logits(eager.logits(), eager.stream(), eager.rows() * VOCAB_SIZE)?;
    eager.commit(0)?;
    model.stage_verification(chunk, scratch, tokens)?;
    model.stream().sync()?;
    Q35Graph::begin_capture(model.stream())?;
    let forward = model.forward_verification(chunk, scratch, None);
    let graph = Q35Graph::end_capture(model.stream());
    forward?;
    let graph = graph?;
    graph.launch(model.stream())?;
    model.stream().sync()?;
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        model.stage_verification(chunk, scratch, tokens)?;
        graph.launch(model.stream())?;
        model.stream().sync()?;
        samples.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    let verified = Qwen38VerifiedSuffix {
        model,
        scratch,
        slot: chunk.slot(),
        rows: chunk.rows(),
    };
    let logits = read_logits(verified.logits(), verified.stream(), eager_logits.len())?;
    compare(&logits, &eager_logits, "CUDA graph verification")?;
    let start = Instant::now();
    verified.commit(accepted)?;
    model.stream().sync()?;
    Ok((logits, samples, start.elapsed().as_secs_f64() * 1000.0))
}

fn check_serial(
    model: &mut Qwen38Decode,
    serial: &mut Serial,
    saved: &mut Qwen38PrefixState,
    tokens: &[u32],
    verified: &[u16],
    accepted: usize,
) -> Result<Vec<f64>> {
    if accepted == 0 {
        model.save_prefix(CONTROL, saved)?;
    }
    let mut samples = Vec::with_capacity(tokens.len());
    for (i, (&token, expected)) in tokens
        .iter()
        .zip(verified.as_chunks::<VOCAB_SIZE>().0)
        .enumerate()
    {
        samples.push(serial.step(model, token, PREFIX + i + 1)?);
        let logits = read_logits(model.logits(), model.stream(), VOCAB_SIZE)?;
        compare(
            expected,
            &logits,
            &format!("shape {} at row {i}", tokens.len()),
        )?;
        if accepted == i + 1 {
            model.save_prefix(CONTROL, saved)?;
        }
    }
    model.restore_prefix(CONTROL, saved)?;
    Ok(samples)
}

fn compare_recurrent_slots(model: &Qwen38Decode) -> Result<usize> {
    let mut matched = 0;
    for (index, layer) in model.layers.iter().enumerate() {
        if let Layer::Recurrent(_, state) = layer {
            matched += state
                .compare_slots(CONTROL, TARGET, model.stream())
                .with_context(|| format!("recurrent layer {index}"))?;
        }
    }
    Ok(matched)
}

#[test]
#[ignore = "requires the idle fixed GB10 and the long QWEN38_FULL_PREFILL_REFERENCE_DIR"]
fn verified_suffix_matches_serial_and_overwrites_rejected_kv() -> Result<()> {
    let reference = load_reference()?;
    let case = reference
        .cases
        .iter()
        .find(|case| case.chunks == [2048, 2048, 2048, 2048, 65])
        .context("missing long-prompt test tokens")?;
    ensure!(
        case.tokens.len() >= PREFIX + CAPACITY + 2,
        "missing verification test tokens"
    );
    let stride = reference.context.div_ceil(PAGE_TOKENS);
    let pages: Vec<Vec<_>> = (0..3)
        .map(|i| (i * stride + 1..=(i + 1) * stride).collect())
        .collect();
    let row = |i: usize| AttentionRow {
        pages: &pages[i],
        shared_prefix_pages: 0,
        length: 1,
    };
    let mut model = Qwen38Decode::load(3, 3 * stride + 1, reference.context)?;
    let prepared = AttentionBatch::upload(
        &[row(0), row(CONTROL), row(TARGET)],
        model.pages,
        model.positions,
        model.stream(),
    )?;
    let mut prompt = model.prompt_scratch(QWEN38_PREFILL_CHUNK_ROWS)?;
    let mut scratch = model.verification_scratch(CAPACITY)?;
    let mut saved = model.prefix_state()?;
    let mut control = Serial::capture(&mut model, row(CONTROL), CONTROL)?;
    let mut target = Serial::capture(&mut model, row(TARGET), TARGET)?;
    for start in (0..SAVED_PREFIX).step_by(QWEN38_PREFILL_CHUNK_ROWS) {
        append_prompt(
            &mut model,
            &prepared,
            &mut prompt,
            0,
            start,
            &case.tokens[start..start + QWEN38_PREFILL_CHUNK_ROWS],
        )?;
    }
    let mut results = Vec::new();
    for &(width, accepted) in SHAPES {
        for slot in [CONTROL, TARGET] {
            model.copy_prompt_prefix(0, slot, 0..SAVED_PREFIX, None)?;
            append_prompt(
                &mut model,
                &prepared,
                &mut prompt,
                slot,
                SAVED_PREFIX,
                &case.tokens[SAVED_PREFIX..PREFIX],
            )?;
        }
        model.stream().sync()?;
        let tokens = &case.tokens[PREFIX..PREFIX + width];
        let chunk = AttentionChunk::new(&prepared, TARGET, PREFIX, width)?;
        let (logits, verification_ms, commit_ms) =
            verify_and_commit(&mut model, &mut scratch, &chunk, tokens, accepted)?;
        let serial_ms = check_serial(
            &mut model,
            &mut control,
            &mut saved,
            tokens,
            &logits,
            accepted,
        )?;
        let matched_state_words = compare_recurrent_slots(&model)?;
        for i in 0..2 {
            let length = PREFIX + accepted + i + 1;
            let replacement = (case.tokens[length - 1] + 1) % u32::try_from(VOCAB_SIZE)?;
            control.step(&mut model, replacement, length)?;
            let expected = read_logits(model.logits(), model.stream(), VOCAB_SIZE)?;
            target.step(&mut model, replacement, length)?;
            let got = read_logits(model.logits(), model.stream(), VOCAB_SIZE)?;
            compare(
                &got,
                &expected,
                &format!("width {width} after keeping {accepted}, step {i}"),
            )?;
        }
        results.push(json!({
            "width": width, "accepted_inputs": accepted, "prefix": PREFIX,
            "matched_logits": (2 * width + 2) * VOCAB_SIZE,
            "matched_state_words": matched_state_words,
            "verification_samples_ms": verification_ms, "commit_ms": commit_ms, "serial_step_ms": serial_ms,
        }));
    }
    if let Some(receipt) = std::env::var_os("QWEN38_VERIFICATION_RECEIPT") {
        fs::write(
            receipt,
            serde_json::to_vec_pretty(&json!({
                "checkpoint": reference.checkpoint, "context": reference.context, "shapes": results,
            }))?,
        )?;
    }
    Ok(())
}
