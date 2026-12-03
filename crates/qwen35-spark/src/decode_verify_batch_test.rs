//! Compare shared-weight verification with independent suffixes on real weights.

use ds_config::qwen35::CONTEXT_LENGTH;
use serde_json::Value;

use super::*;
use crate::dflash2::DRAFT_TOKENS;

const SLOTS: usize = 4;
const WIDTH: usize = DRAFT_TOKENS + 1;
const TAILS: [usize; SLOTS] = [13, 5, 15, 9];
const COMMITS: [usize; SLOTS] = [0, 1, 6, WIDTH];

fn capture(
    model: &mut Qwen38Decode,
    forward: impl FnOnce(&mut Qwen38Decode) -> Result<()>,
) -> Result<Q35Graph> {
    model.stream().sync()?;
    Q35Graph::begin_capture(model.stream())?;
    let forward = forward(model);
    let graph = Q35Graph::end_capture(model.stream());
    forward?;
    let graph = graph?;
    graph.launch(model.stream())?;
    model.stream().sync()?;
    Ok(graph)
}

fn replay(graph: &Q35Graph, model: &Qwen38Decode) -> Result<f64> {
    let start = Instant::now();
    graph.launch(model.stream())?;
    model.stream().sync()?;
    Ok(start.elapsed().as_secs_f64() * 1_000.0)
}

fn seed(
    model: &mut Qwen38Decode,
    batch: &AttentionBatch,
    tokens: &[u32],
) -> Result<Qwen38PrefixState> {
    let mut prompt = model.prompt_scratch(QWEN38_PREFILL_CHUNK_ROWS)?;
    for start in (0..SAVED_PREFIX).step_by(QWEN38_PREFILL_CHUNK_ROWS) {
        append_prompt(
            model,
            batch,
            &mut prompt,
            0,
            start,
            &tokens[start..start + QWEN38_PREFILL_CHUNK_ROWS],
        )?;
    }
    for slot in 1..SLOTS {
        model.copy_prompt_prefix(0, slot, 0..SAVED_PREFIX, None)?;
    }
    for (slot, tail) in TAILS.into_iter().enumerate() {
        append_prompt(
            model,
            batch,
            &mut prompt,
            slot,
            SAVED_PREFIX,
            &tokens[SAVED_PREFIX..SAVED_PREFIX + tail],
        )?;
    }
    let mut saved = model.prefix_state()?;
    for slot in 0..SLOTS {
        model.save_prefix(slot, &mut saved)?;
    }
    Ok(saved)
}

fn verify_graphs(
    model: &mut Qwen38Decode,
    chunks: &[AttentionChunk<'_>],
    tokens: &[u32],
    packed: &mut Qwen38VerificationScratch,
    independent: &mut [Qwen38VerificationScratch],
) -> Result<Value> {
    let layout = VerificationLayout::new(chunks)?;
    model.stage_verifications(&layout, packed, tokens)?;
    for ((chunk, span), scratch) in chunks.iter().zip(layout.spans()).zip(&mut *independent) {
        model.stage_verification(
            chunk,
            scratch,
            &tokens[span.offset..span.offset + span.rows],
        )?;
    }
    let single_graph = capture(model, |m| {
        for (chunk, scratch) in chunks.iter().zip(&mut *independent) {
            m.forward_verification(chunk, scratch, None)?;
        }
        Ok(())
    })?;
    let packed_graph = capture(model, |m| m.forward_verifications(&layout, packed, None))?;
    let actual = read_logits(&packed.logits, model.stream(), layout.rows * VOCAB_SIZE)?;
    for (span, scratch) in layout.spans().iter().zip(independent) {
        let expected = read_logits(&scratch.logits, model.stream(), span.rows * VOCAB_SIZE)?;
        let begin = span.offset * VOCAB_SIZE;
        compare(
            &actual[begin..begin + expected.len()],
            &expected,
            &format!("packed logits for slot {}", span.slot),
        )?;
    }
    let mut single_ms = Vec::new();
    let mut packed_ms = Vec::new();
    for trial in 0..6 {
        if trial % 2 == 0 {
            single_ms.push(replay(&single_graph, model)?);
            packed_ms.push(replay(&packed_graph, model)?);
        } else {
            packed_ms.push(replay(&packed_graph, model)?);
            single_ms.push(replay(&single_graph, model)?);
        }
    }
    Ok(
        json!({"slots": chunks.len(), "queries": layout.rows, "bf16_words": actual.len(), "independent_ms": single_ms, "packed_ms": packed_ms}),
    )
}

fn continuation(
    model: &mut Qwen38Decode,
    batch: &AttentionBatch,
    scratch: &mut Qwen38VerificationScratch,
    slot: usize,
    token: u32,
) -> Result<Vec<u16>> {
    let prefix = SAVED_PREFIX + TAILS[slot] + COMMITS[slot];
    let next = AttentionChunk::new(batch, slot, prefix, 1)?;
    let verified = model.verify_suffix(&next, scratch, &[token])?;
    read_logits(verified.logits(), verified.stream(), VOCAB_SIZE)
}

fn check_commit(
    model: &mut Qwen38Decode,
    batch: &AttentionBatch,
    saved: &Qwen38PrefixState,
    chunks: &[AttentionChunk<'_>],
    scratch: &mut Qwen38VerificationScratch,
    tokens: &[u32],
) -> Result<()> {
    let vocab = u32::try_from(VOCAB_SIZE)?;
    let alternate = |slot: usize| (tokens[slot * WIDTH + COMMITS[slot].min(WIDTH - 1)] + 1) % vocab;
    let mut expected = Vec::new();
    for (slot, chunk) in chunks.iter().enumerate() {
        let start = slot * WIDTH;
        model
            .verify_suffix(chunk, scratch, &tokens[start..start + WIDTH])?
            .commit(COMMITS[slot])?;
        expected.push(continuation(model, batch, scratch, slot, alternate(slot))?);
        model.restore_prefix(slot, saved)?;
    }
    let rejected = model
        .verify_suffixes(chunks, scratch, tokens)?
        .commit(&[1, 1, 1, WIDTH + 1]);
    ensure!(rejected.is_err(), "invalid packed acceptance was committed");
    model
        .verify_suffixes(chunks, scratch, tokens)?
        .commit(&COMMITS)?;
    for (slot, want) in expected.iter().enumerate() {
        let got = continuation(model, batch, scratch, slot, alternate(slot))?;
        compare(&got, want, &format!("packed rollback for slot {slot}"))?;
    }
    Ok(())
}

#[test]
#[ignore = "requires the idle fixed GB10 and the long QWEN38_FULL_PREFILL_REFERENCE_DIR"]
fn packed_suffixes_match_independent_verification_and_rollback() -> Result<()> {
    let reference = load_reference()?;
    let case = reference
        .cases
        .iter()
        .find(|c| c.chunks == [2048, 2048, 2048, 2048, 65])
        .context("missing long Qwen verifier input")?;
    let context_pages = CONTEXT_LENGTH.div_ceil(PAGE_TOKENS);
    let pages: Vec<Vec<_>> = (0..SLOTS)
        .map(|i| (i * context_pages + 1..=(i + 1) * context_pages).collect())
        .collect();
    let mut model = Qwen38Decode::load(SLOTS, SLOTS * context_pages + 1, CONTEXT_LENGTH)?;
    let rows: Vec<_> = pages
        .iter()
        .map(|pages| AttentionRow {
            pages,
            shared_prefix_pages: 0,
            length: 1,
        })
        .collect();
    let batch = AttentionBatch::upload(&rows, model.pages, model.positions, model.stream())?;
    let saved = seed(&mut model, &batch, &case.tokens)?;
    let mut packed = model.verification_scratch(SLOTS * WIDTH)?;
    let mut independent = (0..SLOTS)
        .map(|_| model.verification_scratch(WIDTH))
        .collect::<Result<Vec<_>>>()?;
    let chunks = TAILS
        .into_iter()
        .enumerate()
        .map(|(slot, tail)| AttentionChunk::new(&batch, slot, SAVED_PREFIX + tail, WIDTH))
        .collect::<Result<Vec<_>>>()?;
    let tokens: Vec<_> = TAILS
        .into_iter()
        .flat_map(|tail| {
            let start = SAVED_PREFIX + tail;
            case.tokens[start..start + WIDTH].iter().copied()
        })
        .collect();
    let mut timings = Vec::new();
    for n in [2, SLOTS] {
        timings.push(verify_graphs(
            &mut model,
            &chunks[..n],
            &tokens[..n * WIDTH],
            &mut packed,
            &mut independent[..n],
        )?);
    }
    check_commit(&mut model, &batch, &saved, &chunks, &mut packed, &tokens)?;
    let receipt = json!({"context_capacity_per_slot": CONTEXT_LENGTH, "prefix_lengths": TAILS.map(|tail| SAVED_PREFIX + tail),
                         "committed_inputs": COMMITS, "continuation_words": SLOTS * VOCAB_SIZE, "trials": timings});
    if let Some(path) = std::env::var_os("QWEN38_VERIFY_BATCH_RECEIPT") {
        fs::write(path, serde_json::to_vec_pretty(&receipt)?)?;
    }
    eprintln!("{receipt}");
    Ok(())
}
