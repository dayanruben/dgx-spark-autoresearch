//! Compare shared-weight verification with independent suffixes on real weights.

use ds_config::qwen35::CONTEXT_LENGTH;
use serde_json::Value;

use super::*;
use crate::dflash2::DRAFT_TOKENS;

const SLOTS: usize = crate::QWEN38_MAX_SLOTS;
const WIDTH: usize = DRAFT_TOKENS + 1;
const TAILS: [usize; SLOTS] = [13, 5, 15, 9, 31, 56];
const COMMITS: [usize; SLOTS] = [0, 1, 6, WIDTH, WIDTH, 5];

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
    committed: usize,
    token: u32,
) -> Result<Vec<u16>> {
    let prefix = SAVED_PREFIX + TAILS[slot] + committed;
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
        expected.push(continuation(
            model, batch, scratch, slot, COMMITS[slot], alternate(slot),
        )?);
        model.restore_prefix(slot, saved)?;
    }
    let mut invalid = [1; SLOTS];
    invalid[SLOTS - 1] = WIDTH + 1;
    let rejected = model.verify_suffixes(chunks, scratch, tokens)?.commit(&invalid);
    ensure!(rejected.is_err(), "invalid packed acceptance was committed");
    model
        .verify_suffixes(chunks, scratch, tokens)?
        .commit(&COMMITS)?;
    for (slot, want) in expected.iter().enumerate() {
        let got = continuation(model, batch, scratch, slot, COMMITS[slot], alternate(slot))?;
        compare(&got, want, &format!("packed rollback for slot {slot}"))?;
    }
    Ok(())
}

fn full_context_verifier() -> Result<(Qwen38Decode, AttentionBatch)> {
    let context_pages = CONTEXT_LENGTH.div_ceil(PAGE_TOKENS);
    let pages: Vec<Vec<_>> = (0..SLOTS)
        .map(|i| (i * context_pages + 1..=(i + 1) * context_pages).collect())
        .collect();
    let model = Qwen38Decode::load(SLOTS, SLOTS * context_pages + 1, CONTEXT_LENGTH)?;
    let rows: Vec<_> = pages
        .iter()
        .map(|pages| AttentionRow {
            pages,
            shared_prefix_pages: 0,
            length: 1,
        })
        .collect();
    let batch = AttentionBatch::upload(&rows, model.pages, model.positions, model.stream())?;
    Ok((model, batch))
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
    let (mut model, batch) = full_context_verifier()?;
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

fn stage_fork_inputs(
    model: &Qwen38Decode,
    layout: &VerificationLayout<'_>,
    chunks: &[AttentionChunk<'_>],
    scratch: &mut Qwen38VerificationScratch,
    tokens: &[u32],
    shared: [usize; SLOTS],
) -> Result<()> {
    model.stage_verifications(layout, scratch, tokens)?;
    let mut lengths = [0; SLOTS * WIDTH];
    for ((span, chunk), shared) in layout.spans().iter().zip(chunks).zip(shared) {
        for (row, length) in lengths[span.offset..span.offset + WIDTH].iter_mut().enumerate() {
            let offset = if row < span.rows {
                row
            } else {
                shared + row - span.rows
            };
            *length = i32::try_from(chunk.prefix() + offset + 1)?;
        }
    }
    let ancestors = shared.map(|value| i32::try_from(value).expect("test ancestor fits i32"));
    scratch.lengths.copy_from_host(&lengths, model.stream())?;
    scratch.ancestors.copy_from_host(&ancestors, model.stream())?;
    model.stream().sync()
}

#[test]
#[ignore = "requires the idle fixed GB10 and the long QWEN38_FULL_PREFILL_REFERENCE_DIR"]
fn shared_forks_match_independent_causal_verification() -> Result<()> {
    check_shared_forks(&[2, 0, 5, 3, 1, 4])
}

#[test]
#[ignore = "requires the idle fixed GB10 and the long QWEN38_FULL_PREFILL_REFERENCE_DIR"]
fn four_shared_forks_match_independent_causal_verification() -> Result<()> {
    check_shared_forks(&[2, 0, 5, 3])
}

fn shared_fixture_batch(
    model: &Qwen38Decode,
    batch: &AttentionBatch,
    slots: &[usize],
) -> Result<AttentionBatch> {
    let context_pages = CONTEXT_LENGTH.div_ceil(PAGE_TOKENS);
    let pages: Vec<Vec<_>> = (0..SLOTS)
        .map(|slot| (slot * context_pages + 1..=(slot + 1) * context_pages).collect())
        .collect();
    let rows: Vec<_> = pages.iter().map(|pages| AttentionRow {
        pages, shared_prefix_pages: 0, length: 1,
    }).collect();
    let stream = model.stream();
    let mut shared = AttentionBatch::upload(&rows, model.pages, model.positions, stream)?;
    shared.interleaved_verification = true;
    for &slot in slots.iter().filter(|&&slot| slot != 0) {
        shared.mirror_prefix_pages(batch, slot, 0, SAVED_PREFIX / PAGE_TOKENS, stream)?;
    }
    Ok(shared)
}

fn check_shared_forks(slots: &[usize]) -> Result<()> {
    let requests = slots.len();
    let rows = requests * WIDTH;
    const SHARED: [usize; SLOTS] = [2, 4, 1, 6, 2, 5];
    const FORK: usize = 2;
    const PRIMARY: usize = WIDTH - FORK;
    const COMMITTED_ANCESTORS: [usize; SLOTS] = [SHARED[0], 0, SHARED[2], 0, SHARED[4], 0];
    const RETAINED: [usize; SLOTS] = [SHARED[0] + 2, 0, SHARED[2] + 1, PRIMARY, SHARED[4] + 1, 1];
    let reference = load_reference()?;
    let case = reference
        .cases
        .iter()
        .find(|c| c.chunks == [2048, 2048, 2048, 2048, 65])
        .context("missing long Qwen verifier input")?;
    let (mut model, batch) = full_context_verifier()?;
    let saved = seed(&mut model, &batch, &case.tokens)?;
    let shared_verifier = (requests == 4
        && std::env::var_os("QWEN38_TRIAL_SHARED_VERIFIER").is_some_and(|flag| flag == "1"))
        .then(|| shared_fixture_batch(&model, &batch, slots))
        .transpose()?;
    let verify_batch = shared_verifier.as_ref().unwrap_or(&batch);
    let mut packed = model.verification_scratch(SLOTS * WIDTH)?;
    let mut reference_scratch = model.verification_scratch(WIDTH)?;
    let mut expected = Vec::new();
    let mut packed_ids = Vec::new();
    let mut chunks = Vec::new();
    let vocab = u32::try_from(VOCAB_SIZE)?;
    for (request, &slot) in slots.iter().enumerate() {
        let shared = SHARED[request];
        let prefix = SAVED_PREFIX + TAILS[slot];
        let main = &case.tokens[prefix..prefix + PRIMARY];
        let fork = [(main[shared] + 1) % vocab, case.tokens[prefix + PRIMARY]];
        let mut joined = Vec::from(&main[..shared]);
        joined.extend(fork);
        let primary_chunk = AttentionChunk::new(&batch, slot, prefix, PRIMARY)?;
        let result = model.verify_suffix(&primary_chunk, &mut reference_scratch, main)?;
        let primary = read_logits(result.logits(), result.stream(), PRIMARY * VOCAB_SIZE)?;
        let fork_chunk = AttentionChunk::new(&batch, slot, prefix, joined.len())?;
        let result = model.verify_suffix(&fork_chunk, &mut reference_scratch, &joined)?;
        let logits = read_logits(result.logits(), result.stream(), joined.len() * VOCAB_SIZE)?;
        let alternate = logits[shared * VOCAB_SIZE..].to_vec();
        let retained = RETAINED[request];
        if COMMITTED_ANCESTORS[request] != 0 {
            result.commit(retained)?;
        } else if retained != 0 {
            model
                .verify_suffix(&primary_chunk, &mut reference_scratch, main)?
                .commit(retained)?;
        }
        let token = case.tokens[prefix + PRIMARY + 1];
        let next = continuation(
            &mut model, &batch, &mut reference_scratch, slot, retained, token,
        )?;
        expected.push((primary, alternate, next, token));
        model.restore_prefix(slot, &saved)?;
        packed_ids.extend(main);
        packed_ids.extend(fork);
        chunks.push(AttentionChunk::new(verify_batch, slot, prefix, WIDTH)?);
    }
    let layout = VerificationLayout::new(&chunks)?.with_forks(PRIMARY, FORK)?;
    stage_fork_inputs(&model, &layout, &chunks, &mut packed, &packed_ids, SHARED)?;
    let graph = capture(&mut model, |model| {
        model.forward_verifications(&layout, &mut packed, None)
    })?;
    let actual = read_logits(&packed.logits, model.stream(), rows * VOCAB_SIZE)?;
    for (request, (primary, alternate, ..)) in expected.iter().enumerate() {
        let start = request * WIDTH * VOCAB_SIZE;
        let split = start + PRIMARY * VOCAB_SIZE;
        compare(&actual[start..split], primary, "fork's primary logits")?;
        compare(
            &actual[split..split + FORK * VOCAB_SIZE],
            alternate,
            "fork's alternate logits",
        )?;
    }
    let mut times = Vec::new();
    for _ in 0..6 {
        times.push(replay(&graph, &model)?);
    }
    check_greedy_verification_output(&mut model, &layout, &mut packed, None)?;
    model.commit_forks(&layout, &RETAINED[..requests], &COMMITTED_ANCESTORS[..requests], &packed.updates)?;
    for (request, (_, _, want, token)) in expected.iter().enumerate() {
        let slot = slots[request];
        let got = continuation(
            &mut model, &batch, &mut reference_scratch, slot, RETAINED[request], *token,
        )?;
        compare(&got, want, "continuation after fork commit")?;
    }
    let receipt = json!({"queries": rows, "slots": slots, "shared_rows": &SHARED[..requests],
        "committed_ancestors": &COMMITTED_ANCESTORS[..requests], "retained_rows": &RETAINED[..requests],
        "matched_logits": actual.len(), "matched_continuations": requests * VOCAB_SIZE,
        "interleaved": layout.uses_interleaving(), "graph_ms": times});
    if let Some(path) = std::env::var_os("QWEN38_FORK_RECEIPT") {
        fs::write(path, serde_json::to_vec_pretty(&receipt)?)?;
    }
    eprintln!("{receipt}");
    Ok(())
}
