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

fn check_greedy_verification_output(
    model: &mut Qwen38Decode,
    layout: &VerificationLayout<'_>,
    scratch: &mut Qwen38VerificationScratch,
    tree: Option<crate::attention::TreeMetadata<'_>>,
) -> Result<()> {
    use crate::cuda::{check_cuda, ffi};
    use crate::nvfp4::GREEDY_HEAD_TILE;
    use ds_config::hw::SM_COUNT;

    let rows = layout.rows;
    let mut stripes = Q35Buf::<f32>::alloc(rows * SM_COUNT)?;
    let mut stripe_ids = Q35Buf::<i32>::alloc(rows * SM_COUNT)?;
    let mut peaks = Q35Buf::alloc(rows * (VOCAB_SIZE / GREEDY_HEAD_TILE))?;
    let mut dense_ids = Q35Buf::alloc(rows)?;
    let mut fused_ids = Q35Buf::alloc(rows)?;
    // SAFETY: Each row has a full vocabulary and disjoint reduction storage.
    let rc = unsafe {
        ffi::qwen38_argmax_bf16_rows(
            scratch.logits.as_ptr(),
            stripes.as_mut_ptr(),
            stripe_ids.as_mut_ptr(),
            dense_ids.as_mut_ptr(),
            i32::try_from(VOCAB_SIZE)?,
            i32::try_from(rows)?,
            model.stream().raw(),
        )
    };
    check_cuda(rc, "sample dense Qwen verifier logits")?;
    model.forward_verifications_to(
        layout,
        scratch,
        None,
        tree,
        Some((&mut peaks, &mut fused_ids)),
    )?;
    let mut dense = vec![0; rows];
    let mut fused = vec![0; rows];
    dense_ids.copy_to_host(&mut dense, model.stream())?;
    fused_ids.copy_to_host(&mut fused, model.stream())?;
    model.stream().sync()?;
    ensure!(dense == fused, "fused Qwen verifier changed a greedy token");
    Ok(())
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

#[test]
#[ignore = "requires the idle fixed GB10 and the long QWEN38_FULL_PREFILL_REFERENCE_DIR"]
fn real_weight_tree_logits_match_independent_paths() -> Result<()> {
    use crate::attention::{TREE_NODES, TreeMetadata, VerificationMode};

    const PARENTS: [i32; TREE_NODES] = [
        -1, 0, 1, 2, 1, 3, 2, 4, 0, 5, 7, 7, 8, 6, 9, 11, 10, 14, 15, 16, 17,
    ];
    const MAX_LINEAGE: usize = 16;
    let reference = load_reference()?;
    let fixture = reference
        .cases
        .iter()
        .find(|case| case.chunks == [2048, 2048, 2048, 2048, 65])
        .context("missing long-prompt test tokens")?;
    let context = ds_config::qwen35::CONTEXT_LENGTH;
    let page_count = context.div_ceil(PAGE_TOKENS);
    let pages: Vec<_> = (1..=page_count).collect();
    let mut model = Qwen38Decode::load_with_verifier(1, page_count + 1, context, VerificationMode::Tree)?;
    let batch = AttentionBatch::upload(
        &[AttentionRow {
            pages: &pages,
            shared_prefix_pages: 0,
            length: 1,
        }],
        model.pages,
        context,
        model.stream(),
    )?;
    let mut prompt = model.prompt_scratch(QWEN38_PREFILL_CHUNK_ROWS)?;
    let mut packed = model.verification_scratch(TREE_NODES)?;
    let mut linear = model.verification_scratch(TREE_NODES)?;
    let mut parents = Q35Buf::alloc(TREE_NODES)?;
    let mut lineage = Q35Buf::alloc(TREE_NODES * MAX_LINEAGE)?;

    let paths: Vec<Vec<_>> = (0..TREE_NODES)
        .map(|node| {
            let mut path = vec![node];
            let mut parent = PARENTS[node];
            while parent >= 0 {
                let row = parent.cast_unsigned() as usize;
                path.push(row);
                parent = PARENTS[row];
            }
            path.reverse();
            path
        })
        .collect();
    let mut routes = [0i32; TREE_NODES * MAX_LINEAGE];
    for (node, path) in paths.iter().enumerate() {
        let base = node * MAX_LINEAGE;
        routes[base] = i32::try_from(path.len() - 1)?;
        for (index, &row) in path[..path.len() - 1].iter().enumerate() {
            routes[base + index + 1] = i32::try_from(row)?;
        }
    }
    parents.copy_from_host(&PARENTS, model.stream())?;
    lineage.copy_from_host(&routes, model.stream())?;
    let tree = TreeMetadata {
        parents: &parents,
        lineage: &lineage,
    };

    for prefix in [9_122, 18_207, 32_767] {
        model.reset_row(0)?;
        let context_ids: Vec<_> = fixture
            .tokens
            .iter()
            .copied()
            .cycle()
            .take(prefix)
            .collect();
        for (index, tokens) in context_ids.chunks(QWEN38_PREFILL_CHUNK_ROWS).enumerate() {
            append_prompt(
                &mut model,
                &batch,
                &mut prompt,
                0,
                index * QWEN38_PREFILL_CHUNK_ROWS,
                tokens,
            )?;
        }
        let node_tokens = &fixture.tokens[3973..3973 + TREE_NODES];
        let chunk = [AttentionChunk::new(&batch, 0, prefix, TREE_NODES)?];
        let tree_layout = VerificationLayout::new_tree(&chunk)?;
        model.stage_verifications(&tree_layout, &mut packed, node_tokens)?;
        let positions = paths
            .iter()
            .map(|path| i32::try_from(prefix + path.len()))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        packed.lengths.copy_from_host(&positions, model.stream())?;
        model.forward_verifications_with_tree(&tree_layout, &mut packed, None, Some(tree))?;
        let actual = read_logits(&packed.logits, model.stream(), TREE_NODES * VOCAB_SIZE)?;
        check_greedy_verification_output(&mut model, &tree_layout, &mut packed, Some(tree))?;
        let mut saved = model.prefix_state()?;
        model.save_prefix(0, &mut saved)?;
        for (node, path) in paths.iter().enumerate() {
            let branch: Vec<_> = path.iter().map(|&row| node_tokens[row]).collect();
            let one = AttentionChunk::new(&batch, 0, prefix, branch.len())?;
            let reference = model.verify_suffix(&one, &mut linear, &branch)?;
            let wanted = read_logits(
                reference.logits(),
                reference.stream(),
                branch.len() * VOCAB_SIZE,
            )?;
            compare(
                &actual[node * VOCAB_SIZE..(node + 1) * VOCAB_SIZE],
                &wanted[(branch.len() - 1) * VOCAB_SIZE..],
                &format!("independent target tree node {node} at {prefix}"),
            )?;
            reference.commit(branch.len())?;
            let next = AttentionChunk::new(&batch, 0, prefix + branch.len(), 1)?;
            let follow = [fixture.tokens[4012 + node]];
            let continuation = model.verify_suffix(&next, &mut linear, &follow)?;
            let expected_next =
                read_logits(continuation.logits(), continuation.stream(), VOCAB_SIZE)?;
            continuation.commit(0)?;
            model.restore_prefix(0, &saved)?;

            model.commit_tree(&tree_layout, path, &packed.updates)?;
            let continuation = model.verify_suffix(&next, &mut linear, &follow)?;
            let actual_next =
                read_logits(continuation.logits(), continuation.stream(), VOCAB_SIZE)?;
            compare(
                &actual_next,
                &expected_next,
                &format!("tree commit continuation {node} at {prefix}"),
            )?;
            continuation.commit(0)?;
            model.restore_prefix(0, &saved)?;
        }
        // One nine-row, one-fork graph serves as the timing control.
        let ordinary = [AttentionChunk::new(&batch, 0, prefix, 9)?];
        let control_layout = VerificationLayout::new(&ordinary)?.with_forks(7, 2)?;
        model.stage_verifications(&control_layout, &mut linear, &node_tokens[..9])?;
        linear.ancestors.copy_from_host(&[3], model.stream())?;
        let shared = prefix + 3;
        let lengths = [
            i32::try_from(prefix + 1)?,
            i32::try_from(prefix + 2)?,
            i32::try_from(prefix + 3)?,
            i32::try_from(prefix + 4)?,
            i32::try_from(prefix + 5)?,
            i32::try_from(prefix + 6)?,
            i32::try_from(prefix + 7)?,
            i32::try_from(shared + 1)?,
            i32::try_from(shared + 2)?,
        ];
        linear.lengths.copy_from_host(&lengths, model.stream())?;
        model.stream().sync()?;
        Q35Graph::begin_capture(model.stream())?;
        let forward =
            model.forward_verifications_with_tree(&tree_layout, &mut packed, None, Some(tree));
        let captured = Q35Graph::end_capture(model.stream());
        forward?;
        let tree_graph = captured?;
        Q35Graph::begin_capture(model.stream())?;
        let forward = model.forward_verifications(&control_layout, &mut linear, None);
        let captured = Q35Graph::end_capture(model.stream());
        forward?;
        let control = captured?;
        let mut elapsed = [Vec::new(), Vec::new()];
        let graphs = [&tree_graph, &control];
        for round in 0..8 {
            for visit in 0..2 {
                let selected = (round + visit) % 2;
                let graph = graphs[selected];
                graph.launch(model.stream())?;
                model.stream().sync()?;
                let start = Instant::now();
                graph.launch(model.stream())?;
                model.stream().sync()?;
                elapsed[selected].push(start.elapsed().as_secs_f64() * 1e3);
            }
        }
        for samples in &mut elapsed {
            samples.sort_by(f64::total_cmp);
        }
        let median = |samples: &[f64]| (samples[3] + samples[4]) / 2.;
        println!(
            "TREE_VERDICT prefix={prefix} nodes={TREE_NODES} exact_logits={} exact_commit_logits={} tree_ms={:.3} one_fork_ms={:.3}",
            actual.len(),
            TREE_NODES * VOCAB_SIZE,
            median(&elapsed[0]),
            median(&elapsed[1])
        );
    }
    Ok(())
}
