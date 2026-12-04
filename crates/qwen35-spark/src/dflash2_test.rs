//! Replay the pinned vLLM `DFlash2` context and proposal trace on the GB10.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Instant,
};

use serde::Deserialize;

use super::*;
use crate::{cuda::Q35Graph, engine::MAX_DECODE_BATCH};

#[derive(Deserialize)]
struct Reference {
    draft: String,
    target: String,
    vllm: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    prompt_tokens: usize,
    rounds: Vec<Round>,
}

#[derive(Deserialize)]
struct Round {
    directory: String,
    attention: Vec<Value>,
    rejected: usize,
    tensors: BTreeMap<String, Tensor>,
}

#[derive(Deserialize)]
struct Tensor {
    file: String,
    shape: Vec<usize>,
    dtype: String,
}

impl Round {
    fn tensor(&self, root: &Path, key: &str) -> Result<(&Tensor, Vec<u8>)> {
        let tensor = self
            .tensors
            .get(key)
            .with_context(|| format!("missing DFlash2 fixture {key}"))?;
        let bytes = fs::read(root.join(&self.directory).join(&tensor.file))?;
        let size = match tensor.dtype.as_str() {
            "torch.bfloat16" => 2,
            "torch.int32" | "torch.float32" => 4,
            "torch.int64" => 8,
            extra => anyhow::bail!("unexpected DFlash2 fixture dtype {extra}"),
        };
        ensure!(
            bytes.len() == size * tensor.shape.iter().product::<usize>(),
            "invalid fixture size for {key}"
        );
        Ok((tensor, bytes))
    }

    fn integers(&self, root: &Path, key: &str) -> Result<Vec<i64>> {
        let (tensor, bytes) = self.tensor(root, key)?;
        Ok(match tensor.dtype.as_str() {
            "torch.int32" => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&word| i64::from(i32::from_le_bytes(word)))
                .collect(),
            "torch.int64" => bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&word| i64::from_le_bytes(word))
                .collect(),
            extra => anyhow::bail!("fixture {key} has noninteger dtype {extra}"),
        })
    }

    fn compare_bf16(
        &self,
        root: &Path,
        key: &str,
        device: &Q35Buf<u16>,
        count: usize,
        stream: &Q35Stream,
    ) -> Result<Value> {
        let (_, bytes) = self.tensor(root, key)?;
        ensure!(
            count > 0 && bytes.len() >= 2 * count,
            "missing BF16 fixture values for {key}"
        );
        let mut actual = vec![0; count];
        device.copy_to_host(&mut actual, stream)?;
        stream.sync()?;
        let mut exact = 0;
        let mut max_error = 0.0_f32;
        let mut abs_error = 0.0_f64;
        for (&got, &want) in actual.iter().zip(bytes.as_chunks::<2>().0) {
            let want = u16::from_le_bytes(want);
            exact += usize::from(got == want);
            let f32_from_bf = |word| f32::from_bits(u32::from(word) << 16);
            let error = (f32_from_bf(got) - f32_from_bf(want)).abs();
            ensure!(error.is_finite(), "nonfinite DFlash2 output in {key}");
            max_error = max_error.max(error);
            abs_error += f64::from(error);
        }
        Ok(
            json!({"count": count, "exact": exact, "mae": abs_error / f64::from(u32::try_from(count)?),
                  "max_abs_error": max_error}),
        )
    }
}

fn load_reference() -> Result<(PathBuf, Reference)> {
    let input = std::env::var_os("QWEN38_DFLASH2_REFERENCE_DIR")
        .context("set QWEN38_DFLASH2_REFERENCE_DIR to a pinned draft replay fixture")?;
    let dir = Path::new(&input).canonicalize()?;
    std::env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
    let manifest: Reference = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    for (snapshot, expected) in [
        (ds_config::require_qwen38_nvfp4()?, &manifest.target),
        (ds_config::require_qwen38_dflash2()?, &manifest.draft),
    ] {
        ensure!(
            snapshot
                .canonicalize()?
                .file_name()
                .and_then(|f| f.to_str())
                == Some(expected.as_str()),
            "DFlash2 replay requires the fixture's exact checkpoint"
        );
    }
    ensure!(!manifest.cases.is_empty(), "missing DFlash2 cases");
    Ok((dir, manifest))
}

fn select_reference(
    draft: &mut DFlash2Draft,
    target: &Qwen38Decode,
    round: &Round,
    root: &Path,
) -> Result<[u32; DRAFT_TOKENS]> {
    let stream = target.stream();
    let (_, hidden) = round.tensor(root, "draft_hidden")?;
    ensure!(
        hidden.len() == QUERIES * HIDDEN_SIZE * 2,
        "invalid reference candidate states"
    );
    draft
        .buffers
        .sampled_hidden
        .copy_from_bytes(&hidden[HIDDEN_SIZE * 2..], stream)?;
    let candidates = round
        .integers(root, "candidate_ids")?
        .into_iter()
        .map(i32::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    ensure!(
        candidates.len() == DRAFT_TOKENS * CANDIDATES
            && candidates
                .iter()
                .all(|&id| usize::try_from(id).is_ok_and(|id| id < VOCAB_SIZE)),
        "invalid reference candidate vocabulary IDs"
    );
    let (_, unary) = round.tensor(root, "unary")?;
    let unary: Vec<f32> = unary
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&word| f32::from_le_bytes(word))
        .collect();
    ensure!(
        unary.len() == candidates.len(),
        "invalid reference unary scores"
    );
    draft
        .buffers
        .candidate_ids
        .copy_from_host(&candidates, stream)?;
    draft.buffers.unary.copy_from_host(&unary, stream)?;
    draft.select(1, stream)?;
    draft.read_proposals(target)
}

fn timed_replays(
    draft: &mut DFlash2Draft,
    target: &Qwen38Decode,
    cache: &mut DFlash2Context,
    anchor: u32,
) -> Result<([u32; DRAFT_TOKENS], Vec<f64>)> {
    let stream = target.stream();
    draft.stage(cache, target, anchor)?;
    stream.sync()?;
    Q35Graph::begin_capture(stream)?;
    let forward = draft.forward(cache, target);
    let graph = Q35Graph::end_capture(stream);
    forward?;
    let graph = graph?;
    graph.launch(stream)?;
    stream.sync()?;
    let mut samples = Vec::new();
    let mut result = [0; DRAFT_TOKENS];
    for _ in 0..5 {
        let start = Instant::now();
        draft.stage(cache, target, anchor)?;
        graph.launch(stream)?;
        result = draft.read_proposals(target)?;
        samples.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    Ok((result, samples))
}

fn compare_layers(
    draft: &mut DFlash2Draft,
    target: &Qwen38Decode,
    cache: &mut DFlash2Context,
    round: &Round,
    dir: &Path,
) -> Result<Vec<Value>> {
    let stream = target.stream();
    begin(&mut draft.buffers, target, QUERIES)?;
    let mut trace = Vec::new();
    for (i, layer) in draft.layers.iter().enumerate() {
        layer.attend(
            &mut draft.buffers,
            &mut [&mut *cache],
            &draft.rope,
            &mut draft.blas,
            i,
            stream,
        )?;
        let query = round.compare_bf16(
            dir,
            &format!("layer{i}-query"),
            &draft.buffers.query,
            QUERIES * QUERY_WIDTH,
            stream,
        )?;
        let attention = round.compare_bf16(
            dir,
            &format!("layer{i}-attention"),
            &draft.buffers.attention,
            QUERIES * QUERY_WIDTH,
            stream,
        )?;
        layer.feed_forward(&mut draft.buffers, &mut draft.blas, QUERIES, stream)?;
        trace.push(json!({"query": query, "attention": attention}));
    }
    Ok(trace)
}

fn replay_round(
    drafter: &mut DFlash2Draft,
    target: &Qwen38Decode,
    cache: &mut DFlash2Context,
    round: &Round,
    dir: &Path,
) -> Result<Value> {
    let stream = target.stream();
    let query_ids = round.integers(dir, "query_ids")?;
    let query_positions = round.integers(dir, "query_positions")?;
    ensure!(
        query_ids.len() == QUERIES
            && query_ids[1..].iter().all(|&id| id == i64::from(MASK))
            && query_positions.len() == QUERIES,
        "unexpected DFlash2 anchor and mask block"
    );
    ensure!(
        round.integers(dir, "sample_indices")?
            == (1..=i64::try_from(DRAFT_TOKENS)?).collect::<Vec<_>>(),
        "unexpected draft sample rows"
    );
    let anchor = u32::try_from(query_ids[0])?;
    let prefix = usize::try_from(query_positions[0])?;
    let first = cache.next;
    let count = prefix
        .checked_sub(first)
        .context("DFlash2 fixture moved backward")?;
    let context = round.integers(dir, "context_positions")?;
    ensure!(
        count > 0
            && context.len() >= count
            && context[..count]
                .iter()
                .zip(cache.next..prefix)
                .all(|(&pos, index)| usize::try_from(pos) == Ok(index)),
        "invalid confirmed target positions"
    );
    let (tensor, aux) = round.tensor(dir, "aux")?;
    let &[rows, width] = tensor.shape.as_slice() else {
        anyhow::bail!("invalid target feature geometry");
    };
    ensure!(
        count <= rows && width == TARGET_FEATURE_WIDTH,
        "invalid DFlash2 context features"
    );
    let mut features = Q35Buf::alloc(rows * width)?;
    features.copy_from_bytes_staged(&aux, stream)?;
    let start = Instant::now();
    drafter.append_context(cache, target, first, &features, rows, count)?;
    stream.sync()?;
    let context_ms = start.elapsed().as_secs_f64() * 1000.0;
    let context_hidden = round.compare_bf16(
        dir,
        "context_hidden",
        &drafter.context_hidden,
        rows * HIDDEN_SIZE,
        stream,
    )?;
    drafter.stage(cache, target, anchor)?;
    let layers = compare_layers(drafter, target, cache, round, dir)?;
    let expected = round
        .integers(dir, "proposals")?
        .into_iter()
        .map(u32::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let from_reference = select_reference(drafter, target, round, dir)?;
    let eager = drafter.propose(cache, target, anchor)?;
    let final_hidden = round.compare_bf16(
        dir,
        "draft_hidden",
        &drafter.buffers.normalized,
        QUERIES * HIDDEN_SIZE,
        stream,
    )?;
    let (captured, timings) = timed_replays(drafter, target, cache, anchor)?;
    ensure!(captured == eager, "CUDA graph changed greedy draft tokens");
    Ok(
        json!({"directory": round.directory, "prefix": prefix, "rejected_inputs": round.rejected,
        "expected": expected, "actual": eager, "selector_with_reference_inputs": from_reference,
        "context_hidden": context_hidden, "layer_differences": layers,
        "draft_hidden": final_hidden, "context_ms": context_ms, "graph_ms": timings, "attention": round.attention,
        "matching_proposals": eager.iter().zip(expected.iter()).filter(|(a, b)| a == b).count()}),
    )
}

#[test]
#[ignore = "requires idle GB10 and a real-weight QWEN38_DFLASH2_REFERENCE_DIR trace"]
fn native_dflash2_replays_pinned_proposals() -> Result<()> {
    let (dir, reference) = load_reference()?;
    let model = Qwen38Decode::load(1, 2, 16)?;
    let mut drafter = DFlash2Draft::load(&model, RING)?;
    let mut cache = drafter.context()?;
    let mut results = Vec::new();
    for case in reference.cases {
        cache.reset(0)?;
        ensure!(
            !case.rounds.is_empty(),
            "no traced rounds for {} prompt tokens",
            case.prompt_tokens
        );
        for round in case.rounds {
            results.push(replay_round(
                &mut drafter,
                &model,
                &mut cache,
                &round,
                &dir,
            )?);
        }
    }
    if let Some(receipt) = std::env::var_os("QWEN38_DFLASH2_RECEIPT") {
        fs::write(
            receipt,
            serde_json::to_vec_pretty(&json!({"target": reference.target,
            "draft": reference.draft, "vllm": reference.vllm, "rounds": results}))?,
        )?;
    }
    for result in &results {
        ensure!(
            result["actual"] == result["expected"]
                && result["selector_with_reference_inputs"] == result["expected"],
            "draft proposals differ for {}: got {}, expected {}, isolated selector {}",
            result["directory"],
            result["actual"],
            result["expected"],
            result["selector_with_reference_inputs"]
        );
    }
    Ok(())
}

fn capture_draft(target: &Qwen38Decode, run: impl FnOnce() -> Result<()>) -> Result<Q35Graph> {
    let stream = target.stream();
    stream.sync()?;
    Q35Graph::begin_capture(stream)?;
    let forward = run();
    let graph = Q35Graph::end_capture(stream);
    forward?;
    let graph = graph?;
    graph.launch(stream)?;
    stream.sync()?;
    Ok(graph)
}

#[test]
#[ignore = "operator probe needs the idle GB10 and the pinned target and draft weights"]
fn packed_context_in_weight_reuse_probe() -> Result<()> {
    std::env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
    let target = Qwen38Decode::load(1, 2, 16)?;
    let mut draft = DFlash2Draft::load_with_requests(&target, 32, 4)?;
    let stream = target.stream();
    let mut input = Q35Buf::alloc_zeroed(32 * TARGET_FEATURE_WIDTH, stream)?;
    let mut reference = Q35Buf::alloc(32 * HIDDEN_SIZE)?;
    let mut trial = Q35Buf::alloc(32 * HIDDEN_SIZE)?;
    let mut cases = Vec::new();
    for widths in [[7, 7, 7, 7], [2, 9, 4, 7], [3, 5, 7, 9], [8, 8, 8, 8]] {
        let rows = widths.iter().sum::<usize>();
        let mut batch = draft
            .context_batch
            .take()
            .context("pinned cuBLAS context batch")?;
        let reference_graph = capture_draft(&target, || {
            batch.ready.record(stream)?;
            let mut start = widths[0];
            for (rows, lane) in widths[1..].iter().copied().zip(&mut batch.lanes) {
                batch.ready.wait(&lane.stream)?;
                draft.context_in.run_rows_into(
                    &mut lane.blas,
                    &input,
                    start..start + rows,
                    &mut reference,
                    start,
                    &lane.stream,
                )?;
                lane.done.record(&lane.stream)?;
                start += rows;
            }
            draft
                .context_in
                .run(&mut draft.blas, &input, &mut reference, widths[0], stream)?;
            for lane in &batch.lanes {
                lane.done.wait(stream)?;
            }
            Ok(())
        })?;
        let packed_graph = capture_draft(&target, || {
            // SAFETY: Each BF16 source row is aligned, the complete input
            // tile is allocated, and the checked output covers all valid rows.
            let code = unsafe {
                qwen38_dflash2_packed_context_in(
                    draft.context_in.weight.as_ptr(),
                    input.as_ptr(),
                    trial.as_mut_ptr(),
                    i32::try_from(rows)?,
                    stream.raw(),
                )
            };
            check_cuda(code, "project packed DFlash2 context input probe")
        })?;
        let mut expected = vec![0; rows * HIDDEN_SIZE];
        let mut actual = vec![0; expected.len()];
        let mut mismatched = vec![0; rows];
        for seed in [0x2fa3_4d71_u32, 0xc2b2_ae35, 0x19e3_779b] {
            let mut bits = seed;
            let values = (0..input.len())
                .map(|word| {
                    bits ^= bits << 13;
                    bits ^= bits >> 17;
                    bits ^= bits << 5;
                    if word < rows * TARGET_FEATURE_WIDTH {
                        let sign = u16::try_from(bits >> 31).unwrap() << 15;
                        (0x3b80 + u16::try_from(bits % 1280).unwrap()) | sign
                    } else {
                        0
                    }
                })
                .collect::<Vec<_>>();
            input.copy_from_host(&values, stream)?;
            reference_graph.launch(stream)?;
            packed_graph.launch(stream)?;
            reference.copy_to_host(&mut expected, stream)?;
            trial.copy_to_host(&mut actual, stream)?;
            stream.sync()?;
            for (row, (reference, trial)) in expected.iter().zip(&actual).enumerate() {
                mismatched[row / HIDDEN_SIZE] += usize::from(reference != trial);
            }
        }
        let (reference_ms, trial_ms) = measure_drafts(stream, &reference_graph, &packed_graph)?;
        cases.push(json!({
            "widths": widths, "compared_words": 3 * rows * HIDDEN_SIZE,
            "mismatched_words": mismatched.iter().sum::<usize>(), "mismatched_by_row": mismatched,
            "reference_ms": reference_ms, "trial_ms": trial_ms,
        }));
        draft.context_batch = Some(batch);
    }
    println!("CONTEXT_IN_PACKED {}", serde_json::to_string(&cases)?);
    Ok(())
}

#[test]
#[ignore = "requires idle GB10 and the pinned DFlash2 weights and cuBLAS builds"]
fn packed_context_commit_matches_independent_rings() -> Result<()> {
    std::env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
    let updates = [
        DFlash2ContextUpdate { slot: 3, position: RING - 4, rows: 7, accepted: 6 },
        DFlash2ContextUpdate { slot: 0, position: RING + 17, rows: 2, accepted: 2 },
        DFlash2ContextUpdate { slot: 2, position: RING - 1, rows: 8, accepted: 4 },
        DFlash2ContextUpdate { slot: 1, position: 302, rows: 5, accepted: 1 },
        DFlash2ContextUpdate { slot: 4, position: RING * 2 - 2, rows: 3, accepted: 3 },
        DFlash2ContextUpdate { slot: 5, position: RING + 81, rows: 9, accepted: 7 },
    ];
    let rows = updates.iter().map(|update| update.rows).sum::<usize>();
    let target = Qwen38Decode::load(1, 2, 16)?;
    let mut draft = DFlash2Draft::load_with_requests(&target, rows, updates.len())?;
    ensure!(draft.can_batch_contexts(), "pinned DFlash2 context batch is unavailable");
    check_context_commit(&target, &mut draft, &updates[..5])?;
    check_context_commit(&target, &mut draft, &updates)
}

fn check_context_commit(
    target: &Qwen38Decode,
    draft: &mut DFlash2Draft,
    updates: &[DFlash2ContextUpdate],
) -> Result<()> {
    let stream = target.stream();
    let rows = updates.iter().map(|update| update.rows).sum::<usize>();
    let mut independent = (0..updates.len()).map(|_| draft.context()).collect::<Result<Vec<_>>>()?;
    let mut packed = (0..updates.len()).map(|_| draft.context()).collect::<Result<Vec<_>>>()?;
    for update in updates {
        for contexts in [&mut independent, &mut packed] {
            let context = &mut contexts[update.slot];
            context.reset(update.position)?;
            for layer in &mut context.layers {
                layer.zero(stream)?;
            }
        }
    }
    let host = (0..u32::try_from(rows * TARGET_FEATURE_WIDTH)?)
        .map(|i| {
            let bits = i.wrapping_mul(0x9e37_79b9).rotate_left(15);
            let sign = if bits & 0x8000_0000 == 0 { 0 } else { 0x8000 };
            (0x3b00 + u16::try_from(bits % 1280).expect("BF16 exponent and mantissa")) | sign
        })
        .collect::<Vec<_>>();
    let mut features = Q35Buf::alloc(host.len())?;
    features.copy_from_host(&host, stream)?;
    let mut row = 0;
    for update in updates {
        draft.append_context_rows(
            &mut independent[update.slot],
            target,
            update.position,
            &features,
            row..row + update.rows,
            update.accepted,
        )?;
        row += update.rows;
    }
    draft.append_context_batch(&mut packed, &features, updates, target)?;
    let mut expected = vec![0; RING * 2 * KV_WIDTH];
    let mut actual = vec![0; expected.len()];
    let mut compared = 0;
    for (slot, (a, b)) in independent.iter().zip(&packed).enumerate() {
        ensure!(a.next == b.next && a.start == b.start, "draft cursor differs in slot {slot}");
        for (layer, (separate, together)) in a.layers.iter().zip(&b.layers).enumerate() {
            separate.copy_to_host(&mut expected, stream)?;
            together.copy_to_host(&mut actual, stream)?;
            ensure!(expected == actual, "draft cache differs in slot {slot}, layer {layer}");
            compared += expected.len();
        }
    }
    println!("{}", json!({"slots": updates.len(), "rows": rows, "matching_e4m3_bytes": compared}));
    Ok(())
}

fn measure_drafts(
    stream: &Q35Stream,
    independent: &Q35Graph,
    packed: &Q35Graph,
) -> Result<([f64; 6], [f64; 6])> {
    let measure = |graph: &Q35Graph| -> Result<f64> {
        let start = Instant::now();
        graph.launch(stream)?;
        stream.sync()?;
        Ok(start.elapsed().as_secs_f64() * 1_000.0)
    };
    let mut separate_ms = [0.0; 6];
    let mut packed_ms = [0.0; 6];
    for (i, (a, b)) in separate_ms.iter_mut().zip(&mut packed_ms).enumerate() {
        if i % 2 == 0 {
            *a = measure(independent)?;
            *b = measure(packed)?;
        } else {
            *b = measure(packed)?;
            *a = measure(independent)?;
        }
    }
    Ok((separate_ms, packed_ms))
}

#[test]
#[ignore = "requires idle GB10 and a real-weight QWEN38_DFLASH2_REFERENCE_DIR trace"]
fn packed_drafts_isolate_requests() -> Result<()> {
    let (dir, reference) = load_reference()?;
    let anchors: Vec<_> = reference
        .cases
        .iter()
        .flat_map(|case| &case.rounds)
        .take(MAX_DECODE_BATCH)
        .map(|round| {
            let ids = round.integers(&dir, "query_ids")?;
            Ok(u32::try_from(
                *ids.first().context("missing draft anchor")?,
            )?)
        })
        .collect::<Result<_>>()?;
    ensure!(
        anchors.len() == MAX_DECODE_BATCH,
        "need four recorded anchors"
    );
    let first = reference
        .cases
        .iter()
        .find(|case| (WINDOW..=RING).contains(&case.prompt_tokens))
        .and_then(|case| case.rounds.first())
        .context("missing full-window DFlash2 case")?;
    let (tensor, features) = first.tensor(&dir, "aux")?;
    let &[rows, TARGET_FEATURE_WIDTH] = tensor.shape.as_slice() else {
        anyhow::bail!("invalid full-window target feature geometry");
    };
    ensure!(
        (WINDOW + 17..=RING).contains(&rows),
        "short full-window draft fixture"
    );

    let target = Qwen38Decode::load(1, 2, 16)?;
    let stream = target.stream();
    let mut draft = DFlash2Draft::load_with_requests(&target, RING, MAX_DECODE_BATCH)?;
    let mut data = Q35Buf::alloc(rows * TARGET_FEATURE_WIDTH)?;
    data.copy_from_bytes_staged(&features, stream)?;
    let positions = [rows, rows - 3, rows - 8, rows - 17];
    let mut contexts = positions
        .map(|_| draft.context())
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    for (context, position) in contexts.iter_mut().zip(positions) {
        draft.append_context(context, &target, 0, &data, rows, position)?;
    }
    let mut independent_tokens = Q35Buf::alloc(MAX_DECODE_BATCH * QUERIES)?;
    let mut packed_tokens = Q35Buf::alloc(MAX_DECODE_BATCH * QUERIES)?;
    let mut device_anchors = Q35Buf::alloc(MAX_DECODE_BATCH)?;
    let mut device_positions = Q35Buf::alloc(MAX_DECODE_BATCH)?;
    let device_lengths = positions
        .into_iter()
        .map(i32::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    device_anchors.copy_from_host(&anchors, stream)?;
    device_positions.copy_from_host(&device_lengths, stream)?;
    // Warm both cuBLAS shapes before capture.
    draft.propose(&mut contexts[0], &target, anchors[0])?;
    for i in 0..MAX_DECODE_BATCH {
        draft.stage_device(&device_anchors, &device_positions, i, stream)?;
    }
    let mut batch = contexts.iter_mut().collect::<Vec<_>>();
    draft.forward_requests(&mut batch, &target)?;
    let packed = capture_draft(&target, || {
        for i in 0..MAX_DECODE_BATCH {
            draft.stage_device(&device_anchors, &device_positions, i, stream)?;
        }
        draft.forward_requests(&mut batch, &target)?;
        for i in 0..MAX_DECODE_BATCH {
            draft.copy_suffix(&mut packed_tokens, i * QUERIES, i, stream)?;
        }
        Ok(())
    })?;
    let independent = capture_independent_drafts(
        &mut draft,
        &target,
        &mut contexts,
        &device_anchors,
        &device_positions,
        &mut independent_tokens,
    )?;
    let (separate_ms, packed_ms) = measure_drafts(stream, &independent, &packed)?;
    let control = read_batch_ids(&independent_tokens, stream)?;
    let trial = read_batch_ids(&packed_tokens, stream)?;
    check_draft_isolation(
        &packed,
        &packed_tokens,
        &mut device_anchors,
        &anchors,
        &trial,
        stream,
    )?;
    let receipt = json!({"positions": positions, "anchors": anchors, "independent_ids": control,
                         "packed_ids": trial, "independent_ms": separate_ms, "packed_ms": packed_ms});
    if let Some(path) = std::env::var_os("QWEN38_PACKED_DRAFT_RECEIPT") {
        fs::write(path, serde_json::to_vec_pretty(&receipt)?)?;
    }
    Ok(())
}

fn capture_independent_drafts(
    draft: &mut DFlash2Draft,
    target: &Qwen38Decode,
    contexts: &mut [DFlash2Context],
    anchors: &Q35Buf<u32>,
    positions: &Q35Buf<i32>,
    tokens: &mut Q35Buf<u32>,
) -> Result<Q35Graph> {
    let stream = target.stream();
    capture_draft(target, || {
        for (i, context) in contexts.iter_mut().enumerate() {
            draft
                .buffers
                .query_ids
                .copy_range_from_device(0, anchors, i, 1, stream)?;
            draft
                .buffers
                .position
                .copy_range_from_device(0, positions, i, 1, stream)?;
            draft.forward(context, target)?;
            draft.copy_suffix(tokens, i * QUERIES, 0, stream)?;
        }
        Ok(())
    })
}

fn check_draft_isolation(
    graph: &Q35Graph,
    tokens: &Q35Buf<u32>,
    anchors: &mut Q35Buf<u32>,
    original_anchors: &[u32],
    original_tokens: &[u32],
    stream: &Q35Stream,
) -> Result<()> {
    ensure!(
        original_anchors[0] != original_anchors[1],
        "expected distinct fixture anchors"
    );
    for (index, block) in original_tokens.as_chunks::<QUERIES>().0.iter().enumerate() {
        ensure!(
            block[0] == original_anchors[index],
            "draft anchor added to the wrong slot"
        );
    }
    anchors.copy_from_host(&[original_anchors[1]], stream)?;
    graph.launch(stream)?;
    let revised = read_batch_ids(tokens, stream)?;
    ensure!(
        revised[0] == original_anchors[1] && revised[1..QUERIES] != original_tokens[1..QUERIES],
        "new anchor did not change the first draft"
    );
    ensure!(
        revised[QUERIES..] == original_tokens[QUERIES..],
        "one anchor changed a different request's proposals"
    );
    Ok(())
}

fn read_batch_ids(tokens: &Q35Buf<u32>, stream: &Q35Stream) -> Result<Vec<u32>> {
    let mut result = vec![0; tokens.len()];
    tokens.copy_to_host(&mut result, stream)?;
    stream.sync()?;
    Ok(result)
}
