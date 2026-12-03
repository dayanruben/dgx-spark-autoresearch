//! Replay the pinned vLLM `DFlash2` context and proposal trace on the GB10.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Instant,
};

use serde::Deserialize;

use super::*;
use crate::cuda::Q35Graph;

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
    draft.select(stream)?;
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
    begin(&mut draft.buffers, target)?;
    let mut trace = Vec::new();
    for (i, (layer, state)) in draft.layers.iter().zip(&mut cache.layers).enumerate() {
        layer.attend(
            &mut draft.buffers,
            state,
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
        layer.feed_forward(&mut draft.buffers, &mut draft.blas, stream)?;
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
