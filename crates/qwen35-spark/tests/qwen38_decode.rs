//! Real token IDs through all 64 layers and the NVIDIA NVFP4 vocabulary head.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use ds_config::qwen35::{NUM_TRUNK_LAYERS, VOCAB_SIZE};
use qwen35_spark::{
    attention::{AttentionBatch, AttentionChunk, AttentionRow},
    cuda::Q35Graph,
    decode::Qwen38Decode,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixtures {
    checkpoint: String,
    layer: usize,
    prefixes: Vec<ReferenceStep>,
}

#[derive(Deserialize)]
struct ReferenceStep {
    token: u32,
    position: usize,
}

fn read_logits(dir: &Path, position: usize) -> Result<Vec<u16>> {
    let path = dir.join(format!("t{position}-logits.bin"));
    let data = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        data.len() == 2 * VOCAB_SIZE,
        "invalid logit fixture {}",
        path.display()
    );
    Ok(data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|word| u16::from_le_bytes(*word))
        .collect())
}

fn replay(
    decoder: &mut Qwen38Decode,
    batch: &mut AttentionBatch,
    steps: &[ReferenceStep],
    expected: &[Vec<u16>],
    graph: Option<&Q35Graph>,
) -> Result<()> {
    decoder.reset_row(0)?;
    decoder.stream().sync()?;
    let mut logits = vec![0; VOCAB_SIZE];
    for (step, reference) in steps.iter().zip(expected) {
        decoder.set_tokens(&[step.token])?;
        batch.set_lengths(&[step.position + 1], decoder.stream())?;
        if let Some(graph) = graph {
            graph.launch(decoder.stream())?;
        } else {
            decoder.forward(batch)?;
        }
        decoder
            .logits()
            .copy_to_host(&mut logits, decoder.stream())?;
        decoder.stream().sync()?;
        let differences = logits.iter().zip(reference).filter(|(a, b)| a != b).count();
        ensure!(
            differences == 0,
            "position {} differs in {differences} logits with graph {}",
            step.position,
            graph.is_some()
        );
    }
    Ok(())
}

fn verify_reference_suffixes(
    decoder: &mut Qwen38Decode,
    batch: &AttentionBatch,
    steps: &[ReferenceStep],
    expected: &[Vec<u16>],
) -> Result<()> {
    let width = 9;
    let mut scratch = decoder.verification_scratch(width)?;
    decoder.reset_row(0)?;
    let mut start = 0;
    while start < steps.len() {
        let rows = width.min(steps.len() - start);
        let ids: Vec<_> = steps[start..start + rows]
            .iter()
            .map(|step| step.token)
            .collect();
        let chunk = AttentionChunk::new(batch, 0, start, rows)?;
        let branch = decoder.verify_suffix(&chunk, &mut scratch, &ids)?;
        let mut logits = vec![0; rows * VOCAB_SIZE];
        branch.logits().copy_to_host(&mut logits, branch.stream())?;
        branch.stream().sync()?;
        for (i, got) in logits.as_chunks::<VOCAB_SIZE>().0.iter().enumerate() {
            let reference = &expected[start + i];
            let count = got.iter().zip(reference).filter(|(a, b)| a != b).count();
            ensure!(
                count == 0,
                "verified position {} differs in {count} reference logits",
                start + i
            );
        }
        let accepted = if start == 0 { rows.div_ceil(2) } else { rows };
        branch.commit(accepted)?;
        start += accepted;
    }
    Ok(())
}

#[test]
#[ignore = "requires idle fixed GB10 and fixtures from capture_qwen38_layer3.py --layers 64"]
fn pinned_checkpoint_logits_match_in_eager_and_graph_decode() -> Result<()> {
    let dir = PathBuf::from(
        std::env::var_os("QWEN38_FULL_DECODE_REFERENCE_DIR")
            .context("set QWEN38_FULL_DECODE_REFERENCE_DIR to full text decode fixtures")?,
    )
    .canonicalize()?;
    std::env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
    let checkpoint = ds_config::require_qwen38_nvfp4()?.canonicalize()?;
    let fixtures: Fixtures = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    ensure!(
        fixtures.layer == NUM_TRUNK_LAYERS - 1
            && checkpoint.file_name().and_then(|x| x.to_str())
                == Some(fixtures.checkpoint.as_str())
            && (1..=32).contains(&fixtures.prefixes.len())
            && fixtures
                .prefixes
                .iter()
                .enumerate()
                .all(|(i, step)| step.position == i),
        "expected a sequential reference from the pinned NVIDIA text checkpoint"
    );
    let expected = fixtures
        .prefixes
        .iter()
        .map(|step| read_logits(&dir, step.position))
        .collect::<Result<Vec<_>>>()?;
    let mut decoder = Qwen38Decode::load(1, 3, 32)?;
    let mut batch = AttentionBatch::upload(
        &[AttentionRow {
            pages: &[2, 1],
            shared_prefix_pages: 0,
            length: 1,
        }],
        3,
        32,
        decoder.stream(),
    )?;
    replay(
        &mut decoder,
        &mut batch,
        &fixtures.prefixes,
        &expected,
        None,
    )?;
    Q35Graph::begin_capture(decoder.stream())?;
    decoder.forward(&batch)?;
    let graph = Q35Graph::end_capture(decoder.stream())?;
    replay(
        &mut decoder,
        &mut batch,
        &fixtures.prefixes,
        &expected,
        Some(&graph),
    )?;
    verify_reference_suffixes(&mut decoder, &batch, &fixtures.prefixes, &expected)
}
