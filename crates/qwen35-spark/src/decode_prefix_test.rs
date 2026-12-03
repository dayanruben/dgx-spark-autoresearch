//! Verify live and saved prefix copies with real checkpoint activations.

use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::json;

use super::*;
use crate::attention::AttentionRow;

const PREFIX: usize = 8192;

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
    handoff: Vec<u32>,
    logits: String,
    decode_logits: Vec<String>,
}

fn prompt_chunk(
    model: &mut Qwen38Decode,
    scratch: &mut Qwen38PromptScratch,
    batch: &AttentionBatch,
    slot: usize,
    start: usize,
    tokens: &[u32],
    output: PromptOutput,
) -> Result<()> {
    model.set_prompt_tokens(scratch, tokens)?;
    model.prefill(
        &AttentionChunk::new(batch, slot, start, tokens.len())?,
        scratch,
        output,
    )
}

fn check_reference(got: &[u16], path: &Path) -> Result<()> {
    let reference = std::fs::read(path)?;
    ensure!(
        reference.len() == got.len() * 2
            && got
                .iter()
                .zip(reference.as_chunks::<2>().0)
                .all(|(&a, &b)| a == u16::from_le_bytes(b)),
        "logits changed from {}",
        path.display()
    );
    Ok(())
}

fn decode_step(
    model: &mut Qwen38Decode,
    batch: &mut AttentionBatch,
    slots: &GdnSlotMap,
    token: u32,
    length: usize,
    output: &mut [u16],
) -> Result<()> {
    model.set_packed_tokens(&vec![token; batch.rows()])?;
    batch.set_lengths(&vec![length; batch.rows()], model.stream())?;
    model.forward_indexed(batch, slots)?;
    model.logits().copy_to_host(output, model.stream())?;
    model.stream().sync()
}

#[test]
#[ignore = "requires idle GB10 and long QWEN38_FULL_PREFILL_REFERENCE_DIR"]
fn copied_prefix_matches_evaluated_prefix_at_fixed_batch_shape() -> Result<()> {
    let (path, reference) = load_reference()?;
    let case = reference
        .cases
        .iter()
        .find(|case| case.chunks == [2048, 2048, 2048, 2048, 65])
        .context("missing 8,192-token prefix and 65-token append")?;
    ensure!(
        case.tokens.len() == PREFIX + 65
            && case.handoff.len() == case.decode_logits.len()
            && !case.handoff.is_empty(),
        "invalid long-prompt handoff"
    );
    let stride = reference.context.div_ceil(PAGE_TOKENS);
    let capacity = 4 * stride + 1;
    let pages: Vec<Vec<_>> = (0..4)
        .map(|i| (i * stride + 1..=(i + 1) * stride).collect())
        .collect();
    let row = |i: usize| AttentionRow {
        pages: &pages[i],
        shared_prefix_pages: 0,
        length: 1,
    };
    let mut model = Qwen38Decode::load(4, capacity, reference.context)?;
    let prepared = AttentionBatch::upload(
        &[row(0), row(1), row(2), row(3)],
        capacity,
        reference.context,
        model.stream(),
    )?;
    prepare_copies(&mut model, &prepared, case, &path)?;
    let mut single = vec![0; VOCAB_SIZE];

    let mut batch = AttentionBatch::upload(
        &[row(2), row(0), row(1)],
        capacity,
        reference.context,
        model.stream(),
    )?;
    let mut single_batch =
        AttentionBatch::upload(&[row(3)], capacity, reference.context, model.stream())?;
    let packed_slots = GdnSlotMap::upload(&[2, 0, 1], 4, model.stream())?;
    let single_slot = GdnSlotMap::upload(&[3], 4, model.stream())?;
    let mut packed = vec![0; 3 * VOCAB_SIZE];
    let mut changed_by_shape = Vec::new();
    for (step, (&id, fixture)) in case.handoff.iter().zip(&case.decode_logits).enumerate() {
        let length = case.tokens.len() + step + 1;
        decode_step(
            &mut model,
            &mut batch,
            &packed_slots,
            id,
            length,
            &mut packed,
        )?;
        decode_step(
            &mut model,
            &mut single_batch,
            &single_slot,
            id,
            length,
            &mut single,
        )?;
        check_reference(&single, &path.join(fixture))?;
        let (rows, _) = packed.as_chunks::<VOCAB_SIZE>();
        ensure!(
            rows[0] == rows[1] && rows[1] == rows[2],
            "copied prefix logits differ at decode step {step}"
        );
        changed_by_shape.push(rows[1].iter().zip(&single).filter(|(a, b)| a != b).count());
    }
    if let Some(receipt) = std::env::var_os("QWEN38_PREFIX_PARITY_RECEIPT") {
        std::fs::write(
            receipt,
            serde_json::to_vec_pretty(&json!({
                "checkpoint": reference.checkpoint, "prefix_tokens": PREFIX, "append_tokens": 65,
                "prompt_logits_matched": 4 * VOCAB_SIZE,
                "matched_b3_logits": 3 * VOCAB_SIZE * case.handoff.len(),
                "different_b1_vs_b3_logits_by_step": changed_by_shape,
            }))?,
        )?;
    }
    Ok(())
}

fn load_reference() -> Result<(PathBuf, Reference)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    std::env::set_current_dir(root)?;
    let path = PathBuf::from(
        std::env::var_os("QWEN38_FULL_PREFILL_REFERENCE_DIR")
            .context("set the long-prompt reference")?,
    );
    let reference: Reference =
        serde_json::from_reader(std::fs::File::open(path.join("manifest.json"))?)?;
    let model = ds_config::require_qwen38_nvfp4()?.canonicalize()?;
    ensure!(
        model.file_name().and_then(|s| s.to_str()) == Some(reference.checkpoint.as_str()),
        "reference checkpoint differs from loaded checkpoint"
    );
    Ok((path, reference))
}

fn prepare_copies(
    model: &mut Qwen38Decode,
    prepared: &AttentionBatch,
    case: &Case,
    path: &Path,
) -> Result<()> {
    let mut scratch = model.prompt_scratch(QWEN38_PREFILL_CHUNK_ROWS)?;
    let mut saved = model.prefix_state()?;
    for start in (0..PREFIX).step_by(QWEN38_PREFILL_CHUNK_ROWS) {
        let end = start + QWEN38_PREFILL_CHUNK_ROWS;
        prompt_chunk(
            model,
            &mut scratch,
            prepared,
            0,
            start,
            &case.tokens[start..end],
            PromptOutput::CacheOnly,
        )?;
        model.copy_prompt_prefix(0, 1, start..end, None)?;
    }
    model.save_prefix(0, &mut saved)?;
    let mut single = vec![0; VOCAB_SIZE];
    for slot in 0..4 {
        if slot >= 2 {
            model.copy_prompt_prefix(0, slot, 0..PREFIX, Some(&saved))?;
        }
        prompt_chunk(
            model,
            &mut scratch,
            prepared,
            slot,
            PREFIX,
            &case.tokens[PREFIX..],
            PromptOutput::LastTokenLogits,
        )?;
        scratch.logits().copy_to_host(&mut single, model.stream())?;
        model.stream().sync()?;
        check_reference(&single, &path.join(&case.logits))?;
    }

    Ok(())
}
