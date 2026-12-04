//! Verify live and saved prefix copies with real checkpoint activations.

use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::json;

use super::*;
use crate::attention::AttentionRow;
use crate::nvfp4_server::can_resume_prompt_checkpoint;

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

fn read_prompt_logits(
    model: &Qwen38Decode,
    scratch: &Qwen38PromptScratch,
    output: &mut [u16],
) -> Result<()> {
    scratch.logits().copy_to_host(output, model.stream())?;
    model.stream().sync()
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

const CHECKPOINT_CASES: &[(usize, &[[usize; 3]])] = &[
    (
        2_048,
        &[
            [65, 129, 64],
            [129, 129, 64],
            [930, 996, 896],
            [897, 897, 832],
        ],
    ),
    (
        8_192,
        &[
            [930, 930, 896],
            [930, 996, 896],
            [996, 1064, 960],
            [128, 128, 64],
            [129, 193, 128],
            [767, 833, 704],
            [895, 961, 832],
            [1984, 2048, 1920],
        ],
    ),
    (12_288, &[[65, 129, 64], [930, 996, 896], [1023, 1023, 960]]),
    (
        16_384,
        &[
            [1823, 1889, 1728],
            [1823, 1957, 1728],
            [1889, 1957, 1792],
            [1823, 2048, 1728],
        ],
    ),
    (
        32_768,
        &[[255, 321, 192], [930, 996, 896], [1535, 1535, 1472]],
    ),
];

#[test]
#[ignore = "requires an idle GB10 with the pinned cuBLAS build and NVIDIA checkpoint"]
fn prompt_checkpoint_preserves_full_logits_with_a_different_suffix() -> Result<()> {
    std::env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
    let stride = CONTEXT_LENGTH.div_ceil(PAGE_TOKENS);
    let first: Vec<_> = (1..=stride).collect();
    let second: Vec<_> = (stride + 1..=2 * stride).collect();
    let capacity = 2 * stride + 1;
    let mut model = Qwen38Decode::load(2, capacity, CONTEXT_LENGTH)?;
    let rows = [first.as_slice(), second.as_slice()].map(|pages| AttentionRow {
        pages,
        shared_prefix_pages: 0,
        length: 1,
    });
    let batch = AttentionBatch::upload(&rows, capacity, CONTEXT_LENGTH, model.stream())?;
    let mut scratch = model.prompt_scratch(QWEN38_PREFILL_CHUNK_ROWS)?;
    let mut coarse = model.prefix_state()?;
    let mut checkpoint = model
        .prompt_checkpoint_state(0)?
        .context("expected pinned cuBLAS")?;
    let tokens: Vec<_> = (0..34_816_u32).map(|i| 256 + (i * 71 % 8191)).collect();
    let mut expected = vec![0; VOCAB_SIZE];
    let mut actual = vec![0; VOCAB_SIZE];
    let mut reused = 0;
    let mut fell_back = 0;
    for &(start, cases) in CHECKPOINT_CASES {
        model.reset_row(0)?;
        for begin in (0..start).step_by(QWEN38_PREFILL_CHUNK_ROWS) {
            prompt_chunk(
                &mut model,
                &mut scratch,
                &batch,
                0,
                begin,
                &tokens[begin..begin + QWEN38_PREFILL_CHUNK_ROWS],
                PromptOutput::CacheOnly,
            )?;
        }
        model.copy_prompt_prefix(0, 1, 0..start, None)?;
        for slot in 0..2 {
            model.save_prefix(slot, &mut coarse)?;
        }
        for &[before, after, saved_rows] in cases {
            let end = start + after;
            let saved_end = start + saved_rows;
            model.restore_prefix(0, &coarse)?;
            prompt_chunk(
                &mut model,
                &mut scratch,
                &batch,
                0,
                start,
                &tokens[start..end],
                PromptOutput::LastTokenLogits,
            )?;
            read_prompt_logits(&model, &scratch, &mut expected)?;

            let mut old = tokens[start..start + before].to_vec();
            old[saved_rows..].fill(47);
            model.restore_prefix(0, &coarse)?;
            model.set_prompt_tokens(&mut scratch, &old)?;
            let chunk = AttentionChunk::new(&batch, 0, start, before)?;
            model.prefill_chunk(
                &chunk,
                &mut scratch,
                PromptOutput::CacheOnly,
                None,
                Some(PrefillCheckpoint {
                    state: &mut checkpoint,
                    rows: saved_rows,
                }),
            )?;

            let begin = if can_resume_prompt_checkpoint(saved_end, start + before, end) {
                reused += 1;
                model.copy_prompt_prefix(0, 1, start..saved_end, Some(&checkpoint))?;
                saved_end
            } else {
                fell_back += 1;
                model.restore_prefix(1, &coarse)?;
                start
            };
            model.set_prompt_tokens(&mut scratch, &tokens[begin..end])?;
            let chunk = AttentionChunk::new(&batch, 1, begin, end - begin)?
                .use_unsplit_prompt_shape(start, end)?;
            model.prefill(&chunk, &mut scratch, PromptOutput::LastTokenLogits)?;
            read_prompt_logits(&model, &scratch, &mut actual)?;
            ensure!(
                actual == expected,
                "checkpoint changed logits at {start}+{before}->{after}"
            );
        }
    }
    ensure!(
        reused >= 8 && fell_back >= 4,
        "expected checkpoint and coarse restores"
    );
    eprintln!(
        "Matched {} BF16 logits across {reused} checkpoint and {fell_back} coarse restores",
        (reused + fell_back) * VOCAB_SIZE
    );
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
        read_prompt_logits(model, &scratch, &mut single)?;
        check_reference(&single, &path.join(&case.logits))?;
    }

    Ok(())
}

#[test]
#[ignore = "requires idle GB10 and retained short coding prompts"]
fn grouped_real_cached_prompt_tails_match_serial() -> Result<()> {
    std::env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
    let fixture =
        std::env::var_os("QWEN_GROUPED_CODING_PROMPTS").context("coding prompt fixture")?;
    let tokens: Vec<Vec<u32>> = serde_json::from_reader(std::fs::File::open(fixture)?)?;
    const START: usize = 8192;
    const PREFIX_END: usize = 9088;
    const END: usize = 9122;
    ensure!(
        tokens.len() == 4
            && tokens
                .iter()
                .all(|p| p.len() == END && p[..PREFIX_END] == tokens[0][..PREFIX_END])
    );
    let positions = 9216_usize;
    let stride = positions.div_ceil(PAGE_TOKENS);
    let page_count = 4 * stride + 1;
    let pages: Vec<Vec<_>> = (0..4)
        .map(|i| (i * stride + 1..=(i + 1) * stride).collect())
        .collect();
    let row = |i: usize| AttentionRow {
        pages: &pages[i],
        shared_prefix_pages: 0,
        length: 1,
    };
    let mut model = Qwen38Decode::load(4, page_count, positions)?;
    let batch = AttentionBatch::upload(
        &[row(0), row(1), row(2), row(3)],
        page_count,
        positions,
        model.stream(),
    )?;
    let mut single = model.prompt_scratch(QWEN38_PREFILL_CHUNK_ROWS)?;
    let mut group = model.grouped_prompt_scratch()?;
    let mut saved = model.prefix_state()?;
    for begin in (0..START).step_by(QWEN38_PREFILL_CHUNK_ROWS) {
        prompt_chunk(
            &mut model,
            &mut single,
            &batch,
            0,
            begin,
            &tokens[0][begin..begin + QWEN38_PREFILL_CHUNK_ROWS],
            PromptOutput::CacheOnly,
        )?;
    }
    let original = AttentionChunk::new(&batch, 0, START, END - START)?;
    model.set_prompt_tokens(&mut single, &tokens[0][START..])?;
    model.prefill_chunk(
        &original,
        &mut single,
        PromptOutput::CacheOnly,
        None,
        Some(PrefillCheckpoint {
            state: &mut saved,
            rows: PREFIX_END - START,
        }),
    )?;
    let chunks = (1..=3)
        .map(|slot| {
            AttentionChunk::new(&batch, slot, PREFIX_END, END - PREFIX_END)?
                .use_unsplit_prompt_shape(START, END)
        })
        .collect::<Result<Vec<_>>>()?;
    let combined: Vec<u32> = tokens[1..]
        .iter()
        .flat_map(|p| p[PREFIX_END..].iter().copied())
        .collect();
    let mut features_single = DFlash2Features::alloc(END - PREFIX_END)?;
    let mut features_group = DFlash2Features::alloc(combined.len())?;
    let width = features_single.data().len();
    let mut logits = [vec![0_u16; 3 * VOCAB_SIZE], vec![0_u16; 3 * VOCAB_SIZE]];
    let mut taps = [vec![0_u16; width * 3], vec![0_u16; width * 3]];
    let mut handoff = [vec![0_u16; 3 * VOCAB_SIZE], vec![0_u16; 3 * VOCAB_SIZE]];
    let mut timings = [Vec::<f64>::new(), Vec::new()];
    for pair in 0..3 {
        for order in 0..2 {
            let mode = (pair + order) % 2;
            for slot in 1..=3 {
                model.copy_prompt_prefix(0, slot, 0..PREFIX_END, Some(&saved))?;
            }
            model.stream().sync()?;
            let began = std::time::Instant::now();
            if mode == 0 {
                for (i, chunk) in chunks.iter().enumerate() {
                    model.set_prompt_tokens(&mut single, &tokens[i + 1][PREFIX_END..])?;
                    model.prefill_with_draft_features(
                        chunk,
                        &mut single,
                        PromptOutput::LastTokenLogits,
                        &mut features_single,
                    )?;
                    single.logits().copy_to_host(
                        &mut logits[mode][i * VOCAB_SIZE..(i + 1) * VOCAB_SIZE],
                        model.stream(),
                    )?;
                    features_single.data().copy_to_host(
                        &mut taps[mode][i * width..(i + 1) * width],
                        model.stream(),
                    )?;
                    model.stream().sync()?;
                }
            } else {
                model.prefill_group(
                    &chunks,
                    &combined,
                    &mut single,
                    &mut group,
                    Some(&mut features_group),
                )?;
                features_group
                    .data()
                    .copy_to_host(&mut taps[mode], model.stream())?;
                for i in 0..3 {
                    group.select_logits(i, &mut single, model.stream())?;
                    single.logits().copy_to_host(
                        &mut logits[mode][i * VOCAB_SIZE..(i + 1) * VOCAB_SIZE],
                        model.stream(),
                    )?;
                }
                model.stream().sync()?;
            }
            timings[mode].push(began.elapsed().as_secs_f64() * 1000.0);
            for (i, slot) in (1..=3).enumerate() {
                let mut step =
                    AttentionBatch::upload(&[row(slot)], page_count, positions, model.stream())?;
                let slot_map = GdnSlotMap::upload(&[slot], 4, model.stream())?;
                decode_step(
                    &mut model,
                    &mut step,
                    &slot_map,
                    47,
                    END + 1,
                    &mut handoff[mode][i * VOCAB_SIZE..(i + 1) * VOCAB_SIZE],
                )?;
            }
        }
        for (label, pair) in [
            ("prompt logits", &logits),
            ("draft features", &taps),
            ("decode handoff logits", &handoff),
        ] {
            let mismatches = pair[0].iter().zip(&pair[1]).filter(|(a, b)| a != b).count();
            ensure!(
                mismatches == 0,
                "{label} changed {mismatches}/{} words",
                pair[0].len()
            );
        }
    }
    eprintln!(
        "GROUPED_REAL prompts={} handoff={} draft={} serial_ms={:?} packed_ms={:?}",
        3 * logits[0].len(),
        3 * handoff[0].len(),
        3 * taps[0].len(),
        timings[0],
        timings[1]
    );
    Ok(())
}
