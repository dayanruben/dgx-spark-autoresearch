//! Real checkpoint parity for the composed recurrent decoder block.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use ds_config::qwen35::HIDDEN_SIZE;
use qwen35_spark::{
    block::{DecodeActivations, GdnBlock, GdnBlockScratch},
    cuda::{Q35Buf, Q35Device, Q35Graph, Q35Stream},
    gdn::GdnState,
    nvfp4::Qwen38Checkpoint,
};

const STEPS: usize = 8;

fn fixture(dir: &Path, step: usize, name: &str, count: usize) -> Result<Vec<u16>> {
    let path = dir.join(format!("t{step}-{name}.bin"));
    let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        bytes.len() == count * 2,
        "invalid size of {}",
        path.display()
    );
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect())
}

fn check_batch(block: &GdnBlock, dir: &Path, rows: usize, stream: &Q35Stream) -> Result<()> {
    let count = rows * HIDDEN_SIZE;
    let mut activations = DecodeActivations::alloc(rows, stream)?;
    let mut scratch = GdnBlockScratch::alloc(rows)?;
    let mut state = GdnState::alloc(rows, 48, stream)?;
    let mut sequence = Vec::with_capacity(STEPS);
    for step in 0..STEPS {
        let mut input = Q35Buf::alloc(count)?;
        let words = fixture(dir, step, "input", count)?;
        input.copy_from_host(&words, stream)?;
        stream.sync()?;
        sequence.push((
            input,
            fixture(dir, step, "hidden", count)?,
            fixture(dir, step, "residual", count)?,
        ));
    }

    let mut hidden_trace = Q35Buf::alloc(STEPS * count)?;
    let mut residual_trace = Q35Buf::alloc(STEPS * count)?;
    for capture in [false, true] {
        for row in 0..rows {
            state.reset(row, stream)?;
        }
        stream.sync()?;
        if capture {
            Q35Graph::begin_capture(stream)?;
        }
        for (step, (input, _, _)) in sequence.iter().enumerate() {
            activations.begin(input, rows, stream)?;
            block.decode(&mut activations, &mut state, &mut scratch, rows, stream)?;
            hidden_trace.copy_range_from_device(
                step * count,
                activations.hidden(),
                0,
                count,
                stream,
            )?;
            residual_trace.copy_range_from_device(
                step * count,
                activations.residual(),
                0,
                count,
                stream,
            )?;
        }
        let graph = if capture {
            let graph = Q35Graph::end_capture(stream)?;
            graph.launch(stream)?;
            Some(graph)
        } else {
            None
        };
        let mut hidden = vec![0; STEPS * count];
        let mut residual = vec![0; STEPS * count];
        hidden_trace.copy_to_host(&mut hidden, stream)?;
        residual_trace.copy_to_host(&mut residual, stream)?;
        stream.sync()?;
        for (step, (_, expected_hidden, expected_residual)) in sequence.iter().enumerate() {
            let range = step * count..(step + 1) * count;
            ensure!(
                hidden[range.clone()] == *expected_hidden && residual[range] == *expected_residual,
                "decoder block differs from vLLM at {rows} rows, step {step}, capture {capture}"
            );
        }
        drop(graph);
    }
    Ok(())
}

#[test]
#[ignore = "requires idle fixed GB10, pinned NVIDIA checkpoint, and QWEN38_GDN_BLOCK_REFERENCE_DIR"]
fn pinned_decoder_block_matches_vllm() -> Result<()> {
    let dir = PathBuf::from(std::env::var_os("QWEN38_GDN_BLOCK_REFERENCE_DIR").context(
        "set QWEN38_GDN_BLOCK_REFERENCE_DIR to fixtures from bench_qwen38_gdn_block.py",
    )?)
    .canonicalize()?;
    std::env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
    let checkpoint = Qwen38Checkpoint::open()?;
    Q35Device::init()?;
    let stream = Q35Stream::new()?;
    let block = GdnBlock::upload(&checkpoint, 0, &stream)?;
    for rows in [1, 4, 9, 16] {
        check_batch(&block, &dir.join(format!("m{rows}")), rows, &stream)?;
    }
    Ok(())
}
