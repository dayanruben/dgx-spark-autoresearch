//! Stateful parity with the retained NVIDIA checkpoint and pinned vLLM layer fixture.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use ds_config::qwen35::SSM_INNER_SIZE;
use qwen35_spark::{
    cuda::{Q35Buf, Q35Device, Q35Graph, Q35Stream},
    gdn::{BA_WIDTH, GdnLayer, GdnScratch, GdnState, QKVZ_WIDTH},
    nvfp4::Qwen38Checkpoint,
};

const STEPS: usize = 8;
const RESET_STEP: usize = 4;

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

fn upload(words: &[u16], stream: &Q35Stream) -> Result<Q35Buf<u16>> {
    let mut buffer = Q35Buf::alloc(words.len())?;
    buffer.copy_from_host(words, stream)?;
    stream.sync()?;
    Ok(buffer)
}

fn check_sequence(
    layer: &GdnLayer,
    dir: &Path,
    rows: usize,
    active_layers: usize,
    stream: &Q35Stream,
) -> Result<()> {
    let mut inputs = Vec::with_capacity(STEPS);
    let mut expected = Vec::with_capacity(STEPS);
    let mut trace = Vec::with_capacity(STEPS);
    for step in 0..STEPS {
        let mut projected = Vec::with_capacity(rows * QKVZ_WIDTH);
        let mut ba = Vec::with_capacity(rows * BA_WIDTH);
        let mut output = Vec::with_capacity(rows * SSM_INNER_SIZE);
        for row in 0..rows {
            let token = if row == 1 && step >= RESET_STEP {
                step - RESET_STEP
            } else {
                step
            };
            projected.extend(fixture(dir, token, "qkvz", QKVZ_WIDTH)?);
            for name in ["b", "a"] {
                ba.extend(fixture(dir, token, name, BA_WIDTH / 2)?);
            }
            output.extend(fixture(dir, token, "attention", SSM_INNER_SIZE)?);
        }
        inputs.push((upload(&projected, stream)?, upload(&ba, stream)?));
        expected.push(output);
        trace.push(Q35Buf::alloc(rows * SSM_INNER_SIZE)?);
    }

    let mut state = GdnState::alloc(rows, active_layers, stream)?;
    let mut scratch = GdnScratch::alloc(rows)?;
    for capture in [false, true] {
        for row in 0..rows {
            state.reset(row, stream)?;
        }
        stream.sync()?;
        if capture {
            Q35Graph::begin_capture(stream)?;
        }
        for (step, ((qkvz, ba), output)) in inputs.iter().zip(&mut trace).enumerate() {
            if rows > 1 && step == RESET_STEP {
                state.reset(1, stream)?;
            }
            layer.decode(qkvz, ba, rows, &mut state, &mut scratch, stream)?;
            output.copy_from_device(scratch.output(), output.len(), stream)?;
        }
        let graph = if capture {
            let graph = Q35Graph::end_capture(stream)?;
            graph.launch(stream)?;
            Some(graph)
        } else {
            None
        };
        for (step, (output, target)) in trace.iter().zip(&expected).enumerate() {
            let mut actual = vec![0; output.len()];
            output.copy_to_host(&mut actual, stream)?;
            stream.sync()?;
            ensure!(
                actual == *target,
                "BF16 result differs from vLLM at step {step}, rows {rows}, capture {capture}"
            );
        }
        drop(graph);
    }
    Ok(())
}

#[test]
#[ignore = "requires idle fixed GB10, pinned NVIDIA checkpoint, and QWEN38_LAYER0_REFERENCE_DIR"]
fn gdn_matches_vllm_through_eager_and_captured_sequences() -> Result<()> {
    let dir = PathBuf::from(std::env::var_os("QWEN38_LAYER0_REFERENCE_DIR").context(
        "set QWEN38_LAYER0_REFERENCE_DIR to the fixtures from capture_qwen38_layer0.py",
    )?)
    .canonicalize()?;
    std::env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
    let checkpoint = Qwen38Checkpoint::open()?;
    Q35Device::init()?;
    let stream = Q35Stream::new()?;
    let layer = GdnLayer::upload(&checkpoint, 0, &stream)?;
    check_sequence(&layer, &dir, 1, 1, &stream)?;
    check_sequence(&layer, &dir, 4, 48, &stream)
}
