//! Real-weight parity from the pinned vLLM fixtures emitted by `bench_qwen_fp8.py`.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use qwen35_spark::{
    cuda::{Q35Buf, Q35Device, Q35Graph, Q35Stream},
    fp8::{Fp8Linear, Fp8Projection},
    nvfp4::Qwen38Checkpoint,
};

fn activation_bits(i: usize) -> u16 {
    let value = match i {
        0..=15 => 0.0,
        16..=31 => 1.0 / 131_072.0,
        _ => f32::from(i16::try_from((i * 31) % 257).expect("remainder fits i16") - 128) / 128.0,
    };
    u16::try_from(value.to_bits() >> 16).expect("upper half of FP32 fits u16")
}

fn check_projection(
    weights: &Fp8Projection<'_>,
    fixture: &Path,
    row_counts: &[usize],
    stream: &Q35Stream,
) -> Result<()> {
    let (n, k) = weights.shape();
    let linear = Fp8Linear::upload(weights, stream)?;
    let capacity = row_counts.iter().copied().max().context("no FP8 cases")?;
    let mut activations = Q35Buf::alloc(capacity * k)?;
    for &rows in row_counts {
        let path = fixture.with_extension(format!("m{rows}.bf16"));
        let reference = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        ensure!(
            reference.len() == rows * n * 2,
            "invalid fixture length for {}",
            path.display()
        );
        let host_input: Vec<_> = (0..rows * k).map(activation_bits).collect();
        let mut input = Q35Buf::alloc(rows * k)?;
        let mut output = Q35Buf::alloc(rows * n)?;
        let mut eager = vec![0_u16; rows * n];

        input.copy_from_host(&host_input, stream)?;
        let mut project = |out: &mut Q35Buf<u16>| {
            if rows <= 16 {
                linear.decode(&input, out, rows, &mut activations, stream)
            } else {
                linear.prefill(&input, out, rows, &mut activations, stream)
            }
        };
        project(&mut output)?;
        output.copy_to_host(&mut eager, stream)?;
        stream.sync()?;
        for (i, (&actual, expected)) in eager.iter().zip(reference.as_chunks::<2>().0).enumerate() {
            let expected = u16::from_le_bytes(*expected);
            ensure!(
                actual == expected,
                "{} element {i} native BF16 0x{actual:04x}, vLLM 0x{expected:04x}",
                path.display()
            );
        }

        output.zero(stream)?;
        stream.sync()?;
        Q35Graph::begin_capture(stream)?;
        project(&mut output)?;
        let graph = Q35Graph::end_capture(stream)?;
        graph.launch(stream)?;
        let mut replay = vec![0_u16; rows * n];
        output.copy_to_host(&mut replay, stream)?;
        stream.sync()?;
        ensure!(
            replay == eager,
            "graph replay differed for {}",
            path.display()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires idle fixed GB10, the pinned NVIDIA checkpoint, and QWEN38_FP8_REFERENCE_DIR"]
fn pinned_fp8_attention_projections_match_vllm() -> Result<()> {
    let dir = PathBuf::from(
        std::env::var_os("QWEN38_FP8_REFERENCE_DIR")
            .context("set QWEN38_FP8_REFERENCE_DIR to the fixtures from bench_qwen_fp8.py")?,
    );
    let dir = dir.canonicalize()?;
    let prefill_dir = std::env::var_os("QWEN38_FP8_PREFILL_REFERENCE_DIR")
        .map(|path| PathBuf::from(path).canonicalize())
        .transpose()?;
    // Cargo runs this single-test executable from the crate directory.
    std::env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
    let checkpoint = Qwen38Checkpoint::open()?;
    Q35Device::init()?;
    let stream = Q35Stream::new()?;
    for layer in [0, 3] {
        let projections = checkpoint.attention_projections(layer)?;
        for (side, weights) in [("input", projections.input), ("output", projections.output)] {
            let name = format!("layer{layer}-{side}");
            check_projection(&weights, &dir.join(&name), &[1, 16], &stream)?;
            if let Some(prefill_dir) = &prefill_dir {
                check_projection(
                    &weights,
                    &prefill_dir.join(&name),
                    &[17, 32, 33, 128, 512, 2048],
                    &stream,
                )?;
            }
        }
    }
    Ok(())
}
