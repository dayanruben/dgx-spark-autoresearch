//! Real-checkpoint parity between the Rust/CUDA path and pinned vLLM CUTLASS.

use std::path::Path;

use anyhow::{Result, ensure};
use qwen35_spark::{
    cuda::{Q35Buf, Q35Device, Q35Graph, Q35Stream},
    nvfp4::{Nvfp4DecodeScratch, Nvfp4Linear, Qwen38Checkpoint},
};

fn activation_bits(i: usize) -> u16 {
    let value = match i {
        0..=15 => 0.0,
        16..=31 => 1.0 / 131_072.0,
        _ => f32::from(i16::try_from((i * 31) % 257).expect("remainder fits i16") - 128) / 128.0,
    };
    u16::try_from(value.to_bits() >> 16).expect("upper half of FP32 fits u16")
}

fn word_digest(words: &[u16]) -> u64 {
    words.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &word| {
        (hash ^ u64::from(word)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[test]
#[ignore = "requires idle fixed GB10 and the pinned NVIDIA Qwen3.8 NVFP4 checkpoint"]
fn pinned_nvfp4_projection_matches_vllm() -> Result<()> {
    // Cargo runs this single-test executable from the crate directory.
    std::env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
    let checkpoint = Qwen38Checkpoint::open()?;
    let weights = checkpoint.projection("model.language_model.layers.0.mlp.down_proj")?;
    let (n, k) = weights.shape();
    ensure!(
        (n, k) == (5_120, 17_408),
        "unexpected down projection shape [{n}, {k}]"
    );
    Q35Device::init()?;
    let stream = Q35Stream::new()?;
    let linear = Nvfp4Linear::upload(&weights, &stream)?;
    let mut scratch = Nvfp4DecodeScratch::alloc(16, k)?;

    // Reference output digests from scripts/bench_qwen_nvfp4.py, checkpoint dbb8f445,
    // vLLM 0.30.1rc1.dev565+g8e58ac22a.d20261002 with FlashInfer CUTLASS.
    for (rows, expected) in [(1, 0x3e8a_4d94_46b5_a6fb), (16, 0x540e_fd50_8fcc_8cce)] {
        let host_input: Vec<_> = (0..rows * k).map(activation_bits).collect();
        let mut input = Q35Buf::alloc(rows * k)?;
        let mut output = Q35Buf::alloc(rows * n)?;
        let mut host_output = vec![0; rows * n];
        input.copy_from_host(&host_input, &stream)?;
        linear.decode(&input, &mut output, rows, &mut scratch, &stream)?;
        output.copy_to_host(&mut host_output, &stream)?;
        stream.sync()?;
        let eager = word_digest(&host_output);
        ensure!(
            eager == expected,
            "eager rows={rows} returned {eager:016x}, expected {expected:016x}"
        );

        output.zero(&stream)?;
        stream.sync()?;
        Q35Graph::begin_capture(&stream)?;
        linear.decode(&input, &mut output, rows, &mut scratch, &stream)?;
        let graph = Q35Graph::end_capture(&stream)?;
        graph.launch(&stream)?;
        output.copy_to_host(&mut host_output, &stream)?;
        stream.sync()?;
        let replay = word_digest(&host_output);
        ensure!(
            replay == expected,
            "graph rows={rows} returned {replay:016x}, expected {expected:016x}"
        );
    }
    Ok(())
}
