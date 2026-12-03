//! Real-checkpoint parity between the Rust/CUDA path and pinned vLLM CUTLASS.

use std::path::Path;

use anyhow::{Result, ensure};
use ds_config::qwen35::HIDDEN_SIZE;
use qwen35_spark::{
    cuda::{Q35Buf, Q35Device, Q35Graph, Q35Stream},
    nvfp4::{Nvfp4DecodeScratch, Nvfp4Linear, Nvfp4Mlp, Nvfp4MlpScratch, Qwen38Checkpoint},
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

fn check_feed_forward(checkpoint: &Qwen38Checkpoint, stream: &Q35Stream) -> Result<()> {
    let row_counts = [1, 16, 17, 33, 128, 512, 2048];
    let mut scratch = Nvfp4MlpScratch::alloc(2048)?;
    // Pinned vLLM digests from scripts/bench_qwen_nvfp4_mlp.py at dbb8f445,
    // using the default decode benchmark and --prefill for the larger cases.
    for (layer, expected) in [
        (
            0,
            [
                0xf62c_0675_628b_d625,
                0xfc4c_a7f9_401c_07a4,
                0xe8ae_d580_4c78_24ed,
                0xf128_3770_ea9e_78d3,
                0x4595_a7e8_7edc_bd55,
                0x7cbd_3b90_c3da_7e25,
                0x6ac5_cae5_62f3_5c86,
            ],
        ),
        (
            3,
            [
                0xbba7_b224_adb0_f1fe,
                0x7dbb_a83b_8232_e95a,
                0xfa6d_a933_e45e_1066,
                0xea82_e176_bd94_e75f,
                0x0a6c_f4d2_ff67_2a42,
                0xb814_4452_2818_b25a,
                0xc268_542d_70a0_bd72,
            ],
        ),
    ] {
        let mlp = Nvfp4Mlp::upload(checkpoint, layer, stream)?;
        for (rows, expected) in row_counts.into_iter().zip(expected) {
            let elements = rows * HIDDEN_SIZE;
            let host_input: Vec<_> = (0..elements).map(activation_bits).collect();
            let mut input = Q35Buf::alloc(elements)?;
            let mut output = Q35Buf::alloc(elements)?;
            let mut host_output = vec![0; elements];
            input.copy_from_host(&host_input, stream)?;
            let mut project = |out: &mut Q35Buf<u16>| {
                if rows <= 16 {
                    mlp.decode(&input, out, rows, &mut scratch, stream)
                } else {
                    mlp.prefill(&input, out, rows, &mut scratch, stream)
                }
            };
            project(&mut output)?;
            output.copy_to_host(&mut host_output, stream)?;
            stream.sync()?;
            ensure!(
                word_digest(&host_output) == expected,
                "feed-forward layer {layer} eager digest differed at {rows} rows"
            );

            output.zero(stream)?;
            stream.sync()?;
            Q35Graph::begin_capture(stream)?;
            project(&mut output)?;
            let graph = Q35Graph::end_capture(stream)?;
            graph.launch(stream)?;
            output.copy_to_host(&mut host_output, stream)?;
            stream.sync()?;
            ensure!(
                word_digest(&host_output) == expected,
                "feed-forward layer {layer} graph digest differed at {rows} rows"
            );
        }
    }
    Ok(())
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
    check_feed_forward(&checkpoint, &stream)
}
