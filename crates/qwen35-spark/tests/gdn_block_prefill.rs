//! Full recurrent prompt block, continuation, and decode handoff on the fixed GB10.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use ds_config::qwen35::HIDDEN_SIZE;
use qwen35_spark::{
    QWEN38_PREFILL_CHUNK_ROWS,
    block::{DecodeActivations, GdnBlock, GdnBlockScratch, GdnPrefillBlockScratch, PrefillChunk},
    cuda::{Q35Buf, Q35Device, Q35Graph, Q35Stream},
    gdn::GdnState,
    nvfp4::Qwen38Checkpoint,
};

fn embeddings(file: &Path, rows: usize, stream: &Q35Stream) -> Result<Q35Buf<u16>> {
    let data = fs::read(file).with_context(|| format!("read {}", file.display()))?;
    ensure!(
        data.len() == rows * HIDDEN_SIZE * 2,
        "invalid embedding fixture {}",
        file.display()
    );
    let mut buffer = Q35Buf::alloc(rows * HIDDEN_SIZE)?;
    buffer.copy_from_bytes(&data, stream)?;
    stream.sync()?;
    Ok(buffer)
}

fn check_output(
    activations: &DecodeActivations,
    rows: usize,
    dir: &Path,
    step: &str,
    stream: &Q35Stream,
) -> Result<()> {
    let mut words = vec![0_u16; rows * HIDDEN_SIZE];
    for (label, buffer) in [
        ("hidden", activations.hidden()),
        ("residual", activations.residual()),
    ] {
        let file = dir.join(format!("{step}-{label}.bin"));
        let data = fs::read(&file).with_context(|| format!("read {}", file.display()))?;
        ensure!(
            data.len() == words.len() * 2,
            "invalid fixture {}",
            file.display()
        );
        buffer.copy_to_host(&mut words, stream)?;
        stream.sync()?;
        for (index, (&actual, expected)) in words.iter().zip(data.as_chunks::<2>().0).enumerate() {
            ensure!(
                actual == u16::from_le_bytes(*expected),
                "{} differs at element {index}",
                file.display()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the idle fixed GB10 and QWEN38_GDN_BLOCK_PREFILL_REFERENCE_DIR"]
fn recurrent_prompt_block_and_decode_handoff_match_vllm() -> Result<()> {
    let dir = PathBuf::from(
        std::env::var_os("QWEN38_GDN_BLOCK_PREFILL_REFERENCE_DIR")
            .context("set the prompt fixtures from bench_qwen38_gdn_block.py --prefill")?,
    )
    .canonicalize()?;
    std::env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
    let checkpoint = Qwen38Checkpoint::open()?;
    Q35Device::init()?;
    let stream = Q35Stream::new()?;
    let block = GdnBlock::upload(&checkpoint, 0, &stream)?;
    let mut activations = DecodeActivations::alloc(QWEN38_PREFILL_CHUNK_ROWS, &stream)?;
    let mut scratch = GdnPrefillBlockScratch::alloc(QWEN38_PREFILL_CHUNK_ROWS)?;
    let mut decode = GdnBlockScratch::alloc(1)?;
    let mut state = GdnState::alloc(2, 48, &stream)?;
    let prefix = embeddings(&dir.join("prefix64-input.bin"), 64, &stream)?;

    for (prefix_rows, rows) in [(0, 17), (0, 65), (0, 512), (0, 2048), (64, 1), (64, 65)] {
        let case = dir.join(format!("p{prefix_rows}-m{rows}"));
        let input = embeddings(&case.join("t0-input.bin"), rows, &stream)?;
        let chunk = PrefillChunk {
            rows,
            slot: usize::from(prefix_rows != 0),
        };
        for capture in [false, true] {
            state.reset(chunk.slot, &stream)?;
            if prefix_rows != 0 {
                activations.begin(&prefix, prefix_rows, &stream)?;
                block.prefill(
                    &mut activations,
                    &mut state,
                    &mut scratch,
                    PrefillChunk {
                        rows: prefix_rows,
                        slot: chunk.slot,
                    },
                    &stream,
                )?;
            }
            activations.begin(&input, rows, &stream)?;
            stream.sync()?;
            if capture {
                Q35Graph::begin_capture(&stream)?;
                block.prefill(&mut activations, &mut state, &mut scratch, chunk, &stream)?;
                let graph = Q35Graph::end_capture(&stream)?;
                graph.launch(&stream)?;
                stream.sync()?;
            } else {
                block.prefill(&mut activations, &mut state, &mut scratch, chunk, &stream)?;
            }
            check_output(&activations, rows, &case, "t0", &stream)?;
            if (prefix_rows, rows) == (0, 65) {
                let token = embeddings(&case.join("decode-input.bin"), 1, &stream)?;
                activations.begin(&token, 1, &stream)?;
                block.decode(&mut activations, &mut state, &mut decode, 1, &stream)?;
                check_output(&activations, 1, &case, "decode", &stream)?;
            }
        }
    }
    Ok(())
}
