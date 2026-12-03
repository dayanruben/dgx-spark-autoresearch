//! Prompt state, continuation, and graph replay using pinned NVIDIA Qwen fixtures.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use ds_config::qwen35::SSM_INNER_SIZE;
use qwen35_spark::{
    QWEN38_PREFILL_CHUNK_ROWS,
    cuda::{Q35Buf, Q35Device, Q35Graph, Q35Stream},
    gdn::{BA_WIDTH, GdnLayer, GdnPrefillInput, GdnPrefillScratch, GdnState, QKVZ_WIDTH},
    nvfp4::Qwen38Checkpoint,
};

fn input(
    dir: &Path,
    name: &str,
    width: usize,
    rows: usize,
    stream: &Q35Stream,
) -> Result<Q35Buf<u16>> {
    let path = dir.join(name);
    let data = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        data.len() == rows * width * 2,
        "invalid input fixture {name}"
    );
    let mut buffer = Q35Buf::alloc(rows * width)?;
    buffer.copy_from_bytes(&data, stream)?;
    stream.sync()?;
    Ok(buffer)
}

#[test]
#[ignore = "requires the fixed idle GB10 and QWEN38_GDN_PREFILL_REFERENCE_DIR"]
fn pinned_prompt_recurrence_matches_vllm() -> Result<()> {
    let dir = PathBuf::from(
        std::env::var_os("QWEN38_GDN_PREFILL_REFERENCE_DIR")
            .context("set the fixture path from bench_qwen38_gdn_prefill.py")?,
    )
    .canonicalize()?;
    std::env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
    let checkpoint = Qwen38Checkpoint::open()?;
    Q35Device::init()?;
    let stream = Q35Stream::new()?;
    let layer = GdnLayer::upload(&checkpoint, 0, &stream)?;
    let mut scratch = GdnPrefillScratch::alloc(QWEN38_PREFILL_CHUNK_ROWS)?;
    let mut state = GdnState::alloc(2, 48, &stream)?;
    let prefix_qkvz = input(&dir, "layer0-prefix64-qkvz.bf16", QKVZ_WIDTH, 64, &stream)?;
    let prefix_ba = input(&dir, "layer0-prefix64-ba.bf16", BA_WIDTH, 64, &stream)?;
    let prefix = GdnPrefillInput {
        qkvz: &prefix_qkvz,
        ba: &prefix_ba,
        rows: 64,
        slot: 1,
    };

    for (prefix_rows, rows) in [(0, 17), (0, 65), (0, 512), (0, 2048), (64, 1), (64, 65)] {
        let name = format!("layer0-p{prefix_rows}-r{rows}");
        let qkvz = input(
            &dir,
            &format!("{name}-qkvz.bf16"),
            QKVZ_WIDTH,
            rows,
            &stream,
        )?;
        let ba = input(&dir, &format!("{name}-ba.bf16"), BA_WIDTH, rows, &stream)?;
        let reference = fs::read(dir.join(format!("{name}-output.bf16")))?;
        ensure!(
            reference.len() == rows * SSM_INNER_SIZE * 2,
            "invalid output fixture {name}"
        );
        let row = GdnPrefillInput {
            qkvz: &qkvz,
            ba: &ba,
            rows,
            slot: usize::from(prefix_rows > 0),
        };
        let mut values = vec![0_u16; rows * SSM_INNER_SIZE];
        for captured in [false, true] {
            state.reset(row.slot, &stream)?;
            if prefix_rows > 0 {
                layer.prefill(&prefix, &mut state, &mut scratch, &stream)?;
            }
            stream.sync()?;
            if captured {
                Q35Graph::begin_capture(&stream)?;
                layer.prefill(&row, &mut state, &mut scratch, &stream)?;
                let graph = Q35Graph::end_capture(&stream)?;
                graph.launch(&stream)?;
                stream.sync()?;
            } else {
                layer.prefill(&row, &mut state, &mut scratch, &stream)?;
            }
            scratch.output().copy_to_host(&mut values, &stream)?;
            stream.sync()?;
            for (i, (actual, expected)) in
                values.iter().zip(reference.as_chunks::<2>().0).enumerate()
            {
                ensure!(
                    *actual == u16::from_le_bytes(*expected),
                    "{name} graph={captured} differed at output element {i}"
                );
            }
        }
    }
    Ok(())
}
