//! Verify the prompt cache layout and decode handoff against pinned `FlashInfer`.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use qwen35_spark::{
    QWEN38_PREFILL_CHUNK_ROWS,
    attention::{
        ATTENTION_WIDTH, AttentionBatch, AttentionCache, AttentionChunk, AttentionPrefillScratch,
        AttentionRope, AttentionRow, AttentionScratch, PAGE_TOKENS, PagedAttention, QKV_WIDTH,
    },
    cuda::{Q35Buf, Q35Device, Q35Graph, Q35Stream},
    nvfp4::Qwen38Checkpoint,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    rows: usize,
    prefix: usize,
    pages: Vec<usize>,
    decode: bool,
}

fn input(file: &Path, rows: usize, stream: &Q35Stream) -> Result<Q35Buf<u16>> {
    let data = fs::read(file).with_context(|| format!("read {}", file.display()))?;
    ensure!(
        data.len() == rows * QKV_WIDTH * 2,
        "invalid prompt QKV fixture {}",
        file.display()
    );
    let mut result = Q35Buf::alloc(rows * QKV_WIDTH)?;
    result.copy_from_bytes(&data, stream)?;
    stream.sync()?;
    Ok(result)
}

fn check_output(out: &Q35Buf<u16>, rows: usize, file: &Path, stream: &Q35Stream) -> Result<()> {
    let data = fs::read(file).with_context(|| format!("read {}", file.display()))?;
    let mut words = vec![0_u16; rows * ATTENTION_WIDTH];
    ensure!(
        data.len() == words.len() * 2,
        "invalid attention fixture {}",
        file.display()
    );
    out.copy_to_host(&mut words, stream)?;
    stream.sync()?;
    for (i, (&got, expected)) in words.iter().zip(data.as_chunks::<2>().0).enumerate() {
        ensure!(
            got == u16::from_le_bytes(*expected),
            "{} differs at element {i}",
            file.display()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the idle fixed GB10 and QWEN38_ATTENTION_PREFILL_REFERENCE_DIR"]
fn paged_prompt_and_next_decode_match_vllm() -> Result<()> {
    let fixtures = PathBuf::from(
        std::env::var_os("QWEN38_ATTENTION_PREFILL_REFERENCE_DIR")
            .context("set the prepared fixtures from bench_qwen38_attention_prefill.py")?,
    )
    .canonicalize()?;
    let cases: Vec<Case> = serde_json::from_slice(&fs::read(fixtures.join("manifest.json"))?)?;
    ensure!(!cases.is_empty(), "missing prompt attention fixtures");
    let capacity = cases
        .iter()
        .map(|case| case.prefix + case.rows + usize::from(case.decode))
        .max()
        .context("missing context lengths")?;
    std::env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
    let checkpoint = Qwen38Checkpoint::open()?;
    Q35Device::init()?;
    let stream = Q35Stream::new()?;
    let attention = PagedAttention::upload(&checkpoint, 3, &stream)?;
    let rope = AttentionRope::alloc(capacity, &stream)?;
    let mut scratch = AttentionPrefillScratch::alloc(QWEN38_PREFILL_CHUNK_ROWS)?;
    let mut decode_scratch = AttentionScratch::alloc(1)?;

    for case in cases {
        check_case(
            case,
            &fixtures,
            &attention,
            &rope,
            &mut scratch,
            &mut decode_scratch,
            &stream,
        )?;
    }
    Ok(())
}

fn check_case(
    case: Case,
    fixtures: &Path,
    attention: &PagedAttention,
    rope: &AttentionRope,
    scratch: &mut AttentionPrefillScratch,
    decode_scratch: &mut AttentionScratch,
    stream: &Q35Stream,
) -> Result<()> {
    let Case {
        rows,
        prefix,
        pages,
        decode,
    } = case;
    let end = prefix + rows;
    let context = end + usize::from(decode);
    let count = pages.iter().copied().max().context("missing page table")? + 1;
    let mut cache = AttentionCache::alloc(count, stream)?;
    let dir = fixtures.join(format!("p{prefix}-m{rows}"));
    let qkv = input(&dir.join("qkv.bin"), rows, stream)?;
    let shared_prefix_pages = prefix / PAGE_TOKENS;
    let row = AttentionRow {
        pages: &pages,
        shared_prefix_pages,
        length: end,
    };
    let unused = AttentionRow {
        pages: &[0],
        shared_prefix_pages: 0,
        length: 1,
    };
    let batch = AttentionBatch::upload(&[unused, row], count, context, stream)?;
    let chunk = AttentionChunk::new(&batch, 1, prefix, rows)?;
    ensure!(
        AttentionChunk::new(&batch, 1, context, 1).is_err()
            && AttentionChunk::new(&batch, 1, prefix, 0).is_err(),
        "prompt cache validated an invalid append"
    );
    if shared_prefix_pages != 0 {
        ensure!(
            AttentionChunk::new(&batch, 1, shared_prefix_pages * PAGE_TOKENS - 1, 1).is_err(),
            "prompt cache allowed writing a shared prefix page"
        );
    }
    if prefix != 0 {
        let prefix_input = input(&dir.join("prefix-qkv.bin"), prefix, stream)?;
        let prefix_table = AttentionBatch::upload(
            &[AttentionRow {
                pages: &pages,
                shared_prefix_pages: 0,
                length: prefix,
            }],
            count,
            context,
            stream,
        )?;
        let prefix = AttentionChunk::new(&prefix_table, 0, 0, prefix)?;
        attention.prefill(&prefix_input, &prefix, rope, &mut cache, scratch, stream)?;
        stream.sync()?;
    }

    for captured in [false, true] {
        if captured {
            Q35Graph::begin_capture(stream)?;
            attention.prefill(&qkv, &chunk, rope, &mut cache, scratch, stream)?;
            let graph = Q35Graph::end_capture(stream)?;
            graph.launch(stream)?;
            stream.sync()?;
        } else {
            attention.prefill(&qkv, &chunk, rope, &mut cache, scratch, stream)?;
        }
        check_output(scratch.output(), rows, &dir.join("gated.bin"), stream)?;
        if decode {
            let next = input(&dir.join("decode-qkv.bin"), 1, stream)?;
            let step = AttentionBatch::upload(
                &[AttentionRow {
                    pages: &pages,
                    shared_prefix_pages,
                    length: context,
                }],
                count,
                context,
                stream,
            )?;
            attention.decode(&next, &step, rope, &mut cache, decode_scratch, stream)?;
            check_output(
                decode_scratch.output(),
                1,
                &dir.join("decode-gated.bin"),
                stream,
            )?;
        }
    }
    Ok(())
}
