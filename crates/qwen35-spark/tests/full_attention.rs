//! Real tokenizer inputs through the first three recurrent layers and paged full attention.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use ds_config::qwen35::HIDDEN_SIZE;
use qwen35_spark::{
    attention::{AttentionBatch, AttentionCache, AttentionRope, AttentionRow},
    block::{
        DecodeActivations, FullAttentionBlock, FullAttentionBlockScratch, GdnBlock, GdnBlockScratch,
    },
    cuda::{Q35Buf, Q35Device, Q35Graph, Q35Stream},
    gdn::GdnState,
    nvfp4::Qwen38Checkpoint,
};

const FIRST_ATTENTION: usize = 3;
const STEPS: usize = 24;

fn fixture(dir: &Path, step: usize, name: &str) -> Result<Vec<u16>> {
    let path = dir.join(format!("t{step}-{name}.bin"));
    let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        bytes.len() == HIDDEN_SIZE * 2,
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

struct ReferenceStep {
    embedding: Q35Buf<u16>,
    batch: AttentionBatch,
    hidden: Vec<u16>,
    residual: Vec<u16>,
}

impl ReferenceStep {
    fn load(dir: &Path, step: usize, stream: &Q35Stream) -> Result<Self> {
        let mut embedding = Q35Buf::alloc(HIDDEN_SIZE)?;
        let words = fixture(dir, step, "embedding")?;
        embedding.copy_from_host(&words, stream)?;
        let batch = AttentionBatch::upload(
            &[AttentionRow {
                pages: &[2, 1],
                shared_prefix_pages: 0,
                length: step + 1,
            }],
            3,
            32,
            stream,
        )?;
        Ok(Self {
            embedding,
            batch,
            hidden: fixture(dir, step, "hidden")?,
            residual: fixture(dir, step, "residual")?,
        })
    }
}

#[test]
#[ignore = "requires an idle fixed GB10, the pinned checkpoint, and QWEN38_LAYER3_REFERENCE_DIR"]
fn checkpoint_prefix_matches_paged_attention_reference() -> Result<()> {
    let dir = PathBuf::from(
        std::env::var_os("QWEN38_LAYER3_REFERENCE_DIR")
            .context("set QWEN38_LAYER3_REFERENCE_DIR to fixtures from capture_qwen38_layer3.py")?,
    )
    .canonicalize()?;
    std::env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
    let checkpoint = Qwen38Checkpoint::open()?;
    Q35Device::init()?;
    let stream = Q35Stream::new()?;
    let mut layers = Vec::with_capacity(FIRST_ATTENTION);
    for layer in 0..FIRST_ATTENTION {
        layers.push((
            GdnBlock::upload(&checkpoint, layer, &stream)?,
            GdnState::alloc(1, 48, &stream)?,
        ));
    }
    let block = FullAttentionBlock::upload(&checkpoint, FIRST_ATTENTION, &stream)?;
    let rope = AttentionRope::alloc(32, &stream)?;
    let mut cache = AttentionCache::alloc(3, &stream)?;
    let mut gdn_scratch = GdnBlockScratch::alloc(1)?;
    let mut scratch = FullAttentionBlockScratch::alloc(1)?;
    let mut activations = DecodeActivations::alloc(1, &stream)?;
    let steps: Vec<_> = (0..STEPS)
        .map(|step| ReferenceStep::load(&dir, step, &stream))
        .collect::<Result<_>>()?;
    let mut hidden_trace = Q35Buf::alloc(STEPS * HIDDEN_SIZE)?;
    let mut residual_trace = Q35Buf::alloc(STEPS * HIDDEN_SIZE)?;
    for captured in [false, true] {
        for (_, state) in &mut layers {
            state.reset(0, &stream)?;
        }
        stream.sync()?;
        if captured {
            Q35Graph::begin_capture(&stream)?;
        }
        for (step, input) in steps.iter().enumerate() {
            activations.begin(&input.embedding, 1, &stream)?;
            for (layer, state) in &mut layers {
                layer.decode(&mut activations, state, &mut gdn_scratch, 1, &stream)?;
            }
            block.decode(
                &mut activations,
                &input.batch,
                &rope,
                &mut cache,
                &mut scratch,
                &stream,
            )?;
            hidden_trace.copy_range_from_device(
                step * HIDDEN_SIZE,
                activations.hidden(),
                0,
                HIDDEN_SIZE,
                &stream,
            )?;
            residual_trace.copy_range_from_device(
                step * HIDDEN_SIZE,
                activations.residual(),
                0,
                HIDDEN_SIZE,
                &stream,
            )?;
        }
        let graph = if captured {
            let graph = Q35Graph::end_capture(&stream)?;
            graph.launch(&stream)?;
            Some(graph)
        } else {
            None
        };
        let mut hidden = vec![0; STEPS * HIDDEN_SIZE];
        let mut residual = vec![0; STEPS * HIDDEN_SIZE];
        hidden_trace.copy_to_host(&mut hidden, &stream)?;
        residual_trace.copy_to_host(&mut residual, &stream)?;
        stream.sync()?;
        for (step, expected) in steps.iter().enumerate() {
            let range = step * HIDDEN_SIZE..(step + 1) * HIDDEN_SIZE;
            ensure!(
                hidden[range.clone()] == expected.hidden && residual[range] == expected.residual,
                "first four decoder blocks differ at step {step}, graph {captured}"
            );
        }
        drop(graph);
    }
    Ok(())
}
