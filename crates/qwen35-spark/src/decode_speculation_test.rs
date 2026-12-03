//! Compare real-weight greedy speculative generation with serial native decode.

use ds_config::{hw::SM_COUNT, qwen35::CONTEXT_LENGTH};

use super::*;
use crate::{
    attention::OVERLAP_CONTEXT_TOKENS,
    cuda::{check_cuda, ffi},
    dflash2::DRAFT_TOKENS,
    tokenizer::Qwen35Tokenizer,
};

const WIDTH: usize = DRAFT_TOKENS + 1;
const OUTPUT: usize = 96;

#[derive(Deserialize)]
struct ChatCase {
    name: String,
    ids: Vec<u32>,
}

struct Sampler(Q35Buf<i32>);

impl Sampler {
    fn run<const N: usize>(
        &mut self,
        logits: &Q35Buf<u16>,
        stream: &Q35Stream,
    ) -> Result<[u32; N]> {
        ensure!(N <= self.0.len() && N * VOCAB_SIZE <= logits.len());
        for row in 0..N {
            // SAFETY: Each row has a full vocabulary and a distinct output word.
            let code = unsafe {
                ffi::qwen38_sample_top_k_p_bf16(
                    logits.as_ptr().wrapping_add(row * VOCAB_SIZE),
                    self.0.as_mut_ptr().wrapping_add(row),
                    i32::try_from(VOCAB_SIZE)?,
                    0.0,
                    1,
                    1.0,
                    42,
                    stream.raw(),
                )
            };
            check_cuda(code, "sample speculative verification")?;
        }
        let mut tokens = [0_i32; N];
        self.0.copy_to_host(&mut tokens, stream)?;
        stream.sync()?;
        ensure!(tokens.iter().all(|&id| id >= 0));
        Ok(tokens.map(i32::cast_unsigned))
    }
}

#[test]
#[ignore = "requires the idle fixed GB10"]
fn batched_verifier_argmax_preserves_row_results() -> Result<()> {
    const ROWS: usize = crate::QWEN38_VERIFICATION_ROWS;
    let mut host = vec![0x7fc0_u16; ROWS * VOCAB_SIZE];
    let expected: [u32; ROWS] = std::array::from_fn(|row| {
        let first = 1 + row * 257;
        let logits = &mut host[row * VOCAB_SIZE..(row + 1) * VOCAB_SIZE];
        logits[first] = 0x3f80;
        logits[first + VOCAB_SIZE / 2] = 0x3f80;
        logits[VOCAB_SIZE - 1] = 0x3f00;
        u32::try_from(first).expect("test token fits the vocabulary")
    });
    crate::cuda::Q35Device::init()?;
    let stream = Q35Stream::new()?;
    let mut logits = Q35Buf::alloc(host.len())?;
    let mut stripe_values = Q35Buf::alloc(ROWS * SM_COUNT)?;
    let mut stripe_ids = Q35Buf::alloc(ROWS * SM_COUNT)?;
    let mut output = Q35Buf::alloc(ROWS)?;
    logits.copy_from_host(&host, &stream)?;
    stream.sync()?;
    let mut serial = Sampler(Q35Buf::alloc(ROWS)?);
    ensure!(serial.run::<ROWS>(&logits, &stream)? == expected);
    Q35Graph::begin_capture(&stream)?;
    // SAFETY: The input, scratch, and output allocations match the requested rows.
    let code = unsafe {
        ffi::qwen38_argmax_bf16_rows(
            logits.as_ptr(),
            stripe_values.as_mut_ptr(),
            stripe_ids.as_mut_ptr(),
            output.as_mut_ptr(),
            i32::try_from(VOCAB_SIZE)?,
            i32::try_from(ROWS)?,
            stream.raw(),
        )
    };
    let graph = Q35Graph::end_capture(&stream);
    check_cuda(code, "record batched target argmax")?;
    graph?.launch(&stream)?;
    let mut actual = [0_i32; ROWS];
    output.copy_to_host(&mut actual, &stream)?;
    stream.sync()?;
    ensure!(actual.map(i32::cast_unsigned) == expected);
    Ok(())
}

fn prime(
    model: &mut Qwen38Decode,
    batch: &AttentionBatch,
    prompt: &mut Qwen38PromptScratch,
    tokens: &[u32],
    mut draft: Option<&mut Qwen38Speculation>,
    sampler: &mut Sampler,
) -> Result<u32> {
    model.reset_row(0)?;
    if let Some(lane) = draft.as_mut() {
        lane.reset(0)?;
    }
    for (i, ids) in tokens.chunks(QWEN38_PREFILL_CHUNK_ROWS).enumerate() {
        let start = i * QWEN38_PREFILL_CHUNK_ROWS;
        model.set_prompt_tokens(prompt, ids)?;
        let chunk = AttentionChunk::new(batch, 0, start, ids.len())?;
        let output = if start + ids.len() == tokens.len() {
            PromptOutput::LastTokenLogits
        } else {
            PromptOutput::CacheOnly
        };
        if let Some(lane) = draft.as_mut() {
            lane.prefill(model, &chunk, prompt, output, None)?;
        } else {
            model.prefill(&chunk, prompt, output)?;
        }
    }
    Ok(sampler.run::<1>(prompt.logits(), model.stream())?[0])
}

#[derive(serde::Serialize)]
struct Trial {
    tokens: Vec<u32>,
    ttft_ms: f64,
    per_step_ms: Vec<f64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    accepted: Vec<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    chosen_ancestors: Vec<usize>,
}

impl Trial {
    fn new(token: u32, start: Instant) -> Self {
        Self {
            tokens: vec![token],
            ttft_ms: start.elapsed().as_secs_f64() * 1_000.0,
            per_step_ms: Vec::new(),
            accepted: Vec::new(),
            chosen_ancestors: Vec::new(),
        }
    }

    fn done(&self, tokenizer: &Qwen35Tokenizer) -> bool {
        self.tokens.len() == OUTPUT || self.tokens.last().is_some_and(|&id| tokenizer.is_eog(id))
    }
}

fn run_serial(
    model: &mut Qwen38Decode,
    serial: &mut Serial,
    sampler: &mut Sampler,
    tokenizer: &Qwen35Tokenizer,
    prompt_len: usize,
    trial: &mut Trial,
) -> Result<()> {
    while !trial.done(tokenizer) {
        let start = Instant::now();
        let next_pos = prompt_len + trial.tokens.len();
        serial.step(
            model,
            *trial.tokens.last().context("missing anchor")?,
            next_pos,
        )?;
        trial
            .tokens
            .push(sampler.run::<1>(model.logits(), model.stream())?[0]);
        trial
            .per_step_ms
            .push(start.elapsed().as_secs_f64() * 1_000.0);
    }
    Ok(())
}

fn run_draft(
    model: &mut Qwen38Decode,
    batch: &AttentionBatch,
    lane: &mut Qwen38Speculation,
    tokenizer: &Qwen35Tokenizer,
    prompt_len: usize,
    trial: &mut Trial,
) -> Result<()> {
    while !trial.done(tokenizer) {
        let start = Instant::now();
        let prefix = prompt_len + trial.tokens.len() - 1;
        let chunk = AttentionChunk::new(batch, 0, prefix, WIDTH)?;
        let anchor = *trial.tokens.last().context("missing anchor")?;
        let chunks = std::slice::from_ref(&chunk);
        let scores = lane.score(model, chunks, &[anchor])?;
        let verified = scores[0].tokens();
        trial.chosen_ancestors.push(lane.selected_ancestor());
        for &token in verified {
            trial.tokens.push(token);
            if trial.done(tokenizer) {
                break;
            }
        }
        if !trial.done(tokenizer) {
            lane.commit(model, chunks, &[verified.len()])?;
            model.stream().sync()?;
        }
        trial.accepted.push(verified.len() - 1);
        trial
            .per_step_ms
            .push(start.elapsed().as_secs_f64() * 1_000.0);
    }
    Ok(())
}

#[test]
#[ignore = "requires the idle fixed GB10 and the pinned QWEN38_CHAT_TOKEN_REFERENCE"]
fn draft_generation_preserves_native_greedy_tokens() -> Result<()> {
    let tokens = coding_prompt()?;
    let trial = compare_decoding(&tokens, 1)?;
    ensure!(
        trial.chosen_ancestors.iter().any(|&count| count != 0),
        "the matched coding fixture never selected a fork"
    );
    Ok(())
}

#[test]
#[ignore = "requires the idle fixed GB10 and the pinned QWEN38_CHAT_TOKEN_REFERENCE"]
fn draft_generation_crosses_attention_overlap_limit() -> Result<()> {
    let fixture = coding_prompt()?;
    let prefix = OVERLAP_CONTEXT_TOKENS - WIDTH;
    let padding = prefix
        .checked_sub(fixture.len())
        .context("coding fixture exceeds the overlap boundary")?;
    let mut tokens: Vec<_> = fixture.iter().copied().cycle().take(padding).collect();
    tokens.extend_from_slice(&fixture);
    compare_decoding(&tokens, 2)?;
    Ok(())
}

fn coding_prompt() -> Result<Vec<u32>> {
    let path = std::env::var_os("QWEN38_CHAT_TOKEN_REFERENCE")
        .context("set QWEN38_CHAT_TOKEN_REFERENCE to the matched chat fixture")?;
    let cases: Vec<ChatCase> = serde_json::from_slice(&fs::read(path)?)?;
    let case = cases
        .into_iter()
        .find(|case| case.name == "coding turn 1")
        .context("missing coding turn 1")?;
    ensure!(case.ids.len() == 9_122, "unexpected coding prompt length");
    Ok(case.ids)
}

fn compare_decoding(tokens: &[u32], expected_graphs: usize) -> Result<Trial> {
    std::env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
    let checkpoint = ds_config::require_qwen38_nvfp4()?;
    let tokenizer = Qwen35Tokenizer::from_hf_checkpoint(&checkpoint)?;
    let pages: Vec<_> = (1..=CONTEXT_LENGTH.div_ceil(PAGE_TOKENS)).collect();
    let row = AttentionRow {
        pages: &pages,
        shared_prefix_pages: 0,
        length: 1,
    };
    let mut model = Qwen38Decode::load(1, pages.len() + 1, CONTEXT_LENGTH)?;
    let batch = AttentionBatch::upload(
        std::slice::from_ref(&row),
        model.pages,
        model.positions,
        model.stream(),
    )?;
    let mut serial = Serial::capture(&mut model, row, 0)?;
    let mut draft = Qwen38Speculation::load(&model, 1)?;
    let mut prompt = model.prompt_scratch(QWEN38_PREFILL_CHUNK_ROWS)?;
    let mut sampler = Sampler(Q35Buf::alloc(WIDTH)?);
    let started = Instant::now();
    let anchor = prime(
        &mut model,
        &batch,
        &mut prompt,
        tokens,
        None,
        &mut sampler,
    )?;
    let mut control = Trial::new(anchor, started);
    run_serial(
        &mut model,
        &mut serial,
        &mut sampler,
        &tokenizer,
        tokens.len(),
        &mut control,
    )?;
    let started = Instant::now();
    let anchor = prime(
        &mut model,
        &batch,
        &mut prompt,
        tokens,
        Some(&mut draft),
        &mut sampler,
    )?;
    let mut speculative = Trial::new(anchor, started);
    run_draft(
        &mut model,
        &batch,
        &mut draft,
        &tokenizer,
        tokens.len(),
        &mut speculative,
    )?;
    let graphs = draft.captured_graphs();
    let receipt = json!({"context_capacity": CONTEXT_LENGTH, "prompt_tokens": tokens.len(),
        "output_cap": OUTPUT, "captured_graphs": graphs, "serial": &control, "speculative": &speculative});
    if let Some(path) = std::env::var_os("QWEN38_SPECULATION_RECEIPT") {
        fs::write(path, serde_json::to_vec_pretty(&receipt)?)?;
    }
    let mismatch = control
        .tokens
        .iter()
        .zip(&speculative.tokens)
        .position(|(a, b)| a != b);
    ensure!(
        control.tokens == speculative.tokens,
        "speculative generation differs at {mismatch:?}"
    );
    ensure!(
        graphs == expected_graphs,
        "expected {expected_graphs} graphs, captured {graphs}"
    );
    eprintln!("{receipt}");
    Ok(speculative)
}
