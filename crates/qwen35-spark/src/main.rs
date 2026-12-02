//! CLI binary for `qwen35-spark`: `serve` (`OpenAI` HTTP/SSE) and `query` (one-shot inference).

use std::env;
use std::io::{self, Write};

use anyhow::{Context, Result, bail};

use qwen35_spark::engine::{EngineConfig, Qwen35Engine, SamplingParams};
use qwen35_spark::server::{DEFAULT_MODEL_ID, ServerConfig, run_server};
use qwen35_spark::tokenizer::{
    ChatFormatOptions, ChatMessage, GenerationPrompt, ReasoningEffort, ThinkingHistory,
    ThinkingMode, parse_assistant_output,
};

fn usage() -> &'static str {
    "Usage:\n  qwen35-spark serve --model <gguf> [--host 0.0.0.0] [--port 8002] [--ctx-size 32768] [--max-slots 4]\n  qwen35-spark query --model <gguf> [--ctx-size 32768] [--max-tokens 256] [--temperature 0.0] [--enable-thinking true|false] [--effort low|medium|xhigh] <prompt>\n"
}

fn parse_bool(val: &str) -> Result<bool> {
    match val.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => bail!("invalid boolean value: {val}"),
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        let mut stderr = io::stderr();
        let _ = stderr.write_all(usage().as_bytes());
        bail!("missing subcommand (`serve` or `query`)");
    };

    match cmd {
        "serve" => run_serve(&args[1..]),
        "query" => run_query(&args[1..]),
        "-h" | "--help" => {
            let mut stdout = io::stdout();
            stdout.write_all(usage().as_bytes())?;
            Ok(())
        }
        other => bail!("unknown subcommand `{other}`\n{}", usage()),
    }
}

fn run_serve(args: &[String]) -> Result<()> {
    let mut model_path: Option<String> = None;
    let mut host = "0.0.0.0".to_string();
    let mut port: u16 = 8002;
    let mut max_ctx: usize = 32_768;
    let mut max_slots: usize = 4;
    let mut model_id = DEFAULT_MODEL_ID.to_string();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_path = args.get(i).cloned();
            }
            "--host" => {
                i += 1;
                host.clone_from(args.get(i).context("--host requires a value")?);
            }
            "--port" => {
                i += 1;
                port = args
                    .get(i)
                    .context("--port requires a value")?
                    .parse::<u16>()
                    .context("invalid --port")?;
            }
            "--ctx-size" => {
                i += 1;
                max_ctx = args
                    .get(i)
                    .context("--ctx-size requires a value")?
                    .parse::<usize>()
                    .context("invalid --ctx-size")?;
            }
            "--max-slots" => {
                i += 1;
                max_slots = args
                    .get(i)
                    .context("--max-slots requires a value")?
                    .parse::<usize>()
                    .context("invalid --max-slots")?;
            }
            "--model-id" => {
                i += 1;
                model_id.clone_from(args.get(i).context("--model-id requires a value")?);
            }
            other => bail!("unknown flag `{other}` for `serve`"),
        }
        i += 1;
    }

    let model = model_path.context("--model <gguf> is required")?;
    let engine = Qwen35Engine::load(
        &model,
        EngineConfig {
            max_ctx,
            max_slots,
            ..EngineConfig::default()
        },
    )?;

    let mut stderr = io::stderr();
    let _ = writeln!(
        stderr,
        "qwen35-spark ready on http://{host}:{port} | boot={:.1} ms | weights={:.2} GiB | ctx={max_ctx} | max_slots={max_slots}",
        engine.boot_ms(),
        f64::from(u32::try_from(engine.weight_bytes() / (1024 * 1024)).unwrap_or(0)) / 1024.0
    );

    let handle = engine.into_scheduler();
    run_server(
        handle,
        ServerConfig {
            host,
            port,
            model_id,
        },
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "CLI argument parsing and synchronous query execution for qwen35-spark query"
)]
fn run_query(args: &[String]) -> Result<()> {
    let mut model_path: Option<String> = None;
    let mut max_ctx: usize = 32_768;
    let mut max_tokens: usize = 256;
    let mut temperature: f32 = 0.0;
    let mut enable_thinking = true;
    let mut effort = ReasoningEffort::Medium;
    let mut prompt_parts: Vec<String> = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_path = args.get(i).cloned();
            }
            "--ctx-size" => {
                i += 1;
                max_ctx = args
                    .get(i)
                    .context("--ctx-size requires a value")?
                    .parse::<usize>()
                    .context("invalid --ctx-size")?;
            }
            "--max-tokens" => {
                i += 1;
                max_tokens = args
                    .get(i)
                    .context("--max-tokens requires a value")?
                    .parse::<usize>()
                    .context("invalid --max-tokens")?;
            }
            "--temperature" => {
                i += 1;
                temperature = args
                    .get(i)
                    .context("--temperature requires a value")?
                    .parse::<f32>()
                    .context("invalid --temperature")?;
            }
            "--enable-thinking" => {
                i += 1;
                enable_thinking = parse_bool(args.get(i).context("--enable-thinking requires a value")?)?;
            }
            "--effort" => {
                i += 1;
                effort = match args.get(i).context("--effort requires a value")?.as_str() {
                    "low" => ReasoningEffort::Low,
                    "xhigh" | "high" => ReasoningEffort::XHigh,
                    _ => ReasoningEffort::Medium,
                };
            }
            other => prompt_parts.push(other.to_string()),
        }
        i += 1;
    }

    let model = model_path.context("--model <gguf> is required")?;
    let prompt_text = prompt_parts.join(" ");
    if prompt_text.is_empty() {
        bail!("query prompt must not be empty");
    }

    let mut engine = Qwen35Engine::load(
        &model,
        EngineConfig {
            max_ctx,
            max_slots: 1,
            ..EngineConfig::default()
        },
    )?;

    let tok = engine.tokenizer();
    let mode = if enable_thinking {
        ThinkingMode::Enabled
    } else {
        ThinkingMode::Disabled
    };
    let opts = ChatFormatOptions {
        thinking: mode,
        reasoning_effort: effort,
        generation_prompt: GenerationPrompt::Include,
        thinking_history: ThinkingHistory::Preserve,
    };
    let prompt_tokens = tok.encode_chat(&[ChatMessage::user(&prompt_text)], &[], opts)?;

    let (gen_toks, reason, timings) = engine.generate_blocking(
        &prompt_tokens,
        &SamplingParams {
            temperature,
            max_tokens,
            ..SamplingParams::default()
        },
    )?;
    let raw_text = tok.decode(&gen_toks);
    let parsed = parse_assistant_output(&raw_text, mode);

    let mut stdout = io::stdout();
    if !parsed.reasoning_content.is_empty() {
        writeln!(stdout, "<think>\n{}\n</think>", parsed.reasoning_content)?;
    }
    writeln!(stdout, "{}", parsed.content)?;
    let mut stderr = io::stderr();
    writeln!(
        stderr,
        "[qwen35-spark] boot={:.1}ms prompt={} ({:.1} tok/s) decode={} ({:.2} tok/s) finish={reason:?}",
        engine.boot_ms(),
        timings.prompt_n,
        timings.prompt_per_second(),
        timings.predicted_n,
        timings.predicted_per_second(),
    )?;
    Ok(())
}
