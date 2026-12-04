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
    "Usage:\n  qwen35-spark serve [--nvfp4 [--dflash2 [--dflash2-tree]]] [--host 127.0.0.1] [--port 8002] [--max-slots N]\n    Slots default to 6 with DFlash2 and 4 otherwise.\n  qwen35-spark query [--max-tokens 256] [--temperature 0.0] [--enable-thinking true|false] [--effort low|medium|xhigh] <prompt>\n"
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
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8002;
    let mut max_slots = None;
    let mut nvfp4 = false;
    let mut dflash2 = false;
    let mut dflash2_tree = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--nvfp4" => nvfp4 = true,
            "--dflash2" => dflash2 = true,
            "--dflash2-tree" => dflash2_tree = true,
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
            "--max-slots" => {
                i += 1;
                max_slots = Some(
                    args.get(i)
                        .context("--max-slots requires a value")?
                        .parse::<usize>()
                        .context("invalid --max-slots")?,
                );
            }
            other => bail!("unknown flag `{other}` for `serve`"),
        }
        i += 1;
    }

    anyhow::ensure!(
        !dflash2_tree || (nvfp4 && dflash2),
        "--dflash2-tree requires --nvfp4 --dflash2"
    );
    let max_slots = max_slots.unwrap_or(if dflash2 {
        qwen35_spark::nvfp4_server::DEFAULT_DFLASH2_SLOTS
    } else {
        qwen35_spark::engine::MAX_DECODE_BATCH
    });
    if nvfp4 {
        let run = if dflash2_tree {
            qwen35_spark::nvfp4_server::run_server_with_dflash2_tree
        } else if dflash2 {
            qwen35_spark::nvfp4_server::run_server_with_dflash2
        } else {
            qwen35_spark::nvfp4_server::run_server
        };
        return run(
            ServerConfig {
                host,
                port,
                model_id: qwen35_spark::nvfp4_server::MODEL_ID.to_string(),
            },
            max_slots,
        );
    }
    anyhow::ensure!(!dflash2, "--dflash2 requires --nvfp4");

    let engine = Qwen35Engine::load(EngineConfig {
        max_slots,
        ..EngineConfig::default()
    })?;

    let mut stderr = io::stderr();
    let max_ctx = engine.engine_config().max_ctx;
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
            model_id: DEFAULT_MODEL_ID.to_string(),
        },
    )
}

fn run_query(args: &[String]) -> Result<()> {
    let mut max_tokens: usize = 256;
    let mut temperature: f32 = 0.0;
    let mut enable_thinking = true;
    let mut effort = ReasoningEffort::Medium;
    let mut prompt_parts: Vec<String> = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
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
                enable_thinking =
                    parse_bool(args.get(i).context("--enable-thinking requires a value")?)?;
            }
            "--effort" => {
                i += 1;
                effort = match args.get(i).context("--effort requires a value")?.as_str() {
                    "low" => ReasoningEffort::Low,
                    "xhigh" | "high" => ReasoningEffort::XHigh,
                    _ => ReasoningEffort::Medium,
                };
            }
            other if other.starts_with("--") => bail!("unknown flag `{other}` for `query`"),
            other => prompt_parts.push(other.to_string()),
        }
        i += 1;
    }

    let prompt_text = prompt_parts.join(" ");
    if prompt_text.is_empty() {
        bail!("query prompt must not be empty");
    }

    let mut engine = Qwen35Engine::load(EngineConfig {
        max_slots: 1,
        ..EngineConfig::default()
    })?;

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
