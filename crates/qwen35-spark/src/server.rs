//! OpenAI-compatible HTTP/SSE inference server for `qwen35-spark`.
//!
//! Serves:
//! - `GET /health`
//! - `GET /v1/models`
//! - `GET /metrics`
//! - `POST /v1/chat/completions` (streaming SSE and non-streaming JSON)
//! - `POST /v1/responses` (streaming SSE and non-streaming JSON)

use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::Receiver;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use ds_frontend::{IncompleteDetails, InputTokensDetails, OutputTokensDetails, ResponseUsage};
use ds_server::sse_fsm::{SseEffect, SseInput, SseMachine, TerminalStatus};
use serde_json::{Map, Value, json};

use crate::engine::{EngineEvent, EngineHandle, EngineMetrics, FinishReason, RequestTimings, SamplingParams};
use crate::tokenizer::{
    ChatFormatOptions, ChatMessage, ChatRole, DecodeMode, GenerationPrompt, ParsedToolCall,
    Qwen35Tokenizer, ReasoningEffort, StreamEvent, StreamOutputParser, ThinkingHistory,
    ThinkingMode, ToolCall,
};

/// Default advertised model ID.
pub const DEFAULT_MODEL_ID: &str = "Qwen3.8-3.6-27B-blend-Q5_K_M";
const MAX_REQUEST_BYTES: usize = 8 * 1024 * 1024;

/// Server binding configuration.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Host address to bind (e.g. `"0.0.0.0"` or `"127.0.0.1"`).
    pub host: String,
    /// TCP port to listen on (e.g. `8002`).
    pub port: u16,
    /// Model identifier advertised in `/v1/models` and responses.
    pub model_id: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "0.0.0.0".to_string(),
            port: 8002,
            model_id: DEFAULT_MODEL_ID.to_string(),
        }
    }
}

struct ServerState {
    engine: Box<dyn ServingEngine>,
    model_id: String,
    req_seq: AtomicU64,
}

pub(crate) struct ServingConfig {
    pub(crate) mode: &'static str,
    pub(crate) context_length: usize,
    pub(crate) temperature: f32,
    pub(crate) top_k: i32,
    pub(crate) top_p: f32,
    pub(crate) default_effort: &'static str,
    pub(crate) reject_over_context: bool,
}

pub(crate) struct GenerationEvents {
    receiver: Receiver<EngineEvent>,
    cancelled: Option<Arc<AtomicBool>>,
}

impl GenerationEvents {
    pub(crate) const fn new(receiver: Receiver<EngineEvent>, cancelled: Option<Arc<AtomicBool>>) -> Self {
        Self { receiver, cancelled }
    }
}

impl Iterator for GenerationEvents {
    type Item = EngineEvent;

    fn next(&mut self) -> Option<Self::Item> {
        self.receiver.recv().ok()
    }
}

impl Drop for GenerationEvents {
    fn drop(&mut self) {
        if let Some(cancelled) = &self.cancelled {
            cancelled.store(true, Ordering::Relaxed);
        }
    }
}

pub(crate) trait ServingEngine: Send + Sync {
    fn serving_config(&self) -> ServingConfig;
    fn tokenizer(&self) -> Arc<Qwen35Tokenizer>;
    fn metrics(&self) -> &EngineMetrics;
    fn boot_ms(&self) -> f64;
    fn submit(&self, prompt: Vec<u32>, sampling: SamplingParams) -> Result<GenerationEvents>;
    fn alive(&self) -> bool { true }
}

impl ServingEngine for EngineHandle {
    fn serving_config(&self) -> ServingConfig {
        let cfg = self.config();
        ServingConfig {
            mode: "qwen35_spark",
            context_length: cfg.context_length,
            temperature: cfg.default_temp,
            top_k: cfg.default_top_k,
            top_p: cfg.default_top_p,
            default_effort: "medium",
            reject_over_context: false,
        }
    }

    fn tokenizer(&self) -> Arc<Qwen35Tokenizer> {
        self.tokenizer()
    }

    fn metrics(&self) -> &EngineMetrics {
        self.metrics()
    }

    fn boot_ms(&self) -> f64 {
        self.boot_ms()
    }

    fn submit(&self, prompt: Vec<u32>, sampling: SamplingParams) -> Result<GenerationEvents> {
        Ok(GenerationEvents::new(self.submit(prompt, sampling)?, None))
    }
}

impl ServerState {
    fn next_id(&self, prefix: &str) -> String {
        let n = self.req_seq.fetch_add(1, Ordering::Relaxed) + 1;
        format!("{prefix}-{n}")
    }
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Start the blocking HTTP/SSE server bound to `config.host:config.port`.
///
/// # Errors
/// Returns an error if binding the TCP listener fails.
pub fn run_server(engine: EngineHandle, config: ServerConfig) -> Result<()> {
    let listener = bind(&config)?;
    serve(&listener, Box::new(engine), config.model_id);
    Ok(())
}

pub(crate) fn bind(config: &ServerConfig) -> Result<TcpListener> {
    let addr = format!("{}:{}", config.host, config.port);
    TcpListener::bind(&addr).with_context(|| format!("failed to bind {addr}"))
}

pub(crate) fn serve(listener: &TcpListener, engine: Box<dyn ServingEngine>, model_id: String) {
    let state = Arc::new(ServerState {
        engine,
        model_id,
        req_seq: AtomicU64::new(0),
    });

    for incoming in listener.incoming() {
        let Ok(stream) = incoming else {
            continue;
        };
        let st = Arc::clone(&state);
        let _ = thread::spawn(move || {
            let _ = handle_connection(stream, &st);
        });
    }
}

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_http_request(stream: &TcpStream) -> Result<Option<HttpRequest>> {
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line)?;
    if n == 0 {
        return Ok(None);
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let raw_path = parts.next().unwrap_or("/");
    let path = raw_path
        .split('?')
        .next()
        .unwrap_or(raw_path)
        .to_string();

    let mut content_length: usize = 0;
    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line)?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if key == "content-length" {
                content_length = val.parse::<usize>().unwrap_or(0);
            } else if key == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
        }
    }

    let mut body = Vec::new();
    if is_chunked {
        loop {
            let mut size_line = String::new();
            if reader.read_line(&mut size_line)? == 0 {
                break;
            }
            let hex = size_line.trim().split(';').next().unwrap_or("0");
            let chunk_len = usize::from_str_radix(hex, 16).unwrap_or(0);
            if chunk_len == 0 {
                let mut trailer = String::new();
                let _ = reader.read_line(&mut trailer);
                break;
            }
            let start = body.len();
            if chunk_len > MAX_REQUEST_BYTES - start {
                bail!("request body exceeds {MAX_REQUEST_BYTES} bytes");
            }
            body.resize(start + chunk_len, 0);
            reader.read_exact(&mut body[start..])?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if content_length > 0 {
        if content_length > MAX_REQUEST_BYTES {
            bail!("request body exceeds {MAX_REQUEST_BYTES} bytes");
        }
        body.resize(content_length, 0);
        reader.read_exact(&mut body)?;
    }

    Ok(Some(HttpRequest { method, path, body }))
}

fn write_http_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

fn write_json(stream: &mut TcpStream, status: &str, val: &Value) -> Result<()> {
    let bytes = serde_json::to_vec(val)?;
    write_http_response(stream, status, "application/json", &bytes)
}

fn write_sse_headers(stream: &mut TcpStream) -> Result<()> {
    let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    stream.write_all(header.as_bytes())?;
    stream.flush()?;
    Ok(())
}

fn write_sse_data(stream: &mut TcpStream, payload: &Value) -> Result<()> {
    let s = serde_json::to_string(payload)?;
    let mut frame = String::with_capacity(s.len() + 10);
    frame.push_str("data: ");
    frame.push_str(&s);
    frame.push_str("\n\n");
    stream.write_all(frame.as_bytes())?;
    stream.flush()?;
    Ok(())
}

fn write_sse_event(stream: &mut TcpStream, event: &str, payload: &Value) -> Result<()> {
    let s = serde_json::to_string(payload)?;
    let mut frame = String::with_capacity(event.len() + s.len() + 20);
    frame.push_str("event: ");
    frame.push_str(event);
    frame.push_str("\ndata: ");
    frame.push_str(&s);
    frame.push_str("\n\n");
    stream.write_all(frame.as_bytes())?;
    stream.flush()?;
    Ok(())
}

fn write_dflash2_metrics(body: &mut String, m: &EngineMetrics, mode: &str) {
    if matches!(mode, "qwen38_nvfp4_dflash2" | "qwen38_nvfp4_dflash2_tree") {
        for (i, count) in m.dflash2_batches.iter().enumerate() {
            let _ = writeln!(body, "qwen38_dflash2_batches_total{{requests=\"{}\"}} {}", i + 1, count.load(Ordering::Relaxed));
        }
        let _ = writeln!(body, "qwen38_dflash2_proposed_tokens_total {}", m.dflash2_proposed_total.load(Ordering::Relaxed));
        let _ = writeln!(
            body, "qwen38_dflash2_tree_rounds_total {}",
            m.dflash2_tree_rounds.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            body, "qwen38_dflash2_precaptured_rounds_total {}",
            m.dflash2_precaptured_rounds.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            body, "qwen38_dflash2_interleaved_rounds_total {}",
            m.dflash2_interleaved_rounds.load(Ordering::Relaxed)
        );
        let _ = writeln!(body, "qwen38_dflash2_matched_tokens_total {}", m.dflash2_matched_total.load(Ordering::Relaxed));
    }
}

fn handle_connection(mut stream: TcpStream, state: &ServerState) -> Result<()> {
    let _ = stream.set_nodelay(true);
    stream.set_read_timeout(Some(Duration::from_secs(15)))?;
    stream.set_write_timeout(Some(Duration::from_secs(15)))?;
    let Some(req) = read_http_request(&stream)? else {
        return Ok(());
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let cfg = state.engine.serving_config();
            let (status, health) = if state.engine.alive() {
                ("200 OK", "ok")
            } else {
                ("503 Service Unavailable", "unavailable")
            };
            write_json(&mut stream, status, &json!({
                "status": health, "engine_mode": cfg.mode, "model": state.model_id,
                "context_length": cfg.context_length
            }))
        }
        ("GET", "/v1/models") => {
            let now = unix_timestamp();
            write_json(
                &mut stream,
                "200 OK",
                &json!({
                    "object": "list",
                    "data": [
                        {"id": state.model_id, "object": "model", "created": now, "owned_by": "qwen35-spark"},
                        {"id": "current", "object": "model", "created": now, "owned_by": "qwen35-spark"}
                    ]
                }),
            )
        }
        ("GET", "/metrics") => {
            let m = state.engine.metrics();
            let mut body = String::with_capacity(1024);
            let tps = f64::from(
                u32::try_from(m.last_decode_tps_x100.load(Ordering::Relaxed)).unwrap_or(0),
            ) / 100.0;
            let prompt_total = m.prompt_tokens_total.load(Ordering::Relaxed);
            let cached_total = m.cached_tokens_total.load(Ordering::Relaxed);
            let queries_total = m.prefix_cache_queries_total.load(Ordering::Relaxed);
            let gen_total = m.generated_tokens_total.load(Ordering::Relaxed);
            let rounds_total = m.mtp_rounds_total.load(Ordering::Relaxed);
            let drafts_total = m.mtp_drafts_total.load(Ordering::Relaxed);
            let accepted_total = m.mtp_accepted_total.load(Ordering::Relaxed);
            let active_slots = m.active_slots.load(Ordering::Relaxed);
            let _ = writeln!(
                body,
                "qwen35_requests_total {}",
                m.requests_total.load(Ordering::Relaxed)
            );
            let _ = writeln!(body, "qwen35_prompt_tokens_total {prompt_total}");
            let _ = writeln!(body, "qwen35_cached_tokens_total {cached_total}");
            let _ = writeln!(body, "qwen35_generated_tokens_total {gen_total}");
            let _ = writeln!(
                body,
                "qwen35_prefix_cache_hits_total {}",
                m.prefix_cache_hits_total.load(Ordering::Relaxed)
            );
            let _ = writeln!(body, "qwen35_active_slots {active_slots}");
            let _ = writeln!(body, "qwen35_decode_tps {tps:.2}");
            let _ = writeln!(body, "qwen35_mtp_rounds_total {rounds_total}");
            let _ = writeln!(body, "qwen35_mtp_drafts_total {drafts_total}");
            let _ = writeln!(body, "qwen35_mtp_accepted_total {accepted_total}");
            write_dflash2_metrics(&mut body, m, state.engine.serving_config().mode);
            let _ = writeln!(body, "qwen35_boot_ms {:.2}", state.engine.boot_ms());
            let _ = writeln!(
                body,
                "vllm:prompt_tokens_total {}",
                prompt_total + cached_total
            );
            let _ = writeln!(body, "vllm:generation_tokens_total {gen_total}");
            let _ = writeln!(body, "vllm:prefix_cache_queries_total {queries_total}");
            let _ = writeln!(body, "vllm:prefix_cache_hits_total {cached_total}");
            let _ = writeln!(body, "vllm:spec_decode_num_drafts_total {rounds_total}");
            let _ = writeln!(body, "vllm:spec_decode_num_draft_tokens_total {drafts_total}");
            let _ = writeln!(
                body,
                "vllm:spec_decode_num_accepted_tokens_total {accepted_total}"
            );
            let _ = writeln!(body, "vllm:num_requests_running {active_slots}");
            write_http_response(
                &mut stream,
                "200 OK",
                "text/plain; version=0.0.4",
                body.as_bytes(),
            )
        }
        ("POST", "/v1/chat/completions") => handle_chat_completions(&mut stream, &req.body, state),
        ("POST", "/v1/responses") => handle_responses(&mut stream, &req.body, state),
        _ => write_json(
            &mut stream,
            "404 Not Found",
            &json!({"error": {"message": format!("Unknown route {} {}", req.method, req.path), "type": "invalid_request_error"}}),
        ),
    }
}

fn extract_text_content(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let mut out = String::new();
            for item in items {
                if let Some(txt) = item.get("text").and_then(Value::as_str) {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(txt);
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn parse_chat_messages(raw_msgs: &[Value]) -> Result<Vec<ChatMessage>> {
    let mut messages = Vec::with_capacity(raw_msgs.len());
    for item in raw_msgs {
        let role_str = item
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user");
        let content = item.get("content").map_or_else(String::new, extract_text_content);
        let reasoning_content = item
            .get("reasoning_content")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let mut tool_calls = Vec::new();
        if let Some(tcs) = item.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let func = tc.get("function").unwrap_or(tc);
                if let Some(name) = func.get("name").and_then(Value::as_str) {
                    let args = match func.get("arguments") {
                        Some(Value::Object(map)) => map.clone(),
                        Some(Value::String(s)) => serde_json::from_str::<Map<String, Value>>(s)
                            .unwrap_or_default(),
                        _ => Map::new(),
                    };
                    tool_calls.push(ToolCall {
                        name: name.to_string(),
                        arguments: args,
                    });
                }
            }
        }
        let msg = match role_str {
            "system" | "developer" => ChatMessage::system(content),
            "assistant" => ChatMessage::assistant(content, reasoning_content, tool_calls),
            "tool" => ChatMessage::tool(content),
            _ => ChatMessage::user(content),
        };
        messages.push(msg);
    }
    if messages.is_empty() {
        bail!("messages array must not be empty");
    }
    Ok(messages)
}

fn parse_thinking_options(body: &Value, default_effort: &str) -> ChatFormatOptions {
    let effort_str = body
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .or_else(|| {
            body.get("reasoning")
                .and_then(|r| r.get("effort"))
                .and_then(Value::as_str)
        })
        .or_else(|| body.get("chat_template_kwargs")?.get("reasoning_effort")?.as_str())
        .unwrap_or(default_effort);
    let enable_thinking = body
        .get("chat_template_kwargs")
        .and_then(|kw| kw.get("enable_thinking"))
        .and_then(Value::as_bool)
        .or_else(|| body.get("enable_thinking").and_then(Value::as_bool))
        .unwrap_or(effort_str != "none");

    let reasoning_effort = match effort_str {
        "low" => ReasoningEffort::Low,
        "xhigh" | "high" => ReasoningEffort::XHigh,
        _ => ReasoningEffort::Medium,
    };

    ChatFormatOptions {
        thinking: if enable_thinking {
            ThinkingMode::Enabled
        } else {
            ThinkingMode::Disabled
        },
        reasoning_effort,
        generation_prompt: GenerationPrompt::Include,
        thinking_history: if body.get("chat_template_kwargs")
            .and_then(|opts| opts.get("preserve_thinking"))
            .and_then(Value::as_bool) == Some(false)
        {
            ThinkingHistory::StripPriorTurns
        } else {
            ThinkingHistory::Preserve
        },
    }
}

fn parse_requested_max_tokens(body: &Value) -> Option<usize> {
    body.get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .or_else(|| body.get("max_output_tokens"))
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
}

fn prompt_tools(body: &Value, mode: &str) -> Result<Vec<Value>> {
    let Some(tools) = body.get("tools").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    if mode != "qwen38_nvfp4" {
        return Ok(tools.clone());
    }
    // The retained checkpoint's vLLM renderer emits the Chat Completions
    // function schema for both request formats.
    tools.iter().map(|tool| {
        anyhow::ensure!(tool.get("type").and_then(Value::as_str) == Some("function"),
            "NVIDIA Qwen accepts function tools");
        let source = tool.get("function").unwrap_or(tool);
        let name = source.get("name").and_then(Value::as_str).context("tool name is required")?;
        let mut function = json!({"name": name, "description": source["description"], "parameters": source["parameters"]});
        for key in ["strict", "defer_loading"] {
            if let Some(value) = source.get(key).filter(|value| !value.is_null()) {
                function[key] = value.clone();
            }
        }
        let mut normalized = json!({"type": "function", "function": function});
        if tool.get("function").is_some()
            && let Some(value) = tool.get("defer_loading").filter(|value| !value.is_null())
        {
            if source.get("defer_loading").is_none_or(Value::is_null) {
                normalized["function"]["defer_loading"] = value.clone();
            }
            normalized["defer_loading"] = value.clone();
        }
        Ok(normalized)
    }).collect()
}

fn parse_sampling(body: &Value, default_temp: f32, default_top_k: i32, default_top_p: f32) -> SamplingParams {
    let temperature = body
        .get("temperature")
        .and_then(Value::as_f64)
        .map_or(default_temp, |v| {
            #[expect(clippy::as_conversions, clippy::cast_possible_truncation, reason = "JSON f64 parameter to f32 sampling scalar")]
            let f = v as f32;
            f
        });
    let top_p = body
        .get("top_p")
        .and_then(Value::as_f64)
        .map_or(default_top_p, |v| {
            #[expect(clippy::as_conversions, clippy::cast_possible_truncation, reason = "JSON f64 parameter to f32 sampling scalar")]
            let f = v as f32;
            f
        });
    let top_k = body
        .get("top_k")
        .and_then(Value::as_i64)
        .and_then(|v| i32::try_from(v).ok())
        .unwrap_or(default_top_k);
    let max_tokens = parse_requested_max_tokens(body).unwrap_or(1024);
    let seed = body
        .get("seed")
        .and_then(Value::as_u64)
        .unwrap_or(42);
    SamplingParams {
        temperature,
        top_k,
        top_p,
        seed,
        max_tokens,
    }
}

fn clamp_max_tokens_to_window(
    requested_max: Option<usize>,
    prompt_len: usize,
    context_length: usize,
) -> Option<usize> {
    let remaining = context_length.saturating_sub(prompt_len);
    if remaining == 0 {
        return None;
    }
    Some(requested_max.map_or(remaining, |req| req.clamp(1, remaining)))
}

impl ServingConfig {
    fn output_limit(&self, requested: Option<usize>, prompt: usize) -> Option<usize> {
        let remaining = self.context_length.saturating_sub(prompt);
        if self.reject_over_context && requested.is_some_and(|tokens| tokens > remaining) {
            return None;
        }
        clamp_max_tokens_to_window(requested, prompt, self.context_length)
    }
}

fn format_openai_tool_call(index: usize, call: &ParsedToolCall, call_id: &str) -> Value {
    let args_str = serde_json::to_string(&call.arguments).unwrap_or_else(|_| "{}".to_string());
    json!({
        "index": index,
        "id": call_id,
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": args_str
        }
    })
}

fn timings_json(t: RequestTimings) -> Value {
    json!({
        "prompt_n": t.prompt_n,
        "prompt_ms": t.prompt_ms,
        "prompt_per_second": t.prompt_per_second(),
        "predicted_n": t.predicted_n,
        "predicted_ms": t.predicted_ms,
        "predicted_per_second": t.predicted_per_second(),
        "cache_n": t.cache_n,
    })
}

fn finish_reason_str(reason: FinishReason, tool_count: usize) -> &'static str {
    if tool_count != 0 {
        "tool_calls"
    } else {
        match reason {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Handles both SSE streaming and non-streaming JSON paths for /v1/chat/completions"
)]
fn handle_chat_completions(
    stream: &mut TcpStream,
    raw_body: &[u8],
    state: &ServerState,
) -> Result<()> {
    let body: Value = match serde_json::from_slice(raw_body) {
        Ok(v) => v,
        Err(err) => {
            return write_json(
                stream,
                "400 Bad Request",
                &json!({"error": {"message": format!("Invalid JSON: {err}"), "type": "invalid_request_error"}}),
            );
        }
    };

    let raw_msgs = body
        .get("messages")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    let messages = match parse_chat_messages(raw_msgs) {
        Ok(m) => m,
        Err(err) => {
            return write_json(
                stream,
                "400 Bad Request",
                &json!({"error": {"message": err.to_string(), "type": "invalid_request_error"}}),
            );
        }
    };
    let cfg = state.engine.serving_config();
    let tools = match prompt_tools(&body, cfg.mode) {
        Ok(tools) => tools,
        Err(err) => return write_json(stream, "400 Bad Request",
            &json!({"error": {"message": err.to_string(), "type": "invalid_request_error"}})),
    };
    let opts = parse_thinking_options(&body, cfg.default_effort);
    let requested_max = parse_requested_max_tokens(&body);
    let mut sampling = parse_sampling(&body, cfg.temperature, cfg.top_k, cfg.top_p);
    let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);

    let tok = state.engine.tokenizer();
    let prompt_tokens = match tok.encode_chat(&messages, &tools, opts) {
        Ok(t) => t,
        Err(err) => {
            return write_json(
                stream,
                "400 Bad Request",
                &json!({"error": {"message": err.to_string(), "type": "invalid_request_error"}}),
            );
        }
    };
    let total_prompt_tokens = prompt_tokens.len();
    let Some(clamped_max) =
        cfg.output_limit(requested_max, total_prompt_tokens)
    else {
        return write_json(
            stream,
            "400 Bad Request",
            &json!({"error": {
                "message": format!("Prompt of {total_prompt_tokens} tokens and requested output exceed the context limit of {}", cfg.context_length),
                "type": "invalid_request_error",
                "code": "context_length_exceeded"
            }}),
        );
    };
    sampling.max_tokens = clamped_max;

    let rx = match state.engine.submit(prompt_tokens, sampling) {
        Ok(r) => r,
        Err(err) => {
            return write_json(
                stream,
                "500 Internal Server Error",
                &json!({"error": {"message": err.to_string(), "type": "server_error"}}),
            );
        }
    };

    let req_id = state.next_id("chatcmpl");
    let created = unix_timestamp();
    let mut decoder = tok.stream_decoder(DecodeMode::SkipSpecial);
    let mut parser = if opts.thinking == ThinkingMode::Enabled {
        StreamOutputParser::new_in_thinking()
    } else {
        StreamOutputParser::new_in_content()
    };

    if is_stream {
        write_sse_headers(stream)?;
        // Initial role chunk
        write_sse_data(
            stream,
            &json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": state.model_id,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
            }),
        )?;

        let mut tool_idx = 0usize;
        let mut final_reason = FinishReason::Stop;
        let mut final_timings = RequestTimings::default();

        for ev in rx {
            match ev {
                EngineEvent::PrefillDone { .. } => {}
                EngineEvent::Token(tid) => {
                    let piece = decoder.push_token(tid);
                    for sev in parser.push_text(&piece) {
                        emit_chat_stream_delta(stream, &req_id, created, &state.model_id, sev, &mut tool_idx, state)?;
                    }
                }
                EngineEvent::Done {
                    finish_reason,
                    timings,
                } => {
                    let tail = decoder.finish();
                    for sev in parser.push_text(&tail) {
                        emit_chat_stream_delta(stream, &req_id, created, &state.model_id, sev, &mut tool_idx, state)?;
                    }
                    for sev in parser.finish() {
                        emit_chat_stream_delta(stream, &req_id, created, &state.model_id, sev, &mut tool_idx, state)?;
                    }
                    final_reason = finish_reason;
                    final_timings = timings;
                    break;
                }
                EngineEvent::Error(msg) => {
                    let _ = write_sse_data(stream, &json!({"error": {"message": msg}}));
                    break;
                }
            }
        }

        let fr = finish_reason_str(final_reason, tool_idx);
        write_sse_data(
            stream,
            &json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": state.model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": fr}],
                "usage": {
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": final_timings.predicted_n,
                    "total_tokens": total_prompt_tokens + final_timings.predicted_n,
                    "prompt_tokens_details": {"cached_tokens": final_timings.cache_n}
                },
                "timings": timings_json(final_timings)
            }),
        )?;
        stream.write_all(b"data: [DONE]\n\n")?;
        stream.flush()?;
        Ok(())
    } else {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        let mut final_reason = FinishReason::Stop;
        let mut final_timings = RequestTimings::default();

        for ev in rx {
            match ev {
                EngineEvent::PrefillDone { .. } => {}
                EngineEvent::Token(tid) => {
                    let piece = decoder.push_token(tid);
                    for sev in parser.push_text(&piece) {
                        collect_stream_event(sev, &mut reasoning, &mut content, &mut tool_calls);
                    }
                }
                EngineEvent::Done {
                    finish_reason,
                    timings,
                } => {
                    let tail = decoder.finish();
                    for sev in parser.push_text(&tail) {
                        collect_stream_event(sev, &mut reasoning, &mut content, &mut tool_calls);
                    }
                    for sev in parser.finish() {
                        collect_stream_event(sev, &mut reasoning, &mut content, &mut tool_calls);
                    }
                    final_reason = finish_reason;
                    final_timings = timings;
                    break;
                }
                EngineEvent::Error(msg) => {
                    return write_json(
                        stream,
                        "500 Internal Server Error",
                        &json!({"error": {"message": msg, "type": "server_error"}}),
                    );
                }
            }
        }

        let fr = finish_reason_str(final_reason, tool_calls.len());
        let mut msg_obj = Map::new();
        msg_obj.insert("role".to_string(), json!("assistant"));
        msg_obj.insert("content".to_string(), json!(content));
        if !reasoning.is_empty() {
            msg_obj.insert("reasoning_content".to_string(), json!(reasoning));
        }
        if !tool_calls.is_empty() {
            let formatted: Vec<Value> = tool_calls
                .iter()
                .enumerate()
                .map(|(i, c)| format_openai_tool_call(i, c, &state.next_id("call")))
                .collect();
            msg_obj.insert("tool_calls".to_string(), Value::Array(formatted));
        }

        write_json(
            stream,
            "200 OK",
            &json!({
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": state.model_id,
                "choices": [{
                    "index": 0,
                    "message": Value::Object(msg_obj),
                    "finish_reason": fr
                }],
                "usage": {
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": final_timings.predicted_n,
                    "total_tokens": total_prompt_tokens + final_timings.predicted_n,
                    "prompt_tokens_details": {"cached_tokens": final_timings.cache_n}
                },
                "timings": timings_json(final_timings)
            }),
        )
    }
}

fn emit_chat_stream_delta(
    stream: &mut TcpStream,
    req_id: &str,
    created: u64,
    model_id: &str,
    sev: StreamEvent,
    tool_idx: &mut usize,
    state: &ServerState,
) -> Result<()> {
    let delta = match sev {
        StreamEvent::ReasoningDelta(s) => json!({"reasoning_content": s}),
        StreamEvent::ContentDelta(s) => json!({"content": s}),
        StreamEvent::ToolCall(tc) => {
            let call_id = state.next_id("call");
            let formatted = format_openai_tool_call(*tool_idx, &tc, &call_id);
            *tool_idx += 1;
            json!({"tool_calls": [formatted]})
        }
    };
    write_sse_data(
        stream,
        &json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
        }),
    )
}

fn collect_stream_event(
    sev: StreamEvent,
    reasoning: &mut String,
    content: &mut String,
    tool_calls: &mut Vec<ParsedToolCall>,
) {
    match sev {
        StreamEvent::ReasoningDelta(s) => reasoning.push_str(&s),
        StreamEvent::ContentDelta(s) => content.push_str(&s),
        StreamEvent::ToolCall(tc) => tool_calls.push(tc),
    }
}

fn extract_reasoning_item_text(item: &Value) -> String {
    for key in ["summary", "content"] {
        if let Some(val) = item.get(key) {
            let txt = extract_text_content(val);
            if !txt.is_empty() {
                return txt;
            }
        }
    }
    item.get("text")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}

fn append_reasoning_text(target: &mut Option<String>, addition: &str) {
    if addition.is_empty() {
        return;
    }
    if let Some(existing) = target {
        if !existing.is_empty() {
            existing.push('\n');
        }
        existing.push_str(addition);
    } else {
        *target = Some(addition.to_string());
    }
}

fn parse_responses_input(body: &Value) -> Result<Vec<ChatMessage>> {
    let mut messages = Vec::new();
    if let Some(instr) = body.get("instructions").and_then(Value::as_str)
        && !instr.is_empty()
    {
        messages.push(ChatMessage::system(instr));
    }

    match body.get("input") {
        Some(Value::String(s)) => messages.push(ChatMessage::user(s.clone())),
        Some(Value::Array(items)) => {
            let mut pending_reasoning: Option<String> = None;
            for item in items {
                let item_type = item.get("type").and_then(Value::as_str).unwrap_or("message");
                match item_type {
                    "reasoning" => {
                        let r_text = extract_reasoning_item_text(item);
                        append_reasoning_text(&mut pending_reasoning, &r_text);
                    }
                    "function_call_output" => {
                        pending_reasoning = None;
                        let out = item.get("output").and_then(Value::as_str).unwrap_or("");
                        messages.push(ChatMessage::tool(out));
                    }
                    "function_call" => {
                        let name = item.get("name").and_then(Value::as_str).unwrap_or("");
                        let args = item
                            .get("arguments")
                            .and_then(Value::as_str)
                            .and_then(|s| serde_json::from_str::<Map<String, Value>>(s).ok())
                            .unwrap_or_default();
                        let tc = ToolCall {
                            name: name.to_string(),
                            arguments: args,
                        };
                        if let Some(last) = messages.last_mut()
                            && last.role == ChatRole::Assistant
                        {
                            if let Some(r_text) = pending_reasoning.take() {
                                append_reasoning_text(&mut last.reasoning_content, &r_text);
                            }
                            last.tool_calls.push(tc);
                        } else {
                            messages.push(ChatMessage::assistant(
                                "",
                                pending_reasoning.take(),
                                vec![tc],
                            ));
                        }
                    }
                    _ => {
                        let role = item.get("role").and_then(Value::as_str).unwrap_or("user");
                        let text = item.get("content").map_or_else(String::new, extract_text_content);
                        match role {
                            "system" | "developer" => {
                                pending_reasoning = None;
                                messages.push(ChatMessage::system(text));
                            }
                            "assistant" => messages.push(ChatMessage::assistant(
                                text,
                                pending_reasoning.take(),
                                Vec::new(),
                            )),
                            "tool" => {
                                pending_reasoning = None;
                                messages.push(ChatMessage::tool(text));
                            }
                            _ => {
                                pending_reasoning = None;
                                messages.push(ChatMessage::user(text));
                            }
                        }
                    }
                }
            }
        }
        _ => bail!("input field is required for /v1/responses"),
    }

    if messages.is_empty() {
        bail!("no messages constructed from /v1/responses input");
    }
    Ok(messages)
}

#[expect(
    clippy::too_many_lines,
    reason = "Handles streaming SSE lifecycle and non-streaming JSON for OpenAI /v1/responses"
)]
fn handle_responses(
    stream: &mut TcpStream,
    raw_body: &[u8],
    state: &ServerState,
) -> Result<()> {
    let body: Value = match serde_json::from_slice(raw_body) {
        Ok(v) => v,
        Err(err) => {
            return write_json(
                stream,
                "400 Bad Request",
                &json!({"error": {"message": format!("Invalid JSON: {err}"), "type": "invalid_request_error"}}),
            );
        }
    };

    let messages = match parse_responses_input(&body) {
        Ok(m) => m,
        Err(err) => {
            return write_json(
                stream,
                "400 Bad Request",
                &json!({"error": {"message": err.to_string(), "type": "invalid_request_error"}}),
            );
        }
    };
    let cfg = state.engine.serving_config();
    let tools = match prompt_tools(&body, cfg.mode) {
        Ok(tools) => tools,
        Err(err) => return write_json(stream, "400 Bad Request",
            &json!({"error": {"message": err.to_string(), "type": "invalid_request_error"}})),
    };
    let opts = parse_thinking_options(&body, cfg.default_effort);
    let requested_max = parse_requested_max_tokens(&body);
    let mut sampling = parse_sampling(&body, cfg.temperature, cfg.top_k, cfg.top_p);
    let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);

    let tok = state.engine.tokenizer();
    let prompt_tokens = match tok.encode_chat(&messages, &tools, opts) {
        Ok(t) => t,
        Err(err) => {
            return write_json(
                stream,
                "400 Bad Request",
                &json!({"error": {"message": err.to_string(), "type": "invalid_request_error"}}),
            );
        }
    };
    let total_prompt_tokens = prompt_tokens.len();
    let Some(clamped_max) =
        cfg.output_limit(requested_max, total_prompt_tokens)
    else {
        return write_json(
            stream,
            "400 Bad Request",
            &json!({"error": {
                "message": format!("Prompt of {total_prompt_tokens} tokens and requested output exceed the context limit of {}", cfg.context_length),
                "type": "invalid_request_error",
                "code": "context_length_exceeded"
            }}),
        );
    };
    sampling.max_tokens = clamped_max;

    let rx = match state.engine.submit(prompt_tokens, sampling) {
        Ok(r) => r,
        Err(err) => {
            return write_json(
                stream,
                "500 Internal Server Error",
                &json!({"error": {"message": err.to_string(), "type": "server_error"}}),
            );
        }
    };

    let resp_id = state.next_id("resp");
    let created = unix_timestamp();
    let mut decoder = tok.stream_decoder(DecodeMode::SkipSpecial);
    let mut parser = if opts.thinking == ThinkingMode::Enabled {
        StreamOutputParser::new_in_thinking()
    } else {
        StreamOutputParser::new_in_content()
    };

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut reasoning_tokens = 0usize;
    let mut final_timings = RequestTimings::default();

    if is_stream {
        write_sse_headers(stream)?;
        let mut machine = SseMachine::new(resp_id, created, state.model_id.clone(), None);
        write_response_effects(stream, machine.step(SseInput::EmitCreated))?;
        write_response_effects(stream, machine.step(SseInput::EmitInProgress))?;

        let mut status = TerminalStatus::Failed;
        let mut error =
            Some(json!({"message": "Qwen scheduler closed before completing the response"}));
        for ev in rx {
            let events = match ev {
                EngineEvent::PrefillDone { .. } => continue,
                EngineEvent::Token(tid) => {
                    let parsed = parser.push_text(&decoder.push_token(tid));
                    if token_is_reasoning(&parsed) {
                        reasoning_tokens += 1;
                    }
                    parsed
                }
                EngineEvent::Done {
                    finish_reason,
                    timings,
                } => {
                    final_timings = timings;
                    status = match finish_reason {
                        FinishReason::Stop => TerminalStatus::Completed,
                        FinishReason::Length => TerminalStatus::Incomplete,
                    };
                    error = None;
                    let mut events = parser.push_text(&decoder.finish());
                    events.extend(parser.finish());
                    events
                }
                EngineEvent::Error(msg) => {
                    error = Some(json!({"message": msg}));
                    break;
                }
            };
            for event in events {
                let input = match event {
                    StreamEvent::ReasoningDelta(text) => SseInput::ReasoningDelta(text),
                    StreamEvent::ContentDelta(text) => SseInput::TextDelta(text),
                    StreamEvent::ToolCall(call) => SseInput::ToolCall {
                        call_id: state.next_id("call"),
                        name: call.name,
                        arguments: serde_json::to_string(&call.arguments)?,
                    },
                };
                write_response_effects(stream, machine.step(input))?;
            }
            if error.is_none() {
                break;
            }
        }

        let incomplete_details =
            (status == TerminalStatus::Incomplete).then_some(IncompleteDetails {
                reason: "max_output_tokens",
            });
        let terminal = machine.step(SseInput::Finish {
            status,
            usage: Some(ResponseUsage {
                input_tokens: total_prompt_tokens,
                input_tokens_details: InputTokensDetails {
                    cached_tokens: final_timings.cache_n,
                },
                output_tokens: final_timings.predicted_n,
                output_tokens_details: OutputTokensDetails {
                    reasoning_tokens: reasoning_tokens.min(final_timings.predicted_n),
                },
                total_tokens: total_prompt_tokens + final_timings.predicted_n,
            }),
            incomplete_details,
            error,
        });
        write_response_effects(stream, terminal)?;
        write_response_effects(stream, machine.step(SseInput::EmitDone))
    } else {
        for ev in rx {
            match ev {
                EngineEvent::PrefillDone { .. } => {}
                EngineEvent::Token(tid) => {
                    let piece = decoder.push_token(tid);
                    let parsed = parser.push_text(&piece);
                    if token_is_reasoning(&parsed) {
                        reasoning_tokens += 1;
                    }
                    for sev in parsed {
                        collect_stream_event(sev, &mut reasoning, &mut content, &mut tool_calls);
                    }
                }
                EngineEvent::Done { timings, .. } => {
                    let tail = decoder.finish();
                    for sev in parser.push_text(&tail) {
                        collect_stream_event(sev, &mut reasoning, &mut content, &mut tool_calls);
                    }
                    for sev in parser.finish() {
                        collect_stream_event(sev, &mut reasoning, &mut content, &mut tool_calls);
                    }
                    final_timings = timings;
                    break;
                }
                EngineEvent::Error(msg) => {
                    return write_json(
                        stream,
                        "500 Internal Server Error",
                        &json!({"error": {"message": msg, "type": "server_error"}}),
                    );
                }
            }
        }

        let resp_obj = build_responses_object(
            &resp_id,
            created,
            &state.model_id,
            &reasoning,
            &content,
            &tool_calls,
            total_prompt_tokens,
            reasoning_tokens.min(final_timings.predicted_n),
            final_timings,
            state,
        );
        write_json(stream, "200 OK", &resp_obj)
    }
}

fn token_is_reasoning(events: &[StreamEvent]) -> bool {
    let has_reasoning = events
        .iter()
        .any(|ev| matches!(ev, StreamEvent::ReasoningDelta(_)));
    let has_non_reasoning = events
        .iter()
        .any(|ev| matches!(ev, StreamEvent::ContentDelta(_) | StreamEvent::ToolCall(_)));
    has_reasoning && !has_non_reasoning
}

fn write_response_effects(stream: &mut TcpStream, effects: Vec<SseEffect>) -> Result<()> {
    for effect in effects {
        match effect {
            SseEffect::Event {
                event_type,
                sequence_number,
                mut body,
            } => {
                let event_type = match event_type {
                    "response.reasoning_text.delta" => "response.reasoning_summary_text.delta",
                    "response.reasoning_text.done" => "response.reasoning_summary_text.done",
                    other => other,
                };
                if matches!(
                    event_type,
                    "response.reasoning_summary_text.delta" | "response.reasoning_summary_text.done"
                ) && let Some(index) = body.as_object_mut().and_then(|obj| obj.remove("content_index"))
                {
                    body["summary_index"] = index;
                }
                if let Some(item) = body.get_mut("item") {
                    summarize_reasoning(item);
                }
                if let Some(items) = body.pointer_mut("/response/output").and_then(Value::as_array_mut) {
                    for item in items {
                        summarize_reasoning(item);
                    }
                }
                body["type"] = json!(event_type);
                body["sequence_number"] = json!(sequence_number);
                write_sse_event(stream, event_type, &body)?;
            }
            SseEffect::DoneFrame => {
                stream.write_all(b"data: [DONE]\n\n")?;
                stream.flush()?;
            }
        }
    }
    Ok(())
}

fn summarize_reasoning(item: &mut Value) {
    if item["type"] == "reasoning" {
        let mut summary = item["content"].take();
        if let Some(parts) = summary.as_array_mut() {
            for part in parts {
                part["type"] = json!("summary_text");
            }
            item["summary"] = summary;
            item["content"] = json!([]);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Assembles OpenAI /v1/responses completion JSON from parsed output and usage metrics"
)]
fn build_responses_object(
    resp_id: &str,
    created: u64,
    model_id: &str,
    reasoning: &str,
    content: &str,
    tool_calls: &[ParsedToolCall],
    total_prompt_tokens: usize,
    reasoning_tokens: usize,
    timings: RequestTimings,
    state: &ServerState,
) -> Value {
    let mut output = Vec::new();
    if !reasoning.is_empty() {
        output.push(json!({
            "id": state.next_id("rs"),
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": reasoning}]
        }));
    }
    if !content.is_empty() || tool_calls.is_empty() {
        output.push(json!({
            "id": state.next_id("msg"),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": content}]
        }));
    }
    for tc in tool_calls {
        let args_str = serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_string());
        output.push(json!({
            "id": state.next_id("fc"),
            "type": "function_call",
            "call_id": state.next_id("call"),
            "name": tc.name,
            "arguments": args_str,
            "status": "completed"
        }));
    }
    json!({
        "id": resp_id,
        "object": "response",
        "created_at": created,
        "status": "completed",
        "model": model_id,
        "output": output,
        "output_text": content,
        "usage": {
            "input_tokens": total_prompt_tokens,
            "output_tokens": timings.predicted_n,
            "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
            "total_tokens": total_prompt_tokens + timings.predicted_n,
            "input_tokens_details": {"cached_tokens": timings.cache_n}
        },
        "timings": timings_json(timings)
    })
}

#[cfg(test)]
mod tests {
    use super::{
        ChatRole, ThinkingMode, clamp_max_tokens_to_window, parse_responses_input,
        parse_thinking_options,
    };
    use serde_json::json;

    #[test]
    fn qwen_responses_respects_reasoning_effort_none() {
        assert_eq!(
            parse_thinking_options(&json!({"reasoning": {"effort": "none"}}), "medium").thinking,
            ThinkingMode::Disabled,
        );
        assert_eq!(
            parse_thinking_options(&json!({"reasoning": {"effort": "medium"}}), "medium").thinking,
            ThinkingMode::Enabled,
        );
    }

    #[test]
    fn qwen_responses_input_attaches_reasoning_and_tool_calls() {
        let msgs = parse_responses_input(&json!({
            "instructions": "sys",
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "check"}]},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking"}]},
                {"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{\"cmd\":\"ls\"}"},
                {"type": "function_call_output", "call_id": "c1", "output": "ok"}
            ]
        }))
        .expect("responses input with reasoning and tool call should parse");
        assert_eq!(msgs.len(), 4, "reasoning must attach to assistant message rather than creating user turn");
        assert_eq!(msgs[2].role, ChatRole::Assistant);
        assert_eq!(msgs[2].reasoning_content.as_deref(), Some("thinking"));
        assert_eq!(msgs[2].tool_calls.len(), 1);
        assert_eq!(msgs[3].role, ChatRole::Tool);
    }

    #[test]
    fn nvidia_qwen_normalizes_responses_function_tools() {
        let flat = json!({"tools": [{"type":"function", "name":"check", "strict":true}]});
        let nested = json!({"tools": [{"type":"function", "function": {"name":"check", "strict":true}}]});
        let actual = super::prompt_tools(&flat, "qwen38_nvfp4").expect("Responses function tool");
        assert_eq!(actual, super::prompt_tools(&nested, "qwen38_nvfp4").expect("chat function tool"));
        assert_eq!(serde_json::to_string(&actual[0]).expect("normalized schema"),
            r#"{"type":"function","function":{"name":"check","description":null,"parameters":null,"strict":true}}"#);
    }

    #[test]
    fn qwen_context_window_clamps_default_and_excess_output_budgets() {
        assert_eq!(clamp_max_tokens_to_window(None, 1000, 262_144), Some(261_144));
        assert_eq!(clamp_max_tokens_to_window(Some(300_000), 1000, 262_144), Some(261_144));
        assert_eq!(clamp_max_tokens_to_window(Some(96), 1000, 262_144), Some(96));
        assert_eq!(clamp_max_tokens_to_window(Some(10), 262_144, 262_144), None);
    }

    #[test]
    fn qwen_tool_call_roundtrip_preserves_parameter_order() {
        use super::{ChatFormatOptions, GenerationPrompt, ThinkingHistory};
        use crate::tokenizer::{format_chat_prompt, parse_assistant_output};

        let raw = "<tool_call>\n<function=edit>\n<parameter=path>\nsrc/a.ts\n</parameter>\n<parameter=oldText>\nold\n</parameter>\n<parameter=newText>\nnew\n</parameter>\n</function>\n</tool_call>";
        let parsed = parse_assistant_output(raw, ThinkingMode::Disabled);
        assert_eq!(parsed.tool_calls.len(), 1);
        let call = &parsed.tool_calls[0];
        let args_json = serde_json::to_string(&call.arguments).expect("serialize tool arguments");
        assert_eq!(
            args_json,
            r#"{"path":"src/a.ts","oldText":"old","newText":"new"}"#,
            "serde_json preserve_order must keep original parameter order"
        );

        let msgs = parse_responses_input(&json!({
            "instructions": "sys",
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "edit file"}]},
                {"type": "function_call", "call_id": "c1", "name": "edit", "arguments": args_json},
                {"type": "function_call_output", "call_id": "c1", "output": "ok"}
            ]
        }))
        .expect("parse roundtripped function_call");
        let prompt = format_chat_prompt(
            &msgs,
            &[],
            ChatFormatOptions {
                thinking: ThinkingMode::Disabled,
                generation_prompt: GenerationPrompt::Include,
                thinking_history: ThinkingHistory::Preserve,
                ..ChatFormatOptions::default()
            },
        )
        .expect("format roundtripped prompt");

        let p_path = prompt.find("<parameter=path>").expect("path parameter");
        let p_old = prompt.find("<parameter=oldText>").expect("oldText parameter");
        let p_new = prompt.find("<parameter=newText>").expect("newText parameter");
        assert!(
            p_path < p_old && p_old < p_new,
            "prompt must keep path -> oldText -> newText order, got:\n{prompt}"
        );
    }
}
