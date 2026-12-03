//! Native SM 12.1 (`sm_121a`) Qwen3.5 inference engine and `OpenAI` HTTP/SSE server
//! for NVIDIA DGX Spark (GB10).

pub mod attention;
pub mod block;
pub mod cuda;
pub mod decode;
pub mod dflash2;
pub mod engine;
pub mod fp8;
pub mod gdn;
pub mod gguf;
pub mod nvfp4;
pub mod nvfp4_server;
pub mod server;
pub mod tokenizer;

/// Maximum rows in one NVIDIA Qwen prefill projection workspace.
///
/// The caller can reuse the workspace for successive chunks of a longer prompt.
pub const QWEN38_PREFILL_CHUNK_ROWS: usize = 2048;
