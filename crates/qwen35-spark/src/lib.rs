//! Native SM 12.1 (`sm_121a`) Qwen3.5 inference engine and `OpenAI` HTTP/SSE server
//! for NVIDIA DGX Spark (GB10).

pub mod attention;
pub mod block;
pub mod cuda;
pub mod decode;
pub mod engine;
pub mod fp8;
pub mod gdn;
pub mod gguf;
pub mod nvfp4;
pub mod server;
pub mod tokenizer;
