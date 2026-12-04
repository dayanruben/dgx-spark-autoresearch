# AGENTS.md — dgx-spark-autoresearch

## Mission

Build and measure native Rust and CUDA inference for the NVIDIA DGX Spark GB10
identified below. Improve single-stream latency and concurrent coding-agent
throughput together. Measure time to first token, inter-token latency, per-stream
throughput, and aggregate throughput under matched workloads.

Aim toward persistent GPU execution with measured reductions in launch gaps,
memory traffic, and exposed stalls. Compare fused kernels against the best
controlled baseline. Track registers, spills, active warps, stalls, and measured
memory bandwidth. Preserve numerical correctness and serving functionality.

## Hardware and operational safety

| Component | Fixed contract |
| --- | --- |
| GPU | NVIDIA GB10, Blackwell SM 12.1, compile for `sm_121a` |
| GPU UUID | `GPU-f4c3257e-b15b-b324-7428-e1c4ef99c225` |
| GPU resources | 48 SMs, 24 MiB L2, 99 KiB opt-in shared memory per block |
| CPU | 20 ARMv9 cores, 10 Cortex-X925 and 10 Cortex-A725 |
| Unified memory | 128 GiB nominal LPDDR5X, approximately 121.7 GiB OS-visible |
| Validation toolchain | Rust 1.100.0 / edition 2024, CUDA 13.0.88 |

Target this machine in code. Reject conflicting GPU visibility and device
modality before CUDA initialization. CUDA entry points must confirm the fixed
GB10 UUID and SM version. Use `/proc/meminfo` for passive unified-memory checks
because this host's NVML memory fields report `[N/A]`. Check current compute
processes and available memory before real model loads or GPU tests.

Keep live inference services running as configured unless the operator grants
explicit approval. This includes the user unit `qwen-blend.service` and
`vllm-current.service`. Bind benchmark processes to free loopback ports and clean
up only processes started by the benchmark. Keep GPU and CPU headroom reserved
before loading weights, KV, activations, or workspace scratch.

## Checkpoints, context, and quality

Every checkpoint is accessed through its fixed directory symlink under
`./models/`. Start providers from the repository root. Validate the entry and
checkpoint on load. Fail clearly for a missing or incompatible checkpoint.
Leave all checkpoint data and model links out of Git. Preserve checkpoint
contents and use symlink setup for location changes.

| Provider | Fixed entry |
| --- | --- |
| NVIDIA Qwen3.8 27B NVFP4 (experimental serving) | `models/qwen38-nvfp4`, containing `config.json` and indexed safetensors shards |
| NVIDIA Sync DFlash2 draft for Qwen3.8 | `models/qwen38-dflash2`, containing `config.json` and `model.safetensors` |
| Historical Qwen3.8-3.6-27B-blend | `models/qwen38-blend`, containing `Qwen3.8-3.6-27B-blend-Q5_K_M.gguf` |
| DeepSeek-V4.1-Flash-1017 | `models/deepseek-4.1-flash-1017` |
| LiquidAI/d1-3B | `models/d1-3b` |
| Qwen3-Embedding-8B | `models/qwen3-embedding-8b` |

Preserve the checkpoint's stored weight formats and the reference activation,
accumulation, and KV precision. Match the reference tokenizer, prompt format,
attention, cache semantics, and tool-call behavior. Additional quantization,
lossy caching, dropped context, or omitted computation invalidate an optimization.

The generative-provider qualification floor remains **500,000 tokens per request**,
including generation allowance. Prefer each model's full native context. A smaller
production limit requires explicit operator approval and measured quality and
performance evidence. The existing zero-output d1 decision exception remains
32,768 tokens. Qwen has a configured native limit of 262,144 tokens and is
experimental under the generative-provider floor. Reject over-context requests
explicitly. Track allocated capacity and end-to-end quality validation separately.
The 475.24 GiB DeepSeek checkpoint exceeds GB10 memory capacity.

## Serving and implementation

Use Rust for orchestration and native SM121 CUDA for compute. Reuse existing
arenas, buffers, protocol machines, and tokenization code when their contracts
apply. Add model-specific providers only for a documented workload and baseline.
Keep prefill and decode progress, cancellation, fair scheduling, prefix reuse,
and request isolation as serving requirements.

Target OpenAI `/v1/responses` streaming and non-streaming, `/v1/models`, and
`/health`. Preserve instruction and history items, reasoning, tools, output
limits, usage, and the SSE lifecycle. Discover gaps through live validation
and report them. A healthy local endpoint may be reused. An explicitly selected
unavailable URL must fail before any local allocation.

Run the existing TLA+ specs and Rust conformance tests for protocol changes.
Extend the specification, broken mutation, and live conformance trace when a
new protocol machine is added. The shared Responses SSE machine carries
the existing lifecycle specification. The Qwen scheduler and shared-KV mappings
have dedicated specifications and conformance traces. Record bounded model
checks and full-scale serving evidence independently.

## Bounded experiments

Run test and benchmark cycles through `./scripts/run_test_cycle.sh` with a hard
300-second per-cycle maximum. Use `--command` for targeted validation. Split
independent work across bounded cycles. Preserve `results/cycle-*.json` and
`results/latest.md`. Record revision, checkpoint, exact workload, concurrency,
cap, output settings, cache state, mode, and hardware state. Include build,
formal, unit, CUDA, real-weight parity, and quality outcomes as applicable.
Record missing measurements and their causes. Keep test receipts and signed,
atomic commits aligned with the code they validate.

See [README.md](README.md) and [SM121 hardware notes](docs/knowledge/sm121-gb10-spark.md).
