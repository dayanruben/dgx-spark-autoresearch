# dgx-spark-autoresearch

Native Rust and CUDA inference research for NVIDIA DGX Spark GB10. The project
targets Blackwell SM 12.1 and unified LPDDR5X memory and measures interactive
latency and concurrent coding throughput.

## Qwen on Spark

The experimental provider runs the installed Qwen3.8-3.6-27B-blend Q5_K_M GGUF.
It uses a Rust GGUF loader and ChatML tokenizer, 64 native SM121 layers, CUDA
Graph decode at batch width one, shared weight reads at batch widths two through
four, and cached recurrent and attention state. The OpenAI surface includes
the Responses endpoint with SSE, Chat Completions, model discovery, health,
and metrics.

The Spark port builds the existing DeepSeek, d1 decision, and Qwen3 embedding
crates. The full DeepSeek checkpoint is 475.24 GiB and exceeds the Spark's
unified memory. The port's build and kernel checks cover the legacy crates.

## Measured comparison

Measured on DGX Spark GB10 on December 2, 2026. Both engines ran the same
Qwen3.8-3.6-27B-blend Q5_K_M GGUF, three fixed-history coding turns, greedy
sampling, and 96 output tokens per turn. Turn one had about 9,100 input tokens.
Rates are aggregate end-to-end tokens per second.

| Engine | 1 client | 4 clients |
| --- | ---: | ---: |
| Rust SM121, four server slots | 4.69 | 13.26 |
| llama.cpp, no MTP, one server slot | 6.96 | 9.16 |
| llama.cpp, no MTP, four server slots | — | 11.75 |
| llama.cpp, MTP, one server slot | 10.33 | — |

At four clients and four server slots, Rust reached 13% higher aggregate
throughput than llama.cpp without MTP. llama.cpp led at one client. The
validation report records per-stream throughput, startup, prefill, TTFT, and
context settings. [Spark benchmark results](results/latest.md).

## Hardware

| Component | Spark |
| --- | --- |
| GPU | NVIDIA GB10, 48 SMs, native `sm_121a`, 24 MiB L2 |
| GPU UUID | `GPU-f4c3257e-b15b-b324-7428-e1c4ef99c225` |
| CPU | 20 ARMv9 cores |
| Shared memory | 128 GiB nominal LPDDR5X, approximately 121.7 GiB OS-visible |
| Toolchain | Rust 1.100.0 and CUDA 13.0.88 at `/usr/local/cuda` |

Check available unified memory and running compute processes before starting
a real model. Leave existing inference services running as configured.
See [SM121 hardware notes](docs/knowledge/sm121-gb10-spark.md).

## Models (symlinks only)

Run from the repository root. Link the directory containing the existing
Qwen GGUF at `models/qwen38-blend`. Replace the source below with the installed
checkpoint directory on the Spark.

```sh
mkdir -p models
ln -s /path/to/qwen38-blend models/qwen38-blend
test -f models/qwen38-blend/Qwen3.8-3.6-27B-blend-Q5_K_M.gguf
```

The GGUF contains weights, tokenizer, and model metadata. The engine opens
the checkpoint through this fixed symlink. Git ignores the whole `models/`
directory.

## Build and run

```sh
cargo build --release --workspace
./target/release/ds serve --engine qwen35 --port 8002
```

```sh
./target/release/ds query --engine qwen35 --no-think 'What is 17*23? Reply with just the number.'
curl -fsS http://127.0.0.1:8002/v1/models
```

The query command reuses a healthy local endpoint. Use `--local` for a
one-shot local load or `--url` for a specific running endpoint.
The server configures up to four 262,144-token slots, including each request's
generation allowance. Its preflight budgets weight storage, KV, prefix
snapshots, scratch and runtime headroom. Qwen remains experimental under
the repository's 500,000-token generative-provider qualification floor.
See [the validation receipt](results/latest.md) for tested context lengths
and outstanding quality checks.

## Validate and benchmark

Use separate cycles for independent work. Each cycle has a 300-second cap.

```sh
./scripts/run_test_cycle.sh --command just test
./scripts/run_test_cycle.sh --command just test-cuda
./scripts/run_test_cycle.sh --command bun scripts/sm121_static_audit.ts
```

For a three-turn shared-prefix comparison, start the native or reference
server on a free loopback port and use the same script for each server.
Keep the checkpoint, request history, sampling and output allowance fixed.
Record client concurrency and the server's parallel slot count.

```sh
./scripts/run_test_cycle.sh --command python3 scripts/bench_qwen_match.py \
  --url http://127.0.0.1:8002 --label native --concurrency 4 \
  --output results/native-c4.json
```

See [the latest Spark results](results/latest.md) for the measured comparison
and [AGENTS.md](AGENTS.md) for the operational and validation contract.

## Workspace

| Path | Purpose |
| --- | --- |
| `crates/qwen35-spark` | Qwen GGUF loading, prompt formatting, SM121 kernels, engine, and server |
| `crates/ds-cli` | `ds serve`, query and client integration |
| `crates/ds-config` | Checkpoint validation and fixed GB10 hardware facts |
| `crates/ds-{engine,cuda,weights,engram,arena}` | Ported DeepSeek execution, kernel, and memory code |
| `crates/ds-{server,frontend}` | OpenAI protocol and shared Responses SSE state machine |
| `crates/d1-decision`, `crates/qwen3-embed` | Decision and embedding providers |
| `crates/ds-bench`, `scripts/` | Bounded validation, benchmarks, and static audit |
| `specs/` | TLA+ models and regression mutations |
| `docs/knowledge/`, `results/` | Hardware notes and experiment receipts |
