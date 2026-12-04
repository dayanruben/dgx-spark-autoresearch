# dgx-spark-autoresearch

Native Rust and CUDA inference for one NVIDIA DGX Spark GB10.
This project uses bounded experiments to improve interactive latency and
concurrent coding throughput while checking numerical and serving correctness.

## Measured performance on DGX Spark

The December 4, 2026 rerun used the exact inference source from signed commit
`0ce93eb`. It served NVIDIA Qwen3.8 27B NVFP4 with DFlash2 and the
[opt-in benchmark configuration](docs/knowledge/benchmarking-and-receipts.md#native-configuration).
Each native process reserved six 262,144-position E4M3 KV slots. The replays
used three fixed-history turns per client, a 96-token output cap, greedy
sampling with seed 42, and simultaneous starts.

| Four clients, 9,122 initial tokens | Native Rust/CUDA | Pinned vLLM | Pinned llama.cpp |
| --- | ---: | ---: | ---: |
| Aggregate throughput | **71.85 tok/s** | 27.67 tok/s | 22.22 tok/s |
| Cold decode per stream | 34.75 tok/s | **34.88 tok/s** | 19.31 tok/s |
| Warm decode per stream | **22.51 tok/s** | 15.22 tok/s | 16.74 tok/s |
| Cold time to first token | **3.74 s** | 13.25 s | 24.37 s |
| Warm time to first token | **243.52 ms** | 1,513.56 ms | 1,774.46 ms |
| Cold p95 SSE event gap | **127.37 ms** | 158.40 ms | 179.60 ms |
| Warm p95 SSE event gap | **127.58 ms** | 1,209.37 ms | 182.78 ms |

Across 1, 4, and 8 clients at 9,122 and 18,207 initial tokens, the rerun
led pinned vLLM on **41 of 42 comparisons**. The remaining comparison was
short four-client cold decode. It led pinned llama.cpp on all 14 available
comparisons, covering the short workload at 1 and 4 clients. All 78 native
completions matched the native control. The pinned providers received matched
requests and produced different completions. SSE gaps are measured between
streamed events, which can contain several tokens. [Latest benchmark receipts](results/latest.md#2026-12-04-shared-kv-verifier-repeat-on-the-signed-source).

## Systems and architecture decisions

- **Single-machine specialization.** The CUDA entry point validates the fixed
  GB10 and targets `sm_121a`. The loader checks Linux unified-memory headroom
  before device allocations.
- **Native quantized projections.** The target keeps the NVIDIA checkpoint's
  stored formats. The benchmark stack enables fused NVFP4 gate/up and greedy
  vocabulary paths, tiled DFlash2 projections, and grouped prompt-suffix
  prefill.
- **Speculative verification.** DFlash2 batches eligible greedy requests.
  Short fork graphs can be prepared at startup. Shared-KV verification
  interleaves eligible four-request attention reads and restores private
  page mappings before slot reuse can overwrite those pages.
- **Serving and validation.** Native HTTP serving exposes OpenAI-compatible
  streaming and non-streaming endpoints and Prometheus metrics. Formal
  checks cover scheduler and cache transitions, with a live CUDA page-table
  conformance test for shared-KV reuse.
- **Fixed checkpoint paths.** Providers load from repository-relative model
  symlinks. Benchmarks use isolated loopback ports and clean up their own
  processes.

## Scope

- **Rust + native SM121 CUDA**, specialized for NVIDIA DGX Spark GB10 (20 ARMv9
  Cortex-X925/A725 cores + Blackwell SM 12.1 / `sm_121a`). Portability is not a goal.
- **Unified LPDDR5X memory discipline**: size model weights, full-context KV slots, recurrent
  state, scratch buffers, and prefix snapshots explicitly
  within the host's ~121.7 GiB OS-visible memory budget using `/proc/meminfo`
  (`MemAvailable`).
- **Real agent workloads**: long shared prefixes, multi-turn `<think>` reasoning,
  order-preserving tool calls, streaming SSE, and concurrent requests.
- **Evidence-driven optimization**: bounded `<= 300s` cycles, formal TLA+
  verification, SASS/register-spill audits, reproducible benchmarks, and retained
  receipts—not unsupported TPS claims.

A worthwhile model offers a meaningful capability, quality, latency, or throughput
advantage on this machine. Adding a provider should have a concrete use case and
a measurable baseline, not just another supported model name.

## Current providers

The primary native SM121 inference engine on DGX Spark GB10 is **`qwen35-spark`**
(`crates/qwen35-spark`). The retained NVIDIA Sync Qwen3.8 27B NVFP4
checkpoint serves with an optional DFlash2 draft and `262,144` positions per
slot. This remains experimental under the `500,000`-token generative-provider
qualification floor in [AGENTS.md](AGENTS.md).

The workspace includes two optional services built for GB10. Each real-model
service requires its own checkpoint.

- `ds-d1` (`d1-decision`) implements `/v1/decisions` for `LiquidAI/d1-3B`.
  Its 32,768-token limit is the project exception for decisions that generate
  zero output tokens. [Decision contract](AGENTS.md#checkpoints-context-and-quality).
- `ds-embed` (`qwen3-embed`) implements `/v1/embeddings` for
  `Qwen3-Embedding-8B`. [Embedding server](crates/qwen3-embed/src/main.rs).

The inherited `ds-engine` contains the upstream DeepSeek-V4.1-Flash-1017
engine. The official checkpoint index lists 475.24 GiB of tensor data across
48 shards, which exceeds this Spark's roughly 121.7 GiB of OS-visible unified
memory. [Checkpoint index](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/model.safetensors.index.json).

The native Qwen server uses `ds-config`, `ds-frontend`, and `ds-server`.
The workspace also provides the `ds` CLI in `ds-cli` and a benchmark runner
in `ds-bench`. The measured Qwen replays above use the Python HTTP harness.
[Workspace crates](#workspace) · [Benchmark methodology](docs/knowledge/benchmarking-and-receipts.md#matched-nvidia-qwen-inference-results).

## Hardware and prerequisites

This repository targets **only this exact machine**:

| Component | Fixed contract |
| --- | --- |
| GPU | NVIDIA GB10, Blackwell SM 12.1, compile for `sm_121a` |
| GPU UUID | `GPU-f4c3257e-b15b-b324-7428-e1c4ef99c225` |
| GPU resources | 48 SMs, 24 MiB L2, 99 KiB opt-in shared memory per block |
| CPU | 20 ARMv9 cores (10 Cortex-X925 and 10 Cortex-A725) |
| Unified memory | 128 GiB nominal LPDDR5X (~121.7 GiB OS-visible) |
| Validation toolchain | Rust 1.100.0 (edition 2024, `rust-toolchain.toml`), CUDA 13.0.88 |

Hardware selection and tuning belong in provider code, not user configuration.
Do not introduce GPU selectors, hardware profiles, architecture fallbacks, or
runtime tuning files. Use `/proc/meminfo` (`MemAvailable`) for passive unified-memory
checks because NVML memory fields report `[N/A]` on GB10.

Providers and launchers must enforce the fixed GB10 UUID and reject conflicting
device modality before CUDA initialization.

**Keep live inference services running unless the operator approves a change.**
Check live compute processes and `/proc/meminfo` before real model loads or GPU
tests.

## Memory and KV budget

The native target uses paged E4M3 KV. Its 16 attention layers store 32 KiB
of K and V per token, derived from the fixed page layout. A full
262,144-position slot therefore reserves 8 GiB for target KV, or 48 GiB
across the six benchmark slots. This calculation covers target KV pages
for the slots. The decode arena also budgets weights, recurrent state,
verifier shadow pages, scratch, and runtime headroom. DFlash2 and prompt
checkpoints have their own allocations. [GB10 hardware notes](docs/knowledge/sm121-gb10-spark.md) ·
[KV layout](crates/qwen35-spark/src/attention.rs) ·
[Decode allocation](crates/qwen35-spark/src/decode.rs).

## Models: symlinks only

Every checkpoint must be exposed through **`./models/{name}`**, relative to the
repository root. Run provider commands from the repository root. Each entry is a
symlink to an existing checkpoint directory containing its weights, tokenizer,
and checkpoint metadata. Do not copy weights into the repository.

| Provider / Model | Fixed symlink | Expected weights / contents |
| --- | --- | --- |
| NVIDIA Qwen3.8 27B NVFP4 (experimental) | `models/qwen38-nvfp4` | Indexed safetensors, model config, tokenizer, and chat template |
| NVIDIA Sync DFlash2 draft | `models/qwen38-dflash2` | `z-lab/Qwen3.8-27B-DFlash2` BF16 safetensors and config |
| DeepSeek-V4.1-Flash-1017 | `models/deepseek-4.1-flash-1017` | 475.24 GiB of tensor data; full weights exceed GB10 unified memory |
| LiquidAI/d1-3B | `models/d1-3b` | `32,768`-token decision sidecar checkpoint |
| Qwen3-Embedding-8B | `models/qwen3-embedding-8b` | Embedding checkpoint |

For a fresh checkout on Spark:

```bash
mkdir -p models
ln -sfn /path/to/nvidia-qwen38-nvfp4 models/qwen38-nvfp4
ln -sfn /path/to/nvidia-sync-dflash2 models/qwen38-dflash2
```

Providers must use their fixed `models/{name}` entry: **no model-path flags,
configuration files, environment overrides, cache scanning, or automatic
downloads**. A missing, broken, or non-symlink entry must fail with a clear error.
Changing the symlink target is the only checkpoint-location setup. The old
`--model-dir` option is rejected and `DS_MODEL_DIR` is ignored. All of `models/`,
including symlinks and checkpoint contents, is excluded from Git.

## Build and use

Install the `ds` CLI into Cargo's bin directory (normally `~/.cargo/bin`):

```bash
just install
```

This builds in release mode and replaces any existing `ds` installation. Keep
running `ds` from the repository root so it can resolve `./models/`.

To build the full workspace in release mode without installing:

```bash
just build

# Protocol testing without loading model weights:
./target/release/ds serve --engine mock --port 8080

# In another terminal: explicitly use that endpoint.
./target/release/ds query --url http://127.0.0.1:8080 "Write a Rust ring buffer"
```

Serve NVIDIA's retained NVFP4 checkpoint from the repository root on an idle Spark.
Each slot reserves the full 262,144-token text context.

```bash
cargo build --release -p qwen35-spark
./target/release/qwen35-spark serve --nvfp4 --host 127.0.0.1 --port 8002 --max-slots 4
```

Link the existing NVIDIA Sync draft snapshot at `models/qwen38-dflash2` and
start DFlash2 to batch greedy drafts and target verification across ready
requests. This mode defaults to six full-context slots. Use `--max-slots` to
set the slot count explicitly.

```bash
./target/release/qwen35-spark serve --nvfp4 --dflash2 --host 127.0.0.1 --port 8002
```

The worker shares completed prompt prefixes and uses the same target arithmetic
during speculative and one-token decoding. `/health` reports the selected mode.

Add `--dflash2-tree` to try the 21-node verifier for a single greedy request.
The worker uses the standard fork for concurrent requests, for two seconds after
an overlapping workload becomes idle, and for prefixes above 32,768 tokens.
Each slot still reserves 262,144 tokens. The opt-in mode reports
`qwen38_nvfp4_dflash2_tree` at `/health`.

```bash
./target/release/qwen35-spark serve --nvfp4 --dflash2 --dflash2-tree --host 127.0.0.1 --port 8002
```

For benchmark runs, use the [full opt-in configuration](docs/knowledge/benchmarking-and-receipts.md#native-configuration)
and the [matched replay instructions](docs/knowledge/benchmarking-and-receipts.md#matched-nvidia-qwen-inference-results).

### `Justfile` tasks

Run `just --list` for all recipes. Benchmark and evaluation recipes that
accept a URL use their configured endpoint. Use `./scripts/run_test_cycle.sh`
for each benchmark cycle, with a maximum of 300 seconds.

| Command | Purpose |
| --- | --- |
| `just build` | Build the full workspace in release mode (`--locked`) |
| `just install` | Build and install the release `ds` binary into `~/.cargo/bin` |
| `just verify-specs` | Run the TLA+ configurations and mutation checks with `everystate` installed |
| `just test-conform` | Run the default Rust trace-conformance tests |
| `just test` | Run the configured formal checks, strict Clippy, and workspace test commands |
| `just test-cuda` | Run native `ds-cuda` GPU kernel tests |
| `just audit-sm121` | Run static `sm_121a` compiler resource & SASS audit (`HMMA`/`mma.sync`/`LDSM`/spills) |
| `just bench [url]` | Run the general coding benchmark against the configured endpoint |
| `just bench-pi [url]` | Run the Pi SDK + `just-bash` in-memory coding-agent benchmark (`<=300s`) |
| `just bench-d1 [url]` | Benchmark live `ds-d1` decision endpoint at `C=1` & `C=4` (`<=300s`) |
| `just bench-mmlu [url]` | Run stratified MMLU-Pro (`100` cases across 2× `<=300s` slices at `C = 4`, `temp = 1.0`) |
| `just bench-mmlu-full [url]` | Run full `200/200` stratified MMLU-Pro across 4× `<=300s` slices at `C = 4` |
| `just bench-terminal [url]` | Run 12 Terminal-Bench trials (`3 × C=4` bounded batches `<=300s`) |

Pass `--url http://127.0.0.1:8002` to direct the `ds` client to the NVFP4
server. An unavailable explicit endpoint fails before local allocation.

### HTTP interface

- `POST /v1/responses` — streaming SSE (`response.reasoning_summary_text.delta`, text deltas, function calls, usage) or non-streaming JSON (primary coding-agent API).
- `POST /v1/chat/completions` — streaming SSE (`stream_options.include_usage`) and non-streaming JSON.
- `GET /v1/models` — active model identifier and context window (`262,144` for `qwen35-spark`).
- `GET /metrics` — Prometheus / OpenMetrics exposition including `qwen38_dflash2_interleaved_rounds_total` in DFlash2 mode.
- `GET /health` — health check (`status`, `engine_mode`, `model`, `context_length`).

### Output length and context

An explicit NVFP4 request must fit its prompt and output allowance within
262,144 tokens. Requests that exceed the limit fail with
`400 Bad Request` and `context_length_exceeded`. Omitting the output budget
uses the remaining window.

### Zero-to-Pi bootstrap

`ds-server` also serves `/`, `/pi.sh`, and `/pi-status` so remote Linux/macOS
clients can bootstrap an isolated Bun 1.4.5 + Pi 1.6.1 `pi-local` runtime
pointed directly at the server's `/v1` API (`PI_CODING_AGENT_DIR=~/.pi-local`).

## Formal verification and tests

The latest implementation passed 28 Rust unit tests, 26 safety and liveness
configurations across 19 TLA+ modules, and 33 expected mutation checks.
Real-weight checks matched 8,939,520 verifier logits and 993,280 continuation
logits bit for bit. The live GB10 shared-KV test checked CUDA page-table
entries after source and destination slot reuse. See the
[validation receipts](results/latest.md#2026-12-04-interleaved-verification-over-shared-qwen-kv-pages).

```sh
./scripts/run_test_cycle.sh --command ./scripts/verify_specs.sh
./scripts/run_test_cycle.sh --command cargo test --release -p qwen35-spark --lib
```

The [formal spec index](specs/README.md) maps checks to protocol models. The
[benchmark guide](docs/knowledge/benchmarking-and-receipts.md) documents the
GB10 setup for serving measurements.

## Study guide

1. Read the [GB10 hardware notes](docs/knowledge/sm121-gb10-spark.md) and
   [matched benchmark guide](docs/knowledge/benchmarking-and-receipts.md).
2. Follow [NVFP4 and DFlash2 scheduling](crates/qwen35-spark/src/nvfp4_server.rs),
   then [speculative verification](crates/qwen35-spark/src/decode_speculation.rs)
   and [paged attention](crates/qwen35-spark/csrc/qwen38_attention.cu).
3. Use the [formal spec index](specs/README.md) and
   [experiment log](results/latest.md) to trace validation claims to their receipts.

## Autoresearch workflow

1. Choose a model or bottleneck and state a testable hypothesis.
2. Establish a correctness and performance baseline on the actual workload.
3. Make one focused change and run a **maximum five-minute** (`<= 300s`) test cycle.
4. Compare quality, latency, throughput, and memory use under matching conditions.
5. Keep improvements supported by evidence; revert regressions and record why.

Run the existing bounded build/test/benchmark cycle with:

```bash
./scripts/run_test_cycle.sh

# Focused build + CPU/mock checks for the fixed model-path contract; no GPU loads.
./scripts/run_model_path_cycle.sh
```

Cycles must emit structured results and preserve `results/cycle-<timestamp>.json`
and `results/latest.md`. Report mock/probe measurements as such; they are not
full-model inference results. Missing measurements are not passes or zeroes.

## Workspace

| Path | Purpose |
| --- | --- |
| `crates/qwen35-spark` | Native SM121 Qwen NVFP4 and DFlash2 serving |
| `crates/d1-decision` | Optional GB10 `LiquidAI/d1-3B` decision service (32,768-token exception) |
| `crates/qwen3-embed` | Optional GB10 `Qwen3-Embedding-8B` embeddings service |
| `crates/ds-arena` | Allocation arenas and reusable buffers |
| `crates/ds-config` | Fixed DGX Spark GB10 hardware constants and model configurations |
| `crates/ds-weights` | Safetensors loading and tiered weight residency |
| `crates/ds-engram` | DeepSeek-specific CPU Engram lookup |
| `crates/ds-cuda` | Shared CUDA device guards, arenas, and pinned memory |
| `crates/ds-engine` | Inherited DeepSeek engine, scheduler, KV cache, structured output, and vision cache |
| `crates/ds-frontend` | Tokenization, prompt formatting, and streaming output parsing |
| `crates/ds-server` | Shared OpenAI `/v1/responses` & `/v1/chat/completions` SSE FSM and server infrastructure |
| `crates/ds-cli` | `ds` serve, query, chat, exec, and Pi commands |
| `crates/ds-bench` | Rust benchmark and verification runner |
| `models/{name}` | Required symlinks to local model checkpoints |
| `specs/` | Executable TLA+ models with 19 modules, 26 configurations, and 33 mutation checks |
| `scripts/` | Bounded `<=300s` test, formal verification, SASS audit, and benchmark entry points |
| `docs/knowledge/` | Hardware notes, kernel audits, memory budgets, and experiment history |
| `results/` | Experiment receipts and summaries |

See [AGENTS.md](AGENTS.md) before changing providers, kernels, or benchmarks.
