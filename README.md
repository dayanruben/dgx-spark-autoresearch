# dgx-spark-autoresearch

Autoresearched Rust LLM inference providers for worthwhile models, built for a
single, fixed NVIDIA DGX Spark GB10 machine.
**No hardware configuration, no portability layer, no alternate-machine support.**

The goal is useful local inference, not a model zoo: pick models worth running,
implement hardware-specialized providers, and improve them through repeatable
experiments. Optimize both **single-stream latency** for interactive work and
**concurrent throughput** for coding agents—without sacrificing correctness,
model quality, or serving functionality.

## Measured performance on DGX Spark

The [opt-in DFlash2 tree results](results/latest.md#2026-12-03-opt-in-dflash2-tree-serving)
test wider speculative verification for single-stream decoding and measure its
effect on concurrent serving.
The [six-slot DFlash2 results](results/latest.md#2026-12-03-six-resident-slots-for-nvidia-qwen-dflash2)
measure admission latency, throughput, and streaming gaps at eight clients.
The [verifier sampling results](results/latest.md#2026-12-03-batched-qwen-verifier-sampling)
measure the batched BF16 reduction and compare end-to-end serving under matched requests.
The [DFlash2 operator results](results/latest.md#2026-12-03-pinned-dflash2-operator-parity)
trace numerical differences against pinned vLLM and measure their serving impact.
The [recurrent commit results](results/latest.md#2026-12-03-batched-qwen-recurrent-state-commits)
measure post-verification CUDA launches and matched native, vLLM, and
llama.cpp coding replays on the pinned NVIDIA Sync checkpoint.
The [queued-checkpoint results](results/latest.md#2026-12-03-prompt-checkpoints-for-queued-qwen-requests)
measure shared prompt reuse and warm latency under an eight-client queue.
The [draft-cache projection results](results/latest.md#2026-12-03-concurrent-dflash2-context-projections)
measure grouped context updates after DFlash2 verification across requests.
The [long-context verification results](results/latest.md#2026-12-03-paired-verification-for-long-qwen-contexts)
measure shared KV reads across chronological Qwen3.8 verifier queries and
compare the signed engine with pinned vLLM at one, four, and eight clients.
The [shared prompt-checkpoint results](results/latest.md#2026-12-03-shared-prompt-checkpoints-across-qwen-slots)
measure local and cross-slot cache reuse on the NVIDIA Sync Qwen3.8 27B NVFP4 checkpoint.
The [concurrent DFlash2 results](results/latest.md#2026-12-03-concurrent-dflash2-on-the-spark)
record matched one-, four-, and eight-stream coding replays with the
NVIDIA Sync Qwen3.8 27B NVFP4 checkpoint.
The [shared DFlash2 verification results](results/latest.md#2026-12-03-shared-prefix-dflash2-verification)
compare one- and four-stream native inference with the pinned vLLM and
llama.cpp baselines.
The [December 2 Spark results](results/latest.md#2026-12-02-autoresearch-cycle)
include the retained NVIDIA Sync NVFP4 deployment and a fresh same-checkpoint
comparison between the native engine and llama.cpp.
The [native NVFP4 projection results](results/latest.md#2026-12-02-nvidia-nvfp4-projection-cycle)
compare the retained checkpoint's decode matrices with the pinned vLLM kernel.
The [NVIDIA Qwen HTTP benchmarks](results/latest.md#2026-12-03-nvidia-qwen-http-serving)
compare the native NVFP4 server and pinned vLLM on the same coding workload.

### Historical blend comparison

Measured head-to-head on this NVIDIA DGX Spark GB10 (`Qwen3.8-3.6-27B-blend-Q5_K_M.gguf`,
stored Q5_K/Q6_K/F32 weights, FP16 KV cache, `262,144` native context per slot)
against `llama.cpp` (`llama-server` `f3586e6`, `--spec-type draft-mtp --spec-draft-n-max 3`)
on the in-memory Pi SDK + `just-bash` coding-agent benchmark (`benchmarks/pi-coding-bench`,
`thinking=low`, `temperature=0.6`, `top_p=0.95`, `260 s` cap), the 3-turn shared-prefix
coding benchmark (`scripts/bench_qwen_match.py`, ~9.1k prompt prefix, `max_tokens=96`),
and LightEval `MMLU-Pro` (`ds_mmlu_pro_200`, `C=4`, `0:12` slice):

| Metric | `ds serve` (`e001edb`) | `llama-server` MTP (`f3586e6`) | `ds serve` vs `llama-server` |
| --- | ---: | ---: | --- |
| **Boot time (warm)** | **4.45–4.88 s** (`5.13 s` wall) | 4.41–4.48 s | **Parity (~5 s warm boot)** |
| **Decode TPS (accurate, Pi)** | 23.82 tok/s | **29.37 tok/s** | 81% of llama.cpp MTP |
| **Step time (`Pi` decode + MTP)** | **~159.5 ms** (`3.80` tok/step, `93.2%` acc) | n/a (not exposed) | **Native `blk.64` MTP (93.2% acc)** |
| **Output-Only TPS (Pi)** | **24.55 tok/s** (`22.39` eff) | n/a (`29.4` eff, unsplit) | **Structured reasoning/output split** |
| **Thinking-Only TPS (Pi)** | **16.26 tok/s** (`21.55` max turn) | n/a (`0` split on `/v1/responses`) | **Native `<think>` SSE summary** |
| **Max Turn Decode TPS** | 27.51 tok/s (`30.09` greedy `ds query`) | **31.68 tok/s** | Within ~13% (`95%` greedy) |
| **ITL (mean / p50 / p95, Pi)** | 42.0 / 41.4 / **43.8 ms** | **34.0 / 32.8 / 40.7 ms** | Tight p95 tail (`+2.4 ms` over p50) |
| **Warm TTFT p50 (Pi)** | 974.4 ms (`691–739 ms` on 30-tok turns) | **366.5 ms** | **92.5% warm hit (`96–100%` on edits)** |
| **Cold Prefill TPS (15k, Pi)** | 816.4 tok/s (`18.64 s`) | **845.1 tok/s** (`18.15 s`) | Within **3.4%** |
| **Pi Coding Bench (`260 s` cap)** | 260.0 s (`FAIL [timed out]`, `7/8` vis, Turn 7) | 260.0 s (`FAIL [timed out]`, `8/8` vis, Turn 6) | Both hit `260 s` cap (6–7 turns) |
| **Coding Agent `C=4` Aggregate** | **19.25 tok/s** (`4 × 262k` ctx) | 13.75 tok/s (`4 × 65k` ctx) | **1.40× (+40.0%) faster** |
| **Coding Agent `C=1` E2E** | 9.37–9.50 tok/s | **10.67 tok/s** (`6.96` no-MTP) | **1.35× vs no-MTP; 89% of MTP** |
| **MMLU-Pro (`C=4`, `0:12` slice)** | 66.7% (`8/12 ± 14.2%`, `0` errors) | **75.0%** (`9/12 ± 13.1%`, `0` errors) | **Within 1σ** |
| **MMLU-Pro `C=4` Throughput** | 36.4 tok/s agg (`9.1 tok/s/stream`; `33.35` `/metrics`) | **54.4 tok/s** agg (`13.6 tok/s/stream`) | Batched `B=4` MTP (`71.7%` acc, `0` retries) |

*Scope notes: Both `pi-coding-bench` runs exited on the `260 s` timeout before the hidden grader passed (`0/1` hidden export check); `ds serve` ran `4 × 262,144` full native context slots while `llama-server` ran `--parallel 4 -c 262144` (`65,536` tokens/slot) for `C=4`; greedy arithmetic (`17 * 23` → `391`) decodes at `30.09 tok/s` via `ds query`.*

## Systems & Architecture Decisions

- **Zero-config, single-machine specialization**: Hardcoded to this exact DGX Spark GB10 (`sm_121a`, `GPU-f4c3257e-b15b-b324-7428-e1c4ef99c225`, 48 SMs, 24 MiB L2, 99 KiB opt-in SMEM/block, 20 ARMv9 cores, 128 GiB nominal LPDDR5X). No device selectors, portability layers, or user tuning configs; CUDA init validates the fixed GB10 UUID, rejects conflicting `CUDA_VISIBLE_DEVICES` / `CUDA_DEVICE_MODALITY`, and checks `/proc/meminfo` `MemAvailable` before model loads.
- **~5-second warm boot**: Direct `mmap` GGUF loading (`qwen35-spark`) with pinned host-staged device upload and immediate CUDA Graph capture for single-slot trunk (`B=1`), `blk.64` MTP draft graph, and 4-token MTP verify graph (`~4.45–4.88 s` warm `qwen35_boot_ms`, `5.13 s` wall).
- **Zero-allocation decode & tool-call prefix stability**: Pre-allocated `ScratchWorkspace` (`gemm_scratch`, `q8_buf`, `mtp_backup_{conv,ssm}`, `mtp_replay_*`, top-k staging) avoids per-step GPU allocations; `serde_json` `preserve_order` retains exact `<parameter=...>` emission order across tool-call round-trips (`edit(path, oldText, newText)`), lifting warm prefix reuse on `pi-coding-bench` Turns 4–6 to `96–100%`; native Rust ChatML formatter and streaming `<think>` + `<tool_call>` parser run without Jinja overhead.
- **SM121a native kernels (0 spills)**: 40 Qwen CUDA kernels compiled for `sm_121a` with **0 register spills** (`SM121a static audit: HMMA=884, MMA=884, LDSM=208, tcgen05=0`), combining 4-warp `Q5_K`/`Q6_K` `Q8_1` GEMV (`__dp4a`), fused Gate+Up+SwiGLU GEMV (`B=1..=4`), 1D-tiled `M_TILE=8` `__launch_bounds__(128, 4)` multi-row GEMV (`m = 5..=64`), BF16 `cuBLASLt` Tensor Core L2-tiled prefill GEMM (`m > 64`), SM121 `mma.sync` `HMMA` prefill GQA FlashAttention, packed Gated `DeltaNet` recurrence + exact GPU-side `blk.64` MTP rollback, and 2-pass SMEM-filtered exact top-k sampling.
- **Continuous batching with batched `B=2..=4` MTP + hybrid prefix caching**: Continuous scheduler across 4 × `262,144`-token slots runs up to 16-token verified `blk.64` MTP steps concurrently (`B=2..=4`), reuses live in-place slot states without snapshot copies (`5 ms` scheduling overhead on `bench_qwen_match` `C=1`), captures snapshots lazily on slot eviction (plus shared system-prompt boundaries and `>= 2048`-token prefills), and yields `1.40×` higher `C=4` coding-agent throughput (`19.25 tok/s` vs `13.75 tok/s`).
- **OpenAI `/v1/responses` + `/v1/chat/completions` + `/metrics`**: Streaming SSE (`response.reasoning_summary_text.delta`, text deltas, function calls, usage details) and non-streaming JSON backed by the verified `SseMachine` FSM plus Prometheus `/metrics` (`qwen35_boot_ms`, `qwen35_decode_tps`, `qwen35_mtp_*`, `qwen35_prefix_cache_hits_total`).
- **100% formal protocol verification (`everystate` / TLA+)**: 17 TLA+ modules, 24 safety + liveness specs, 29 bug-catching broken mutations, and 17 live Rust `everystate conform` trace tests (`just verify-specs` in `< 1s`) covering the Qwen3.5 MTP scheduler (`Qwen35MtpScheduler.tla`), HTTP API, Responses/Chat SSE FSMs, streaming parser/printer, KV pool, hot-swap, and sidecars.
- **Symlink-only model contract**: Fixed relative symlinks (`./models/{name}`), zero Hugging Face cache scanning, zero startup downloads, and no `--model-dir` or env-var overrides.
- **Preserved live system services**: Existing user units (`qwen-blend.service`, `vllm-current.service`) are never stopped or altered without explicit operator approval; benchmarks bind free loopback ports and verify zero lingering GPU compute processes afterward.

## Scope

- **Rust + native SM121 CUDA**, specialized for NVIDIA DGX Spark GB10 (20 ARMv9
  Cortex-X925/A725 cores + Blackwell SM 12.1 / `sm_121a`). Portability is not a goal.
- **Unified LPDDR5X memory discipline**: size GGUF weights, full-context FP16 KV
  slots, GDN/conv state, scratch buffers, and hybrid prefix snapshots explicitly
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

The workspace also contains `d1-decision` (`LiquidAI/d1-3B`, `32,768`-token
decision exception), `qwen3-embed` (`Qwen3-Embedding-8B`), and the upstream
`ds-*` / `ds` crates (`DeepSeek-V4.1-Flash-1017`, whose `475.24 GiB` checkpoint
exceeds GB10 unified memory capacity; shared protocol crates `ds-config`,
`ds-frontend`, `ds-server`, `ds-cli`, `ds-bench` are actively reused across
providers).

Production serving and qualification floors are documented in [AGENTS.md](AGENTS.md);
targets are not a claim that every path has been validated. See
[results/](results/) for recorded experiments, including their mode and
limitations.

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

**Do not stop `qwen-blend.service`, `vllm-current.service`, or other live
inference services without explicit operator approval.** Check live compute
processes and `/proc/meminfo` before real model loads or GPU tests.

## Memory and KV budget (`Qwen3.8-3.6-27B-blend` on GB10)

The `19.54 GB` Q5_K_M/Q6_K GGUF (64 trunk layers: 48 Gated DeltaNet + 16 full
GQA + `blk.64` MTP) and four full `262,144`-token FP16 KV + recurrent slots fit
comfortably in GB10 unified LPDDR5X memory with zero eviction of native formats:

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ NVIDIA DGX Spark GB10 Unified LPDDR5X (~121.7 GiB OS-visible; 127.6M kB)   │
│  ├─ GGUF model weights (Q5_K/Q6_K/F32 + blk.64 MTP) ............. ~18.2 GiB│
│  ├─ Active KV + GDN/Conv pool (4 slots × 262,144 tokens FP16) .... ~64.6 GiB│
│  │    └─ 16.0 GiB KV (65,536 B/tok) + ~150 MiB conv/SSM state per slot     │
│  ├─ Hybrid Prefix Snapshot Cache (up to 8 snaps, exact GDN+KV) ... ≤4.0 GiB│
│  ├─ ScratchWorkspace (Q8_1, 192 MiB cuBLASLt BF16, MTP verify) ... ~2.0 GiB│
│  ├─ Runtime headroom floor (`RUNTIME_HEADROOM_BYTES`) ............  8.0 GiB│
│  └─ Linux page cache (warm mmap shards) + free headroom .......... ~24.9 GiB│
└────────────────────────────────────────────────────────────────────────────┘
```

| Tier / Pool | Capacity | Measured / Budget | Code |
| --- | --- | --- | --- |
| **GB10 Unified LPDDR5X** | 128 GiB nominal (~121.7 GiB Linux) | Preflight checked via `/proc/meminfo` | `crates/qwen35-spark/src/engine.rs` |
| **Model Weights (`Q5_K_M` + MTP)** | `19,535,701,984` bytes (`~18.2 GiB`) | Native Q5_K/Q6_K/F32 kept in device buffers | `crates/qwen35-spark/src/gguf.rs` |
| **Active Slot Pool (`4 × 262,144`)** | **1,048,576 tokens total** across 4 slots | `16.0 GiB` FP16 KV + `~150 MiB` GDN/conv per slot (`~64.6 GiB`) | `SlotState`, `slot_state_bytes` |
| **Hybrid Prefix Snapshots** | **8 snapshots / 4 GiB** cap | Exact GDN conv/SSM + used FP16 KV prefix (`92.5–100%` hit) | `PrefixSnapshot`, `save_snapshot_from_slot` |
| **Compute Scratch & Graphs** | `2.0 GiB` budget + CUDA Graphs | `B=1` trunk + `blk.64` draft + 4-tok MTP verify graphs | `ScratchWorkspace`, `Q35Graph` |

See [docs/knowledge/sm121-gb10-spark.md](docs/knowledge/sm121-gb10-spark.md) and
[specs/README.md](specs/README.md) (`Qwen35MtpScheduler.tla`) for SM121 layout
and formal state-machine guarantees.

## Models: symlinks only

Every checkpoint must be exposed through **`./models/{name}`**, relative to the
repository root. Run provider commands from the repository root. Each entry is a
symlink to an existing checkpoint directory containing its weights, tokenizer,
and checkpoint metadata. Do not copy weights into the repository.

| Provider / Model | Fixed symlink | Expected weights / contents |
| --- | --- | --- |
| NVIDIA Qwen3.8 27B NVFP4 (experimental) | `models/qwen38-nvfp4` | Indexed safetensors, model config, tokenizer, and chat template |
| NVIDIA Sync DFlash2 draft | `models/qwen38-dflash2` | `z-lab/Qwen3.8-27B-DFlash2` BF16 safetensors and config |
| Qwen3.8-3.6-27B-blend (historical) | `models/qwen38-blend` | `Qwen3.8-3.6-27B-blend-Q5_K_M.gguf` |
| DeepSeek-V4.1-Flash-1017 | `models/deepseek-4.1-flash-1017` | 475.24 GiB checkpoint; exceeds GB10's 121.7 GiB unified memory (retained for schema/mock tests) |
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

Set `QWEN38_EXPERIMENT_GROUPED_PREFILL=1` with DFlash2 to try grouping
two or three eligible cached prompt suffixes in the same projection pass.
The worker keeps separate attention, DeltaNet state, and draft context for
each request. See the [grouped prefill benchmark](results/latest.md#2026-12-04-grouped-qwen-cached-prompt-prefill).

For a checkout with the historical `Qwen3.8-3.6-27B-blend-Q5_K_M.gguf` checkpoint:

```bash
./target/release/ds serve --engine qwen35           # default port 8002 (-p to override)
./target/release/ds query --engine qwen35 --max-tokens 128 --temperature 0 "What is 17 * 23? Answer with only the integer."
./target/release/ds chat
./target/release/ds exec -- python my_agent.py      # injects PORT + OPENAI_* envs
./target/release/ds pi -- -p "Review this repository"
```

### `Justfile` tasks

Run `just --list` for all recipes. Benchmark and eval tasks target a running `ds serve`
endpoint (`http://127.0.0.1:8002` by default; pass a custom URL as the first argument) and
keep every individual cycle capped at `<= 300s` via `./scripts/run_test_cycle.sh`:

| Command | Purpose |
| --- | --- |
| `just build` | Build the full workspace in release mode (`--locked`) |
| `just install` | Build and install the release `ds` binary into `~/.cargo/bin` |
| `just verify-specs` | Exhaustively model-check all 24 TLA+ specs (17 modules + 7 liveness) and 29 broken mutations (`< 1s`) |
| `just test-conform` | Run all 17 live Rust `everystate conform` trace-conformance tests |
| `just test` | Run `verify-specs`, strict `clippy`, and all workspace CPU, CUDA, and conform tests |
| `just test-cuda` | Run native `ds-cuda` GPU kernel tests |
| `just audit-sm121` | Run static `sm_121a` compiler resource & SASS audit (`HMMA`/`mma.sync`/`LDSM`/spills) |
| `just bench [url]` | Measure `C = 1` and `C = 4` TPS, TTFT, ITL, and cache reuse on a 3-turn shared-prefix coding task |
| `just bench-pi [url]` | Run the Pi SDK + `just-bash` in-memory coding-agent benchmark (`<=300s`) |
| `just bench-d1 [url]` | Benchmark live `ds-d1` decision endpoint at `C=1` & `C=4` (`<=300s`) |
| `just bench-mmlu [url]` | Run stratified MMLU-Pro (`100` cases across 2× `<=300s` slices at `C = 4`, `temp = 1.0`) |
| `just bench-mmlu-full [url]` | Run full `200/200` stratified MMLU-Pro across 4× `<=300s` slices at `C = 4` |
| `just bench-terminal [url]` | Run 12 Terminal-Bench trials (`3 × C=4` bounded batches `<=300s`) |

`query`, `chat`, `exec`, and `pi` reuse a healthy `ds serve --engine qwen35`
endpoint on `localhost:8002` by default. Pass `--engine qwen35` when using
`--local` (alias `--self`) to force a private in-process DGX Spark GB10 engine,
or use `--url` to require a specific endpoint (an unavailable explicit `--url`
fails before any local allocation). `--url` and `--local` are mutually
exclusive.

### HTTP interface

- `POST /v1/responses` — streaming SSE (`response.reasoning_summary_text.delta`, text deltas, function calls, usage) or non-streaming JSON (primary coding-agent API).
- `POST /v1/chat/completions` — streaming SSE (`stream_options.include_usage`) and non-streaming JSON.
- `GET /v1/models` — active model identifier and context window (`262,144` for `qwen35-spark`).
- `GET /metrics` — Prometheus / OpenMetrics exposition (`qwen35_boot_ms`, `qwen35_decode_tps`, `qwen35_mtp_*`, `qwen35_prefix_cache_hits_total`, plus `vllm:*` / `ds_*` routes on shared `ds-server`).
- `GET /health` — health check (`status`, `engine_mode`, `model`, `context_length`).

### Output length: the KV window is the only limit

`qwen35-spark` computes remaining capacity from the full `262,144`-token native
context (`clamp_max_tokens_to_window(requested, prompt_tokens, 262_144)`): an
omitted `max_output_tokens` uses the full remaining window `262_144 - prompt_tokens`,
larger explicit budgets clamp to that limit, and prompts meeting or exceeding
`262,144` tokens fail explicitly with `400 Bad Request` (`context_length_exceeded`).
The inherited `ds-engine` DeepSeek path uses `available_output_tokens`
(`1,048,576 - prompt_tokens`), and `mock` has no KV buffers and is bounded only
by its scripted output.

### Zero-to-Pi bootstrap

`ds-server` also serves `/`, `/pi.sh`, and `/pi-status` so remote Linux/macOS
clients can bootstrap an isolated Bun 1.4.5 + Pi 1.6.1 `pi-local` runtime
pointed directly at the server's `/v1` API (`PI_CODING_AGENT_DIR=~/.pi-local`).

## Formal verification (100% protocol TLA+ coverage)

Every concurrent GPU/CPU protocol, scheduler, Qwen3.5 MTP rollback/batching
state machine, KV pool, prompt/cache rule, HTTP route, streaming SSE wire
protocol, parser, structured-output FSM, and CLI renderer in this repository is
formally modeled in executable TLA+ under [specs/](specs/) and exhaustively
model-checked with [`everystate`](https://github.com/mattzcarey/everystate) in
**under 1 second** (`17` TLA+ modules, `24` safety + liveness specs, `29`
bug-catching broken mutations, and `17` live Rust `everystate conform` trace
tests):

```bash
# Exhaustively verify all 24 TLA+ specs + 29 broken-mutation checks (< 1s):
./scripts/verify_specs.sh

# Run all TLA+ specs + workspace CPU, CUDA, & `everystate conform` tests:
just test

# Run all 17 Rust trace-conformance tests against the TLA+ specs:
just test-conform
```

| Spec | Subsystem verified |
| --- | --- |
| `specs/Qwen35MtpScheduler.tla` | Qwen3.5 hybrid multi-slot scheduler, `B=1` `blk.64` MTP rollback sync, `B=2..4` batched decode desync, prefix snapshot coherence |
| `specs/Gb300Engine.tla` | Engine KV/staging buffer ring, async prefill/decode flush (+ liveness; inherited upstream spec retained in `verify_specs.sh`; DGX Spark is single-GPU unified-memory GB10) |
| `specs/ExpertHotSwap.tla` | Dynamic expert table pointer-patch-before-DMA ordering (+ liveness; inherited upstream spec retained in `verify_specs.sh`; DGX Spark is single-GPU unified-memory GB10) |
| `specs/SchedulerLane.tla` | Continuous-batching prefill/decode lane fairness, KV decode reservations, DSpark sync soundness |
| `specs/IdleWarmup.tla` | Post-boot deferred CUDA Graph warmup queue, immediate incoming-request preemption, slot-0 reset (+ liveness) |
| `specs/KvCachePool.tla` | `PagedKvAllocator`, O(1) `IntrusiveFreeList`, refcounted prefix sharing, LRU eviction & hash unindexing |
| `specs/PrefixCacheThinking.tla` | Prompt formatting `drop_thinking`, pre-`<think>` snapshots, post-decode snapshots, even-aligned partial restore |
| `specs/HttpApiSurface.tla` | HTTP routes, request validation (`400`/`413`/`503`), metrics accounting, graceful `SIGHUP` reload drain (+ liveness) |
| `specs/ResponsesSse.tla` | `POST /v1/responses` streaming SSE lifecycle, single open item, exact `sequence_number` |
| `specs/ChatCompletionsSse.tla` | `POST /v1/chat/completions` SSE chunks, `StopSequenceMatcher`, `include_usage`, contiguous tool-call indices |
| `specs/DsmlParser.tla` | Streaming `<think>...</think>` + DSML `calls`/`invoke`/`parameter` extraction + EOF preservation |
| `specs/StructuredOutput.tla` | `llguidance` constraint FSM ensuring grammar logit masks apply only after `</think>` |
| `specs/VisionCache.tla` | `VisionScratchArena` exclusivity and bounded LRU image cache refcounting |
| `specs/StreamPrinter.tla` | CLI incremental `<think>` rail & answer rendering state machine |
| `specs/DecisionEndpoint.tla` | `d1-decision` `/v1/decisions` admission & bounded concurrency (+ liveness) |
| `specs/D1Sidecar.tla` | Lazy `ds-d1` sidecar spawn, strict GPU isolation, idle VRAM unload (+ liveness; inherited upstream spec retained in `verify_specs.sh`; DGX Spark is single-GPU unified-memory GB10) |
| `specs/RtxSidecarMux.tla` | Mutually-exclusive `ds-d1` ↔ `ds-embed` sidecar swap mux (+ liveness; inherited upstream spec retained in `verify_specs.sh`; DGX Spark is single-GPU unified-memory GB10) |

*Scope note: TLA+ covers finite-state protocol and concurrency invariants;
numerical kernel parity and full-scale model quality are gated separately by
live GB10 CUDA parity tests, greedy parity checks, and `evals/`.*

## Study guide

If you are reading this repository to study DGX Spark GB10 / SM121 Rust + CUDA
LLM inference engineering, start in this order:

1. **GB10 hardware & memory layout:** [docs/knowledge/sm121-gb10-spark.md](docs/knowledge/sm121-gb10-spark.md) and [crates/qwen35-spark/src/gguf.rs](crates/qwen35-spark/src/gguf.rs) — why 48 GDN layers + 16 full-attention layers + `blk.64` MTP fit natively in GB10 unified LPDDR5X at `4 × 262,144` FP16 context.
2. **SM121a Blackwell kernels:** [crates/qwen35-spark/csrc/qwen35_kernels.cu](crates/qwen35-spark/csrc/qwen35_kernels.cu) (`Q5_K`/`Q6_K` `Q8_1` GEMV, fused Gate+Up+SwiGLU, `M_TILE=8` multi-row GEMV, `cuBLASLt` BF16 L2-tiled GEMM, `mma.sync` `HMMA` prefill GQA, packed GDN recurrence, 2-pass SMEM-filtered top-k) and `scripts/sm121_static_audit.ts`.
3. **Engine, prefix cache & MTP speculative decoding:** [crates/qwen35-spark/src/engine.rs](crates/qwen35-spark/src/engine.rs) and [crates/qwen35-spark/src/cuda.rs](crates/qwen35-spark/src/cuda.rs) — CUDA Graph capture (`B=1` trunk, draft, 4-tok verify), batched `B=2..=4` 16-token MTP verification + exact GDN rollback, lazy-on-eviction `PrefixSnapshot`, and prefill checkpoints.
4. **Prompt encoding & API server:** [crates/qwen35-spark/src/tokenizer.rs](crates/qwen35-spark/src/tokenizer.rs) (`preserve_order` tool-call serialization, zero-Jinja ChatML formatter, streaming `<think>`/`<tool_call>` parser) and [crates/qwen35-spark/src/server.rs](crates/qwen35-spark/src/server.rs).
5. **Formal models & autoresearch receipts:** [specs/README.md](specs/README.md), [results/latest.md](results/latest.md), and [docs/knowledge/README.md](docs/knowledge/README.md).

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
| `crates/qwen35-spark` | Primary DGX Spark GB10 SM121 `Qwen3.8-3.6-27B-blend` GGUF engine, kernels, server, and CLI integration |
| `crates/d1-decision` | Native `LiquidAI/d1-3B` `/v1/decisions` sidecar engine (`32,768`-token decision exception) |
| `crates/qwen3-embed` | Native `Qwen3-Embedding-8B` `/v1/embeddings` engine |
| `crates/ds-arena` | Allocation arenas and reusable buffers |
| `crates/ds-config` | Fixed DGX Spark GB10 hardware constants and model configurations |
| `crates/ds-weights` | Safetensors loading and tiered weight residency |
| `crates/ds-engram` | DeepSeek-specific CPU Engram lookup |
| `crates/ds-cuda` | Shared CUDA device guards, arenas, and pinned memory |
| `crates/ds-engine` | Inherited DeepSeek engine, scheduler, KV cache, structured output, and vision cache |
| `crates/ds-frontend` | Tokenization, prompt formatting, and streaming output parsing |
| `crates/ds-server` | Shared OpenAI `/v1/responses` & `/v1/chat/completions` SSE FSM and server infrastructure |
| `crates/ds-cli` | `ds` serve, query, chat, exec, and Pi commands |
| `crates/ds-bench` | Benchmark and verification runner |
| `models/{name}` | Required symlinks to local model checkpoints |
| `specs/` | Executable TLA+ formal models (`17` modules, `24` specs, `29` broken mutations) verified by `everystate` |
| `scripts/` | Bounded `<=300s` test, formal verification, SASS audit, and benchmark entry points |
| `docs/knowledge/` | Hardware notes, kernel audits, memory budgets, and experiment history |
| `results/` | Experiment receipts and summaries |

See [AGENTS.md](AGENTS.md) before changing providers, kernels, or benchmarks.
