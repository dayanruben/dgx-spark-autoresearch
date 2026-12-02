# DGX Spark validation and comparison

Measured on NVIDIA DGX Spark GB10 (`GPU-f4c3257e-b15b-b324-7428-e1c4ef99c225`,
SM 12.1 / `sm_121a`, 128 GiB nominal / ~121.7 GiB OS-visible LPDDR5X) at
Milestone 2E revision `e001edb` with Rust 1.100.0, CUDA 13.0.88, and the
installed `Qwen3.8-3.6-27B-blend-Q5_K_M.gguf` checkpoint (`262,144` native
context per slot). Reference baseline: `llama.cpp` (`llama-server`) revision
`f3586e6` with `--spec-type draft-mtp --spec-draft-n-max 3`. All test and
benchmark cycles ran within `<= 300s` via `./scripts/run_test_cycle.sh`.

## Verification Gate (`e001edb`)

- **Formal TLA+ verification (`./scripts/verify_specs.sh`, `everystate 0.4.6`):**
  All **24** specs (17 modules + 7 liveness, including `Qwen35MtpScheduler.tla`
  at `distinct=13311 depth=17`) and **29** broken-mutation checks passed.
- **SM121a static SASS / spill audit (`bun scripts/sm121_static_audit.ts`):**
  `250` kernels across `8` TUs; `qwen35_kernels`: **40/40 kernels with 0 spills**,
  `HMMA=884`, `MMA=884`, `LDSM=208`, `tcgen05=0`, `lineinfo SASS diffs=0`.
- **Workspace clippy & tests (`cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo test --release`):** `0` clippy warnings; `21/21` `qwen35-spark` release
  tests passed (including SM121 multi-M GEMV `m=[5,8,12,16,30,64]`, L2-tiled
  GEMM parity, 2-pass SMEM top-k, multi-row `d_start_pos` GQA, `preserve_order`
  tool-call round-trip, and `everystate_conform_qwen35_mtp_scheduler_trace`), plus
  full workspace CPU/conform suites (`ds-cli` `17/17`, `ds-engine` `48/48`,
  `ds-server` `13/13`, `ds-frontend` `7/7`, `ds-bench` `12/12`, `ds-config` `4/4`,
  `ds-engram` `4/4`, `ds-arena` `3/3`, `d1-decision` `4/4`, `qwen3-embed` `1/1`).
- **Real-weight greedy parity (`ds query --engine qwen35 --max-tokens 128 --temperature 0`):**
  Returned `391` (`decode=81`, `30.09 tok/s`).

## Matched Three-Turn Coding Workload (`scripts/bench_qwen_match.py`)

Matched ~9,122-token Turn 1 prompt across 3 turns, greedy sampling, `max_tokens=96`.
`ds serve` reserved `4 × 262,144` full native context slots (`~64.6 GiB` KV+GDN);
`llama-server` ran `--parallel 4 -c 262144` (`65,536` tokens/slot) with MTP
drafts `<= 3`.

| Engine | Client concurrency / slots | Warm boot ready | Aggregate E2E tok/s | Per-stream E2E tok/s |
| --- | ---: | ---: | ---: | ---: |
| Rust SM121 (`ds serve`, `e001edb`) | 1 / 4 (`262k`/slot) | **4.45–4.88 s** (`5.13 s` wall) | 9.37 (M2E2: 9.50) | 9.37 (M2E2: 9.50) |
| `llama-server` MTP (`f3586e6`) | 1 / 4 (`65k`/slot) | 4.41 s | **10.67** | **10.67** |
| Rust SM121 (`ds serve`, `e001edb`) | 4 / 4 (`262k`/slot) | **4.45–4.88 s** (`5.13 s` wall) | **19.25** | **4.76–4.99** |
| `llama-server` MTP (`f3586e6`) | 4 / 4 (`65k`/slot) | 4.41 s | 13.75 | 3.39–3.54 |

`ds serve` delivered **`1.40×` (+40.0%) higher `C=4` aggregate coding-agent
throughput** than `llama-server` MTP (`qwen35_decode_tps=21.35`, `711/1006` MTP
accepted tokens, `sse_chunk_gap_ms_p95=385–392 ms`).

## Pi Coding-Agent Benchmark (`benchmarks/pi-coding-bench`)

Probabilistic coding-agent workload (`thinking=low`, `temperature=0.6`,
`top_p=0.95`, `260 s` timeout cap, cold Turn 1 prompt `~15.2k` growing to `~27–28.5k`):

| Metric | `ds serve` (`e001edb`) | `llama-server` MTP (`f3586e6`) |
| --- | ---: | ---: |
| Warm server boot | 4.88 s (`5.13 s` wall) | 4.48 s |
| Cold Prefill TPS (Turn 1) | 816.4 tok/s (`18.64 s`) | 845.1 tok/s (`18.15 s`) |
| Warm Cache Hit % (Turns 2..N) | 92.5% (`96–100%` Turns 4–6) | 93.5% |
| Warm TTFT p50 | 974.4 ms (`691–739 ms` on 30-tok turns) | 366.5 ms |
| Decode TPS (accurate / max turn / peak) | 23.82 / 27.51 / 25.68 tok/s | 29.37 / 31.68 / 31.70 tok/s |
| Thinking / Output-Only TPS | 16.26 / 24.55 tok/s | n/a (unsplit on `/v1/responses`) |
| ITL (mean / p50 / p95) | 42.0 / 41.4 / 43.8 ms | 34.0 / 32.8 / 40.7 ms |
| Speculative MTP acceptance | 3.80 tok/step (`93.2%`) | enabled (`--spec-draft-n-max 3`) |
| Verdict at `260 s` cap | `FAIL [timed out]` (Turn 7, `7/8` vis, `0/1` hid) | `FAIL [timed out]` (Turn 6, `8/8` vis, `0/1` hid) |

## MMLU-Pro `C=4` (`ds_mmlu_pro_200`, slice `0:12`)

Matched `temperature=1.0`, `reasoning_effort=low`, `max_tokens=2048`, `timeout=180`:

- `ds serve` (`e001edb`): **8/12 (`66.7% ± 14.2%`)**, `0` errors / retries / truncations,
  `3m 52s` LightEval wall (`249.76 s` cycle wall), `8,451` output tokens
  (`36.4 tok/s` agg, `9.1 tok/s/stream`), server `qwen35_decode_tps=33.35 tok/s`
  (`8.34 tok/s/stream`), `71.7%` MTP acceptance (`5,786/8,074`), `qwen35_boot_ms=4452.15`.
- `llama-server` MTP (`f3586e6`): **9/12 (`75.0% ± 13.1%`)**, `0` errors / retries /
  truncations, `1m 49s` LightEval wall (`120.43 s` cycle wall), `5,927` output
  tokens (`54.4 tok/s` agg, `13.6 tok/s/stream`), accuracy difference within `1σ`.

## Limitations & Host State

- `Qwen3.8-3.6-27B-blend` remains **experimental** under the `500,000`-token
  generative-provider qualification floor; full `262,144`-token generation and
  the full `200`-sample MMLU-Pro slice (`12/200` measured) remain unvalidated.
- `qwen-blend.service` and `vllm-current.service` were left untouched (`inactive`)
  throughout, and `nvidia-smi` confirmed `0` lingering GPU compute processes
  with `MemAvailable: 123,392,404 kB` after the final cycle.
