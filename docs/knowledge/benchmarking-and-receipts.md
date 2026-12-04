# DGX Spark benchmarks and receipts

## Matched NVIDIA Qwen inference results

The December 4 runs used NVIDIA Qwen3.8 27B NVFP4 snapshot `dbb8f445`
and DFlash2 snapshot `50307d4c`. The native server reserved six
262,144-position slots with E4M3 KV. The pinned vLLM baseline used the same
checkpoints and eight sequence slots. The available llama.cpp comparisons
used GGUF repacks of the NVIDIA checkpoint and draft at 1 and 4 clients on
the short workload. The provider replays matched request records. Trial and
control completions matched within the native engine, while the pinned
providers returned different completions. [Benchmark receipts](../../results/latest.md#2026-12-04-interleaved-verification-over-shared-qwen-kv-pages).

| Initial tokens | Clients | Aggregate tok/s, native / vLLM | Cold decode tok/s per stream, native / vLLM | Cold TTFT, native / vLLM |
| ---: | ---: | ---: | ---: | ---: |
| 9,122 | 1 | 24.06 / 14.30 | 45.62 / 44.20 | 3.48 / 6.78 s |
| 9,122 | 4 | 72.14 / 27.67 | 34.96 / 34.88 | 3.74 / 13.25 s |
| 9,122 | 8 | 98.36 / 29.78 | 24.72 / 14.78 | 4.07 / 23.62 s |
| 18,207 | 1 | 16.92 / 10.81 | 45.72 / 43.05 | 7.68 / 11.99 s |
| 18,207 | 4 | 50.06 / 19.92 | 28.92 / 24.65 | 8.21 / 26.43 s |
| 18,207 | 8 | 69.75 / 29.72 | 22.24 / 14.40 | 8.86 / 32.05 s |

Each native value is the mean of two simultaneous-start sweeps. The seven
compared metrics were aggregate throughput, cold and warm per-stream decode
throughput, cold and warm time to first token, and cold and warm p95 SSE
event gaps. The native means led pinned vLLM on 42 of 42 comparisons and
llama.cpp on 14 of 14 available comparisons. The exact-source repeat of
`0ce93eb` led vLLM on 41 of 42. Short four-client cold decode varied from
35.17 in the first sweep to 34.75 tok/s per stream in the repeat against
vLLM's 34.88. The later explicit graph-upload experiment also showed variation
in the implicit-upload control. [Exact-source repeat](../../results/latest.md#2026-12-04-shared-kv-verifier-repeat-on-the-signed-source) ·
[Graph-upload trial](../../results/latest.md#2026-12-04-graph-upload-combined-with-shared-kv-verification).

The harness replays three fixed-history coding turns through
`/v1/chat/completions` with streaming enabled, temperature zero, seed 42,
and up to 96 output tokens per turn. The short prompt uses
`build_shared_repo_context(salt)` from the harness. The long replay builds the
context by joining the same function's outputs for
`f"{salt}-section-0"` and `f"{salt}-section-1"` with two newlines. Each native
sweep starts a fresh process for each prompt length and runs client counts
1, 4, and 8 in that order.

TTFT measures time to the first streamed output. Decode throughput divides
completion tokens minus one by the time between the first and last output
events. SSE event gaps can span several tokens. The replay measures serving performance for these prompts and tracks
slot capacity and broader generation quality separately.

### Native configuration

Use the fixed checkpoint symlinks from the repository root and confirm GB10
compute and memory headroom. Start the experimental server on a free loopback
port.

```sh
QWEN38_EXPERIMENT_GROUPED_PREFILL=1 \
QWEN38_EXPERIMENT_TILED_CONTEXT_IN=1 \
QWEN38_EXPERIMENT_FUSED_GATE=1 \
QWEN38_EXPERIMENT_GREEDY_HEAD=1 \
QWEN38_EXPERIMENT_PRECAPTURE=1 \
QWEN38_TRIAL_SHARED_VERIFIER=1 \
./target/release/qwen35-spark serve --nvfp4 --dflash2 --dflash2-tree \
  --host 127.0.0.1 --port 8002 --max-slots 6
```

Run the short client replay in a separate terminal. Change the client count to
1 or 8 for the other cases. The controlled-arrival experiment adds
`--cold-first-stream 0 --cold-lead-ms 80` and rotates the first stream through
0–3 in separate four-client runs.

```sh
./scripts/run_test_cycle.sh --command python3 scripts/bench_qwen_match.py \
  --url http://127.0.0.1:8002 --model nvidia/Qwen3.8-27B-NVFP4 \
  --label native --concurrency 4 --max-tokens 96 \
  --output results/native-c4.json
```

The `qwen38_dflash2_interleaved_rounds_total` counter in `/metrics` confirms
the shared-KV path ran. The repeat recorded hits at four clients for both
prompt lengths and zero at one and eight clients.

## Bounded cycle receipts

`scripts/run_test_cycle.sh` caps each cycle at 300 seconds, fixes CUDA visibility
to the GB10 UUID, clears the inherited CUDA device modality, and writes
`results/cycle-<YYYYMMDD-HHMMSS>.json` and `results/latest.md`. Match a receipt's
revision, checkpoint, mode, and workload to the run being reported. Cycle receipts and raw replay data are local artifacts. The published summaries
record the relevant run identifiers and measurements. The historical December 2
comparison also has a [structured receipt](../../results/spark-20261202.json).

Schema v3 records GB10 unified memory as `memory_available_gib`,
`memory_used_gib`, and `memory_total_gib` under `hardware`, with
`memory_kind` set to `unified`. The availability and total are also emitted at
the top level. Passive memory snapshots use NVML when numeric fields are present
and fall back to Linux `/proc/meminfo`. CUDA allocation probes identify
`cudaMemGetInfo` as their source. The command wrapper records its exit and timing
and observes the `qwen-blend.service` user unit. Model-level tests invoked through
that wrapper publish their own measurements.

| Cycle | Interpretation |
| --- | --- |
| `--command` | Bounded command outcome. Use the command's own receipt for inference measurements. |
| `mock` | Deterministic API plumbing without real model execution. |
| `probe` | Kernel or Layer-0 measurements. Record model throughput separately. |
| `gb300` | Legacy DeepSeek full-mode selector. The full checkpoint exceeds Spark's capacity. |

The results reader recognizes older receipt fields and identifies Spark memory
from its recorded GB10 UUID. The copy of the Spark cycle data embedded in the
dated comparison retains its original measurements and revisions under schema
v3 labels. `source_schema_version` identifies the original wrapper format.

## Historical research

The earlier Q5_K_M blend comparison used the native GGUF engine and llama.cpp
with MTP. [Historical blend comparison](../../README.md#historical-blend-comparison).

The upstream GB300 DeepSeek campaign used SM103 kernels, HBM3e and Grace C2C.
Its prefill and decode results belong to that checkpoint, hardware, and
workload. The upstream throughput and memory-budget notes remain useful for
investigating those implementations. [History](autoresearch-history.md) ·
[Upstream memory plan](memory-and-expert-residency.md) · [Spark hardware](sm121-gb10-spark.md).
