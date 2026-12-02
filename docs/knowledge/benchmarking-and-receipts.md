# DGX Spark benchmarks and receipts

## Matched inference results

The Spark comparison runs the same Qwen3.8-3.6-27B-blend Q5_K_M checkpoint
with the native SM121 engine and llama.cpp. It uses three fixed-history coding
turns, greedy sampling, about 9,100 input tokens on turn one, and a 96-token
output allowance per turn. Record client concurrency, server slot count, and
MTP settings alongside throughput. A one-slot reference can receive four
clients while serving them through one slot. [Measured results](../../results/latest.md).

Run the client through the bounded runner against an isolated server on a free
loopback port. Use the same client settings for both engines.

```sh
./scripts/run_test_cycle.sh --command python3 scripts/bench_qwen_match.py \
  --url http://127.0.0.1:8002 --label native --concurrency 4 \
  --output results/native-c4.json
```

The comparison records aggregate end-to-end throughput, per-stream throughput,
prefill and decode rates, first-token latency, and SSE chunk gaps. A chunk can
contain multiple tokens, particularly under MTP. Context capacity, tested retrieval
length, and broad output quality each have their own validation status.
[Structured Spark receipt](../../results/spark-20261202.json).

## Bounded cycle receipts

`scripts/run_test_cycle.sh` caps each cycle at 300 seconds, fixes CUDA visibility
to the GB10 UUID, clears the inherited CUDA device modality, and writes
`results/cycle-<YYYYMMDD-HHMMSS>.json` and `results/latest.md`. Match a receipt's
revision, checkpoint, mode, and workload to the run being reported. The published
comparison remains available in the dated structured receipt after later cycles
refresh the generated Markdown summary.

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

The upstream GB300 DeepSeek campaign used SM103 kernels, HBM3e and Grace C2C.
Its prefill and decode results belong to that checkpoint, hardware, and
workload. The upstream throughput and memory-budget notes remain useful for
investigating those implementations. [History](autoresearch-history.md) ·
[Upstream memory plan](memory-and-expert-residency.md) · [Spark hardware](sm121-gb10-spark.md).
