# DGX Spark validation and comparison

Measured on NVIDIA DGX Spark GB10 (`spark-slx`) at inference source revision
`80f3577` with Rust
1.100.0, CUDA 13.0.88, and the installed Qwen3.8-3.6-27B-blend Q5_K_M GGUF.
Reference binary from llama.cpp revision `f3586e66bc916d672773d4a6505513ba91a3595c`.
Each test and benchmark ran in a separate cycle capped at 300 seconds.

## Matched three-turn coding workload

Both servers received the same fixed history, approximately 9,100 prompt tokens
on the first turn, greedy sampling, and a 96-token output allowance per turn.
Each process started with an empty prompt cache. Output lengths varied with
model completion. Server decode rates below are medians across turns and
streams. SSE chunk gaps can contain multiple tokens, especially with MTP.
Health-ready time includes process startup and model/cache allocation for
the configured limits shown.

| Engine | Client concurrency / slots | Health ready | End-to-end tok/s | Per-stream end-to-end tok/s | Server decode tok/s per stream | First-turn TTFT | SSE chunk gap p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust SM121 | 1 / 4 | 5.00 s | 4.69 | 4.69 | 9.33 | 21.78 s | 107.7 ms |
| llama.cpp, no MTP | 1 / 1 | 4.85 s | 6.96 | 6.96 | 10.74 | 10.23 s | 93.0 ms |
| llama.cpp, MTP drafts ≤3 | 1 / 1 | 4.26 s | 10.33 | 10.33 | 23.49 | 11.11 s | <0.1 ms |
| Rust SM121 | 4 / 4 | 5.20 s | 13.26 | 3.32–3.34 | 5.66 | 21.63–23.56 s | 158.2 ms |
| llama.cpp, no MTP | 4 / 1 | 3.58 s | 9.16 | 2.28–2.58 | 10.78 | 10.27–37.40 s | 92.3 ms |
| llama.cpp, no MTP | 4 / 4 | 3.50 s | 11.75 | 2.92–2.99 | 7.32 | 18.31–43.21 s | 113.6 ms |

The native engine delivered 13% higher aggregate throughput than the four-slot
reference in this run. The reference led at one client. Cold prefill at one
client measured 419 tok/s for Rust and 895 tok/s for llama.cpp without MTP.
The native C=4 server served three first-turn requests from a 9,083-token cached
prefix following the first admission. The native server reserved 262,144 tokens
per slot. The reference used a total 131,072-token context across its slots.

The [raw evidence](spark-20261202.json) includes each turn's input, output and
cached token counts, prefill, decode, TTFT and SSE latency, and unified memory
availability. The matched script is [bench_qwen_match.py](../scripts/bench_qwen_match.py).

## Validation

The release workspace build, 114 workspace tests, eight live GB10 CUDA tests,
and strict Qwen Clippy passed. The existing TLA+ suite passed 22 configurations
and detected all 26 expected broken mutations. The static audit found zero
register spills in 34 Qwen entry kernels. Earlier and final `ds` builds were
byte-identical across the standalone CLI's last lint-only change at `3d05e3b`.

The real-weight API tests verified the fixed greedy arithmetic and Python
fixtures, response item IDs and sequencing, reasoning-summary SSE, a tool-call
round trip, and explicit context rejection. Local and remote query paths
returned `391`. A 17,478-token prompt correctly retrieved its embedded test value
in 51.55 seconds. The live server allocated four 262,144-token slots with
16 GiB FP16 KV per slot and a 4 GiB prefix-snapshot budget.
See [the hardware notes](../docs/knowledge/sm121-gb10-spark.md) for the full budget.

Full-context generation and broad model-quality parity remain unvalidated.
Qwen remains experimental under the 500,000-token qualification floor.
The shared Responses SSE state machine has formal coverage. The Qwen scheduler
and prefix snapshots still lack dedicated conformance coverage. Both existing
inference services were inactive before and after the measured work.

The generic `--command` wrapper records exits and wall-clock caps. The raw
evidence links its receipts to the model-level and static-audit measurements.
The embedded cycle receipts use Spark unified-memory fields and the observed
`qwen-blend.service` status. The original wrapper schema version is recorded.
