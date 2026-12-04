# DGX Spark GB10 and SM121

The Spark host uses a single integrated NVIDIA GB10 with SM 12.1, 48 SMs,
24 MiB L2, 99 KiB opt-in shared memory per block, and 128 GiB nominal unified
LPDDR5X. Linux on this host exposes about 121.7 GiB. The CUDA 13.0.88 toolchain
compiles native `sm_121a` code. The host compiler's `-mcpu=native` selects the
local ARMv9 core features.

The upstream Station used `tcgen05` and FP32 `redux.sync` instructions.
SM121 uses the existing `mma.sync` Tensor Core paths and shuffle reductions
where those instructions are unavailable. Run the static audit to inspect
`HMMA`, `LDSM`, resource usage, and register spills in emitted SASS.

```sh
./scripts/run_test_cycle.sh --command bun scripts/sm121_static_audit.ts
```

## NVIDIA Sync NVFP4 and DFlash2

The retained NVIDIA Sync Qwen3.8 27B NVFP4 checkpoint uses a paged E4M3 KV
cache in native serving. The December 4 DFlash2 runs reserved six
262,144-position slots. The shared-KV verifier reads matching physical prefix
pages for eligible four-request groups and keeps each slot's private KV copy.
The worker restores the private page mappings before either slot can overwrite
a shared page. A live GB10 conformance test verified the CUDA page-table
entries after source and destination slot reuse. [Formal specification](../../specs/Qwen38SharedKv.tla).

In a separate same-binary CUDA profile, the median four-request verifier
round fell from 130.36 to 127.24 ms. The summed attention-tile kernel time
fell from 10.56 to 8.20 ms. Those two paths used 128 and 32 attention-tile
launches per round, respectively. [Profile and serving results](../../results/latest.md#2026-12-04-interleaved-verification-over-shared-qwen-kv-pages) ·
[Benchmark setup](benchmarking-and-receipts.md#native-configuration).

## Historical GGUF engine

The Q5_K_M GGUF blend checkpoint contains 64 trunk layers and one MTP block.
The trunk uses 48 Gated DeltaNet layers and 16 gated full-attention layers,
one every fourth layer. Decode uses the stored Q5_K/Q6_K formats, transient
Q8_1 activation blocks for quantized matvec as in the reference CUDA path,
and one CUDA Graph for single-stream replay. Batch widths two through four
share quantized weight reads. Prefill uses BF16-input Tensor Core GEMMs with
FP32 output where the GEMM path applies. Prompt caching stores exact recurrent
state and FP16 KV snapshots. Native Qwen execution uses the 64-layer trunk.

FP16 K and V cost 65,536 bytes per token across the 16 full-attention layers.
A 262,144-token slot reserves 16 GiB of KV plus about 150 MiB of recurrent state.
Four such slots reserve approximately 64.6 GiB. The load check budgets the GGUF
file size, up to 4 GiB for prefix snapshots, 2 GiB for scratch, and 8 GiB of
runtime headroom in addition to the slot allocations. NVML reports memory as
`[N/A]` on this integrated device. `cudaMemGetInfo` can reflect free pages
while `/proc/meminfo` also accounts for reclaimable file cache. The GB10 preflight
uses `MemAvailable`; successful allocations and live tests are recorded separately.

Upstream GB300 HBM and RTX sidecar notes document historical hardware and
measurements. The measured DGX Spark results are linked here. [Spark results](../../results/latest.md).
