# DGX Spark validation and comparison

## 2026-12-04 Shared-KV verifier repeat on the signed source

Executable `87c72e3d` was built from the source in signed commit
`0ce93eb`. Before the repeat, a SHA-256 manifest verified the
benchmark checkout's Rust, CUDA, and formal source files against
the signed checkout. The repeat used the same checkpoint, workload,
and enabled flags as the preceding matrix. All 78 native completions
matched its original control.

The repeat led pinned vLLM on 41 of 42 comparisons and pinned
llama.cpp on all 14. The four-client short cold decode rate was
34.75 tok/s per stream, compared with 35.17 in the previous
sweep and 34.88 for pinned vLLM. The two-sweep mean was
34.96 tok/s per stream. Averaging each metric across the two
native sweeps put the shared-KV configuration ahead in all 42
vLLM comparisons. The short four-client cold decode margin
was 0.07 tok/s per stream.

Different clients built the first prefix in the two short four-client
runs. The signed repeat used 47 interleaved rounds in short
four-client serving and 41 in long four-client serving. The
one- and eight-client cases used none. Long eight-client warm
p95 SSE gap was 173.14 ms in the repeat and 292.47 ms in
the first candidate sweep.

The exact-source receipts are `cycle-20261204-032115.json` and
`cycle-20261204-032208.json`. Their data and the two-sweep
comparison are in the shared-verifier experiment directory.

## 2026-12-04 Graph upload combined with shared-KV verification

Two opposite-order short sweeps tested explicit upload of the
prepared private and interleaved graphs in one binary from
`0ce93eb` with patch SHA-256 prefix `919e1c10`. Both arms
enabled shared-KV verification and otherwise matched the signed
matrix configuration and workload. All 78 paired native request
and completion records matched.

| Four clients, mean of two sweeps | Implicit upload | Explicit upload | Pinned vLLM |
| --- | ---: | ---: | ---: |
| Aggregate tok/s | 72.09 | 71.96 | 27.67 |
| Cold decode tok/s per stream | 34.40 | 34.04 | 34.88 |
| Warm decode tok/s per stream | 22.16 | 22.11 | 15.22 |
| Cold p95 SSE gap | 127.44 ms | 127.87 ms | 158.40 ms |
| Warm p95 SSE gap | 128.29 ms | 128.75 ms | 1,209.37 ms |

Explicit upload lowered cold decode in both pairs. The implicit
upload arm also crossed the vLLM threshold in only one of these
two short runs. The shared-KV runtime on main retains implicit
upload. The real-weight interleaved fork fixture matched 8,939,520
verifier logits and 993,280 continuation logits. Clippy reported
the existing warnings with warnings capped.

The lint, build, and fixture receipts are
`cycle-20261204-032325.json`, `032347`, and `032422`.
Serving receipts span `032501` through `032741`. The patch
and raw data are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/grouped-prefill/shared-upload-final/`.

## 2026-12-04 Interleaved verification over shared Qwen KV pages

`QWEN38_TRIAL_SHARED_VERIFIER=1` interleaves the attention blocks
of four ready speculative requests when most of them share the same
physical prefix pages. The worker retains ordinary private KV copies
and direct page tables. Before either mapped slot can overwrite a
shared page, the verifier table reverts to its private copy. Other
concurrencies, tree verification, and target-only decode retain their
existing paths. The experiment preserves the stored E4M3 bytes and
the order of attention reductions and verification commits.

Both arms used release binary SHA-256 prefix `a65e0895`, base
`22b4635`, and patch SHA-256 prefix `0882a911`. The fixed GB10
ran NVIDIA Qwen `dbb8f445` and DFlash2 `50307d4c`. Grouped
prefill, tiled DFlash2 context projection, fused gate/up and vocabulary,
and guarded graph pre-capture were enabled in both arms. The flags were
`QWEN38_EXPERIMENT_GROUPED_PREFILL=1`,
`QWEN38_EXPERIMENT_TILED_CONTEXT_IN=1`,
`QWEN38_EXPERIMENT_FUSED_GATE=1`,
`QWEN38_EXPERIMENT_GREEDY_HEAD=1`, and
`QWEN38_EXPERIMENT_PRECAPTURE=1`. Each
process reserved six 262,144-position E4M3 slots. The paired workload
rotated the 80 ms lead among four clients, each with 9,122 initial
tokens and three turns at a 96-token cap, temperature zero, and
seed 42. All 48 paired native completions matched. The pinned vLLM
provider matched request records and returned different completions.

| Mean of four client orders | Private KV reads | Shared interleaved KV | Pinned vLLM |
| --- | ---: | ---: | ---: |
| Aggregate tok/s | 70.95 | 71.86 | 29.30 |
| Cold decode tok/s per stream | 33.98 | 34.84 | 34.61 |
| Warm decode tok/s per stream | 21.80 | 22.80 | 15.33 |
| Cold TTFT | 3,709 ms | 3,628 ms | 11,605 ms |
| Warm TTFT | 244 ms | 244 ms | 1,503 ms |
| Cold p95 SSE gap | 131.81 ms | 127.87 ms | 154.45 ms |
| Warm p95 SSE gap | 131.78 ms | 128.56 ms | 1,189.33 ms |

Cold decode, aggregate throughput, and both p95 SSE gaps improved
in all four pairs. The candidate beat vLLM on all seven means and
two of the four individual cold-decode comparisons. It used 46–47
interleaved rounds per replay. Median active SM clocks ranged from
2,405 to 2,411 MHz across both arms.

Both real-weight fixtures matched 8,939,520 verifier logits and
993,280 continuation logits bit for bit. The median of six captured
passes per fixture fell from 100.48 to 97.80 ms. The same-binary
Nsight pair matched another 12 completions. Across 19 control and
20 interleaved four-request rounds, summed attention-tile kernel
time fell from 10.56 to 8.20 ms. Median elapsed round time fell
from 130.36 to 127.24 ms. The graph used 32 attention-tile launches
instead of 128, with 80 registers per thread instead of 90. Both
reported 48,320 shared bytes per block and zero local bytes.
Active warps, hardware stalls, and achieved DRAM bandwidth were
outside the measurement.

Fixture receipts are `cycle-20261204-030058.json` and `030111`.
Controlled replays span `030143` through `030449`. Profile and
export receipts span `030516` through `030615`.

The simultaneous-start sweep matched another 78 native completions
at one, four, and eight clients with 9,122- and 18,207-token initial
prompts. The trial led pinned vLLM on all 42 comparisons and pinned
llama.cpp on all 14 available short-prompt comparisons. Both
providers returned different completions from the native arms.
Four-client short cold decode reached 35.17 tok/s per stream,
versus 34.60 for the native control and 34.88 for vLLM. Four-client
long aggregate throughput reached 50.75 tok/s, versus 48.83 for
the native control and 19.92 for vLLM. Four-client short and long
sweeps used 47 and 43 interleaved rounds. The one- and eight-client
cases used zero. Long eight-client warm p95 SSE gap rose from
242.39 to 292.47 ms against the native control, with neither arm
using the new graph. The pinned vLLM figure was 1,054.72 ms.

The matrix receipts are `cycle-20261204-031215.json`, `031308`,
`031402`, and `031511`. The cache model passed 397 states and
caught the stale-alias mutation. Its CUDA conformance test checked
actual page-table entries after source and destination reuse.
All 28 ordinary Rust unit tests passed. The formal, unit, and CUDA
conformance receipts are `031757`, `031759`, and `031830`.

The final source was rebuilt as executable SHA-256 prefix `87c72e3d`.
It repeated the real-weight fixture, matched another 12 native
completions on the controlled client-2 pair, and used 47 interleaved
rounds. The pair measured 72.11 versus 71.45 aggregate tok/s and
33.85 versus 33.94 cold decode tok/s per stream. Clippy reported
the existing warnings with warnings capped. Final lint, build,
fixture, and replay receipts span `031844` through `031955`.
The path remains opt-in. The runner, patches, raw replay data, and
trace exports are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/grouped-prefill/shared-verifier-port/`.

## 2026-12-04 Explicit upload of pre-captured verifier graphs

The trial added `cudaGraphUpload` for the 15 prepared DFlash2
graphs on the same CUDA stream that replays them. Both arms
used base `435b787`, the signed pre-capture source from
`22b4635`, and upload patch SHA-256 prefix `e3b98d89`.
They shared the same binary, grouped prefill, the tiled DFlash2
projection, fused NVFP4 gate/up and greedy vocabulary, and six
262,144-position E4M3 slots. The fixed GB10 ran NVIDIA Qwen
`dbb8f445` and DFlash2 `50307d4c`. Four client orders each used
an 80 ms lead, starting at 9,122 tokens with three turns, a
96-token cap, temperature zero, and seed 42. All 48 paired
native completion records matched. Matched requests to the
pinned vLLM baseline produced different completions.

| Mean of four client orders | Implicit upload | Explicit upload | Pinned vLLM |
| --- | ---: | ---: | ---: |
| Aggregate tok/s | 71.65 | 71.68 | 29.30 |
| Cold decode tok/s per stream | 34.04 | 34.52 | 34.61 |
| Warm decode tok/s per stream | 21.98 | 22.03 | 15.33 |
| Cold TTFT | 3,626 ms | 3,631 ms | 11,605 ms |
| Warm TTFT | 257 ms | 243 ms | 1,503 ms |
| Cold p95 SSE gap | 129.79 ms | 129.79 ms | 154.45 ms |
| Warm p95 SSE gap | 130.73 ms | 130.68 ms | 1,189.33 ms |

Cold decode improved in all four pairs. Aggregate throughput
fell in three, and mean worker boot time increased from
9.52 to 9.76 seconds. The same-binary CUDA profile matched
12 more native completions and observed all 15 uploads before
the first graph launch. The CUDA API time for the first
four-request launch fell from 3.61 to 2.66 ms. Median API time
over 22 observed four-request launches rose from 2.67 to
3.49 ms. These are host API intervals. GPU stall, active-warp,
and DRAM counters were outside this trial. Explicit upload
stays in the experimental checkout.

The real-weight fork fixture matched 8,939,520 verifier logits
and 993,280 continuation logits. All 28 Rust unit tests, 25
formal checks, and 31 expected mutations passed. The fixture
receipt is `cycle-20261204-025506.json`, the unprofiled runs
span `025538` through `025843`, and the profile runs span
`025909` through `030009`. Unit and formal receipts are
`030010` and `030012`. The source patch, benchmark data, and
trace exports are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/grouped-prefill/preupload-trial/`.

## 2026-12-04 Guarded DFlash2 graph pre-capture on current main

`QWEN38_EXPERIMENT_PRECAPTURE=1` prepares the 15 nonempty masks of
the first four request slots for short-context fork verification.
The worker can replay a prepared graph after demand reaches four in
a busy period. Other demand levels and longer prefixes use lazy
capture. The peak resets when the worker returns to idle. Tree
and target-only verification retain their existing paths.

Both arms ran the same binary from base `435b787` and patch SHA-256
prefix `05cc9ad7`. They used grouped prefill, the tiled DFlash2
projection, fused NVFP4 gate/up and greedy vocabulary, NVIDIA Qwen
`dbb8f445`, and DFlash2 `50307d4c` on the fixed GB10. Each process
reserved six 262,144-position E4M3 slots. The paired replays rotated
an 80 ms lead among four clients. Each stream started at 9,122
tokens and ran three turns with a 96-token cap, temperature zero,
and seed 42. All 48 matched native request and completion records
were identical. The pinned vLLM runs matched requests and produced
different completions.

| Mean of four client orders | Lazy capture | Guarded pre-capture | Pinned vLLM |
| --- | ---: | ---: | ---: |
| Aggregate tok/s | 71.23 | 71.92 | 29.30 |
| Cold decode tok/s per stream | 33.76 | 34.39 | 34.61 |
| Warm decode tok/s per stream | 21.79 | 21.74 | 15.33 |
| Cold TTFT | 3,622 ms | 3,612 ms | 11,605 ms |
| Warm TTFT | 253 ms | 243 ms | 1,503 ms |
| Cold p95 SSE gap | 129.80 ms | 129.65 ms | 154.45 ms |
| Warm p95 SSE gap | 131.07 ms | 130.98 ms | 1,189.33 ms |

Cold decode and aggregate throughput improved in all four pairs.
The trial surpassed vLLM in two of the four cold-decode comparisons.
It replayed 60 prepared rounds in each timed workload. Mean worker
boot time increased from 9.19 to 9.61 seconds. The real-weight fork
fixture matched 8,939,520 verifier logits and 993,280 continuation
logits. All 28 Rust unit tests, 25 formal checks, and 31 expected
mutation checks passed. The live smoke checks covered the Responses
SSE lifecycle and function calls.

The real-weight receipt is `cycle-20261204-024227.json`. The
controlled serving receipts span `024259` through `024602`.
The Rust and formal receipts are `024628` and `024630`.

The simultaneous-start sweep matched another 78 completions across
one, four, and eight clients at 9,122 and 18,207 initial tokens.
The trial led pinned vLLM on 41 of 42 comparisons and pinned
llama.cpp on all 14 matched short-workload comparisons. Both
providers returned different completions from the native arms. Short
four-client cold decode remained behind vLLM at 34.37 versus
34.88 tok/s per stream. The short four-client sweep ran 62
prepared rounds. The other five cases ran zero. Short eight-client
aggregate throughput moved from 98.02 to 94.31 tok/s with different
prefix-building clients and seven more verification rounds. The
long sweep used zero prepared graphs and measured lower aggregate
throughput at all three concurrencies. The path remains opt-in.

The sweep receipts are `cycle-20261204-024634.json`, `024727`,
`024821`, and `024932`.

The profiled pair matched 12 more completions. Nsight Systems
captured all 15 startup graphs before the first launch. Their
capture-through-instantiation intervals summed to 99.23 ms and
spanned 169.08 ms. Nsight warned of incomplete CUDA events and the
trace samples cover different numbers of inference rounds. Hardware
active warps, stalls, and DRAM bandwidth
were outside the measurement. Profile receipts span `025042`
through `025142`.

Two fresh eight-client pairs controlled which client started 80 ms
early. All 48 completions matched and both arms replayed zero
prepared graphs. Aggregate throughput was 93.92 and 94.72 tok/s
with the option off and 98.58 and 98.68 with it on. Cold decode
moved in opposite directions across the two pairs. Warm decode
fell in both. The enabled arm took 77 verifier rounds in each
replay. The disabled arm took 86 and 85. These runs show the
spread from different batch compositions without prepared replay.
Their receipts span `025143` through `025318`.

Clippy reported the existing warning set with warnings capped in
`cycle-20261204-025350.json`. The source patch, raw replay metrics,
trace exports, and comparison scripts are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/grouped-prefill/precapture-main/`.

## 2026-12-04 Fused greedy verifier vocabulary on current main

`QWEN38_EXPERIMENT_GREEDY_HEAD=1` enables reduction of each vocabulary
tile from the verifier's rounded BF16 scores at 17–64 rows. A second
kernel chooses the winning token per row, including the lowest token
ID on ties. At 36 rows, the head writes 279,360 bytes of tile scores
instead of 17,879,040 bytes of dense scores. These counts describe
output storage. The ordinary logits path remains available for
non-greedy sampling and the single-step verifier.

The paired serving test used base `e7d1701` and patch SHA-256 prefix
`a27b35bd`. Both arms used the same binary, gate/up fusion, tiled
DFlash2, grouped prefill, and six 262,144-position E4M3 slots with
NVIDIA Qwen `dbb8f445` and DFlash2 `50307d4c` on the fixed GB10.
Four clients rotated the 80 ms lead, each with three turns starting
at 9,122 input tokens, a 96-token cap, temperature zero, and seed 42.
All 48 native request and completion pairs matched. Pinned vLLM used
the same request records and arrival protocol and returned different
completions.

| Mean of four client orders | Dense head | Fused head | Pinned vLLM |
| --- | ---: | ---: | ---: |
| Aggregate tok/s | 71.16 | 71.08 | 29.30 |
| Cold decode tok/s per stream | 33.64 | 33.87 | 34.61 |
| Warm decode tok/s per stream | 21.76 | 22.09 | 15.33 |
| Cold TTFT | 3,612 ms | 3,627 ms | 11,605 ms |
| Warm TTFT | 254 ms | 254 ms | 1,503 ms |
| Cold p95 SSE gap | 130.28 ms | 130.07 ms | 154.45 ms |
| Warm p95 SSE gap | 130.81 ms | 130.73 ms | 1,189.33 ms |

Both cold and warm decode improved in all four pairs. Aggregate throughput
fell in three and cold TTFT increased in two. The path remains opt-in.

Same-binary CUDA traces matched 12 additional completions. In nine complete
four-request rounds per arm, median projection and selection time fell
from 3.14 to 3.00 ms, and median elapsed round time fell from 129.37 to
129.22 ms. The fused projection used 128 registers per thread versus 126
for the dense projection. Both used 27,648 shared bytes per block and
reported zero local bytes. Hardware active warps, stalls, and DRAM
bandwidth were outside the measurement.

The real-weight fixtures matched all 153 greedy token IDs from the dense
reference across 36- and 54-row forks and 21-node trees at three prefix
lengths. All 28 unit tests passed. Clippy reported only the existing lint
diagnostics with warnings capped.

The four-request fixture receipt is `cycle-20261204-023135.json`.
Serving receipts span `023206` through `023510`, and trace receipts
span `023536` through `023643`. Unit, lint, six-request, and tree
receipts are `023644`, `023646`, `023708`, and `023722`.
The source patch, benchmarks, and traces are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/grouped-prefill/fused-head-main/`.

## 2026-12-04 Fused NVFP4 gate/up on current main

`QWEN38_EXPERIMENT_FUSED_GATE=1` enables the fused gate/up epilogue for
supported verification batches of 17–64 rows. The kernel keeps the
BF16 rounding points for the projections, SiLU, and the gated product
before packing values and scales for the existing NVFP4 down projection.
Each layer can omit a separate SwiGLU quantization launch.

The test used base `6cd24c8` and patch SHA-256 prefix `4978fc66`. Both arms
ran the same binary with tiled DFlash2 context projection and grouped
prefill, NVIDIA Qwen `dbb8f445`, DFlash2 `50307d4c`, and six
262,144-position E4M3 slots on the fixed GB10. Each four-client replay
ran three turns starting with 9,122 tokens and rotated the 80 ms lead,
with a 96-token cap, temperature zero, and seed 42. All 48 native
request and completion pairs matched. The four-request verification
fixture matched 8,939,520 BF16 verifier logits and 993,280 continuation
logits bit for bit.

| Mean of four client orders | Control | Fused gate/up | Pinned vLLM |
| --- | ---: | ---: | ---: |
| Aggregate tok/s | 70.89 | 71.25 | 29.30 |
| Cold decode tok/s per stream | 33.54 | 33.67 | 34.61 |
| Warm decode tok/s per stream | 21.90 | 21.69 | 15.33 |
| Cold TTFT | 3,622 ms | 3,627 ms | 11,605 ms |
| Warm TTFT | 253 ms | 268 ms | 1,503 ms |
| Cold p95 SSE gap | 130.94 ms | 130.17 ms | 154.45 ms |
| Warm p95 SSE gap | 131.36 ms | 130.67 ms | 1,189.33 ms |

Aggregate throughput and both p95 SSE gaps improved in all four pairs.
Cold decode improved in three. Warm TTFT rose from 248 to 307 ms for
the client-3 pair. The fusion remains opt-in. The pinned vLLM runs used
the same request records and arrival protocol and returned different
completions.

The same-binary CUDA traces matched 12 additional native completions.
The median gate/up projection plus SwiGLU quantization time was
28.75 ms in 25 complete control rounds and 28.02 ms in nine complete
trial rounds. The trial removed 64 separate SwiGLU quantization
launches per round. Median elapsed round time was 130.03 and 129.31 ms,
respectively. The fused kernel used 124 registers per thread versus
126 in the control, with 27,648 shared bytes per block and zero
reported local bytes in both. Hardware warp, stall, and DRAM counters
were outside the measurement.

The six-request fixture matched another 13,409,280 verifier logits
and 1,489,920 continuation logits. At 9,122, 18,207, and 32,767 cached
tokens, the tree fixture matched 31,288,320 BF16 verifier and commit
logits in total. All 28 unit tests passed. Clippy reported only existing
diagnostics when run with warnings capped.

The four-request parity receipt is `cycle-20261204-022044.json`.
Serving receipts span `022115` through `022419`, and trace receipts
span `022445` through `022600`. Unit, lint, six-request, and tree
receipts are `022601`, `022603`, `022624`, and `022639`.
The source patch, replay records, parity receipts, and traces are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/grouped-prefill/fused-gate-main/`.

## 2026-12-04 Tiled DFlash2 with verifier fusions and graph pre-capture

The archived first-wave engine based on `3687b44` was rebuilt with the
signed DFlash2 context changes through `a67bc09`. The combined source
patch SHA-256 begins `bd6b61da` and the release executable SHA-256 begins
`efe5e350`. Both arms ran the same executable with grouped prefill before
the first decode, guarded graph pre-capture, the fused NVFP4 gate/up
epilogue, and the fused vocabulary reduction. The trial switched on
the tiled DFlash2 context projection. The cache fixture matched
461,373,440 E4M3 bytes, and all 48 paired native completions matched.

The fixed GB10 served NVIDIA Qwen `dbb8f445` with DFlash2 `50307d4c`
and six 262,144-position E4M3 slots. In the controlled comparison, four
clients each ran three turns starting at 9,122 tokens and rotated the
80 ms lead. Both providers used a 96-token cap, temperature zero, and
seed 42. Pinned vLLM matched the request records and returned different
completions.

| First client | Cold decode tok/s per stream, control | Tiled trial | Pinned vLLM |
| ---: | ---: | ---: | ---: |
| 0 | 33.56 | 34.87 | 35.45 |
| 1 | 33.52 | 34.37 | 32.50 |
| 2 | 32.58 | 33.30 | 35.33 |
| 3 | 33.80 | 34.45 | 35.16 |

| Mean of four client orders | Control | Tiled trial | Pinned vLLM |
| --- | ---: | ---: | ---: |
| Aggregate tok/s | 70.58 | 71.84 | 29.30 |
| Cold decode tok/s per stream | 33.37 | 34.25 | 34.61 |
| Warm decode tok/s per stream | 21.91 | 22.16 | 15.33 |
| Cold TTFT | 3,623 ms | 3,616 ms | 11,605 ms |
| Warm TTFT | 243 ms | 256 ms | 1,503 ms |
| Cold p95 SSE gap | 133.05 ms | 129.71 ms | 154.45 ms |
| Warm p95 SSE gap | 133.68 ms | 130.26 ms | 1,189.33 ms |

Aggregate throughput, cold decode, and both p95 SSE gaps improved in
all four pairs. Warm TTFT increased from 244 to 297 ms in the client-3
pair. The separately traced trial matched 12 more native completions and
recorded 19 complete consecutive four-request rounds. Median round
time was 129.44 ms, of which the tiled projection took 1.26 ms.
The tiled kernel used 78 registers and zero reported local bytes per
thread, with 1,024 shared bytes per block. Hardware active warps,
stalls, and DRAM bandwidth were unmeasured.

The cache fixture is `cycle-20261204-020853.json`. The controlled
replays span `020917` through `021222`, and the trace cycles are
`021248` and `021318`. The source patch and raw replays are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/grouped-prefill/tiled-fusion-stack/`.

### Wider coding matrix

The same binary ran the standard simultaneous-start workload at one,
four, and eight clients with initial prompts of 9,122 and 18,207 tokens.
The short sweep ran the control first, and the long sweep ran the tiled
trial first. Each workload had one replay per arm. All 78 native
request records and completions matched.

| Initial prompt and clients | Aggregate tok/s, control / trial / vLLM | Cold decode tok/s per stream, control / trial / vLLM |
| --- | ---: | ---: |
| 9,122 and 1 | 24.00 / 24.02 / 14.30 | 45.51 / 45.72 / 44.20 |
| 9,122 and 4 | 70.78 / 71.43 / 27.67 | 33.81 / 34.30 / 34.88 |
| 9,122 and 8 | 98.01 / 98.36 / 29.78 | 24.51 / 25.50 / 14.78 |
| 18,207 and 1 | 16.84 / 16.88 / 10.81 | 45.42 / 45.59 / 43.05 |
| 18,207 and 4 | 48.21 / 48.28 / 19.92 | 26.39 / 27.07 / 24.65 |
| 18,207 and 8 | 68.69 / 70.53 / 29.72 | 22.11 / 22.02 / 14.40 |

The combined trial led archived vLLM in 41 of 42 comparisons across
aggregate throughput, cold and warm decode, cold and warm TTFT, and
cold and warm p95 SSE gaps. The exception was cold decode with four
short-prompt clients. It also led the archived llama.cpp reference in
all 14 comparisons available for one and four short-prompt clients.
Those provider runs matched request records and returned different
completions. The eight-client warm SSE gap regressed from 152.22 to
207.03 ms on the short workload and from 303.76 to 321.91 ms on the long
workload versus the native control. One-client runs cannot invoke the
four-request projection. The combined binary remains an experiment.

Matrix cycle receipts are `cycle-20261204-021330.json`, `021423`,
`021516`, and `021627`. `matrix-comparison.json` contains the full
metric comparison.

## 2026-12-04 Tiling DFlash2 context projection weights

`QWEN38_EXPERIMENT_TILED_CONTEXT_IN=1` selects a one-warp kernel for
the same four-request, at-most-32-row projection. It stages one 250 MiB
device-side copy of the BF16 weights in contiguous 16-by-16 tiles. The
existing weight allocation also serves the normal projection shapes.
The fixed GB10 headroom check includes the extra allocation. The observed
one-time repack took 2.55 ms in the operator probe.

The fixed-input screen compared one, two, four, and eight warps per
block across four width sets and three seeds. Each configuration matched
1,628,160 BF16 words from cuBLAS. At four seven-row requests, the row-major
weight path took 2.54 ms and the tiled variants took 1.26, 1.65, 1.66,
and 1.66 ms respectively. The selected kernel also took 1.26–1.27 ms
across the other three widths. The integrated cache regression matched
461,373,440 E4M3 bytes.

The serving build used base `5ef0909` and patch `74fb23ea` (SHA-256 prefix).
Both arms ran the same binary with NVIDIA Qwen `dbb8f445`, DFlash2
`50307d4c`, six 262,144-position E4M3 slots, and grouped prefill. Four
clients replayed three turns beginning at 9,122 tokens, with a 96-token
cap, temperature zero, and seed 42. In each pair the selected client
started about 80 ms ahead. All 48 request and completion pairs matched.
The pinned vLLM results use the same request records and arrival protocol.

| Mean of four client orders | Row-major packed | Tiled packed | Pinned vLLM |
| --- | ---: | ---: | ---: |
| Aggregate tok/s | 70.53 | 70.25 | 29.30 |
| Cold decode tok/s per stream | 33.07 | 33.34 | 34.61 |
| Warm decode tok/s per stream | 21.63 | 21.91 | 15.33 |
| Cold TTFT | 3,634 ms | 3,656 ms | 11,605 ms |
| Warm TTFT | 268 ms | 255 ms | 1,503 ms |
| Cold p95 SSE gap | 132.04 ms | 130.85 ms | 154.45 ms |
| Warm p95 SSE gap | 133.65 ms | 132.54 ms | 1,189.33 ms |

Cold decode and both p95 gaps improved in all four serving pairs. Aggregate
throughput fell in three, and cold TTFT rose in three. The tiled path
stays opt-in. Separate traces of the client-2 cohort matched 12 more
native completions. Across 25 four-request rounds per trace, median
projection duration fell from 2.90 to 1.26 ms and median round time
fell from 131.66 to 129.83 ms. The kernel used 78 registers per thread
and 1,024 shared bytes per block, with zero reported local bytes.
Active warps, hardware stalls, and physical DRAM bandwidth were unmeasured.

The operator and cache receipts are `cycle-20261204-015918.json` and
`cycle-20261204-020142.json`. The four pairs span `020207` through
`020513`, and the trace cycles are `020539` and `020607`. All 28
unit tests passed in `020620`. Clippy finished in `020621` with only
existing lint diagnostics. The patches, replays and trace exports are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/grouped-prefill/tiled-context-in/`.

## 2026-12-04 Reusing DFlash2 context projection weights

`QWEN38_EXPERIMENT_PACKED_CONTEXT_IN=1` enables a CUDA projection for four
compatible draft-cache updates with up to 32 total rows. Each warp reuses
its BF16 weight fragment for both slices of input rows and accumulates in
FP32. The padded staging buffer reserves 1.56 MiB. Other shapes keep the
existing cuBLAS path. The packed kernel does not change the context-KV
projection, accepted positions, or E4M3 cache writes.

With the pinned draft's 262 MB context-in matrix, the isolated projection
matched all 1,628,160 BF16 words from the concurrent cuBLAS reference
across three seeded inputs per shape. Six opposite-order graph samples
per shape measured the projection alone.

| Rows per request | cuBLAS median | Packed median |
| --- | ---: | ---: |
| 7, 7, 7, 7 | 3.83 ms | 2.54 ms |
| 2, 9, 4, 7 | 3.82 ms | 2.50 ms |
| 3, 5, 7, 9 | 3.76 ms | 2.51 ms |
| 8, 8, 8, 8 | 3.76 ms | 2.50 ms |

The integrated cache fixtures matched all 461,373,440 checked E4M3 bytes
across mixed accept lengths, reordered slots, and ring wrap. All 48 native
request and completion pairs matched in serving. Both arms used the
same binary built from `294ab5a` plus patch `b0589c54` (SHA-256 prefix),
with fixed GB10, Qwen `dbb8f445`, DFlash2 `50307d4c`, and six
262,144-position E4M3 slots. Four clients each ran three turns beginning
at 9,122 tokens, with a 96-token cap, temperature zero, and seed 42.
The 80 ms configured lead rotated through all four clients. The matched
vLLM runs used the same request bodies and produced different completions.

| Mean of four client orders | cuBLAS | Packed | Pinned vLLM |
| --- | ---: | ---: | ---: |
| Aggregate tok/s | 70.46 | 70.72 | 29.30 |
| Cold decode tok/s per stream | 32.93 | 33.34 | 34.61 |
| Warm decode tok/s per stream | 21.63 | 21.69 | 15.33 |
| Cold TTFT | 3,616 ms | 3,612 ms | 11,605 ms |
| Warm TTFT | 269 ms | 255 ms | 1,503 ms |
| Cold p95 SSE gap | 133.50 ms | 131.76 ms | 154.45 ms |
| Warm p95 SSE gap | 133.68 ms | 132.10 ms | 1,189.33 ms |

The packed path improved both p95 event gaps in all four pairs. Aggregate
throughput and cold decode improved in three of four pairs, with different
orders regressing on the two metrics. The change remains opt-in pending
wider serving coverage and repeat validation. The independent packed trace
matched another 12 native completions. It measured 2.90 ms across 25
four-request draft projection intervals, against 3.48 ms in 23 intervals
from the earlier unpaired cuBLAS trace. The packed kernel used 40 registers
per thread, 4,096 shared bytes per block, and zero reported local bytes.
Active warps, hardware stalls, and measured DRAM traffic were outside the
trace's coverage.

The operator and ring fixtures ran in `cycle-20261204-014845.json` and
`cycle-20261204-015131.json`. Serving receipts span `015155` through
`015500`, and trace receipts span `015526` through `015556`. The unit
suite passed 28 tests in `015606`. Strict Clippy in `015608` flagged
existing diagnostics in the server and verifier tests. Scripts, replay
data, and CUDA trace exports are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/grouped-prefill/packed-context-in/`.

## 2026-12-04 Pinned vLLM with the same four-client arrival order

The fixed GB10 ran vLLM `0.30.1rc1.dev565+g8e58ac22a.d20261002` from
the archived image digest `d8686cc0`. The model arguments matched the
archived run apart from the ephemeral loopback port. Both providers used
NVIDIA Qwen `dbb8f445`, DFlash2 `50307d4c`, FP8 KV, and a 262,144-token
request limit. vLLM had eight sequence slots and the native runs had six.

After priming vLLM on the four-client workload, the prefix cache reset
succeeded before each timed replay. The harness matched the previous native
arrival experiment by giving each client in turn an 80 ms configured lead.
Each replay began with four 9,122-token prompts and used three turns per
client, a 96-token cap, temperature zero, and seed 42. All 48 request
records matched across providers. Both generated 96 tokens per cold
request. The native runs produced 887 tokens per three-turn replay and
vLLM produced 875–881. Completion hashes differed across providers.
vLLM showed zero preemptions in all four runs and did not expose its
cached-token count in the per-request Chat Completions response.

| First client | Cold decode tok/s per stream, native release | Native fusions and graph trial | vLLM |
| ---: | ---: | ---: | ---: |
| 0 | 33.74 | 33.73 | 35.45 |
| 1 | 33.19 | 33.85 | 32.50 |
| 2 | 32.17 | 32.81 | 35.33 |
| 3 | 33.27 | 33.99 | 35.16 |

| Mean of four client orders | Native release | Native fusions and graph trial | vLLM |
| --- | ---: | ---: | ---: |
| Aggregate tok/s | 70.76 | 71.44 | 29.30 |
| Cold decode tok/s per stream | 33.09 | 33.59 | 34.61 |
| Warm decode tok/s per stream | 21.61 | 21.90 | 15.33 |
| Cold TTFT | 3,616 ms | 3,607 ms | 11,605 ms |
| Warm TTFT | 269 ms | 255 ms | 1,503 ms |
| Cold p95 SSE gap | 133.13 ms | 132.06 ms | 154.45 ms |
| Warm p95 SSE gap | 132.96 ms | 132.51 ms | 1,189.33 ms |

The release led 25 of 28 metric comparisons under this protocol. Cold decode
was the remaining gap in three of the four orders. The tuned native build
added 0.50 tok/s per stream on average and remained 1.01 tok/s behind vLLM.
The earlier simultaneous-start vLLM figure was 34.88 tok/s per stream.

Startup and priming receipts span `cycle-20261204-013700.json` through
`014103`. The four timed cycles span `014134` through `014308`. All four
replay cycles passed. The outer wrapper returned a nonzero status during
cleanup. A subsequent check confirmed that the exact benchmark container
was absent and that the GPU had zero compute processes. The command,
container logs, reset receipts, metrics, and verification are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/grouped-prefill/balanced-vllm/`.

## 2026-12-04 Sampling directly from grouped prompt logits

The trial sampled grouped prefill logits in one host round trip. It maintained
the vocabulary projection and seed for each request and removed the three
device copies back to the single-request scratch buffer in a three-tail
group. The isolated sampler check matched independent greedy, seeded GPU
top-k, and CPU fallback sampling. The separate real-weight regression matched
2,234,880 prompt logits, 7,833,600 draft-feature words, and 2,234,880 decode
handoff logits bit for bit.

The trial was built from `29ab620` with patch SHA-256 prefix `c09831af`.
Its serving control was the `181c0b1` release binary. Both arms used grouped
prefill with NVIDIA Sync Qwen `dbb8f445`, DFlash2 `50307d4c`, six
262,144-position E4M3 slots, and the fixed GB10. The four-client workload used
9,122 initial tokens, three turns, a 96-token output cap, temperature zero,
and seed 42. An 80 ms configured lead gave each client one paired turn as
the sole cold request with zero cached tokens. All 48 native request and
completion pairs matched.

| Prefix-building client | Aggregate tok/s, control / trial | Cold decode tok/s per stream, control / trial | Grouped prefill, control / trial |
| ---: | ---: | ---: | ---: |
| 0 | 70.91 / 70.37 | 33.74 / 33.79 | 154.71 / 153.99 ms |
| 1 | 70.79 / 70.34 | 33.19 / 33.16 | 154.06 / 153.79 ms |
| 2 | 70.75 / 70.89 | 32.17 / 32.79 | 154.01 / 154.89 ms |
| 3 | 70.59 / 70.71 | 33.27 / 33.28 | 155.60 / 155.09 ms |

The grouped prefill mean moved from 154.59 to 154.44 ms. Aggregate throughput
averaged 70.76 and 70.58 tok/s respectively. Cold decode averaged 33.09 and
33.26 tok/s per stream. The serving change was discarded because the
phase and aggregate gains did not repeat. Mixed-sampler serving latency
and hardware counters were outside this experiment.

The initial build in `cycle-20261204-012953.json` lacked the benchmark
lockfile. The corrected sampler and real-weight checks are `013103` and
`013105`. Serving cycles span `013135` through `013450`. The source patch,
raw results, and passive check of the pinned vLLM image and compile-cache
directory are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/grouped-prefill/grouped-sampler/`.

## 2026-12-04 Four-client replay with a controlled first request

`scripts/bench_qwen_match.py` accepts `--cold-first-stream` and
`--cold-lead-ms`. In that mode, peer requests launch after the configured
offset from the replay start. Each cold turn reports its actual send offset.
The follow-up turns keep their usual timing. Without these options the
standard simultaneous-start replay is still available. A local HTTP stub
matched all 12 request digests and outputs between the two modes and
verified that only cold turns carried the new timestamps.

The bounded GB10 experiment used the same archived first-wave binary
(`9fa32f06`, SHA-256 prefix) for both arms. Both used grouped prefill and
scheduled the compatible suffixes before first decode. The trial enabled
guarded graph pre-capture, the NVFP4 gate/up fusion, and the fused greedy
vocabulary head together. The client lead was 78.83–80.06 ms as measured
immediately before each HTTP call. In all eight replays the designated
client was the sole cold request with zero cached tokens. The other three
clients reused 9,088 tokens, and each run grouped the three 34-token tails.

All 48 native request and completion pairs matched. The workload used the
NVIDIA Sync Qwen `dbb8f445` and DFlash2 `50307d4c` snapshots on six
262,144-position E4M3 slots, with four clients, 9,122 initial tokens, three
turns, a 96-token cap, temperature zero, and seed 42.

| Prefix-building client | First arm | Aggregate tok/s, control / trial | Cold decode tok/s per stream, control / trial | Warm TTFT, control / trial |
| ---: | --- | ---: | ---: | ---: |
| 0 | Control | 70.41 / 71.11 | 33.82 / 33.73 | 260 / 242 ms |
| 1 | Control | 70.96 / 71.58 | 33.22 / 33.85 | 253 / 241 ms |
| 2 | Trial | 70.81 / 71.66 | 32.25 / 32.81 | 252 / 242 ms |
| 3 | Trial | 70.79 / 71.40 | 33.91 / 33.99 | 245 / 296 ms |

Across all four client identities, mean aggregate throughput rose from
70.74 to 71.44 tok/s and mean cold decode from 33.30 to 33.59 tok/s per
stream. Both arms used the same speculative round count at each client
identity. The bundle stays experimental given the warm TTFT regression for
client 3 and the remaining cold decode gap. The archived vLLM figure is
34.88 tok/s per stream on the same request bodies with simultaneous
launches. The vLLM run did not use the controlled lead.

The Spark compile check is `cycle-20261204-012303.json`, and the eight replay
receipts span `012304` through `012616`. The harness patch, local HTTP
stub, replay JSON, and GPU telemetry are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/grouped-prefill/balanced-cold/`.

## 2026-12-04 Narrow FP8 projection pipeline

The trial waited for the current tile's asynchronous copies and synchronized
the block before staging the next tile. This let one synchronization per
128-input stage make current data visible and retire the previous buffer's
readers. The narrow 64-column, 32-row kernel kept its tiles, FP8 inputs, FP32
accumulation order, and BF16 writes. The real-weight four-slot test matched
8,939,520 verifier and 993,280 continuation logits bit for bit.

The base was `8caf67e`, with release source identical to `181c0b1`. The trial
patch SHA-256 starts with `de661402`. Both arms used grouped prefill on fixed
GB10, NVIDIA Sync Qwen `dbb8f445` and DFlash2 `50307d4c`, and six
262,144-position E4M3 slots. Four clients started with 9,122-token prompts
and ran three turns with a 96-token cap, temperature zero, and seed 42.
All 24 unprofiled and 12 profiled native completion pairs matched.

| Metric | Control first, control / trial | Trial first, control / trial | Pinned vLLM |
| --- | ---: | ---: | ---: |
| Aggregate tok/s | 70.57 / 70.45 | 70.52 / 70.10 | 27.67 |
| Cold decode tok/s per stream | 32.25 / 33.43 | 33.13 / 32.28 | 34.88 |
| Warm decode tok/s per stream | 21.64 / 21.60 | 21.22 / 22.35 | 15.22 |
| Cold TTFT | 3,742 / 3,761 ms | 3,739 / 3,748 ms | 13,248 ms |
| Warm TTFT | 253 / 307 ms | 258 / 252 ms | 1,514 ms |
| Cold p95 SSE gap | 132.46 / 132.67 ms | 132.99 / 132.63 ms | 158.40 ms |
| Warm p95 SSE gap | 132.84 / 132.56 ms | 132.96 / 132.28 ms | 1,209.37 ms |

For the first uninterrupted cold cohort, the control trace captured 17
complete four-request rounds and the trial captured 18. Each sample covered
128 FP8 projections and a full verifier graph. Median summed FP8 time fell
from 32.99 to 32.61 ms. The median interval between argmax completions fell
from 131.68 to 131.53 ms. Both kernels used 104 registers per thread,
24,576 shared bytes per block, and zero reported local bytes per thread.
Active warps, stalls, and DRAM bandwidth were unmeasured.

The sole request with zero cached tokens identifies the one that built the
shared prefix. Its client index was 2 for control A, 3 for trial A, 2 for trial B,
and 0 for control B. The two runs sharing client 2 were 32.25 and 32.28 tok/s
per stream. Across six unprofiled controls using the same binary from this
and the preceding two trials, client 2's two runs were 32.19 and 32.25,
client 0's three were 33.13–33.76, and client 3's one run was 33.40.
This was a retrospective comparison. Arrival order was uncontrolled, and
the data do not establish a causal effect of client identity. The trial was
rejected for serving because the kernel gain did not produce repeatable
cold decode gains and aggregate throughput fell in both orders.

The parity receipt is `cycle-20261204-011714.json`. The unprofiled pairs span
`011746` through `011907`, and the trace receipts span `011936` through
`012036`. Patch, logs, metrics, and SQLite exports are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/grouped-prefill/fp8-barriers/`.

## 2026-12-04 Wider DeltaNet commit tiles

The trial doubled the DeltaNet state columns handled by each batched verification
commit block from 32 to 64. Path selection, FP32 update order, BF16 history
copies, and the separate serial and tree launches were preserved. The
four-request real-weight test matched 8,939,520 verifier and 993,280
continuation logits bit for bit across reordered slots and mixed accepted paths.

The base was `04f5bd2`, a report-only change from release control `181c0b1`.
The trial patch SHA-256 starts with `44311bfc`. Each arm used the same fixed GB10,
NVIDIA Sync Qwen `dbb8f445` and DFlash2 `50307d4c`, grouped prefill, and six
262,144-position E4M3 slots. Each replay used four clients, 9,122 initial tokens,
three turns per client, a 96-token output cap, temperature zero, and seed 42.
All 24 unprofiled native completion pairs and 12 profiled pairs matched.

| Serving metric | Control first, control / trial | Trial first, control / trial | Pinned vLLM |
| --- | ---: | ---: | ---: |
| Aggregate tok/s | 69.42 / 70.61 | 69.96 / 69.73 | 27.67 |
| Cold decode tok/s per stream | 33.40 / 33.17 | 32.19 / 33.91 | 34.88 |
| Warm decode tok/s per stream | 21.65 / 21.67 | 22.32 / 21.71 | 15.22 |
| Cold TTFT | 3,743 / 3,741 ms | 3,754 / 3,739 ms | 13,248 ms |
| Warm TTFT | 252 / 251 ms | 252 / 249 ms | 1,514 ms |
| Cold p95 SSE gap | 132.52 / 133.10 ms | 132.86 / 133.23 ms | 158.40 ms |
| Warm p95 SSE gap | 133.02 / 133.22 ms | 133.03 / 135.25 ms | 1,209.37 ms |

| CUDA trace metric | Control | Trial |
| --- | ---: | ---: |
| Blocks per four-request commit | 39,744 | 21,312 |
| Registers per thread | 40 | 54 |
| Local bytes per thread | 0 | 0 |
| Four-request commit median | 5.584 ms (25 launches) | 5.588 ms (40 launches) |
| Consecutive four-request round median | 132.63 ms (23 rounds) | 131.93 ms (40 rounds) |

The two profiled replays produced the same completions, with different batch
width histories. Each consecutive-round sample included two 36-row embedding
gathers and the full verifier graph. Active warps, stalls, and DRAM bandwidth
were unmeasured. The wider tile was rejected because the commit stayed flat,
cold decode gains did not repeat in both orders, and warm event gaps increased.
In a separate control trace, the first 18 steady four-request rounds took a
median 131.41 ms. Median summed NVFP4 and FP8 projection times were 48.43 and
32.86 ms respectively.

The passing real-weight receipt is `cycle-20261204-011030.json`. The initial
test invocation in `011020` lacked the reference fixture path. Unprofiled
replays span `011102` through `011224`, and trace cycles span `011251` through
`011352`. The source patch, logs, metrics, and SQLite exports are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/grouped-prefill/commit-tiles/`.

## 2026-12-04 Grouped prefill copy and padding trial

On the fixed GB10, the trial reused DeltaNet BA zero padding and passed packed
attention inputs and outputs directly to the per-request kernels. The reference
BA GEMM shape, E4M3 KV format, and per-request operation order were preserved.
Three opposite-order real-weight parity pairs matched 2,234,880 prompt words,
7,833,600 draft-feature words, and 2,234,880 decode-handoff words bit for bit.

The two paired replays each matched 12 native completions and executed 60
speculative batches per arm. The release control was `181c0b1` and the trial was
the same revision plus the copy and padding patch (`81116d7d`, SHA-256 prefix).
Both enabled grouped prefill with six 262,144-position E4M3 slots on NVIDIA
Qwen `dbb8f445` and DFlash2 `50307d4c`. Each replay began with four concurrent
9,122-token cold coding prompts and included two warm follow-up turns per
client. The output cap was 96 tokens with temperature zero and seed 42.

| Metric | Control first, control / trial | Trial first, control / trial | Pinned vLLM |
| --- | ---: | ---: | ---: |
| Grouped prefill (three 34-token tails) | 153.79 / 147.57 ms | 154.23 / 147.12 ms | — |
| Aggregate tok/s | 70.64 / 70.60 | 70.62 / 70.47 | 27.67 |
| Cold decode tok/s per stream | 33.21 / 33.40 | 33.76 / 33.40 | 34.88 |
| Warm decode tok/s per stream | 21.29 / 21.61 | 21.68 / 21.59 | 15.22 |
| Cold TTFT | 3,741 / 3,740 ms | 3,738 / 3,753 ms | 13,248 ms |
| Warm TTFT | 257 / 305 ms | 261 / 307 ms | 1,514 ms |
| Cold p95 SSE gap | 132.6 / 132.5 ms | 133.0 / 132.4 ms | 158.4 ms |
| Warm p95 SSE gap | 132.3 / 132.9 ms | 132.6 / 133.3 ms | 1,209.4 ms |

Separate Nsight Systems CUDA traces bounded the grouped GPU phase from the
102-row embedding gather to the first single-row output normalization on the
same stream. That span fell from 140.06 to 133.64 ms. The trace removed 384
device copies totaling 287,440,896 bytes and 144 padding clears totaling
1,321,205,760 bytes. These totals describe CUDA operations. DRAM traffic,
registers, spills, occupancy, and warp stalls were not measured in this cycle.
Warm TTFT rose in both paired orders, so the trial was rejected for serving.
The combined experiment leaves the contribution of each edit unresolved.

Patch, replay data, trace exports, and bounded cycle receipts are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/grouped-prefill/copy-free/`.
The GPU parity receipt is `cycle-20261204-004329.json`, the paired replays span
`004358` through `004518`, and the traced controls and trials are `003958`
and `010434` respectively.

## 2026-12-04 Grouped prefill across the coding replay matrix

The same experimental binary ran grouped cached-suffix
prefill on and off at one, four, and eight clients. Both arms
enabled guarded graph pre-capture and the NVFP4 gate/up
and vocabulary fusions. The pinned NVIDIA Qwen `dbb8f445`
and DFlash2 `50307d4c` snapshots used six 262,144-position
E4M3 slots on the fixed GB10. Each coding stream used
three turns, a 96-token response cap, temperature zero,
and seed 42. The short sweep ran the control first and
the long sweep ran grouped prefill first. All 78 request
records and native completions matched.

| Prompt and clients | Aggregate tok/s, serial / grouped | Cold decode tok/s per stream, serial / grouped / vLLM | Warm TTFT, serial / grouped / vLLM |
| --- | ---: | ---: | ---: |
| 9,122 and 1 | 24.27 / 24.14 | 46.29 / 46.03 / 44.20 | 126 / 126 / 1,412 ms |
| 9,122 and 4 | 70.11 / 70.88 | 31.81 / 34.09 / 34.88 | 297 / 241 / 1,514 ms |
| 9,122 and 8 | 97.06 / 94.50 | 25.10 / 25.50 / 14.78 | 823 / 662 / 4,865 ms |
| 18,207 and 1 | 16.93 / 16.98 | 45.99 / 46.21 / 43.05 | 149 / 147 / 1,026 ms |
| 18,207 and 4 | 48.56 / 49.37 | 27.41 / 28.50 / 24.65 | 272 / 271 / 2,468 ms |
| 18,207 and 8 | 69.23 / 68.50 | 21.78 / 23.08 / 14.40 | 819 / 1,332 / 1,439 ms |

Grouped prefill ran once in the short four-client replay
(three 34-token tails in 156.46 ms) and twice at eight
clients (three tails in 155.51 ms and two in 130.18 ms).
Short eight-client aggregate throughput fell by 2.6% as
speculative rounds increased from 76 to 85. The long
sweep ran zero grouped prefill stages. Its results reflect
variation between runs through the serial path.

The grouped build led pinned vLLM in 41 of 42
comparisons across aggregate throughput, cold and warm
decode, cold and warm TTFT, and cold and warm SSE gap p95.
The remaining cell was short four-client cold decode with
a 0.79 tok/s per-stream gap. It also led in all 14 archived
llama.cpp comparisons at short one- and four-client load.
The archive lacks matched llama.cpp results for the other
four workloads. Native and pinned providers used matched
requests and generated different completions.

The four matrix cycles were `cycle-20261204-001919.json`,
`cycle-20261204-002014.json`, `cycle-20261204-002109.json`,
and `cycle-20261204-002222.json`.

### Vocabulary projection and initial decode scheduling

A second isolated build compared individual vocabulary
projections for finished prompt tails with one three-row
projection. A separate switch grouped the newly compatible
tails just after the donor prompt emitted its first token,
before the worker's next decode pass. That switch required
at least two compatible peers, an empty queue, and no other
request already decoding.

The batched vocabulary head matched all 12,303,360 BF16
words across prompt logits, draft features, and the decode
handoff in the three-tail real-weight test. A direct-output
variant against `807a96a` matched another 20,505,600 words
across two- and three-tail test groups. Its median three-tail
time was 145.63 ms including readback. All 48 request and
completion comparisons matched in the first serving screen.

| Short four-client metric | Existing grouped prefill | Batched vocabulary head | Batched head and prefill before first decode |
| --- | ---: | ---: | ---: |
| Aggregate tok/s | 71.07 | 70.34 | 71.06 |
| Cold decode tok/s per stream | 34.20 | 33.53 | 34.17 |
| Warm decode tok/s per stream | 22.18 | 21.81 | 22.22 |
| Cold TTFT | 3,857 ms | 3,867 ms | 3,747 ms |
| Warm TTFT | 269 ms | 269 ms | 242 ms |

The batched head reduced the live three-suffix stage from
155.11–155.55 ms to 149.25–150.25 ms. Cold decode slowed
in both paired runs. Grouping before the first decode
improved cold TTFT in both orders and left mean aggregate
throughput flat. The pinned vLLM cold decode rate was
34.88 tok/s per stream. These variants remain experimental.

The first screen used cycles `cycle-20261204-002421.json`
through `cycle-20261204-002754.json`. The direct-output
real-weight fixture passed in `cycle-20261204-002935.json`.

### Scheduling with the existing vocabulary head

With the original vocabulary head in both arms, grouping
newly shareable tails before the donor's first decode pass
raised mean cold decode from 33.13 to 33.77 tok/s per stream
in two opposite-order pairs. Median cold TTFT averaged
3,835 ms in the control and 3,758 ms in the trial.
Aggregate throughput was 71.08 and 70.95 tok/s.
All 24 native requests and completions matched. Both trials
used the new path once. Both controls also grouped tails
during their next ordinary prefill turn. The four replays
used `cycle-20261204-003024.json` through
`cycle-20261204-003148.json`.

A CPU affinity experiment restricted the isolated native
server to logical CPUs 5–9 and 15–19, which reported a
3.90 GHz maximum frequency. The control could use all 20
CPUs. Both arms enabled grouped prefill, the graph guard,
and both verifier fusions. All 24 native completions matched.
Mean aggregate throughput was 70.65 tok/s with all cores and
70.89 on the faster cores. Cold four-client decode fell from
34.35 to 33.43 tok/s per stream and was lower in both orders.
The engine keeps its existing affinity. The valid runs used
`cycle-20261204-003224.json` through `cycle-20261204-003348.json`.

### Qualification of the opt-in scheduler

The scheduling change is part of
`QWEN38_EXPERIMENT_GROUPED_PREFILL=1`. It requires a fresh
matching checkpoint, at least two usable tails, an empty
pending queue, and the donor as the only decoding request.
The worker retains round-robin order for the competing
prefill tails.

The release built on `807a96a` passed five Rust scheduler
tests, 25 formal configurations, and all 31 mutation checks.
The real-weight fixture matched 12,303,360 BF16 words,
including draft features and the first decode handoff.
The two loopback smoke checks passed for Responses
streaming, non-streaming, and tool calls.

The exact release matched all 78 native requests and
completions in the two prompt-length sweeps. With grouped
prefill enabled on this release, short four-client cold
decode was 33.22 tok/s per stream and cold TTFT was
3,735 ms. It launched one group before the first decode
pass. It led pinned vLLM in 41 of 42 comparisons. The
guard and projection fusions were confined to the
separate experimental builds above.

The final qualification receipts span
`cycle-20261204-003435.json` through `cycle-20261204-003643.json`.
Source patches, raw replays, and comparisons are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/grouped-prefill/`.

## 2026-12-04 Grouped Qwen cached prompt prefill

DFlash2 serving can opt into grouped projection passes with
`QWEN38_EXPERIMENT_GROUPED_PREFILL=1`. On each prefill step,
the worker can include up to three compatible final prompt
suffixes. It uses the existing prefix import rules and keeps
separate attention page tables, DeltaNet state and reference
BA shapes, draft context, and vocabulary scoring for each
request. A suffix that would create a new prompt checkpoint
uses the serial path.

The real-weight parity fixture used four captured 9,122-token
coding prompts. Three slots restored the same 9,088-token prompt
checkpoint and then evaluated their different 34-token suffixes.
All 2,234,880 prompt logits, 7,833,600 draft feature words,
and 2,234,880 next-step decode logits matched serial execution
bit for bit across three opposite-order pairs. Median time
for the three suffixes, including fixture readback but excluding
prefix restoration and the decode handoff, fell from 300.16
to 151.08 ms in the second test run.

The standalone and combined serving experiments each used
two opposite-order pairs on loopback. Each pair ran four
coding streams with three turns, temperature zero, seed 42,
and a 96-token output cap. The fixed GB10 used NVIDIA Qwen
`dbb8f445`, DFlash2 `50307d4c`, and six 262,144-position
E4M3 slots. All 48 native requests and completions matched.
Each grouped run exercised one group of three 34-token tails.
The live grouped stages took 155.16–156.07 ms, including
DFlash2 context refresh and first-token sampling.

| Short four-client metric | Serial | Grouped | Serial with guard and fusions | Grouped with guard and fusions | Pinned vLLM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aggregate tok/s | 69.07 | 70.35 | 70.27 | 71.19 | 27.67 |
| Cold decode tok/s per stream | 31.65 | 32.50 | 32.44 | 33.47 | 34.88 |
| Warm decode tok/s per stream | 21.60 | 21.48 | 21.64 | 21.92 | 15.22 |
| Cold TTFT | 3,913 ms | 3,848 ms | 3,911 ms | 3,836 ms | 13,248 ms |
| Warm TTFT | 245 ms | 259 ms | 241 ms | 242 ms | 1,514 ms |
| Cold SSE-gap p95 | 132.35 ms | 132.84 ms | 131.54 ms | 131.68 ms | 158.40 ms |
| Warm SSE-gap p95 | 132.70 ms | 132.63 ms | 132.39 ms | 131.93 ms | 1,209.37 ms |

The columns with guard and fusions use the earlier isolated
startup capture and NVFP4 gate/up and vocabulary trials,
enabled in both arms. Pinned vLLM ran matched inputs and
produced different completions. The short four-client cold
decode gap is 1.42 tok/s per stream with all three experiments.
The paired serving measurements here cover the short
four-client workload.

The final source was built against `2b1e39c`. All four Rust
scheduler tests passed, with the existing scheduler trace
conformance checker enabled. The bounded formal suite passed
25 specifications and detected all 31 expected mutations.
The final real-weight parity test matched the same BF16 words
and timed 301.03 ms serial and 151.82 ms grouped. The final
release passed the loopback Responses and tool-call smoke
and matched 12 additional native completions. That replay
exercised one three-suffix group in 154.92 ms and measured
33.45 cold tokens/s per stream without the experimental guard
and verifier fusions. This release check was a single run.

The initial parity and standalone A/B receipts span
`cycle-20261204-000705.json` through `cycle-20261204-001140.json`.
The combined receipts span `cycle-20261204-001226.json`
through `cycle-20261204-001425.json`. The final source
qualification receipts span `cycle-20261204-001554.json`
through `cycle-20261204-001711.json`. Source patches, receipts,
and raw comparisons are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/grouped-prefill/`.

## 2026-12-04 Guarded graph startup and cached-suffix projection batching

A guarded pre-capture trial used prepared short-context fork
graphs only in bursts whose peak active-plus-queued demand
was four. The peak resets when the worker becomes idle.
Other bursts used the lazy graph cache and retained normal
first-use warm-up. The trial and control shared a release
binary and used the same gate/up and vocabulary fusions,
NVIDIA Qwen `dbb8f445`, DFlash2 `50307d4c`, and six
262,144-position E4M3 slots.

Two opposite-order standalone runs used four 9,122-token
coding prompts, three turns, a 96-token cap, and temperature
zero. The guarded runs used nine and ten prepared graph
masks. All 24 native request and completion records matched.

| Short four-client metric | Lazy capture | Guarded | Pinned vLLM |
| --- | ---: | ---: | ---: |
| Aggregate tok/s | 70.39 | 69.25 | 27.67 |
| Cold decode tok/s per stream | 31.61 | 32.50 | 34.88 |
| Warm decode tok/s per stream | 21.45 | 22.47 | 15.22 |
| Cold TTFT | 3,917 ms | 3,906 ms | 13,248 ms |
| Warm TTFT | 265 ms | 264 ms | 1,514 ms |
| Cold SSE-gap p95 | 131.76 ms | 132.22 ms | 158.40 ms |
| Warm SSE-gap p95 | 131.90 ms | 131.85 ms | 1,209.37 ms |

A wider sweep matched another 78 completions and covered one,
four, and eight streams at both prompt lengths. Guarded
short four-client cold decode reached 32.96 tok/s per stream
versus 31.80 for the control. The guarded build led pinned
vLLM in 41 of 42 comparisons. The remaining comparison
was short four-client cold decode. Long eight-client warm
TTFT was 1,145 ms versus 1,064 for the control and 1,439
for vLLM. The long runs had zero prepared graph hits.
Guarded startup stays experimental. Standalone short
four-client aggregate throughput declined in both orders.

The standalone runs recorded 12 short cached prompt tails
starting at position 9,088 and ending at 9,122. Their median
time was 101.48 ms, with a range of 100.17–102.32 ms. The
timer covers the final target and draft prefill plus
first-token sampling after prefix import.

The real-weight projection probe grouped three independent
suffixes into one row batch for FP8 attention input, FP8
attention output, and the NVFP4 FFN. It reused the existing
quantization and projection APIs, with separate per-stream
inputs and a concatenated copy of those same inputs. Layer
0 and 60 are DeltaNet blocks. Layers 3 and 63 are full
attention blocks. Three synthetic BF16 inputs per shape
produced 150,220,800 identical BF16 output words across the
36 cases. These are isolated projection results.

| Three suffixes in tokens | Sum of operator medians, separate | Sum of operator medians, grouped |
| --- | ---: | ---: |
| 34, 34, 34 | 3.498 ms | 1.220 ms |
| 33, 34, 35 | 3.494 ms | 1.232 ms |
| 95, 95, 95 | 3.697 ms | 1.548 ms |

The table sums the three operator times after averaging
across the four sampled layers. Each median came from seven
opposite-order pairs of warm 14-launch CUDA graph batches,
timed through stream completion. At 102 packed rows, forcing
the wider FP8 and NVFP4 tiles matched another 62,668,800 BF16
words and left the timed sum at 1.248 ms for 34-token
suffixes. The default tiles were faster for that shape.

Scaling the short-suffix projection measurements to 64
layers estimates 146 ms of savings for three suffixes.
Recurrent state updates, attention, prefix imports, draft
context, staging copies and HTTP interleaving remain outside
this estimate. The operator result supports grouping shared
projections while preserving each request's attention and
recurrent-state execution shape. Grouped serving remains
unmeasured.

The guarded build and serving receipts span
`cycle-20261203-235317.json` through `cycle-20261203-235847.json`.
The initial projection test ran from the crate directory and
could not resolve the fixed model symlink
(`cycle-20261204-000047.json`). The harness now enters the
repository root before loading weights. The corrected build
and GPU cycles passed in `cycle-20261204-000114.json` and
`cycle-20261204-000119.json`. The staged patches, test
source, raw comparisons and receipts are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/startup-graphs/guarded/`.

## 2026-12-03 Pre-capturing short-context DFlash2 verifier graphs

Two archived four-client traces spent a combined 74.7 and
75.0 ms capturing the two-, three-, and four-slot verifier
graphs after the first client had started decoding.
Subtracting overlap with all captures that the startup
policy could prepare increases the measured cold medians
from 32.32 to 32.87 tok/s and from 31.88 to 32.51 tok/s.
These calculations hold request order, verification work,
and GPU timings fixed. Removing all prefill and capture
overlap in the same calculation gives 35.58 and 35.42
tok/s, which estimates the opportunity in both phases.

An isolated trial prepared the 15 nonempty subsets of the
first four slots with the short-context fork geometry. Draft
warm-up ran at position zero before any requests were admitted.
Target graph nodes were captured ahead of service readiness,
then ran with actual token positions and prompts
during inference. Longer-context, tree, and other mask
captures kept the lazy path. The same binary enabled the
previously measured gate/up and vocabulary fusions in both arms.

Both builds used NVIDIA Qwen `dbb8f445` and DFlash2 `50307d4c`
with six 262,144-position E4M3 slots. Each main replay ran
four streams of three coding turns with a 9,122-token first
prompt, a 96-token output cap, temperature zero, and seed 42.
The two replay pairs ran in opposite orders. All 24 native
request and completion records matched. Active SM clocks
had the same 2,405 MHz median in all four runs.

| Short four-client metric | Lazy capture | Startup capture | Pinned vLLM |
| --- | ---: | ---: | ---: |
| Aggregate tok/s | 69.32 | 71.04 | 27.67 |
| Cold decode tok/s per stream | 31.43 | 32.59 | 34.88 |
| Warm decode tok/s per stream | 22.23 | 21.68 | 15.22 |
| Cold TTFT | 3,920 ms | 3,889 ms | 13,248 ms |
| Warm TTFT | 272 ms | 263 ms | 1,514 ms |
| Cold SSE gap p95 | 131.26 ms | 131.36 ms | 158.40 ms |
| Warm SSE gap p95 | 131.57 ms | 131.79 ms | 1,209.37 ms |

Cold decode improved in both replay orders. The trial used
59–60 verification rounds versus 61–62 for lazy capture,
so the HTTP performance change also reflects scheduling and
batch composition. Startup preparation took 325–334 ms.
The total measured time in lazy captures fell from 162–163 ms
to 7 ms per replay. Time to healthy service came from coarse
polling. System memory samples included unrelated host activity.

The wider short and long sweeps matched another 78 native
completions at one, four, and eight clients. Long requests
started at 18,207 tokens. The short sweep ran the control
first. The long sweep ran startup capture first.

| Prompt and clients | Aggregate tok/s, lazy / startup | Cold decode tok/s per stream, lazy / startup | Warm TTFT, lazy / startup |
| --- | ---: | ---: | ---: |
| 9,122 and 1 | 24.14 / 24.22 | 46.03 / 45.98 | 127 / 125 ms |
| 9,122 and 4 | 68.15 / 69.93 | 31.59 / 31.75 | 294 / 297 ms |
| 9,122 and 8 | 92.95 / 92.86 | 25.63 / 24.76 | 796 / 772 ms |
| 18,207 and 1 | 16.97 / 16.99 | 45.88 / 46.31 | 149 / 148 ms |
| 18,207 and 4 | 48.73 / 49.69 | 27.17 / 28.03 | 270 / 271 ms |
| 18,207 and 8 | 69.47 / 68.58 | 21.95 / 22.61 | 1,115 / 1,501 ms |

The wider startup arm led pinned vLLM in 40 of 42
comparisons. Short four-client cold decode and long
eight-client warm TTFT were the exceptions. Pinned vLLM
replayed the matched requests and produced different
completions from native. The short eight-client cold decode
loss and the long eight-client warm TTFT increase kept
startup pre-capture experimental.

The timing reanalysis used `cycle-20261203-234351.json`.
The binary build and standalone replays used
`cycle-20261203-234326.json`, `cycle-20261203-234401.json`,
`cycle-20261203-234430.json`, `cycle-20261203-234457.json`,
and `cycle-20261203-234525.json`. The wider receipts were
`cycle-20261203-234610.json`, `cycle-20261203-234706.json`,
`cycle-20261203-234802.json`, and `cycle-20261203-234914.json`.
The patch, comparison JSON, and run outputs are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/startup-graphs/`.

## 2026-12-03 DFlash2 confidence calibration and a second draft head

The offline replay used 1,217 captured DFlash2 frames from eight
independent prompts, four short coding requests, and three long
coding turns. Each tree kept 16 candidates per depth and nine
target rows including the anchor. The additional features
measured the leading score gap, entropy, agreement among prior
rows, and next-depth candidate confidence. Eight combinations
of features and ridge penalties used leave-one-prompt-out
training on independent prompts. All short and long replays used
fits from independent prompts only.

| Replay policy | Independent rounds | Short rounds | Long rounds |
| --- | ---: | ---: | ---: |
| Standard fork | 170 | 87 | 53 |
| Existing rank-aware tree | 159 | 83 | 50 |
| Context model selected on independent rounds | 159 | 83 | 50 |
| Lookahead model selected on independent log loss | 160 | 83 | 50 |
| Existing rank-aware tree with early-commit oracle | 155 | 80 | 49 |

The best fit by independent round count reduced mean per-trajectory
short-prompt log loss from 0.685 to 0.679 and kept the same short
round count. The early-commit oracle can shorten the already
verified prefix with knowledge of future capture frames. Its
80 short rounds bound this strategy for the fixed reference
tree and captured frames.

The pinned NVIDIA checkpoint
`dbb8f445b3145f8a4c18ddc769f032d57d32867c` contains one
multi-token prediction (MTP) layer with 15 BF16 tensors. The
vLLM implementation separately normalizes the next token
embedding and prior target hidden state, concatenates them,
applies the MTP projection and full-attention decoder layer,
then scores with the shared vocabulary head.
[vLLM Qwen MTP implementation](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py)

An oracle that concentrated the draft tree on the correct first
token whenever present in the existing shortlist reduced the
independent, short, and long totals to 146, 78, and 46 rounds.
An oracle that intervened only when the top draft token was
wrong reached 147, 80, and 47. Both policies use future tokens
in the offline replay. The measurements describe the value of
first-token information within the existing DFlash2 shortlist.

The GB10 probe loaded the eight actual BF16 MTP matrices
(849,346,560 bytes) read-only from the pinned checkpoint. It
timed their BF16-input, FP32-accumulation, BF16-output cuBLAS
projections in a captured graph. Median graph times were
3.683, 3.700, and 3.712 ms for one, four, and eight rows across
nine 16-launch samples each. The standalone timing graph used
synthetic activations. It omits attention, normalization, cache
maintenance, and vocabulary scoring. MTP token accuracy and
serving throughput remain unmeasured.

In a fixed-cost model using the prior 121.19 ms four-client
verifier graph, the native short rate of 31.57 tok/s would need
a 9.49% time reduction to reach vLLM's 34.88 tok/s. Replacing
87 independent fork rounds with 78 oracle rounds permits
about 1.16 ms of extra work per graph. Adding the measured
3.70 ms for the projections alone gives a modeled 7.61%
reduction. This model excludes admission and interleaving.
An always-on secondary MTP pass was rejected for this gap.

The offline and GPU cycles were `cycle-20261203-233636.json`,
`cycle-20261203-233832.json`, `cycle-20261203-233930.json`,
and `cycle-20261203-233932.json`. Full outputs are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/lookahead-calibration/`.

## 2026-12-03 Target FP8 weight traffic

A read-only scan of NVIDIA Qwen `dbb8f445b3145f8a4c18ddc769f032d57d32867c`
covered all 208 stored E4M3 target attention projection
matrices, totaling 7,214,202,880 bytes across three shards. The
weighted mean per-tensor symbol entropy was 6.505 bits per
weight. Per-tensor dictionaries of 63 and 127 codes covered
85.253% and 98.680% of the weights. A contiguous band of eight
exponents covered 46.273% of 64-value tiles and 19.204% of
128-value tiles. These counts describe the checkpoint bytes
before runtime projection-specific normalization or repacking.

A CUDA 13.0.88 probe on GB10 compared a dense read against a
lossless packed read. Each 128-value tile used 124 dictionary
codes and up to four literal escape bytes. Tiles with more
than four outliers retained all raw bytes. Storage totals
include the four-byte tile headers and 496-byte dictionary.
CUDA rebuilt every byte in the two real tensors and matched
the dense reference checksums. Both tensors exceeded the 24
MiB L2. Each of seven opposite-order pairs warmed the kernel
once, then timed 40 weight reads using CUDA events.

| Target tensor | Dense bytes | Packed bytes | Dense median | Packed median |
| --- | ---: | ---: | ---: | ---: |
| Layer 0 DeltaNet QKV | 52,428,800 | 49,408,072 | 0.234 ms | 0.282 ms |
| Layer 63 attention Q | 62,914,560 | 59,364,316 | 0.278 ms | 0.316 ms |

The layout cut storage by 5.6–5.8% and increased GPU read
time by 13.7–20.4%. The packed kernel used 32 registers per
thread and 496 bytes of shared memory. The dense kernel
used 40 registers. PTXAS reported zero spills in both. The
test measured read and reconstruction time. Matrix
multiplication and HTTP serving remain unmeasured for this
format. The dictionary was rejected for target decode.

The earlier 36-row four-client graph spent 32.97 ms in target
FP8 projection kernels and approximately 42.30 ms in target
NVFP4 FFN kernels, excluding vocabulary projection. The FFN
checkpoint contains 9,625,927,680 bytes of weight and block
scale tensors. Assuming one read of each checkpoint weight
and scale per graph gives an effective rate of 219 GB/s
for FP8 and 228 GB/s for NVFP4 FFN. These estimates divide
checkpoint bytes by kernel time. Hardware DRAM counters
remain unavailable. If both phases reached the 232 GB/s
measured by the earlier dense BF16 read-only probe, their
combined time would fall by about 2.6 ms. This projection
favors reducing verifier rounds or bytes read over another
same-traffic tile layout for the short four-client gap.

Five bounded cycles completed successfully: scan build
`cycle-20261203-233008.json`, scan `cycle-20261203-233009.json`,
CUDA build `cycle-20261203-233211.json`, layer 0
`cycle-20261203-233213.json`, and layer 63
`cycle-20261203-233214.json`. Full outputs are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/lossless-target-fp8/`.

## 2026-12-03 Lossless DFlash2 BF16 weight packing

The draft checkpoint at revision
`50307d4c4cde6860d4eee73e2547cd786fe8e8a4` has 35 BF16 attention
and FFN projection matrices across five layers. A read-only scan
covered 1,599,078,400 values in those matrices. The file occupies
3.85 GB and the scanned matrices occupy 3.20 GB. The 15 most
frequent exponents in each matrix covered 99.979% of its values
when aggregated across matrices.

In 98.710% of the 256-value tiles, the smallest and largest
exponents were at most 15 apart. Each eligible tile stores sign
and mantissa bytes, four-bit exponent deltas, and a four-byte
header containing an exponent base and a payload offset. The
other tiles retain raw BF16 bits. Across the scanned matrices
this layout occupies 2,433,915,008 bytes, including the headers,
a 23.90% reduction. The checkpoint files were opened read-only.

The CUDA 13.0.88 probe compiled for `sm_121a`. It reconstructed
every bit of each selected tensor on the GB10, compared the
dense results with the original weights, and matched integer
checksums for the timed read kernels. Each tensor exceeded the
24 MiB L2. The timed kernels read and reduced weights without
writing a dense tensor. The first pass of each sample was a
warm-up and seven pairs alternated execution order. Each sample
averaged 20 reads using CUDA events.

| Draft BF16 tensor | Original bytes | Packed bytes | Original read | Packed read |
| --- | ---: | ---: | ---: | ---: |
| Layer 0 gate | 178,257,920 | 135,683,072 | 0.769 ms | 0.740 ms |
| Layer 4 down | 178,257,920 | 135,657,856 | 0.773 ms | 0.745 ms |

The median read time fell by 3.6–3.9%. The packed read used 28
registers per thread, compared with 14 in the original read.
PTXAS reported zero spill loads and stores in both. The timed
probe measured reads and integer reconstruction. BF16 matrix
multiplication, logits, and serving throughput remain unmeasured
for this layout.

The prior 36-row profile spent 20.12 ms of a 121.19 ms verifier
graph in the draft. Even if all draft work sped up by the full
23.90% storage reduction, that graph would save about 4.8 ms.
Closing the measured short four-client cold decode gap from
31.57 to 34.88 tok/s requires about 9.5% less per-token time
at fixed acceptance. Prioritize the target verifier, which
accounted for 101.04 ms of this graph, and keep packing available
for future residency experiments.

The scan, build, and GPU probe used five successful bounded
cycles: `cycle-20261203-232330.json`,
`cycle-20261203-232331.json`, `cycle-20261203-232704.json`,
`cycle-20261203-232706.json`, and `cycle-20261203-232708.json`.
Full outputs are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/lossless-bf16/`.

## 2026-12-03 Fused NVFP4 gate/up layout and tile sizes

The layout screen compared the existing gate/up packing with two
variants that group 64 gate columns beside the corresponding 64 up
columns. One variant also pre-swizzles the values for the shared-memory
load. All variants retained the packed weight and scale bytes while
changing their placement. Each used the same device allocation and
packed the gate and up partitions separately. The screen alternated
variant order after read-only L2 eviction and after an immediate replay.

Both layouts matched the dense BF16 output and the fused down-input
values and scales. The screen compared 630,252,288 bytes across 26
row-count and cache-state cases, including positive, negative, and
zero projection scales.

| Shape, immediate replay | Existing packing | Paired | Paired and pre-swizzled |
| --- | ---: | ---: | ---: |
| 36 rows, fused | 433.10 µs | 432.98 µs | 432.02 µs |
| 54 rows, fused | 434.18 µs | 434.74 µs | 433.66 µs |
| 512 rows, dense | 706.54 µs | 1,003.52 µs | 989.18 µs |

The fused timings were within 0.5% of the original layout across
the six row counts and both cache states. The corresponding dense
fallbacks took about 40% longer at 512 rows, so the trial retained the
existing packing. The build and timing receipts are
`cycle-20261203-230609.json` and `cycle-20261203-230613.json`.

The tile screen held the original packing constant and compared
five dispatches varying CTA rows, warp rows, and output columns.
The six fused schedules matched the separate projection and
quantization on 70,854,912 packed value and scale bytes. No variant
improved the 36-row median in either cache state. At 54 rows, the
64-column, 56-row CTA with eight rows per warp moved the median
from 434.02 to 431.46 µs after read-only eviction and from 435.04 to
432.50 µs on immediate replay. The kernel-only gain was about 0.6%.
That variant used 62 registers per thread and 17,280 bytes of
shared memory, versus 124 and 27,648 in the existing geometry.
Both compiled with zero spills. The combined serving trial kept
the existing tile geometry. The
tile-screen receipts are `cycle-20261203-230734.json` and
`cycle-20261203-230738.json`.

### Combining the two epilogues

One trial binary enabled the previously tested gate/up quantization
and greedy vocabulary reduction together. The fork and opt-in
single-request tree both used the fusions at supported row counts.
Both comparison arms used `--dflash2-tree` so they shared the
same tree admission and proposal logic.

The 36- and 54-row fixtures matched 22,348,800 BF16 verifier
logits, 2,483,200 continuation logits, and all 90 greedy token
selections. With dense selection, the fused gate/up path
reduced median device graph time from 100.061 to 99.316 ms at
36 rows and from 112.368 to 111.287 ms at 54 rows. In separate
timed graphs with gate/up fusion active in both arms, fusing
greedy selection reduced the median from 99.403 to 99.232 ms
and from 111.561 to 111.128 ms. Each comparison used 16
opposite-order pairs. The packed fixture receipts are
`cycle-20261203-231101.json` and `cycle-20261203-231121.json`.

With gate/up fusion active, the 21-node tree matched 15,644,160
verifier logits and the same number of continuation logits
against independent paths at prefix lengths 9,122, 18,207,
and 32,767. This used the dense output to compare every BF16 word.
The tree fixture and release build receipts are
`cycle-20261203-231144.json` and `cycle-20261203-231242.json`.

Two opposite-order short sweeps matched 78 native completions
at one, four, and eight clients. Both used the NVIDIA Qwen
`dbb8f445` target, DFlash2 `50307d4c`, E4M3 KV, and six
262,144-token slots. Each client made three turns from 9,122
initial tokens with temperature zero, seed 42, and a 96-token cap.

| Clients | Aggregate tok/s, control / trial / vLLM | Cold decode tok/s per stream, control / trial / vLLM | Warm decode tok/s per stream, control / trial |
| ---: | ---: | ---: | ---: |
| 1 | 24.07 / 24.18 / 14.30 | 45.81 / 46.03 / 44.20 | 33.52 / 33.68 |
| 4 | 69.00 / 69.09 / 27.67 | 31.14 / 31.57 / 34.88 | 21.51 / 21.70 |
| 8 | 94.65 / 95.70 / 29.78 | 24.65 / 24.56 / 14.78 | 20.95 / 20.05 |

The one- and four-client cold rates improved in both replay
orders. Short eight-client warm SSE-gap p95 averaged 172.77 ms
in the trial and 152.19 ms in the control. Pinned vLLM received
the matched requests and generated different completions. The
short receipts span `cycle-20261203-231300.json` through
`cycle-20261203-231547.json`.

The 18,207-token sweep ran the trial first and matched another
39 native completions.

| Clients | Aggregate tok/s, control / trial / vLLM | Cold decode tok/s per stream, control / trial / vLLM | Warm decode tok/s per stream, control / trial |
| ---: | ---: | ---: | ---: |
| 1 | 16.94 / 16.91 / 10.81 | 45.81 / 46.00 / 43.05 | 38.83 / 38.92 |
| 4 | 49.15 / 48.66 / 19.92 | 28.24 / 27.17 / 24.65 | 24.63 / 25.02 |
| 8 | 68.68 / 70.17 / 29.72 | 22.33 / 23.08 / 14.40 | 15.24 / 18.27 |

Warm TTFT at eight long clients moved from 1,003 to 1,321 ms,
and warm SSE-gap p95 moved from 284 to 245 ms. The longer
four-client run lost cold decode throughput. Alongside the
short eight-client warm regression, this kept the combined
build experimental. The long serving receipts are
`cycle-20261203-231643.json` and `cycle-20261203-231754.json`.

Across the six workload cells, the trial led pinned vLLM on 41
of 42 comparisons for aggregate throughput, cold and warm TTFT,
cold and warm decode, and cold and warm SSE p95. The remaining
cell was short four-client cold decode, at 31.57 versus 34.88
tok/s per stream. This count covers the matched coding replay
matrix.

An Nsight Systems pair matched another 15 native completions.
For both verifier shapes, a typical trial graph ran 64 fused
gate/up projections and one fused vocabulary projection.
Gate/up used 124 registers per thread and the vocabulary
projection used 128. The trace recorded zero local bytes per
thread in the fused gate/up kernel.

| Target rows | Complete graphs, control / trial | Whole graph median, control / trial | Target phase median, control / trial |
| ---: | ---: | ---: | ---: |
| 21 | 59 / 59 | 106.73 / 106.52 ms | 88.88 / 88.42 ms |
| 36 | 22 / 24 | 121.92 / 121.19 ms | 101.72 / 101.04 ms |

At 36 rows the median summed gate/up time moved from 28.31 to
27.96 ms. The vocabulary projection moved from 3.05 to 2.96 ms,
and the subsequent token reduction moved from 70.54 to 4.54 µs.
Hardware stall, active-warp, and DRAM bandwidth counters were
outside the trace. Receipts span `cycle-20261203-231927.json`
through `cycle-20261203-232047.json`. Postflight found no GPU
compute process. The source patches, raw timings, and binary
fingerprints are under
`shortlist-study/packed-verifier-stack/paired-gate-layout/` in the
resident-admission experiment.

## 2026-12-03 Fused NVFP4 verifier epilogues

### Greedy vocabulary reduction

The NVFP4 target-head experiment reduced the existing rounded
BF16 scores inside each 128-column projection tile. A second CUDA
kernel reduced the per-tile maxima into token IDs. Both variants
keep the stable lowest-token tie break and ignore NaNs and
negative infinity the same way as the dense sampler. The register
variant reduces accumulator fragments before their tile-wide
write. The shared variant first writes the rounded BF16 values
to shared memory. Both preserve the projection arithmetic.

The operator screen used the full 248,320 by 5,120 vocabulary
projection at 18, 21, 27, 36, 45, and 54 rows. It alternated
variant order after read-only L2 eviction and immediate replay.
The two fused variants matched all 3,360 token checks including
signed-zero, infinite, and cross-tile ties.

| Target rows | Cache state | Dense head and argmax | Shared reduction | Register reduction |
| ---: | --- | ---: | ---: | ---: |
| 36 | Read-only eviction | 3.200 ms | 3.028 ms | 3.026 ms |
| 36 | Immediate replay | 3.195 ms | 3.018 ms | 3.022 ms |
| 54 | Read-only eviction | 3.289 ms | 3.050 ms | 3.046 ms |
| 54 | Immediate replay | 3.289 ms | 3.043 ms | 3.044 ms |

PTXAS used 128 registers per thread for both fused variants
versus 126 for the control, with 27,648 shared bytes and zero
spills for all three. At 36 rows the register variant writes
279,360 bytes of partial scores. The dense path writes 17,879,040.
Both counts follow from the global buffer geometry. Physical
DRAM traffic was outside the measurement. The serving trial
uses the register variant for the fixed nine-row
fork batches above 16 rows. The operator build and timing
receipts are `cycle-20261203-222845.json` and
`cycle-20261203-222849.json`.

The real-weight test matched all 90 sampled IDs across four-
and six-request verifier shapes. For each shape it timed the
full target graph, including the final selection, in 16
opposite-order pairs. The 36-row median moved from 100.175
to 100.048 ms, with the fused graph faster in 10 pairs.
The 54-row median moved from 112.485 to 112.202 ms, with
the fused graph faster in 13 pairs. The dense fixtures also
matched independent-path logits and post-commit continuations.
Real-weight receipts are `cycle-20261203-223135.json` and
`cycle-20261203-223152.json`.

Two opposite-order HTTP pairs matched all 30 native completions
on the 9,122-token, three-turn coding workload. Both arms used
NVIDIA Qwen `dbb8f445`, DFlash2 `50307d4c`, E4M3 KV, six
262,144-token slots, temperature zero, seed 42, and a 96-token cap.
The one-client run uses the dense path in both arms.

| Clients | Aggregate tok/s, control / trial | Cold decode tok/s per stream, control / trial / vLLM | Warm decode tok/s per stream, control / trial |
| ---: | ---: | ---: | ---: |
| 1 | 22.11 / 22.10 | 40.99 / 41.01 / 44.20 | 28.45 / 28.45 |
| 4 | 68.66 / 68.96 | 31.55 / 31.84 / 34.88 | 21.76 / 21.48 |

The four-client cold result improved in one replay order and
regressed in the other. Warm median TTFT averaged 297 ms in
the trial and 266 ms in the control. The fused head stayed
experimental. Pinned vLLM received matched requests and returned
different completions. Replay receipts span
`cycle-20261203-223229.json` through `cycle-20261203-223422.json`.

### Fused gate/up projection and SwiGLU quantization

The feed-forward trial pairs 64 gate columns and the corresponding
64 up columns inside each CUDA block. It retains the same packed
weights and rounds the projected values, SiLU result, and multiply
to BF16 at the original boundaries. The epilogue emits the packed
input values and scales for the down projection. Its destination
is separate from the gate/up activation input.

The operator matched 11,809,152 packed values and scale bytes
across six row counts, read-only L2 eviction and immediate
replay, and positive, negative, and zero projection scales.

| Target rows | Cache state | Separate projection and quantization | Fused |
| ---: | --- | ---: | ---: |
| 36 | Read-only eviction | 450.38 µs | 434.02 µs |
| 36 | Immediate replay | 458.66 µs | 436.50 µs |
| 54 | Read-only eviction | 457.57 µs | 437.09 µs |
| 54 | Immediate replay | 466.93 µs | 437.06 µs |

The fused projection compiled with 124 registers per thread
versus 126, zero spills, and 27,648 shared bytes in both builds.
The verifier-only trial uses it for packed shapes above 16 rows.
At 36 rows the intermediate accounts for 5,013,504 logical buffer
bytes per layer across the write and subsequent read. The fused
epilogue uses shared memory for that intermediate. Physical DRAM
traffic was outside the measurement.
Operator receipts are `cycle-20261203-223511.json` and
`cycle-20261203-223515.json`.

The real-weight fixtures matched 22,348,800 BF16 verifier logits
and 2,483,200 continuation logits across 36- and 54-row batches.
Median target graph time moved from 99.955 to 99.479 ms at
36 rows and from 112.449 to 111.300 ms at 54 rows. The fused
path was faster in 12 of 16 and 16 of 16 opposite-order pairs,
respectively. The real-weight receipts are
`cycle-20261203-225014.json` and `cycle-20261203-225032.json`.

Two opposite-order short serving pairs matched all 30 native
completions. The 9,122-token workload used the same target and
draft checkpoint, six E4M3 slots, three turns, and 96-token caps
as in the vocabulary experiment. The one-client ordinary fork
kept its existing feed-forward projection and quantization.

| Clients | Aggregate tok/s, control / trial | Cold decode tok/s per stream, control / trial / vLLM | Warm decode tok/s per stream, control / trial |
| ---: | ---: | ---: | ---: |
| 1 | 22.11 / 22.11 | 41.02 / 41.00 / 44.20 | 28.48 / 28.45 |
| 4 | 69.25 / 68.43 | 31.22 / 32.36 / 34.88 | 21.79 / 22.05 |

Four-client cold decode improved in both pairs and aggregate
throughput fell in both. The controls used 61 verifier rounds
in each replay. The trials used 64 and 62. Median warm TTFT
averaged 324 ms for the control and 245 ms for the fusion. The short serving
receipts span `cycle-20261203-225107.json` through
`cycle-20261203-225300.json`.

The eight-client short pair and the one-, four-, and eight-client
long sweep matched another 63 native completions. The long
workload started at 18,207 tokens. The short eight-client pair ran
control first, and the long sweep ran the fused arm first.

| First prompt / clients | Aggregate tok/s, control / trial / vLLM | Cold decode tok/s per stream, control / trial / vLLM | Warm decode tok/s per stream, control / trial |
| --- | ---: | ---: | ---: |
| 9,122 / 8 | 96.41 / 94.84 / 29.78 | 24.39 / 24.20 / 14.78 | 19.40 / 20.03 |
| 18,207 / 1 | 15.94 / 15.95 / 10.81 | 39.36 / 39.52 / 43.05 | 32.96 / 33.08 |
| 18,207 / 4 | 48.58 / 48.73 / 19.92 | 27.76 / 27.71 / 24.65 | 25.01 / 24.21 |
| 18,207 / 8 | 70.43 / 70.20 / 29.72 | 21.77 / 22.21 / 14.40 | 15.07 / 15.49 |

The short eight-client warm SSE-gap p95 rose from 151.96 to
202.77 ms. The short cold decode gain at four clients came with
lower aggregate throughput, and the long results were mixed.
The feed-forward fusion stayed experimental. Wider receipts
span `cycle-20261203-225349.json` through
`cycle-20261203-225607.json`. GPU stall, active-warp, and bandwidth
counters were outside both epilogue experiments. Postflight found
no GPU compute processes. The trial source, timings, receipts, and
binary fingerprints are under
`shortlist-study/packed-verifier-stack/vocab-epilogue/` in the
resident-admission experiment.

## 2026-12-03 Cold decode scheduling and finishing peers

The isolated build traced client SSE emissions and host worker stages
on the same Spark clock. Its priority policy allowed at most two
consecutive decode steps before serving a pending locally cached
prefill. It required all active cold requests to be ready for greedy
decode, one with at most 16 output tokens left, and no cached
request already decoding. A separate policy allowed a finishing
peer to remain in a speculative batch if all ready requests were
cold and another ready request could use multiple output tokens.
The same binary tested the standard worker, each policy separately,
and the two together.

The target was NVIDIA Qwen `dbb8f445` with DFlash2 `50307d4c`,
E4M3 KV, and six 262,144-token slots on the fixed GB10. All
replays used four clients with 9,122-token initial inputs,
three coding turns, a 96-token cap, temperature zero, and seed 42.
The priority eligibility unit test passed in
`cycle-20261203-221506.json` and the release build in
`cycle-20261203-221549.json`.

In the first control, wall-clock overlap with locally cached
prefill ranged from zero to 355 ms among cold streams. Subtracting
that overlap from each stream's measured decode interval would
raise median cold decode from 32.32 to 32.92 tok/s. This is an
arithmetic sensitivity check. It holds verifier work and batch
composition fixed and omits any effects of moving the prefill.
Subtracting all prefill overlap produced 34.79 and 34.61 tok/s
for the two controls, still below the pinned vLLM rate of 34.88.
Verification host spans overlapped a median 88–89% of the
cold decode intervals. These spans include graph capture and
waiting for GPU completion.

All eight three-turn replays matched native requests and completions.
The priority-only runs deferred two prefill steps each. The combined
runs deferred one and two. The cold-only finishing-peer condition
never triggered under either policy that enabled it. Consequently,
the results in that arm measure run-to-run variation in the standard
execution path.

| Four-client policy | Aggregate tok/s | Cold / warm decode tok/s per stream | Cold / warm TTFT | Cold / warm SSE-gap p95 |
| --- | ---: | ---: | ---: | ---: |
| Standard | 68.10 | 32.10 / 21.86 | 3,915 / 269 ms | 132.55 / 133.00 ms |
| Cold decode priority | 67.60 | 31.81 / 22.03 | 3,921 / 294 ms | 132.76 / 133.05 ms |
| Finishing peer with all requests cold | 69.76 | 31.88 / 21.30 | 3,927 / 245 ms | 132.66 / 133.14 ms |
| Combined | 68.91 | 31.51 / 22.03 | 3,923 / 354 ms | 132.78 / 132.97 ms |
| Pinned vLLM | 27.67 | 34.88 / 15.22 | 13,248 / 1,514 ms | 158.40 / 1,209.37 ms |

Cold decode priority slowed the target metric in both replay
orders. The pinned provider used matched requests and returned
different completions. The eight replay receipts span
`cycle-20261203-221606.json` through `cycle-20261203-221920.json`.

### Finishing peers in mixed batches

The second build allows an otherwise eligible finishing peer
to participate if at least one cold request can still use
several speculative tokens. An entirely cached batch keeps the
standard rule. The trace records both eligible and selected
batches to distinguish phase timing changes from policy hits.

Two opposite-order pairs matched all 24 native completions.
The first trial encountered an entirely cached finishing batch
and kept the standard rule. The reverse-order trial used the
new path once, with one finishing request, one cold request
continuing, and one cached request continuing. The standard
arm recorded an eligible mixed batch in each order.

| Four-client policy | Aggregate tok/s | Cold / warm decode tok/s per stream | Cold / warm TTFT | Cold / warm SSE-gap p95 |
| --- | ---: | ---: | ---: | ---: |
| Standard | 68.90 | 31.51 / 21.66 | 3,919 / 266 ms | 132.63 / 133.04 ms |
| Finishing peer with a cold request continuing | 69.69 | 31.47 / 21.70 | 3,923 / 272 ms | 132.67 / 132.59 ms |
| Pinned vLLM | 27.67 | 34.88 / 15.22 | 13,248 / 1,514 ms | 158.40 / 1,209.37 ms |

The slowest cold stream reached 26.18 rather than 25.34 tok/s
in the pair with a hit, while the median cold decode rate fell
slightly. Only one trial hit the new path, so the results do not
establish a repeatable gain for slow streams. The signed runtime
kept the standard scheduler. The unit and build receipts are
`cycle-20261203-222023.json` and `cycle-20261203-222105.json`.
Replay receipts span `cycle-20261203-222123.json` through
`cycle-20261203-222249.json`. Hardware stall and bandwidth counters
were outside the host trace. Postflight found no GPU compute
processes. The patches, timing records, and receipts are under
`shortlist-study/packed-verifier-stack/cold-drain-priority/` in the
resident-admission experiment.

## 2026-12-03 Rank-aware nine-row DFlash2 tree

The offline replay used 1,217 recorded draft frames from 15 native
greedy trajectories. One held-out prompt duplicated a matched
benchmark input and was removed. Eight nonbenchmark trajectories
provided leave-one-prompt-out predictions and model selection.
The four short and three long benchmark trajectories were replayed
with coefficients fitted on the eight nonbenchmark trajectories.

The fitted tree combines the transition score, candidate's
unconditional vocabulary rank, and mean transition score across
the predecessor shortlist. It retains 16 candidate IDs per position
and nine target rows per request, including the anchor. On short
prompts, conditional log loss for included targets fell from 0.712
to 0.682. The table counts per-request verifier rounds before GPU
execution cost and serving interleaving.

| Nine-row policy | Nonbenchmark | Short | Long |
| --- | ---: | ---: | ---: |
| Standard fork | 170 | 87 | 53 |
| Fixed joint fork | 172 | 83 | 50 |
| Fixed tree | 162 | 86 | 49 |
| Fitted rank-aware tree | 159 | 83 | 50 |
| Rank-aware tree with online verification feedback | 157 | 83 | 48 |
| Rank-aware tree with exact prompt lookup | 157 | 83 | 50 |
| Rank-aware tree reusing preceding draft predictions | 156 | 83 | 50 |
| Shortest-path oracle with known target continuation | 103 | 56 | 31 |

The oracle uses the same shortlist and row budget and has access to
the target continuation. It gives a lower bound on this fixed
capture. In the four short cases, the correct next token was
outside the shortlist at four of 380 candidate anchor positions.

The shared-row simulation held the total at nine rows per active
request while assigning variable sizes. It selected a minimum of
eight rows and allocated extras by predicted marginal probability.
Across 15 overlapping four-request nonbenchmark groups, the mean
median finish moved from 22.33 to 22.17 rounds against the fitted
fixed-size tree. Mean last finish rose from 28.40 to 28.93. The
short matched group stayed at 20.5 median rounds and 24 last-finish
rounds. This offline simulation starts the requests together and
omits GPU time, admission, and prefill.

The four bounded offline receipts are `cycle-20261203-215333.json`,
`cycle-20261203-215516.json`, `cycle-20261203-215616.json`, and
`cycle-20261203-215711.json`.

The Spark trial applied the fitted nine-row tree only when exactly
four ready requests occupied the worker. It compared a CUDA build
from `3687b44` plus the trial patch against the standard fork in
the same binary. In the real-weight fixture at 9,122 tokens, every
one of 8,939,520 verifier logits and 993,280 continuation logits
matched independent paths. Across six opposite-order pairs, the
target graph median was 103.41 ms for the tree and 100.50 ms for
the fork. The four exact coding trajectories also matched through
18 tree rounds, ending when the first reached its output cap.
The fixture receipts are `cycle-20261203-220021.json` and
`cycle-20261203-220039.json`.

Two opposite-order four-client HTTP pairs matched all 24 native
completions. The target was NVIDIA Qwen `dbb8f445` with DFlash2
`50307d4c`, E4M3 KV, and six 262,144-token slots. The short coding
replay started at 9,122 tokens and used three turns, a 96-token cap,
temperature zero, and seed 42. Median active GPU clocks were
2,405–2,411 MHz. Each trial used 59 verifier rounds, including
43–44 tree rounds, versus 61–62 standard fork rounds.

| Four-client build | Aggregate tok/s | Cold / warm decode tok/s per stream | Cold / warm SSE-gap p95 |
| --- | ---: | ---: | ---: |
| Standard fork | 68.96 | 31.32 / 21.42 | 132.91 / 132.32 ms |
| Rank-aware tree | 69.99 | 29.76 / 23.87 | 136.05 / 136.17 ms |
| Pinned vLLM | 27.67 | 34.88 / 15.22 | 158.40 / 1,209.37 ms |

The trial improved aggregate and warm decode throughput in both
replay orders. Cold decode and event gaps regressed in both.
Pinned vLLM used matched requests and returned different
completions. The serving receipts span
`cycle-20261203-220122.json` through `cycle-20261203-220245.json`.

### Local prefix at admission

The guarded build enabled the tree only when all four requests
already had at least one locally reusable 2,048-token prefill chunk
when admitted. A later prefix import could improve cache reuse
without enabling the tree for that request. The unit test exercised
both paths. With the guard enabled, a fresh single-turn four-client
replay emitted 96 tokens per client, used 15 four-request verifier
rounds, and recorded zero tree rounds. The unit, build, and cold-only
receipts are `cycle-20261203-220531.json`,
`cycle-20261203-220615.json`, and `cycle-20261203-220722.json`.
The initial cold-harness run failed to import its helper. The retry
used the same verified binary and the correct module path.

Two further opposite-order pairs matched all 24 native completions.
The guarded trial used 22–23 tree rounds and 58 total verifier
rounds per replay. Active GPU clock medians matched within each pair.
Values below are the means of the two runs per arm.

| Four-client build | Aggregate tok/s | Cold / warm decode tok/s per stream | Cold / warm TTFT | Cold / warm SSE-gap p95 |
| --- | ---: | ---: | ---: | ---: |
| Standard fork | 68.82 | 31.62 / 21.05 | 3,914 / 246 ms | 133.04 / 133.26 ms |
| Tree with local-prefix guard | 70.92 | 31.36 / 22.85 | 3,915 / 246 ms | 132.55 / 135.90 ms |
| Pinned vLLM | 27.67 | 34.88 / 15.22 | 13,248 / 1,514 ms | 158.40 / 1,209.37 ms |

The guarded tree improved aggregate and warm decode throughput in
both orders. Cold decode remained below the control and pinned
vLLM. Warm SSE-gap p95 rose in both orders, so the guarded tree
stayed experimental. Register, spill, stall, and achieved bandwidth
counters were outside the trial. Guarded replay receipts span
`cycle-20261203-220745.json` through `cycle-20261203-220910.json`.
Postflight found zero GPU compute processes.

A separate offline simulation skipped a complete draft phase only
when every active request had sufficient probability mass in its
previous draft. The threshold selected from the 15 overlapping
nonbenchmark groups skipped no rounds across the four short
benchmark requests. The normalized model credited 20 ms of every
123 ms round to the draft and omitted admission and prefill.
Its receipt is `cycle-20261203-220939.json`.

The screen code, trial source patches, validation results, clock
samples, and binary fingerprints are in
`shortlist-study/packed-verifier-stack/rank-conditioned-planner/`
under the resident-admission experiment.

## 2026-12-03 Projection operand lifetimes

The operator screen moved either weight or activation fragment loads into
the inner matrix multiply loop. Each accumulator kept the same input
order and precision. Both schedules matched every BF16 word in 60 cases
with 18, 27, 36, 45, and 54 rows. The screen reused the same packed
weight allocation and alternated variant order after a read-only L2
eviction and an immediate replay. It compared 233,349,120 output words
across the two alternatives.

| NVFP4 operator | Rows | Read-only eviction, control / weight-first | Immediate replay, control / weight-first |
| --- | ---: | ---: | ---: |
| Gate/up | 36 | 407.36 / 393.06 µs | 409.44 / 402.29 µs |
| Gate/up | 54 | 410.03 / 393.06 µs | 417.63 / 405.34 µs |

The weight-first NVFP4 kernel used 77 registers per thread versus
126 for the control, with 27,648 shared bytes and zero spills in both.
It slowed the down projection by 10.2–15.8% across the displayed
row counts and cache states. The FP8 kernel used 106 registers per
thread versus 104, with zero spills, and gains varied by projection
and cache state. The serving trial therefore applies weight-first
ordering only to the NVFP4 gate/up projection at 36 and 54 rows.
The screen receipts are `cycle-20261203-214225.json` and
`cycle-20261203-214228.json`.

Both real-weight branches matched all 22,348,800 verifier logits
and 2,483,200 continuation logits after mixed commits. Median
device time across 16 opposite-order pairs increased from
100.232 to 100.567 ms at 36 rows and from 112.558 to 112.880 ms
at 54 rows. The trial was faster in three and five of the 16
paired samples, respectively. The real-weight receipts are
`cycle-20261203-214447.json` and `cycle-20261203-214504.json`.

Two opposite-order serving pairs used the same binary and matched
all 30 native completions. Both arms used NVIDIA Qwen `dbb8f445`,
DFlash2 `50307d4c`, E4M3 KV, and six 262,144-token slots. Each replay
ran three turns at 9,122 initial tokens with a 96-token cap,
temperature zero, and seed 42.

| Clients | Aggregate tok/s, control / trial | Cold decode tok/s per stream, control / trial / vLLM | Warm decode tok/s per stream, control / trial |
| ---: | ---: | ---: | ---: |
| 1 | 22.09 / 22.12 | 40.96 / 40.95 / 44.20 | 28.42 / 28.42 |
| 4 | 69.11 / 69.12 | 31.14 / 31.38 / 34.88 | 21.32 / 21.22 |

Four-client cold decode regressed in the first pair and improved in
the reverse-order pair. Pinning the experimental kernel to the
isolated operator's winning shape did not yield a repeatable
serving improvement. The signed runtime retains the current kernel.
The replay receipts span `cycle-20261203-214650.json` through
`cycle-20261203-214842.json`. The earlier launch at
`cycle-20261203-214554.json` could not find the telemetry wrapper
and exited before starting a server.

The Nsight Systems pair matched another 12 completions. It captured
22 complete 36-row control graphs and 24 trial graphs. All 64 gate/up
launches per trial graph used the 77-register kernel. Median summed
gate/up time increased from 28.38 to 28.66 ms, and median graph time
increased from 122.42 to 123.11 ms. The projection slowdown was
visible inside the graph even with the lower register count.
The trace measures elapsed kernel time and reported resources.
Hardware stall, active-warp, and memory-bandwidth counters were
outside this capture. Trace and export receipts span
`cycle-20261203-214920.json` through `cycle-20261203-215022.json`.
Postflight found no remaining GPU compute process.

Source, raw outputs, clock samples, and receipts are in
`shortlist-study/packed-verifier-stack/operand-lifetime/` under
the resident-admission experiment.

## 2026-12-03 Opt-in DFlash2 tree serving

`serve --nvfp4 --dflash2 --dflash2-tree` enables a 21-node single-request
verifier. The extra KV shadow pages and verifier workspace are reserved
only with the flag. The worker uses the standard fork if requests overlap,
for two seconds after the overlapping workload goes idle, and above a
32,768-token prefix. All six test slots retained their 262,144-token
capacity. The loopback health endpoint reported the new engine mode.

The live fallback check served two overlapping requests and a third
immediately after them with zero tree rounds. It used three tree rounds
after 2.2 seconds of idle time and returned to the standard fork for a
49,071-token input. All five requests returned 24 output tokens each.

The real-weight GPU check matched 15,644,160 verifier logits and
15,644,160 continuation logits bit for bit against independent paths.
It used 9,122-, 18,207-, and 32,767-token prefixes. Release build,
strict Clippy, 27 Qwen unit tests, five serving conformance tests, and
25 formal specs with 31 mutation checks passed. Bounded cycle receipts
span `cycle-20261203-213005.json` through `cycle-20261203-213230.json`.

The fork and tree replays used the same binary built from `3687b44` plus the
serving patch, the NVIDIA Sync NVFP4 target `dbb8f445`, the DFlash2 draft
`50307d4c`, and E4M3 KV. Each replay ran three fixed-history coding turns
at temperature zero with seed 42 and up to 96 output tokens per turn.
The first prompt had 9,122 tokens in the short replay and 18,207 in the
long replay. Each concurrency sweep measured the initial cold turn and
two warm turns. The short sweep ran fork first and the long sweep ran
tree first. The pinned external providers received matched requests
and could produce different token streams.

| First prompt | Clients | Aggregate tok/s, fork / tree / vLLM | Cold decode tok/s per stream, fork / tree / vLLM | Warm decode tok/s per stream, fork / tree / vLLM |
| ---: | ---: | ---: | ---: | ---: |
| 9,122 | 1 | 22.02 / 23.98 / 14.30 | 40.83 / 45.61 / 44.20 | 28.35 / 33.48 / 31.04 |
| 9,122 | 4 | 67.78 / 68.90 / 27.67 | 32.54 / 30.81 / 34.88 | 22.05 / 21.63 / 15.22 |
| 9,122 | 8 | 96.91 / 91.29 / 29.78 | 24.55 / 24.47 / 14.78 | 20.07 / 22.46 / 7.14 |
| 18,207 | 1 | 15.85 / 16.90 / 10.81 | 39.28 / 45.68 / 43.05 | 32.87 / 38.75 / 28.92 |
| 18,207 | 4 | 48.07 / 48.37 / 19.92 | 26.45 / 27.23 / 24.65 | 24.39 / 24.19 / 15.52 |
| 18,207 | 8 | 70.46 / 70.85 / 29.72 | 22.28 / 21.75 / 14.40 | 17.49 / 15.37 / 9.56 |

Both sweeps matched all 78 native completions. At one client, verification
rounds fell from 57 to 47 for the short prompt and 52 to 43 for the long
prompt. Both four- and eight-client sweeps used zero tree rounds. The
matched short llama.cpp reference reached 31.24 and 19.31 cold decode
tok/s per stream and 12.98 and 22.23 aggregate tok/s at one and four
clients, respectively.

The trial's median single-client time to first token was 3,509 ms cold and
124 ms warm for the short prompt, and 7,697 ms cold and 149 ms warm for
the long prompt. Pinned vLLM measured 6,780 / 1,412 ms and 11,989 / 1,026 ms
on the same respective turns. The native fork retained a shorter p95
interval between SSE deltas on both single-client prompts. The tree
emits more tokens per verifier round, with longer gaps between groups.

The short four-client cold decode rate remained below pinned vLLM.
Concurrent measurements used one pair per prompt length. The variation
in the eight-client short replay occurred with the tree disabled by
admission. GPU kernel counters and quality at full context remain
unmeasured for this serving change.

Short replay receipts are `cycle-20261203-213314.json` and
`cycle-20261203-213410.json`. Long replay receipts are
`cycle-20261203-213505.json` and `cycle-20261203-213616.json`.
The runtime SHA-256 starts with `5471abfb542448c2` and the tested source
patch SHA-256 starts with `2ab062f89bea3ed9`. Preflight checked the
GB10 UUID, SM 12.1, idle compute, and OS-visible memory. Postflight found
no active compute processes.

## 2026-12-03 Joint planning for nine-row DFlash2 verification

The nine-row control chooses a greedy main path and scores where
to attach its alternate. The trial jointly scores both branches
using the conditional probabilities from the same 16-token
shortlist. It maximizes expected accepted prefix length by
working backwards over candidate predecessors. The fixed
geometry uses an anchor, five main tokens, and three alternate
tokens. Every emitted token still passes the native verifier.

The offline screen covered four branch splits, ten temperatures
and three depth discounts on 1,312 recorded greedy transitions
from 16 trajectories. Eight small exhaustive cases agreed
with the planner's expected-length objective. The five-plus-three
layout at temperature 1.25 reduced the short four-request
trajectories from 87 to 83 verifier rounds and the three long
trajectories from 53 to 50. The three tuning trajectories
went from 57 to 58 and the six held-out trajectories stayed at
137. One held-out prompt duplicated a short request. Excluding
it, the held-out count moved from 113 to 114. The short replay
selected the configuration, so the short offline gain is a
selection result. The strongest fitted
confidence calibration on the tuning set reached 56 rounds
but needed 89 on the four matched short trajectories. It was
excluded from serving.

The GPU planner matched the CPU model on all 1,312 captured
frames for each of the six-plus-two and five-plus-three layouts.
The checks compared 49,856 token, length and ancestor words.
The five-plus-three planner itself took 8.00 µs at four requests
in a warm CUDA graph. It used 39 registers per thread and 2,352
bytes of shared memory with zero spills. Build and GPU receipts span
`cycle-20261203-210758.json` through `cycle-20261203-210802.json`.

The four- and six-request real-weight fixtures compared the
three-row alternate against independent causal verification.
They matched 22,348,800 verifier logits and 2,483,200 continuation
logits after mixed primary and alternate commits. A pinned
9,122-token coding fixture also matched all 96 native greedy
tokens with the joint planner enabled. The receipts span
`cycle-20261203-210847.json` through `cycle-20261203-210916.json`.

Two opposite-order short Responses pairs used one binary based
on `3687b44`. Both arms used NVIDIA Qwen `dbb8f445`, DFlash2
`50307d4c`, E4M3 KV, and six 262,144-token slots. Each request
had three turns and a 96-token cap at temperature zero and seed 42.
All 30 native completions matched. The trial reduced four-client
speculative rounds from 63 in both controls to 61 and 60.

| Clients | Aggregate tok/s, control / trial | Cold decode tok/s per stream, control / trial / vLLM | Warm median TTFT, control / trial |
| ---: | ---: | ---: | ---: |
| 1 | 22.11 / 22.10 | 40.99 / 40.92 / 44.20 | 124 / 124 ms |
| 4 | 68.12 / 69.43 | 32.02 / 30.96 / 34.88 | 291 / 247 ms |

The pinned vLLM replays matched requests and produced different
continuations. Build receipt `cycle-20261203-210450.json` and the
short replay receipts from `cycle-20261203-210525.json` through
`cycle-20261203-210719.json` record the setup and workload.

The combined trial uses the previously measured 21-node
tree during a single-client busy period and the new nine-row
joint fork once requests overlap. On the 9,122-token prompt,
the combined trial matched all 39 native completions. It
executed 47 tree rounds at one client and zero at four or eight
clients. The single-client comparison reproduces the
previously measured tree benefit.

| Clients | Aggregate tok/s, control / combined | Cold decode tok/s per stream, control / combined / vLLM | Warm decode tok/s per stream, control / combined |
| ---: | ---: | ---: | ---: |
| 1 | 22.01 / 23.98 | 40.84 / 45.66 / 44.20 | 28.34 / 33.43 |
| 4 | 67.88 / 68.02 | 31.50 / 29.93 / 34.88 | 22.39 / 20.83 |
| 8 | 93.11 / 96.38 | 24.68 / 25.27 / 14.78 | 22.80 / 20.56 |

The short combined receipts are `cycle-20261203-210944.json`
and `cycle-20261203-211041.json`.

The 18,207-token combined replay matched another 39 completions.
It executed 43 tree rounds at one client and zero at four or
eight clients. The combined and control native processes used
the same model, draft, and slot configuration as the short runs.

| Clients | Aggregate tok/s, control / combined | Cold decode tok/s per stream, control / combined / vLLM | Warm decode tok/s per stream, control / combined |
| ---: | ---: | ---: | ---: |
| 1 | 15.82 / 16.86 | 39.22 / 45.59 / 43.05 | 32.84 / 38.60 |
| 4 | 48.55 / 47.81 | 28.45 / 26.94 / 24.65 | 24.53 / 25.17 |
| 8 | 68.13 / 68.73 | 22.77 / 20.48 / 14.40 | 17.24 / 17.39 |

The short and long combined comparisons each used one pair.
The long pair's receipts are `cycle-20261203-211136.json` and
`cycle-20261203-211249.json`.

The four-client Nsight Systems comparison isolated the new fork
with the tree disabled. It matched all 12 completions and
captured 22 complete control graphs and 21 trial graphs with
36 rows. Median whole-graph time rose from 123.18 to 123.68 ms.
The planner kernel fell from 11.06 to 7.81 µs. The target
attention kernels and branch page operations increased from
11.33 to 11.88 ms per graph. Target projections changed from
79.25 to 78.95 ms and recurrent kernels from 8.45 to 8.40 ms.
The trace does not cover hardware stall or bandwidth counters.
The profile and export receipts span `cycle-20261203-211403.json`
through `cycle-20261203-211505.json`.

### Isolating the single-client tree

A reversed-order comparison kept the original nine-row fork in
all concurrent batches and enabled the 21-node tree for eligible
single-request batches. All 78 completions matched. Single-client
cold decode reached 45.65 tok/s at 9,122 initial tokens and 45.48
tok/s at 18,207. The respective native controls reached 40.77 and
39.31 tok/s, and the pinned vLLM controls reached 44.20 and
43.05 tok/s. The corresponding tree-only warm decode was 33.49
and 38.56 tok/s. The tree-only binary had nine tree rounds in
the short eight-client workload after transient idle periods.
It had zero tree rounds in both four-client runs and the long
eight-client run. The matched replay receipts span
`cycle-20261203-211507.json` through `cycle-20261203-211811.json`.

### Keeping the tree out of brief gaps between concurrent turns

The next trial keeps using the original fork for two seconds
after the worker becomes idle following an overlapped busy
period. This compares the same tree-capable binary with the
cooldown enabled and disabled. In the short replay, all 39
completions matched, and both arms used 47 tree rounds at one
client. Single-client cold decode was 45.76 tok/s without the
cooldown and 45.70 with it. Both arms used zero tree rounds
at four and eight clients, so the eight-client throughput
variation in this pair cannot establish a cooldown effect.
The build receipt is `cycle-20261203-211939.json`. The short
receipts are `cycle-20261203-212015.json` and
`cycle-20261203-212109.json`.

All 36 long four- and eight-client completions matched. Both
arms again used zero tree rounds. A separate loopback Responses
check created three two-request speculative batches. An immediate
single request used four original-fork batches and zero tree
rounds. After 2.2 seconds of quiet, another single request used
three tree rounds. All four requests completed their 24-token
allowance. The long replay receipts are `cycle-20261203-212205.json`
and `cycle-20261203-212303.json`. The idle recovery receipt is
`cycle-20261203-212401.json`.

Across the trials, all 273 paired native completions matched.
The isolated tree retains the single-client lead over pinned
vLLM at both prompt lengths. Keep the joint concurrent fork
experimental because its short four-client cold decode regressed.
The cooldown has functional validation. Its serving pairs
did not isolate a throughput benefit. The source patches,
offline screens, traces and receipts are under
`shortlist-study/packed-verifier-stack/joint-fork-planner/`
in the resident-admission results directory. The final hardware
check found no GPU compute processes and 122,700,476 KiB of
available unified memory.

## 2026-12-03 Streaming loads for verifier projection weights

In a prior four-request trace, FP8 and NVFP4 projections accounted
for 79.22 ms of a 102.63 ms target phase. This trial gives streaming
weight reads lower cache retention for narrow projections. It uses
`.cs` on register loads and the L2 evict-first hint on asynchronous
weight copies. Activation loads and all existing arithmetic are
shared by both arms. The runtime selection uses FP8 up to 32 rows
and NVFP4 up to 54 rows, and applies only to large weight tensors.
[CUDA 13.0 PTX ISA](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html)

The operator screen compared default, L2-only, streaming and
read-only-cache weight loads and two loop-unroll variants on the
fixed SM121a GPU. It matched 538,717,280 BF16 output words across
66 shapes. Both narrow streaming kernels kept the control's
register count. The tested 32-row FP8 and 64-row NVFP4 streaming
kernels used 102 and 124 registers per thread, down from 104
and 126. PTXAS reported zero spills for the tested projections.
The screen build and GPU receipts are `cycle-20261203-204440.json`
and `cycle-20261203-204443.json`.

The first screen evicted L2 by modifying a 64 MiB buffer. The
follow-up timed the same physical weight buffers after a dirty
eviction, after a read-only eviction, and after an immediate
replay. All 113,757,696 checked BF16 outputs matched across those
cache states. Layer-weighted medians account for projection counts
and exclude arithmetic between projections.

| Cache state | Nine-row control / trial (ms) | 36-row control / trial (ms) |
| --- | ---: | ---: |
| Dirty eviction | 75.69 / 67.52 | 78.29 / 73.74 |
| Read-only eviction | 65.79 / 65.87 | 68.51 / 68.29 |
| Immediate replay | 64.71 / 63.04 | 68.35 / 66.78 |

The large initial estimate depended on the dirty eviction workload.
The follow-up receipts are `cycle-20261203-205007.json` and
`cycle-20261203-205009.json`.

Separate real-weight fixtures captured both variants against the
same warmed model and alternated replay order over 16 pairs per
shape. The two paths matched 24,583,680 verifier logits. They also
matched 2,731,520 continuation logits after independent causal
verification and commit. Medians below use CUDA events.

| Requests / verifier rows | Control (ms) | Streaming (ms) | Streaming faster |
| --- | ---: | ---: | ---: |
| 1 / 9 | 84.08 | 83.44 | 13 of 16 |
| 4 / 36 | 100.75 | 99.85 | 16 of 16 |
| 6 / 54 | 112.80 | 111.61 | 15 of 16 |

The fixtures use mixed primary and alternate paths, including
zero accepted tokens in one slot of the multi-request fixtures.
The parity receipts span `cycle-20261203-205059.json` through
`cycle-20261203-205131.json`. The pinned 9,122-token coding
fixture also matched all 96 serial and speculative greedy tokens
with the streaming policy enabled. Its passing receipt is
`cycle-20261203-205203.json`.

Two opposite-order short Responses pairs used one binary based on
`3687b44`. Both arms used NVIDIA Qwen `dbb8f445`, DFlash2
`50307d4c`, E4M3 KV, and six 262,144-token slots. The replay used
9,122 initial tokens, three turns, a 96-token output cap, temperature
zero and seed 42. All 30 native completions matched.

| Clients | Aggregate tok/s, control / trial | Cold decode tok/s per stream, control / trial / vLLM | Warm decode tok/s per stream, control / trial |
| ---: | ---: | ---: | ---: |
| 1 | 22.07 / 22.21 | 40.96 / 41.21 / 44.20 | 28.41 / 28.59 |
| 4 | 68.31 / 69.34 | 31.40 / 31.31 / 34.88 | 22.08 / 21.42 |

Single-client median cold time to first token fell from 3,485 to
3,461 ms. Four-client warm median first-token latency was 246 ms
in both arms after rounding. The pinned vLLM runs match the native
requests and emit different continuations. The build receipt is
`cycle-20261203-204627.json`. The serving receipts span
`cycle-20261203-204702.json` through `cycle-20261203-204855.json`.

The eight-client short replay matched all 24 completions.
Aggregate throughput fell from 97.43 to 94.05 tok/s and cold
decode fell from 25.27 to 23.97 tok/s per stream. Warm median
first-token latency rose from 852 to 1,091 ms. The pinned vLLM
replay achieved 29.78 aggregate tok/s and 14.78 cold decode
tok/s per stream. The native receipts are
`cycle-20261203-205229.json` and `cycle-20261203-205302.json`.

The 18,207-token replay matched another 39 completions at one,
four and eight clients.

| Clients | Aggregate tok/s, control / trial | Cold decode tok/s per stream, control / trial / vLLM | Warm decode tok/s per stream, control / trial |
| ---: | ---: | ---: | ---: |
| 1 | 15.90 / 15.94 | 39.32 / 39.65 / 43.05 | 32.89 / 33.19 |
| 4 | 48.99 / 49.11 | 27.33 / 27.51 / 24.65 | 24.35 / 24.52 |
| 8 | 67.29 / 68.45 | 22.96 / 21.76 / 14.40 | 18.02 / 16.23 |

At eight clients, warm p95 event gaps rose from 175.48 to
302.86 ms. The receipts are `cycle-20261203-205335.json` and
`cycle-20261203-205447.json`.

The Nsight Systems pair matched another 15 native completions.
The 74 nine-row graphs in each arm had median GPU times of
102.79 and 102.01 ms. Their target FP8 medians were 32.52 and
32.07 ms, and NVFP4 medians were 45.63 and 45.19 ms. The trial
used streaming weights in 128 FP8 and 129 NVFP4 target projection
launches per nine-row graph. At 36 rows the policy selected the
129 NVFP4 projections. Median complete graph time changed from
122.87 ms in 17 control graphs to 122.03 ms in 16 trials.
Hardware active-warp, bandwidth and stall counters were outside
the profile's coverage. Profile and export receipts span
`cycle-20261203-205600.json` through `cycle-20261203-205723.json`.

A separate operator screen staged two or four weight tiles in
registers before consuming them in the original arithmetic
order. Both variants matched the control, with 75,838,464 BF16
comparisons across all load-ahead and streaming cases. At nine
rows after read-only eviction, the layer-weighted baseline
was 66.10 ms and the two- and four-tile variants took 79.82 and
80.12 ms. Immediate replay reduced those times to 62.19 and
62.38 ms against 65.52 ms for the baseline. PTXAS reported no
spills. The clean-eviction regression disqualified both
load-ahead variants. The receipts are
`cycle-20261203-205725.json` and `cycle-20261203-205728.json`.

Keep streaming projection loads experimental. All 108 native
Responses completions matched. The policy sped the verifier
graphs, while the broad eight-client serving replays regressed
in decode or tail latency. The patches, probes, profile and
receipts are under
`shortlist-study/packed-verifier-stack/weight-load-policy/`
in the resident-admission results directory. The final hardware
check found no compute processes and 122,737,736 KiB of available
unified memory.

## 2026-12-03 One-round recurrent writeback for a single client

The trial applied the existing chronological recurrent verifier
to a stable one-request draft batch. It committed attention
immediately and carried the accepted recurrent path into the
next speculative round. The control used a separate recurrent
commit. Both settings used the same build, NVIDIA Qwen `dbb8f445`,
DFlash2 `50307d4c`, E4M3 KV, and six 262,144-token slots. Each
replay had three turns, a 96-token cap, temperature zero and seed 42.

Two opposite-order pairs at 9,122 initial tokens matched all six
native completions. The trial used 66 fused rounds and one explicit
flush per process. Aggregate throughput was 22.11 tok/s in both
arms. Cold decode moved from 40.95 to 41.04 tok/s, and warm decode
from 28.43 to 28.48. Warm median first-token latency moved from
123 to 126 ms. The pinned vLLM replay reached 44.20 cold and 31.04
warm decode tok/s, while llama.cpp reached 31.24 cold and 28.98
warm on matched requests. Native and provider continuations differ.
The build receipt is `cycle-20261203-203616.json`. The short replay
receipts span `cycle-20261203-203652.json` through
`cycle-20261203-203807.json`.

Two opposite-order pairs at 18,207 initial tokens matched another
six completions. The trial fused 61 rounds and used one explicit
flush per process. Aggregate throughput rounded to 15.92 tok/s
in both arms. Cold decode moved from 39.45 to 39.46 tok/s and
warm decode from 33.04 to 33.08. The pinned vLLM replay reached
43.05 cold and 28.92 warm decode tok/s. The long replay receipts
span `cycle-20261203-203833.json` through
`cycle-20261203-203959.json`.

The single-client path stays experimental. Both prompt lengths
showed nearly flat serving throughput. The patch, binary hash,
replays and receipts are under
`shortlist-study/packed-verifier-stack/two-round-writeback/stable-journal-roles/single-stream/`
in the resident-admission results directory. After the experiments,
the GB10 had no compute processes and 122,753,696 KiB of available
unified memory.

## 2026-12-03 Reusing verifier graphs across journal rotations

The two-round verifier can capture a separate CUDA graph for each
rotation of its three physical journals. This trial captures the
same ordered list of physical addresses every time and reads the
current write, oldest and newest roles from the device. The host
stages the role word with the existing draft-position copy. Graphs
still specialize by batch shape and writeback phase.

The four-request CUDA fixture reused three captured graphs across
all six bank permutations, one graph per verifier phase. In all 18
checks the result matched direct pointers bit for bit, including
output, FP32 live state, convolution history, and all three journal
contents. CUDA-event medians for the 48 recurrent layers were
8.70 and 8.80 ms with no previous journal, 9.31 and 9.34 ms when
retaining one journal, and 11.48 and 11.45 ms when writing both.
PTXAS reported 128 registers per thread and zero spills for the
packed recurrence in both paths. The build and fixture receipts
are `cycle-20261203-202525.json`, `cycle-20261203-202732.json`
and `cycle-20261203-202736.json`.

Two opposite-order four-client Responses pairs compared the same
binary with the two-round packed verifier enabled in both arms.
The workload used 9,122 initial tokens, three turns, a 96-token
output cap, temperature zero and seed 42. Both arms reserved six
262,144-token slots with E4M3 KV on NVIDIA Qwen `dbb8f445` and
DFlash2 `50307d4c`. All 24 completions matched. Packed draft graph
captures fell from 27 in both controls to 11 and nine in the
trials. Total verifier captures fell from 30 in both controls to
14 and 11. The first pair used the same 14 graph keys after
removing the physical-bank bits.

Across these pairs, mean aggregate throughput rose from 69.13
to 70.65 tok/s. Cold decode moved from 32.60 to 32.39 tok/s per
stream and warm decode from 22.13 to 21.55 tok/s per stream.
Cold and warm p95 event gaps fell from 131.54 to 129.50 ms and
131.15 to 127.73 ms. Median warm first-token latency moved from
249 to 248 ms. Pinned vLLM reached 34.88 cold decode
tok/s per stream on the matched requests. The four replay
receipts span `cycle-20261203-202541.json` through
`cycle-20261203-202704.json`.

The same binary also compared the complete two-round trial with
the earlier packed one-journal path. Two opposite-order short
four-client pairs matched 24 more completions. The complete
trial raised cold decode from 32.24 to 32.95 tok/s per stream
and warm decode from 22.44 to 22.51. Aggregate throughput fell
from 70.04 to 69.27 tok/s and warm median first-token latency
rose from 245 to 271 ms. The packed one-journal path remains
the stronger short-prompt aggregate baseline. The four replay
receipts span `cycle-20261203-202821.json` through
`cycle-20261203-202947.json`.

At 18,207 initial tokens and eight clients, the same comparison
matched all 24 completions. Aggregate throughput fell from
70.44 to 69.08 tok/s. Warm median first-token latency fell from
1,188 to 825 ms and warm p95 event gaps rose from 223.40 to
241.54 ms. The archived vLLM replay reached 29.72 aggregate
tok/s and 14.40 cold decode tok/s per stream. Native cold
decode was 23.05 with one journal and 23.00 with the stable
two-journal trial. The trial trace also verified chronological
order through one explicit two-journal flush. The receipts are
`cycle-20261203-203015.json` and `cycle-20261203-203056.json`.

At eight clients on the shorter prompt, stable banking reduced
packed draft graph captures from 35 to 20. All 24 completions
matched. Aggregate throughput fell from 96.80 to 91.58 tok/s
and speculative rounds increased from 79 to 90. The trial reached
25.57 cold and 20.84 warm decode tok/s per stream, compared with
26.23 cold and 19.78 warm for the pointer-specialized two-round
control. The receipts are `cycle-20261203-203136.json` and
`cycle-20261203-203209.json`.

At 18,207 initial tokens and four clients, stable banking
reduced packed draft graph captures from 28 to 12 relative to
the pointer-specialized two-round control. All 12 completions
matched. Aggregate throughput rose from 48.72 to 49.05 tok/s
and cold decode rose from 27.94 to 28.22 tok/s per stream. Warm
decode fell from 25.56 to 24.54 tok/s per stream. The receipts
are `cycle-20261203-203243.json` and `cycle-20261203-203316.json`.

At eight clients on that prompt, packed draft graph captures
fell from 36 to 18 and all 24 completions matched. Aggregate
throughput was 69.49 and 69.43 tok/s. Cold decode rose from
22.26 to 23.06 tok/s per stream and warm median first-token
latency fell from 1,187 to 895 ms against the pointer-specialized
two-round control. The receipts are `cycle-20261203-203350.json`
and `cycle-20261203-203431.json`.

The short four-client Nsight pair matched another 12 completions.
The service recorded 31 graph captures in the control and 12 in
the stable-bank trial. Nsight recorded 21 versus six CUDA graph
instantiations, with 93.45 and 25.95 ms of total host API time.
Nsight captured 21 comparable consecutive folded GPU rounds in the
control and two in the trial. Their median verifier phases took
123.70 and 123.68 ms, with uneven trace coverage. The profile and
export receipts span `cycle-20261203-203512.json` through
`cycle-20261203-203614.json`.

Keep stable journal roles in the experiment checkout. All 144
native Responses completions matched their paired controls.
Stable roles reduced capture costs. The full two-round stack still
reduced aggregate throughput against the one-round path on the
short four-client and long eight-client workloads. The patch, raw
replays, traces and receipts are under
`shortlist-study/packed-verifier-stack/two-round-writeback/stable-journal-roles/`
in the resident-admission results directory.

## 2026-12-03 Materializing recurrent state every second round

The trial keeps the first round's accepted recurrent updates in
a journal. The next verifier replays them in registers and leaves
the live state intact. The following verifier replays both journals
in token order, writes the live FP32 state and BF16 history once, and
scores the new suffix. A separate combined flush handles batches that
must materialize both journals before verification.

The four-request synthetic fixture over all 48 recurrent layers
matched every output bit. The first phase also left all 226,492,416
state words and 8,847,360 live history values unchanged. The second
phase matched both against materializing on each round. The paired
median over two rounds fell from 22.01 to 20.70 ms in 12 pairs.
The build and operator receipts are `cycle-20261203-200042.json`
and `cycle-20261203-200046.json`.

The first real-weight fixture matched 17,879,040 verifier logits and
993,280 continuation logits. Host-clock samples varied materially
with replay order. The follow-up used CUDA events and all six orders
of the three arms, each repeated four times. Both the paired inline
path and the combined explicit flush matched all 18,872,320 BF16
verifier and continuation logits from the one-journal control. Median
target times for two rounds were 205.64 ms for the control, 204.01 ms
for the paired inline trial and 206.50 ms for the explicit flush path.
The inline trial was faster in 22 of 24 comparisons. The median clock
was 2,411 MHz among samples above 2 GHz. Real-weight receipts are
`cycle-20261203-200324.json` and `cycle-20261203-200739.json`.

The two-slot scheduler model checked 7,137 distinct states. It
preserved journal ownership, chronological order and agreement
between the materialized and logical positions. The model
rejected slot reuse before a flush at depth eight and reversed
journal order at depth seven. The formal receipt is
`cycle-20261203-200923.json`.

Two opposite-order short-prompt Responses pairs used the same
binary with packed recurrent verification enabled in both arms.
The binary used engine base `3687b44`, NVIDIA Qwen `dbb8f445`, and
DFlash2 `50307d4c`. Both arms reserved six 262,144-token slots with
E4M3 KV and ran four clients over three turns with a 96-token output
cap, temperature zero and seed 42. All 24 completions matched.
Paired writeback moved cold decode from 31.76 to 31.82 tok/s per
stream. Aggregate throughput fell from 68.39 to 67.80 tok/s and
warm decode fell from 22.01 to 21.89 tok/s per stream. Cold and warm
median first-token latency moved from 4,059 to 4,013 ms and 302 to
299 ms. Cold and warm event-gap p95 rose from 131.17 to 134.94 ms
and 130.48 to 134.85 ms. The pinned vLLM replay reached 34.88 cold
decode tok/s per stream and 27.67 aggregate tok/s on the matched
requests. The pinned llama.cpp replay reached 19.31 cold decode
tok/s per stream and 22.23 aggregate tok/s. Provider comparisons
match requests, and their generated continuations differ from
the native reference. The short replays materialized two journals inline 20
times per trial and used nine or ten explicit single-journal flushes.
The four replay receipts run from `cycle-20261203-200941.json`
through `cycle-20261203-201109.json`.

At eight clients on the same workload, all 24 completions matched.
Cold and warm event-gap p95 fell from 195.18 to 153.17 ms and
197.00 to 147.25 ms. Aggregate throughput fell from 96.12 to
92.05 tok/s. The pinned vLLM replay reached 29.78 aggregate tok/s.
The trial executed 18 inline two-journal writes and 17 single
flushes. The receipts are `cycle-20261203-201353.json` and
`cycle-20261203-201427.json`.

The 18,207-token workload kept the same slot and output limits.
At four clients all 12 completions matched. Aggregate throughput
fell from 49.01 to 48.41 tok/s, cold decode from 27.01 to 26.89
tok/s per stream, and warm decode from 25.36 to 24.55 tok/s per
stream. The pinned vLLM replay reached 19.92 aggregate tok/s.
The trial executed 17 inline two-journal writes and 13 single
flushes. The receipts are `cycle-20261203-201501.json` and
`cycle-20261203-201534.json`.

At eight clients on the longer workload, all 24 completions
matched. Aggregate throughput moved from 70.09 to 69.96 tok/s
and cold decode fell from 22.87 to 22.11 tok/s per stream. Warm
decode rose from 16.58 to 17.49 tok/s per stream and warm
event-gap p95 fell from 315.55 to 251.36 ms. Warm median
first-token latency rose from 1,057 to 1,309 ms. The pinned
vLLM replay reached 29.72 aggregate tok/s. The trial executed 22
inline two-journal writes and 15 single flushes. The receipts are
`cycle-20261203-201607.json` and `cycle-20261203-201648.json`.

The short four-client Nsight Systems pair matched another 12
completions. The control trace recorded six graph instantiations
totalling 23.52 ms of host API time. The rotating three-bank trial
recorded 17 totalling 75.91 ms. The packed recurrent kernels
reported 128 registers per thread and zero local-memory bytes per
thread in both traces. The control trace contained two comparable
consecutive folded rounds and the trial trace contained 21. The
serving counters recorded 59 and 60 speculative rounds overall.
The uneven trace coverage limits the timing comparison and
attribution of the serving regressions. The profile and export
receipts span `cycle-20261203-201730.json` through
`cycle-20261203-201832.json`.

Keep two-round writeback experimental. It needs about 275.3 MiB
more journal space for six slots, and the four-client and
eight-client serving pairs showed lower aggregate throughput.
All 96 paired Responses completions matched, including the
profiled pair. The post-run check found no GPU compute processes
and 122,658,680 KiB of available unified memory.
The isolated patch, test programs, comparison JSON, raw replays
and receipts are in
`shortlist-study/packed-verifier-stack/two-round-writeback/`
in the resident-admission results directory.

## 2026-12-03 Batched recurrent fork verification

The trial launched the recurrent convolution and state-update
kernels once per layer across the ready fork batch. Four requests
used 96 launches over 48 layers, down from 384. Each request kept
its own history, FP32 state, and accepted-path metadata. The
kernel kept the original reduction order and precision. Single
requests and layouts outside the packed fork geometry kept their
existing dispatch.

Three real-weight fixtures each matched 8,939,520 BF16 verifier
logits and 993,280 continuation logits. They covered mixed primary
and alternate acceptance, a request accepting zero tokens, and
accepted paths read from device memory. The device-path fixture
measured 101.16 ms for batched verification with deferred writeback
and 104.72 ms for batched verification with a separate commit.
That fixture isolates writeback inside the batched kernel setup.
The independent-serial fork fixture used physical slots 2, 0, 5
and 3. Its target-only median was 98.90 ms. The validation receipts
are `cycle-20261203-194800.json`, `cycle-20261203-194840.json` and
`cycle-20261203-194857.json`.

A direct real-weight pair kept deferred writeback enabled in
both CUDA graphs and changed only dispatch. It matched another
8,939,520 verifier logits and 993,280 continuation logits.
The packed graph was faster in all eight opposite-order pairs.
Median target-graph time fell from 103.63 to 101.40 ms. The
receipt is `cycle-20261203-195625.json`.

Two opposite-order Responses pairs used the same binary with
deferred writeback enabled in both arms. The trial enabled the
batched launch. All 24 short-prompt four-client completions
matched. Aggregate throughput rose from 68.95 to 69.76 tok/s and
warm decode from 21.90 to 22.64 tok/s per stream. Cold decode
was 31.83 and 31.93 tok/s per stream. Warm first-token latency
rose from 248 to 267 ms. Cold and warm event-gap p95 fell from
131.74 to 129.45 ms and from 129.61 to 127.55 ms, respectively.
Pinned vLLM reached 34.88 cold decode tok/s per stream on the
matched short prompts. Its generated tokens differ from the
native reference. The four serving receipts span
`cycle-20261203-194911.json` through `cycle-20261203-195035.json`.

An operator sweep compared 256 and 1,024 threads against the
512-thread batched verifier. Both widths matched the state,
history, verification outputs and journal bit for bit over two
consecutive rounds. Twelve opposite-order samples per variant
gave these medians for four requests over 48 recurrent layers.

| Threads per block | Paired 512-thread control (ms) | Trial (ms) | Registers per thread |
| ---: | ---: | ---: | ---: |
| 256 | 11.06 | 13.24 | 176 |
| 1,024 | 11.09 | 11.26 | 64 |

The 512-thread kernel used 128 registers per thread. PTXAS
reported zero spills across all three widths. The runtime trial
kept 512 threads. The build and timing receipts span
`cycle-20261203-195130.json` through `cycle-20261203-195136.json`.

The Nsight Systems pair matched 12 more Responses completions.
Captured four-request rounds showed 48 recurrent and 48
convolution launches in the trial, versus 192 of each in the
control. Recurrent registers per thread rose from 102 to 128.
The control trace had 19 comparable consecutive four-request
rounds and the trial had two. The serving counters recorded 47
four-request batches in each process. The sparse trial trace
limits the wall-clock comparison. Trace receipts span
`cycle-20261203-195138.json` through `cycle-20261203-195240.json`.

The longer-prompt workload used 18,207 initial tokens, six
262,144-position slots, E4M3 KV, three turns, and a 96-token cap
at temperature zero and seed 42. Both builds used Qwen `dbb8f445`
and DFlash2 `50307d4c`. One pair at each concurrency matched all
36 completions.

| Clients | Control / batched aggregate tok/s | Control / batched cold decode tok/s per stream | Control / batched warm decode tok/s per stream | Control / batched warm SSE event-gap p95 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 48.66 / 49.81 | 27.85 / 28.14 | 24.24 / 23.95 | 145.22 / 142.91 |
| 8 | 69.88 / 70.19 | 21.72 / 22.19 | 16.36 / 17.13 | 170.70 / 283.78 |

The eight-client warm event-gap regression was measured in one
pair. An SSE event can carry more than one token. The long
serving receipts span `cycle-20261203-195347.json` through
`cycle-20261203-195534.json`.

Two opposite-order eight-client pairs at 9,122 initial tokens
matched all 48 completions. Aggregate throughput reversed
direction across the pairs and averaged 95.81 tok/s for control
and 95.76 for the trial. Mean cold decode rose from 24.96 to
25.24 tok/s per stream and warm decode from 20.31 to 22.59.
Cold event-gap p95 rose from 152.24 to 244.39 ms in one pair and
fell from 240.41 to 194.66 ms in the other. Mean warm event-gap
p95 rose from 148.88 to 170.92 ms. The receipts are
`cycle-20261203-195241.json`, `cycle-20261203-195315.json`,
`cycle-20261203-195657.json` and `cycle-20261203-195731.json`.

Across the serving comparisons, all 120 completions matched.
Median GPU clocks for samples above 2 GHz ranged from 2,398 to
2,411 MHz across logged runs. The packed launch stayed experimental
because eight-client warm tail latency regressed. Source, traces,
comparisons and receipts are under
`shortlist-study/packed-verifier-stack/batched-recurrence/` in
the resident-admission experiment.

## 2026-12-03 Deferred recurrent-state writeback

The fused verifier reads each slot's FP32 recurrent state once,
applies the previous round's accepted updates in chronological
order, writes that accepted state, and verifies the new suffix
from the registers it already holds. The convolution reads the
accepted history snapshot and materializes it alongside the new
convolution output. It keeps the stored precisions and the
original multiply and fused multiply-add sequence.

At four active requests and 48 recurrent layers, the isolated
synthetic graph took 12.06 ms against 15.35 ms for the separate
commit and verify graphs over 12 paired samples. Two consecutive
rounds matched 452,984,832 FP32 state words, 17,694,720 BF16 live
history values, 21,233,664 BF16 verification outputs, 106,168,320
BF16 provisional history values and 43,130,880 FP32 journal words.
Both recurrent kernels compiled at 102 registers per thread and
1,544 bytes of shared memory with zero spills.
The synthetic receipts are `cycle-20261203-192826.json` and
`cycle-20261203-192830.json`.

In the real-weight four-request fixture, the fused graph matched
8,939,520 BF16 verifier logits and 993,280 continuation logits.
It materialized two alternate paths and one primary path. One
slot accepted zero tokens and used the ordinary verifier in the
same batch. The full target pass fell from 104.65 ms to 102.46 ms
over eight paired replays. The first fixture attempted a 54-row
length upload with 36 rows reserved. The corrected fixture
reserved the full upload. The passing receipts are
`cycle-20261203-193334.json` and `cycle-20261203-193404.json`.

The captured serving graph reads accepted paths from device
memory and alternates between two journal buffers. The worker
uses the fused graph for a stable speculative batch. It flushes
pending state before slot reuse, prompt processing, a change in
the ready set, or one-token decoding. The extra journal reserves
275.3 MiB for six slots. A fully fused four-slot round removes a
second read of 604 MB of recurrent state at the code level. The
device-path fixture matched a further 9,932,800 BF16 verifier and
continuation logits. It took 103.55 ms against 105.87 ms for the
ordinary path. The existing scheduler checks passed three Rust
tests, 25 formal configurations and 31 expected mutations. The
validation receipts are `cycle-20261203-193849.json`,
`cycle-20261203-193923.json` and `cycle-20261203-193924.json`.
The separate two-slot journal model checked 2,385 distinct states
for ownership and logical-position consistency. The mutation
allowing reuse before a journal flush violated that invariant
at depth eight. Its receipt is `cycle-20261203-194416.json`.

Two opposite-order four-client Responses pairs at 9,122 initial
tokens matched all 24 completions. The two trial processes
logged 82 fused rounds and 14 explicit flushes. Mean aggregate
throughput rose from 69.78 to 70.21 tok/s. Cold decode was 31.61
and 31.64 tok/s per stream, and warm decode was 21.56 and 22.13.
Warm SSE event-gap p95 fell from 133.27 to 129.97 ms. Pinned vLLM
reached 34.88 cold decode tok/s per stream on the matched requests.
The serving receipts span `cycle-20261203-193615.json` through
`cycle-20261203-193736.json`.

An independent Nsight Systems pair matched 12 more completions.
Among consecutive four-request rounds, 19 control and 18 fused
samples contained the complete target graph. The median elapsed
interval between argmax completions fell from 131.74 to 128.96 ms.
The separate recurrent commit fell from 5.57 to 0 ms and recurrence
inside the verification graph rose from 7.69 to 9.41 ms. These
rounds exclude changes in batch width and additional prefill
embeddings. Hardware bandwidth and stalls were unmeasured. The
four trace receipts span `cycle-20261203-193926.json` through
`cycle-20261203-194028.json`.

Three further pairs matched all 60 completions. Each row is one
pair on the NVIDIA Qwen `dbb8f445` and DFlash2 `50307d4c` models,
with six 262,144-position slots, E4M3 KV, three turns, a 96-token
cap, temperature zero and seed 42. The raw records include GPU
clocks, prefix-cache counts, SSE event gaps and all output digests.

| Initial tokens | Clients | Control / fused aggregate tok/s | Control / fused cold decode tok/s per stream | Control / fused warm decode tok/s per stream | Control / fused warm TTFT (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 9,122 | 8 | 95.54 / 98.77 | 24.48 / 24.85 | 20.38 / 21.71 | 772 / 950 |
| 18,207 | 4 | 48.55 / 49.52 | 27.84 / 27.84 | 25.00 / 23.69 | 271 / 274 |
| 18,207 | 8 | 69.41 / 70.63 | 22.19 / 21.94 | 16.19 / 15.19 | 807 / 996 |

At eight clients the short warm event-gap p95 fell from 192.54
to 148.74 ms and the long warm event-gap p95 rose from 233.11 to
243.97 ms. The experiment stayed opt-in because warm decode
regressed on both longer-prompt workloads and eight-client warm
TTFT rose. The wider serving receipts span
`cycle-20261203-194029.json` through `cycle-20261203-194322.json`.
The scripts, source patch, traces and receipts are under
`shortlist-study/packed-verifier-stack/deferred-recurrence/` in
the resident-admission experiment.

## 2026-12-03 Draft projections and recurrent commit

### BF16 draft projection sweep

The fixed GB10 compared cuBLASLt heuristics with the signed
cuBLAS GEMM using unchanged BF16 draft weights and FP32
accumulation. The operator tested the QKV, attention output,
gate/up and down projections from layers 0 and 4, with 9, 36
and 54 input rows and three seeded activation fixtures. Of 128
heuristic cases across those 24 shapes, 88 matched all tested
BF16 output words. The full screen compared 154,275,840 words.

The fastest exact choice that improved both layers in the same
geometry was the 54-row gate/up heuristic. Its paired medians
improved by 0.56% and 0.48%. The 36-row gate/up case reached
1.96% in one layer and 1.19% in the other with different
heuristics. The screen retained the existing GEMM dispatch.
The build and GPU receipts are `cycle-20261203-191631.json` and
`cycle-20261203-191633.json`.

### Overlapping commits on separate CUDA streams

The trial moved target recurrent state and accepted attention
KV onto a separate CUDA stream while draft-cache projections
and ring writes proceeded on the usual stream. A CUDA event
joins the two streams before the worker can reuse state. The
signed trace contained 19 four-slot commit phases. Median
recurrent commit time was 5.60 ms, and combined target and
draft commit elapsed time was 9.95 ms.

The trial matched 22,348,800 real-weight verifier logits and
2,483,200 continuation logits in the four- and six-request
fixtures. The two opposite-order four-client Responses pairs
matched all 24 completions with the same NVIDIA Qwen `dbb8f445`,
DFlash2 `50307d4c`, E4M3 KV, and six 262,144-position slots. The
initial coding prompt had 9,122 tokens, three turns and a 96-token
output cap at temperature zero and seed 42.

| Build | Aggregate tok/s | Cold / warm decode tok/s per stream | Cold / warm TTFT (ms) | Cold / warm SSE event-gap p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Control | 68.97 | 31.85 / 21.61 | 3,923 / 268 | 132.52 / 133.00 |
| Overlapped commit | 68.80 | 31.34 / 20.94 | 3,928 / 270 | 132.72 / 132.88 |
| Pinned NVIDIA Sync vLLM | 27.67 | 34.88 / 15.22 | 13,248 / 1,514 | 158.40 / 1,209.37 |

The overlap stayed experimental because both decode rates fell.
SSE events can carry multiple output tokens. The archived vLLM
run matched the requests and produced different greedy completions.
The real-weight receipts are `cycle-20261203-191952.json` and
`cycle-20261203-192028.json`. The serving receipts span
`cycle-20261203-192042.json` to `cycle-20261203-192206.json`.

A separate Nsight Systems pair matched another 12 completions.
The median combined commit span was 9.90 ms in 19 control
phases and 9.88 ms in 21 trial phases. The target and draft used
distinct streams in every trial sample. GPU kernel activity
overlapped in nine samples, for up to 0.55 ms, with zero median
overlap. The trace cycles are logged in `overlap-trace.log`.
The export of the control and the trial's serving run began in
the same second and shared a receipt filename. The retained JSON
is the serving receipt. The raw SQLite traces and the per-phase
timings are under `bf16-draft-matmul/` in the packed-verifier
experiment.

### Recurrent commit block geometry

The operator used all 48 recurrent layers, six physical slots,
four active requests and mixed primary and alternate acceptance.
Each shape matched the signed 32-value block on 230,916,096
FP32 state or packed history words, including inactive slots.
Each timing row uses 12 opposite-order CUDA event pairs.

| Values updated per block | Paired control (ms) | Trial (ms) | Registers per thread |
| ---: | ---: | ---: | ---: |
| 16 | 5.744 | 5.778 | 42 |
| 32 | 5.742 | 5.739 | 40 |
| 64 | 5.747 | 5.747 | 54 |
| 128 | 5.747 | 5.753 | 95 |

PTXAS reported zero spills in all four layouts. The kernel reads
and writes 1.208 GB of FP32 state per four-request commit, excluding
history, keys and deltas. Geometry changes produced no speedup
outside the same-shape timing variation. Hardware occupancy,
achieved bandwidth and stall counters were unmeasured.
The build and operator receipts are `cycle-20261203-192344.json`
and `cycle-20261203-192347.json`.

## 2026-12-03 Short prompt scheduling at four clients

### Batching requests at their output limit

The standard worker uses a one-token target step for the entire
ready batch if any request has just one output token left. The
trial kept the batch speculative if another request could use
multiple output tokens and every ready slot still qualified for
greedy verification within the context limit. A request reaching
its cap still releases the slot and commits no speculative tail.
A solo request on its final token and a batch whose requests are
all finishing still use the one-token path.

Four opposite-order pairs at 9,122 initial tokens used the same
binary and matched all 48 completions. Each replay hit one mixed
batch with a single finishing peer. The 18,207-token pair matched
another 12 completions and exercised three mixed batches in the
candidate. The native short rows average the four replays.

| Initial tokens | Build | Aggregate tok/s | Cold / warm decode tok/s per stream | Cold / warm TTFT (ms) | Cold / warm SSE event-gap p95 (ms) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 9,122 | Native control | 68.48 | 31.17 / 21.44 | 3,927 / 259 | 133.09 / 133.18 |
| 9,122 | Finishing-peer trial | 69.01 | 32.07 / 21.47 | 3,927 / 300 | 133.08 / 133.11 |
| 9,122 | Pinned NVIDIA Sync vLLM | 27.67 | 34.88 / 15.22 | 13,248 / 1,514 | 158.40 / 1,209.37 |
| 18,207 | Native control | 48.60 | 27.59 / 24.59 | 8,203 / 287 | 147.43 / 147.76 |
| 18,207 | Finishing-peer trial | 49.02 | 27.82 / 24.21 | 8,191 / 271 | 147.96 / 148.85 |
| 18,207 | Pinned warm-start vLLM | 19.92 | 24.65 / 15.52 | 26,426 / 2,468 | 161.10 / 165.72 |

Short cold decode rose 2.9% across the four paired replays. The
trial stayed experimental because short warm TTFT and long warm
decode regressed against the native control.

`shortlist-study/packed-verifier-stack/edge-output-decode/` in the
resident-admission experiment contains both comparisons and the build
and GPU receipts. The serving receipts span `cycle-20261203-190700.json`
to `cycle-20261203-191148.json`. Three Rust scheduler tests passed,
including the two transition conformance tests, and the existing
formal suite verified 25 specifications and caught 31 expected
mutations. The successful validation receipts are
`cycle-20261203-191348.json` and `cycle-20261203-191349.json`.

### Completing short prompt suffixes before decode

In two signed control runs, one of four requests prefilled the
shared 9,122-token prompt from scratch. The other three each
reused an aligned 9,088-token prefix and evaluated a final
34-token suffix. The trial allowed one or three extra prefill
steps before the next decode pass. It selected only a compatible
final suffix of at most 64 tokens in existing round-robin order,
and only when all ready jobs had emitted a single token. The
first token of each request was emitted as soon as prefill finished.

The same candidate binary ran with the policy enabled and disabled.
Two opposite-order pairs per policy matched all 48 native requests
and completions. The checkpoints were NVIDIA Qwen `dbb8f445` and
DFlash2 `50307d4c` with E4M3 KV and six 262,144-position slots.
Each request stream ran three turns with temperature zero, seed 42,
and a 96-token cap. Each process began fresh.

| Extra final-prefill steps | Aggregate tok/s | Cold / warm decode tok/s per stream | Cold / warm TTFT (ms) | Cold / warm SSE event-gap p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| 0 | 69.23 | 31.44 / 21.46 | 3,915 / 246 | 133.11 / 133.20 |
| 1 | 69.23 | 30.89 / 21.06 | 3,826 / 253 | 136.92 / 137.27 |
| 3 | 68.97 | 31.02 / 20.95 | 3,752 / 265 | 136.65 / 136.49 |
| Pinned NVIDIA Sync vLLM | 27.67 | 34.88 / 15.22 | 13,248 / 1,514 | 158.40 / 1,209.37 |
| Pinned llama.cpp | 22.22 | 19.31 / 16.74 | 24,368 / 1,774 | 179.60 / 182.78 |

The three-step trial reduced median cold TTFT by 163 ms. Its
warm TTFT rose by 19 ms and both decode rates fell. The single-step
trial narrowed the first-token gain and also reduced decode rate.
Both policies stayed in the experimental checkout. The archived
provider replays matched requests and generated different greedy
completions. SSE events can carry several tokens.

The reanalysis of 23 four-request graphs in the earlier signed
Nsight Systems trace measured 102.63 ms in the target phase and
20.67 ms in the draft. The medians of summed target kernel times
were 45.94 ms for NVFP4 projections, 33.28 ms for FP8 projections,
10.42 ms for attention on 22 graphs, and 7.73 ms for recurrence.
GPU gaps between target kernel activity accounted for 0.69 ms.
This trace does not measure hardware stalls or achieved bandwidth.

`shortlist-study/packed-verifier-stack/cold-prefill-cohort/` in
the resident-admission experiment contains the comparison,
`profile-breakdown.json`, and cycle receipts. The six serving
receipts span `cycle-20261203-190226.json` to
`cycle-20261203-190445.json`.

## 2026-12-03 Intermediate packed verifier widths

The experiment compared 12 and 15 tree nodes per request at
draft planner temperatures 1.5 and 1.0. The tree ran when
four requests were ready and none was still prefilling.
The signed control was the nine-row fork in `3687b44`. Each
process reserved six 262,144-position slots and used the same
NVIDIA Qwen `dbb8f445`, DFlash2 `50307d4c`, E4M3 KV,
9,122-token prompts, three turns, 96-token cap, temperature
zero, and seed 42.

### Packed ancestry regression

The initial 48- and 60-row trials passed the fixed real-weight
fixture. The HTTP replay matched 48 request records and differed
on 31 native completions. The 12-node build differed on 15 of
24 completions and the 15-node build on 16 of 24. Those replays
were excluded from the speed comparison. The 15-node binary
with the tree disabled matched all 12 native completions and
delivered 68.28 aggregate tok/s.

The exact coding trajectory reproduced the failure in the first
tree round at a 9,122-token prefix. In slot 1 the root logits
matched, and the child on the observed path predicted token
42,029 instead of 1,209. The Gated DeltaNet verifier had applied
the first request's lineage table to every packed request. The
fixed fixture assigns distinct parent maps to its four slots
so a missing lineage offset changes the expected logits.

### Real-weight parity and verifier cost

Each repaired build matched a serial reference on every tested
verifier logit and on 993,280 BF16 continuation logits after
committing paths into four separate slots. The coding fixture
replayed 18 consecutive exact tree rounds for 12 nodes and 17
for both 15-node variants, ending when the first request hit
the 96-token reference cap.

| Nodes per request | Target rows | Exact BF16 verifier logits | Tree median (ms) | Paired fork median (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 48 | 11,919,360 | 107.73 | 100.78 |
| 15 | 60 | 14,899,200 | 114.81 | 100.84 |
| 15, batched DeltaNet | 60 | 14,899,200 | 114.31 | 100.68 |

The batched variant used one launch per Gated DeltaNet convolution
and one per recurrence across four requests. This reduced the
median target pass by 0.51 ms against the 15-node build. These
six-sample tests measured elapsed graph time. Register use, spills,
occupancy, memory bandwidth and stall counters were unmeasured.

### Four-client Responses replays

Two opposite-order replays per build matched all 72 native
request and completion records. Each replay began with a fresh
process and retained shared prefixes during the workload. Cold
decode measures each stream's first turn. The eight bounded
serving cycles took 26–28 seconds each. Median GPU clocks among
samples above 2,000 MHz ranged from 2,398 to 2,411 MHz.

| Build | Aggregate tok/s | Cold / warm decode tok/s per stream | Cold / warm TTFT (ms) | Cold / warm SSE event-gap p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Signed fork `3687b44` | 67.93 | 31.53 / 22.42 | 3,930 / 290 | 133.00 / 133.36 |
| 12-node tree | 69.84 | 29.71 / 22.49 | 3,938 / 246 | 140.58 / 140.85 |
| 15-node tree | 69.09 | 31.47 / 22.00 | 3,939 / 248 | 147.37 / 147.82 |
| 15-node tree, batched DeltaNet | 68.14 | 31.04 / 22.40 | 3,945 / 249 | 146.75 / 147.65 |
| Pinned NVIDIA Sync vLLM | 27.67 | 34.88 / 15.22 | 13,248 / 1,514 | 158.40 / 1,209.37 |
| Pinned llama.cpp | 22.22 | 19.31 / 16.74 | 24,368 / 1,774 | 179.60 / 182.78 |

An SSE event can carry multiple output tokens. The archived provider
replays matched the requests and returned different greedy completions.
llama.cpp used GGUF repacks of the NVIDIA checkpoint and draft model.

The 12-node tree reduced verifier rounds from 63 to 56–57 and
raised aggregate throughput 2.8%. Its cold per-stream decode fell
5.8%. The 15-node tree preserved cold decode within 0.3% of the
control and increased the cold event-gap p95 by 14.37 ms. The
batched variant saved 0.51 ms in the isolated pass and delivered
lower aggregate and cold decode rates than the unbatched 15-node
variant. All three tree variants remained below vLLM on cold
per-stream decode. The candidates stayed experimental.

`shortlist-study/packed-verifier-stack/packed-middle/repaired-http.json`
in the resident-admission experiment contains both replay orders.
The serving receipts span `cycle-20261203-185436.json` through
`cycle-20261203-185754.json`. The isolated parity receipts are
`cycle-20261203-185034.json`, `cycle-20261203-185203.json` and
`cycle-20261203-185334.json`.

## 2026-12-03 Tree verification during single-request serving

This experiment rebased the 21-node DFlash2 tree on the signed
`3687b44` fused-fork engine. The worker uses the tree while
serving one request in a busy period. Once a second request
overlaps or queues behind it, the worker uses the nine-row fork
until it becomes idle. The tree planner uses the screened
temperatures 1.25 and 2.25 on either side of the 12,288-token
attention threshold. The wider tree stayed opt-in for the trial.

The same GB10, NVIDIA Qwen `dbb8f445`, DFlash2 `50307d4c`,
E4M3 KV, and six 262,144-position slots were used for both native
builds. Each client ran three turns with a 96-token cap,
temperature zero and seed 42. The one- and four-client results
average two opposite-order replays. The eight-client comparison
uses one pair. All 108 native request and completion checks
matched. Pinned vLLM used the same requests and returned
different greedy completions.

| Initial tokens | Clients | Control / candidate / vLLM aggregate tok/s | Control / candidate / vLLM cold decode tok/s per stream |
| ---: | ---: | ---: | ---: |
| 9,122 | 1 | 22.04 / 24.02 / 14.30 | 40.81 / 45.64 / 44.20 |
| 9,122 | 4 | 68.08 / 67.51 / 27.67 | 30.94 / 31.05 / 34.88 |
| 9,122 | 8 | 93.94 / 96.65 / 29.78 | 24.84 / 24.69 / 14.78 |
| 18,207 | 1 | 15.87 / 16.85 / 10.81 | 39.31 / 45.54 / 43.05 |
| 18,207 | 4 | 48.25 / 48.32 / 19.92 | 27.32 / 27.11 / 24.65 |
| 18,207 | 8 | 69.51 / 68.53 / 29.72 | 20.83 / 22.77 / 14.40 |

Single-client verification rounds fell from 57 to 47 at 9,122
input tokens and from 52 to 43 at 18,207 in both orders. Warm
decode reached 33.46 and 38.57 tok/s against vLLM's 31.04 and
28.92 tok/s. The candidate's cold event-gap p95 was 110.92 and
116.19 ms. The one-client control measured 106.09 and 110.09 ms,
and vLLM measured 122.93 and 117.64 ms. An event can contain
multiple output tokens.

The candidate executed zero tree rounds at four and eight clients.
Short four-client cold decode remains below pinned vLLM. Long
eight-client warm decode fell from 16.74 to 16.08 tok/s in the
single pair. The complete TTFT, event-gap, decode and per-round
metrics are in `repeat.json`.

At each of the two initial prefix lengths, the 21-node graph
matched 5,214,720 BF16 logits and another 5,214,720 continuation
logits after committing each path. The graph took 90.30 and
95.11 ms against 84.44 and 88.11 ms for the same-binary fork.
The candidate passed 26 Rust tests, five Responses conformance
checks, 25 formal cases and 31 expected mutations. The scheduler
suite checked the existing protocol. Serving replays measured
the new busy-period guard. GPU clock medians matched within each
pair at 2,398 or 2,411 MHz in samples with at least 90% utilization.
Strict Clippy passed after changing a buffer length comparison to
an emptiness check. Its rebuilt executable had the same SHA-256
as the benchmarked binary.

Separate real-weight checks crossed a cache-page boundary at
9,215 tokens, the attention cutoff at 12,287, and page boundaries
at 65,535 and 131,071. Each check matched 5,214,720 BF16 node
logits and the same number of post-commit logits. At 131,071
tokens the tree graph took 158.01 ms and the fork took 128.45 ms.
The 262,123-token run reached the bounded command deadline before
printing a parity result.

An offline screen replayed the four captured short cold requests
with fixed tree widths from 9 through 17 and six temperatures.
At 14 nodes the lowest median was 19 verification rounds, against
21.5 for the signed fork. The best 15- and 16-node configurations
used 18.5 median rounds. The simulated starts were synchronized.
These counts exclude GPU cost, admission, and serving interleaving.

Raw traces, build fingerprints and source patches are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/exclusive-tree/`.
The initial parity receipt is `cycle-20261203-181330.json`. The
boundary receipts are `cycle-20261203-182235.json` and
`cycle-20261203-182941.json`. The offline screen is
`concurrent-width-screen.json`. The timeout receipt is
`cycle-20261203-182413.json`.

## 2026-12-03 Wider packed projection groups

The projection sweep reused the same physical allocation for each
packing layout, repacked before each sample, evicted 64 MiB from L2
and rotated the measurement order. The native control grouped eight
output tiles with 128 input elements. The sweep tested 16- and
32-tile output groups and a 512-input group. All three layouts
matched 255,248,608 BF16 output words each over 54 cases.

| Synthetic NVFP4 projection | 128 inputs | 512 inputs |
| --- | ---: | ---: |
| Down, 9 rows | 270.3 µs | 248.8 µs |
| Down, 36 rows | 259.1 µs | 250.8 µs |
| Gate and up, 36 rows | 454.7 µs | 457.7 µs |
| Vocabulary, 36 rows | 3,182.6 µs | 3,206.1 µs |

Applying the 512-input layout to all NVFP4 projections matched
22,348,800 verifier logits and 2,483,200 continuation logits bit
for bit. Median target graph time changed from 101.13 to 101.25 ms
at 36 rows and from 113.04 to 113.07 ms at 54 rows.
The two-token-tile NVFP4 decode kernel used 80 registers per
thread, up from 76. The 128-column verifier kernel used 126 in
both builds. Compiler spill counts were zero. Achieved bandwidth,
active warps and hardware stall counters remain unmeasured.

The short coding replays started at signed engine `3687b44`, with
the NVIDIA Qwen checkpoint `dbb8f445`, DFlash2 `50307d4c`, E4M3
KV and six 262,144-position slots. They ran three turns per client
starting at 9,122 tokens, with a 96-token output cap, temperature
zero, and seed 42. All 30 native request and completion records
matched across the two opposite-order pairs.

| Clients | Engine | Aggregate tok/s | Cold / warm decode tok/s per stream | Cold / warm TTFT | Cold SSE-gap p95 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Native control | 21.71 | 40.21 / 27.81 | 3,520 / 126 ms | 108.20 ms |
| 1 | All NVFP4, 512 inputs | 21.93 | 40.74 / 28.11 | 3,497 / 126 ms | 106.38 ms |
| 1 | Pinned Sync vLLM | 14.30 | 44.20 / 31.04 | 6,780 / 1,412 ms | 122.93 ms |
| 4 | Native control | 67.37 | 31.41 / 20.74 | 4,027 / 252 ms | 135.03 ms |
| 4 | All NVFP4, 512 inputs | 67.40 | 31.08 / 21.45 | 3,990 / 300 ms | 133.82 ms |
| 4 | Pinned Sync vLLM | 27.67 | 34.88 / 15.22 | 13,248 / 1,514 ms | 158.40 ms |

Native values average each arm's two replays. An SSE event can
carry multiple output tokens. The pinned vLLM run used the same
requests and returned different greedy completions.

### 512 inputs on the down projection

The selective build kept the original packing for gate/up,
vocabulary, and FP8 projections. Its 36- and 54-row graph
medians were 101.08 and 113.68 ms. It matched the same verifier
and continuation logits and all 30 native request and completion
records from its two opposite-order replay pairs.
The selective two-token-tile kernel used 52 registers and zero
spills in the compiler audit. The 128-column verifier kernel
used 126 registers and zero spills.

| Clients | Control / selective aggregate tok/s | Control / selective cold decode tok/s per stream | Control / selective cold TTFT |
| ---: | ---: | ---: | ---: |
| 1 | 21.99 / 21.61 | 40.77 / 39.94 | 3,492 / 3,533 ms |
| 4 | 69.42 / 67.53 | 31.26 / 31.36 | 3,931 / 4,014 ms |

Four-client aggregate throughput fell in both pairs. The broad
layout improved single-client decode in both pairs and increased
four-client warm TTFT by 48 ms on average. Both layouts were
rejected for serving.

The allocation sweep, isolated patches, GPU clock samples and
receipts are in
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/wider-weight-groups/`.
The allocation sweep is `results.jsonl` from
`cycle-20261203-175945.json`. The serving comparison is
`comparison.json`. The selective proof is
`down-only/parity-36.json`, `down-only/parity-54.json` and
`down-only/comparison.json`. The two parity cycle receipts
are `cycle-20261203-180446.json` and `cycle-20261203-180517.json`.

## 2026-12-03 Bulk weight copies on GB10

The experiments started from `3687b44` and used the NVIDIA Qwen
checkpoint `dbb8f445` and DFlash2 `50307d4c` on the fixed SM 12.1
GB10 with driver `580.196.07`. Each native server used E4M3 KV,
2,048-row prefill chunks and six slots of 262,144 positions each.
The coding replay used 9,122 initial tokens, three turns per
client, a 96-token cap, temperature zero and seed 42. Each replay
started a fresh server and included an API and tool-call smoke test.

Packed weights were swizzled at load time so the bulk copy could
move one contiguous weight group into shared memory. The CUDA
barriers tracked the weight copy separately from the row-wise
activation copies. The weight formats, arithmetic and cache
precision were preserved. [CUDA 13.0 PTX ISA](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html)

### Verifier results

The swizzled and double-buffered layouts each matched 122,097,888
BF16 output words in the 55-shape synthetic sweep. The buffer-count
and nine-row tuning sweep repeated this check. Using one physical
packed allocation for the control, swizzle-only and bulk layouts
matched another 53,389,536 BF16 words per candidate. That sweep
repacked weights before each sample, evicted 64 MiB from L2 and
rotated the measurement order. At 36 rows the layer-weighted
isolated FP8 sum fell from 31.01 to 30.90 ms and the NVFP4 sum
from 44.89 to 44.24 ms. At 512 rows the NVFP4 sum fell from
74.18 to 70.06 ms. These sums use layer counts and omit the
operators between projections.

Both bulk builds matched 22,348,800 BF16 verifier and 2,483,200
continuation logits across the real-weight 36- and 54-row cases.
The double-buffered bulk build took 101.35 and 113.16 ms in the
respective target graphs. The tuned build added a 48-row FP8 tile
for 36 active rows, a third buffer for selected NVFP4 down
projections and a dedicated nine-row dispatch. It took 101.50
and 113.76 ms against 101.13 and 113.04 ms for the signed
control. Both bulk builds matched the pinned 96-token native
greedy fixture.

Across 23 four-client verifier graphs per build, Nsight Systems
measured 122.57 ms for the complete control graph and 123.64 ms
with double-buffered bulk copies. The sum of the FP8 and NVFP4
target projection medians was 78.70 and 79.62 ms. FP8 registers
per thread fell from 104 to 72 and NVFP4 fell from 126 to 78.
Both projection families compiled with zero spills. Each bulk
kernel used 16 additional bytes of shared memory for the barriers.
The Nsight Compute probe matched another 83,226,624 BF16 words
per layout at 36 and 2,048 rows. It returned `ERR_NVGPUCTRPERM`.
Achieved bandwidth, active warps and hardware stall counters
remain unmeasured. [NVIDIA profiling permissions](https://developer.nvidia.com/ERR_NVGPUCTRPERM)

### Short coding replays

| Build | Clients | Aggregate tok/s | Cold / warm decode tok/s per stream | Cold / warm TTFT | Cold / warm SSE-gap p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native control | 1 | 21.70 | 40.37 / 27.97 | 3,556 / 127 ms | 107 / 107 ms |
| Tuned bulk | 1 | 22.16 | 40.98 / 28.39 | 3,441 / 126 ms | 106 / 106 ms |
| Pinned Sync vLLM | 1 | 14.30 | 44.20 / 31.04 | 6,780 / 1,412 ms | 123 / 123 ms |
| Pinned llama.cpp | 1 | 12.98 | 31.24 / 28.98 | 8,867 / 504 ms | 134 / 132 ms |
| Native control | 4 | 68.21 | 31.03 / 20.84 | 4,014 / 250 ms | 135 / 135 ms |
| Tuned bulk | 4 | 67.13 | 30.63 / 21.31 | 3,937 / 249 ms | 136 / 136 ms |
| Pinned Sync vLLM | 4 | 27.67 | 34.88 / 15.22 | 13,248 / 1,514 ms | 158 / 1,209 ms |
| Pinned llama.cpp | 4 | 22.22 | 19.31 / 16.74 | 24,368 / 1,774 ms | 180 / 183 ms |

The tuned comparison averages two opposite-order native pairs
with GPU clock logs. Median active SM clocks were 2,525–2,528 MHz
for the controls and 2,509–2,528 MHz for the candidates. Active
samples had at least 90% GPU utilization. An earlier control
replay reached 60.18 aggregate tok/s at four clients and had no
clock log. The repeat with clock logging is the comparison shown
above. SSE gaps measure delivered events that can carry several
tokens. The pinned vLLM replay used the same requests and returned
different greedy completions. Pinned llama.cpp `ee467158` used GGUF
repacks of the same NVIDIA target and draft with E4M3 target KV and
BF16 draft KV. It also returned different greedy completions.

In a separate pair of opposite-order four-client replays,
double-buffered bulk copies moved aggregate throughput from 69.11
to 69.63 tok/s and cold decode from 31.80 to 31.26 tok/s per
stream. Cold TTFT fell from 3,939 to 3,822 ms and cold SSE-gap p95
rose from 133.03 to 137.47 ms. All 84 native request and completion
records matched across the double-buffered, tuned, and clock-logged
tuned comparisons. The wide bulk-copy verifier builds stay in the
experimental checkout.

### Bulk copies for prompt-sized NVFP4 projections

The narrowed build used bulk copies only on aligned NVFP4 prompt
projections above 128 rows. It matched 3,973,120 BF16 logits bit
for bit against the pinned vLLM fixtures, including eager and
captured 65- and 512-row final chunks after 8,192 cached tokens
and their decode handoffs. All 30 native request and completion
records matched across the two opposite-order short replay pairs.

| Clients | Control / candidate aggregate tok/s | Control / candidate cold decode tok/s per stream | Control / candidate cold TTFT |
| ---: | ---: | ---: | ---: |
| 1 | 21.60 / 21.22 | 40.30 / 39.51 | 3,604 / 3,682 ms |
| 4 | 67.26 / 67.41 | 31.10 / 30.99 | 4,027 / 3,981 ms |

The prefill-only build stays in the experimental checkout. The
real-weight receipt is `cycle-20261203-174529.json` and the
serving comparison is `prefill-http-comparison.json`.

### Four-client 32-row verifier

An offline screen used the captured draft scores and serial target
continuations from four short cold requests. At a shared budget
of nine verification rows per active request, the median finish
round moved from 21.5 with the signed fork to 21.0 with a pooled
budget and an eight-row minimum. The last request finished at
round 24 versus 25. This simulation synchronized the four starts
and excluded measured GPU cost and serving interleaving.

A separate candidate shortened the alternate branch to one row
at exactly four active requests. The primary path and draft
proposal length stayed the same. The 32 target rows fit in one
FP8 row tile. The real-weight target graph took 99.14 ms versus
101.13 ms at 36 rows and matched 7,946,240 BF16 logits and
993,280 continuation logits after mixed fork commits.

Across two opposite-order four-client replays, aggregate throughput
fell from 68.46 to 66.89 tok/s and cold decode from 31.84 to 29.89
tok/s per stream. Warm decode rose from 20.69 to 21.33 tok/s and
cold SSE-gap p95 stayed at about 134 ms. All 24 native request and
completion records matched. The 32-row fork was rejected for serving.
The parity receipt is `cycle-20261203-175342.json` and
the replay comparison is `short-fork/short-fork-http-comparison.json`.

The patch, raw replies, GPU samples and cycle receipts are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/split-verification-draft/`.
The allocation-controlled sweep is `same-allocation/same-allocation.jsonl`
from `cycle-20261203-174013.json`. The Nsight Systems summaries are
`bulk-trace-control.json` and `bulk-trace-candidate.json`. The
four tuned serving replay receipts are `cycle-20261203-174018.json`,
`cycle-20261203-174056.json`, `cycle-20261203-174135.json` and
`cycle-20261203-174213.json`. The replay comparison is
`observed-http-comparison.json`.

## 2026-12-03 Fused Gated DeltaNet fork verification

Each recurrent head now loads its FP32 state once and snapshots
the register values at the chosen fork. The primary run and its
alternate share the same CTA. The convolution reads both paths
from the packed input and original history in one launch. This
preserves each path's BF16 rounding and FP32 update order.

The existing NVIDIA Qwen `dbb8f445` and DFlash2 `50307d4c` used
E4M3 KV and six slots with 262,144 positions each. The final build
matched 22,348,800 verifier logits and 2,483,200 continuation
logits bit for bit across the four- and six-request fixtures.
At four requests the target-only fixture median fell from
102.31 to 101.13 ms. Both pinned 96-token generation fixtures
matched the native serial path. Strict Clippy, 26 Rust tests,
five Responses conformance tests, 25 formal cases and 31
expected mutations passed.

### Four-client GPU trace

Nsight Systems captured 20 control and 23 fused verifier
graphs at four active requests. The selected recurrent kernel
used 512 threads, 102 registers per thread and zero spills.
The prior recurrence used 256 threads and 104 registers per
thread. The trace recorded zero per-thread local memory for
both recurrent kernels.

| Median per four-request graph | Native control | Fused fork |
| --- | ---: | ---: |
| Complete speculative graph | 124.79 ms | 123.22 ms |
| Target phase | 104.25 ms | 102.63 ms |
| Recurrent kernel time | 9.25 ms | 7.73 ms |
| Convolution kernel time | 0.83 ms | 0.68 ms |
| Target gaps between kernels | 0.88 ms | 0.69 ms |
| Recurrent and convolution launches | 768 | 384 |

Achieved memory bandwidth, active warps, and stall reasons
were outside this profile.

### Matched serving replays

The final build replayed 9,122- and 18,207-token coding prompts
at one, four, and eight clients. Each client ran three turns
with a 96-token output cap, temperature zero and seed 42. The native checks matched
162 request and completion records across selection, final,
profiled and repeat replays. Pinned NVIDIA Sync
vLLM ran the same requests and emitted different greedy
completions. The short one- and four-client llama.cpp results use
GGUF repacks of the same NVIDIA target and draft, with E4M3 target
KV and BF16 draft KV.

| Initial tokens | Clients | Control / fused / vLLM aggregate tok/s | Control / fused / vLLM cold decode tok/s per stream |
| ---: | ---: | ---: | ---: |
| 9,122 | 1 | 22.00 / 21.98 / 14.30 | 40.78 / 40.74 / 44.20 |
| 9,122 | 4 | 67.81 / 69.90 / 27.67 | 30.88 / 31.36 / 34.88 |
| 9,122 | 8 | 92.32 / 93.22 / 29.78 | 23.83 / 24.25 / 14.78 |
| 18,207 | 1 | 15.78 / 15.82 / 10.81 | 39.23 / 39.30 / 43.05 |
| 18,207 | 4 | 48.43 / 48.47 / 19.92 | 27.64 / 26.49 / 24.65 |
| 18,207 | 8 | 69.55 / 68.20 / 29.72 | 21.77 / 22.64 / 14.40 |

Across the two selection replays and final four-client short
replay, the 512-thread version raised mean cold decode from
30.63 to 31.59 tok/s per stream and aggregate throughput from
67.60 to 68.87 tok/s. The 256-thread fusion averaged 31.42
cold tok/s and 67.69 aggregate tok/s in its two selection
replays. In the final long eight-client replay, warm TTFT fell
from 1,137 to 965 ms and warm SSE-gap p95 rose from 286 to
323 ms. SSE gap metrics measure event delivery, and an event
can contain several output tokens.

Across three short eight-client pairs, the native control and
fused version averaged 92.90 and 92.87 aggregate tok/s. The first
fused replay reached 229.20 ms cold SSE-gap p95. The two
alternating repeats measured 153.16 and 152.91 ms, against
160.39 and 155.27 ms in the respective controls. The additional
replays are in `eight-repeat-comparison.json`. Pinned vLLM
still leads single-client cold decode at both lengths, short
single-client warm decode, and short four-client cold decode.

The build, formal, conformance, parity and serving receipts
are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/packed-seventeen/`.
The decisive build receipt is `cycle-20261203-170624.json`.
The two final parity receipts are `cycle-20261203-170947.json`
and `cycle-20261203-171001.json`. The final HTTP matrix is in
`qualified-comparison.json`. The CUDA graph summaries are in
`fused-profile.json`. The source patch and binary fingerprints
are in `fused-qualified.patch` and `fused-qualified.sha256`.

The results cover greedy coding replays and the two generation
fixtures. Full-window generation quality and the 500,000-token
generative-provider qualification remain open.

## 2026-12-03 Four-client Qwen verifier and projection trials

The GB10 runs started from the signed nine-row fork with the grouped
weight layout from `eb50d5e`. All native processes used the NVIDIA
Qwen checkpoint `dbb8f445`, DFlash2 `50307d4c`, E4M3 target KV, and
six slots with 262,144 positions each. Each client ran the same three
coding turns at temperature zero with seed 42 and a 96-token cap.
New processes started each replay with an empty request cache. The
pinned Sync vLLM deployment used the same requests and returned
different greedy completions.

| Short four-client comparison | Aggregate tok/s | Cold / warm decode tok/s per stream | Cold SSE-gap p95 |
| --- | ---: | ---: | ---: |
| Native fork control for the tree | 68.18 | 30.99 / 21.21 | 134.50 ms |
| 17-node verifier | 67.38 | 28.97 / 21.76 | 157.88 ms |
| 17-node verifier with 72-row tiles | 67.29 | 29.24 / 21.87 | 157.37 ms |
| Native fork control for projection tiles | 69.24 | 31.51 / 21.07 | 134.41 ms |
| Native fork with 48-row projection tiles | 67.54 | 31.59 / 21.97 | 135.08 ms |
| Pinned Sync vLLM | 27.67 | 34.88 / 15.22 | 158.40 ms |

Each native row averages two replays at 9,122 initial tokens,
with both candidates bracketed by controls in their respective
experiments. The four-client SSE metric measures event gaps.
An event can contain several output tokens.

The 17-node verifier at temperature 1.5 ran when two to four
requests were ready and no admitted request was still prefilling.
It reduced the three-turn verification count from 60–63 to
53–54. Both tree builds matched 16,885,760 BF16 logits and
993,280 continuation logits across four independent slots with
9,122 cached tokens. Their median target graph times were
127.45 ms and 126.88 ms. Their respective nine-row control
graphs took 103.04 ms and 102.75 ms. The first parity test's
control fixture tried to upload 54 positions into a 36-row
buffer. The corrected fixture uploaded exactly the active rows.
All 48 tree candidate HTTP outputs matched their native controls.

An offline follow-up switched between the nine-row fork and the
17-node tree using their predicted accepted tokens and measured
target graph costs. Across the four captured short cold
trajectories, the fixed fork cost 87 normalized rounds. No
tested switching threshold reduced that cost. A selector given
the true next tokens in advance reached 77.97 normalized rounds.
This bound uses independent trajectories and excludes draft time
and serving interleaving.

The projection sweep compared two tile layouts on representative
matrix shapes and checked 33,713,888 BF16 output words per candidate
with deterministic synthetic inputs. The selected 36-row layout
used 92 FP8 and 76 NVFP4 registers per thread, with zero spills.
It cut isolated projection time by 8.7–31.0% across the three
FP8 shapes and 7.1–24.7% across the two NVFP4 MLP shapes. The
vocabulary projection kept the original dispatch. The real-weight
four-slot verification matched 8,939,520 BF16 logits and 993,280
continuation logits. The median target graph took 102.75 ms versus
102.31 ms for the control. All 90 candidate HTTP requests and
completions matched. Short eight-client cold event-gap p95 rose
from 155.52 to 227.28 ms in the wider replay. The projection
variants and both trees stay in the experiment checkout.

The raw data and patches are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/packed-seventeen/`.
The four-slot tree parity receipts are `cycle-20261203-164509.json`
and `cycle-20261203-164617.json`. The projection sweep receipt is
`cycle-20261203-165124.json` and the real-weight fork receipts are
`cycle-20261203-165304.json` and `cycle-20261203-165416.json`.
The two comparison files are `packed-seventeen-comparison.json`
and `four-comparison.json`. Hardware stall counters, active warps,
and achieved memory bandwidth were outside these measurements.

## 2026-12-03 Wider verification with the packed weight layout

The replay used the weight layout from signed `eb50d5e`, six
262,144-position slots, NVIDIA Qwen `dbb8f445`, DFlash2
`50307d4c`, and E4M3 target KV. The tree runs selected a wider
verifier while a single request occupied the worker. The
short replay used 21 nodes with the smaller NVFP4 row tile.
The long replay used 13 nodes. The native control used the
nine-row fork. Each client ran three turns at temperature zero
with seed 42 and a 96-token cap. All 84 native request and
completion checks, including the alternate-width one-client
runs, matched the control. Pinned vLLM received the same
requests and returned different greedy completions.

| Initial tokens | Clients | Native fork / tree aggregate tok/s | Native fork / tree / vLLM cold decode tok/s per stream | Native fork / tree cold SSE-gap p95 |
| ---: | ---: | ---: | ---: | ---: |
| 9,122 | 1 | 21.99 / 23.92 | 40.73 / 45.53 / 44.20 | 106.22 / 111.16 ms |
| 9,122 | 4 | 68.17 / 66.85 | 30.38 / 30.81 / 34.88 | 135.14 / 135.55 ms |
| 9,122 | 8 | 91.51 / 93.85 | 23.63 / 24.23 / 14.78 | 198.92 / 156.91 ms |
| 18,207 | 1 | 15.79 / 16.64 | 39.19 / 42.50 / 43.05 | 110.25 / 112.11 ms |
| 18,207 | 4 | 47.91 / 48.34 | 26.62 / 26.97 / 24.65 | 150.78 / 150.90 ms |
| 18,207 | 8 | 66.81 / 67.98 | 22.45 / 22.34 / 14.40 | 177.80 / 177.96 ms |

The 21-node verifier cut short single-client rounds from 57
to 47 and reached 33.37 warm decode tok/s. At 18,207 input
tokens it reached 45.45 warm decode tok/s and 16.96 aggregate
tok/s, with lower cold decode than the 13-node run. The
long eight-client tree replay used seven tree rounds out of
84 and warm SSE-gap p95 rose from 177.73 to 328.46 ms.
The tree policies stay experimental. SSE events can contain
multiple output tokens.

The real-weight parity test compared every tree node's logits
and every accepted-path continuation against independent paths.
At 9,122 and 18,207 cached tokens, the 13-node target graph took
87.23 and 90.61 ms. The 21-node target graph took 90.31 and
94.74 ms. The control graphs took 84.95–85.15 and 88.70–88.85 ms.

The tree's common prefix uses paired KV loads. The kernel trial
compared pipelined and immediate loads with either 256 or 512
threads per Gated DeltaNet recurrence block. All four variants'
BF16 logits matched. Each timed graph used the same target
checkpoint, causal paths, and split reduction order.

| Cached tokens | Pipelined, 256 threads | Immediate, 256 threads | Pipelined, 512 threads | Immediate, 512 threads |
| ---: | ---: | ---: | ---: | ---: |
| 9,122 | 87.65 ms | 88.20 ms | 87.64 ms | 88.25 ms |
| 18,207 | 91.10 ms | 92.29 ms | 91.13 ms | 92.31 ms |

On the long HTTP replay, the two immediate-load variants took
46 rounds and reached 41.90 and 41.87 cold decode tok/s. Paired
overlap at 256 threads took the same 46 rounds and reached
42.45 tok/s. All nine candidate completion records matched the
native fork. The original pipeline and 256-thread recurrence
remain the faster tree configuration on this workload. The
recurrence used 223 registers per thread at 256 threads and
120 at 512, with zero spills. Both paired attention kernels
used 80 registers per thread and zero spills. Hardware warp,
stall, and bandwidth counters were outside the measurement.

A planner screen captured 597 exact next-token positions from
three long single-client requests and all four short cold
requests in the concurrent replay. The captured prompt digests
match the HTTP requests. The serial target trajectory and the
original 16 candidates and transition scores matched at each
position. The screen compared 143 fixed width and temperature
settings. On the long cold turn, 16 nodes at temperature
1.625 saved one round and 21 nodes at 2.25 saved two, relative
to the 13-node control's 20 rounds. The long three-turn totals
were 45, 43, and 46 rounds. The four short concurrent prompts
were replayed as independent trajectories. Their simulated
total was 87 rounds with the signed fork, 84 for the best
nine-row alternative, and 75 with a 17-node tree at temperature
1.5. Those counts exclude interleaving and target compute time.

### Live replay of the selected planners

Each selected long-prompt policy ran twice, in reverse order
around a 13-node control. The 16-node target graph took
92.00 ms at 18,207 cached tokens. The recalibrated 21-node
graph took 94.81 ms. The test matched all 3,973,120 and
5,214,720 BF16 logit words at each prefix and again after
commit. All 15 streamed request and completion checks matched
the signed native fork.

| Long single-client policy | Cold decode tok/s | Three-turn aggregate tok/s | Cold SSE-gap p95 | Verified rounds |
| --- | ---: | ---: | ---: | ---: |
| 13 nodes at 1.5 | 42.42 | 16.65 | 112.28 ms | 46 |
| 16 nodes at 1.625 | 44.18–44.21 | 16.72 mean | 113.34 ms mean | 45 |
| 21 nodes at 2.25 | 45.56–45.60 | 16.75 mean | 116.01 ms mean | 43 |
| Pinned vLLM | 43.05 | 10.81 | 117.64 ms | — |

Both selected policies led pinned vLLM on cold decode in
both repeats. The 21-node run averaged 45.58 tok/s cold and
38.57 tok/s warm. The 16-node run had the shorter event gaps.
The short-prompt 21-node result used temperature 1.25.
The screened settings still require concurrent measurement
and full-window quality validation before integration.

The stack, parity, and runtime receipts are under
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/packed-verifier-stack/`.
The two tree parity receipts are `cycle-20261203-161407.json`
and `cycle-20261203-161546.json`. The four-variant parity
receipt is `cycle-20261203-162229.json`. The capture receipts
are `cycle-20261203-162640.json` and `cycle-20261203-162802.json`.
The selected planner parity receipts are
`cycle-20261203-163129.json` and `cycle-20261203-163244.json`.
Their serving receipts run from `cycle-20261203-163334.json`
through `cycle-20261203-163524.json`. All 28 bounded cycles
completed within their 300-second deadlines.

## 2026-12-03 Grouped FP8 and NVFP4 weight layout

The native packer places the existing 128-input groups for eight
adjacent 16-output tiles together. Decode and prefill read the
same layout and retain their accumulation order. Split checkpoint
matrices pack into global output rows, including when a shard
boundary crosses a group. Unaligned matrix dimensions use the
original order. The allocation size and quantized values are
identical.

The isolated GB10 sweep compared the original layout and two
group sizes across 49 matrix shapes and row counts, with a
64 MiB cache eviction pass before each timed kernel. Both
variants matched the control's BF16 outputs across 181,321,152
comparisons. Weighted by the target's projection counts, the
eight-tile layout reduced the sum of isolated projection times
by 13.1–14.8% at 9–54 verification rows. The four-tile layout
had mixed results. The split-packing test compared another
467,072 packed bytes, including FP8 normalization, NVFP4 scales,
and cases using the original order.

The prototype and integrated implementation ran the matched
HTTP coding workloads in opposite orders to the native fork
control with draft warm-up by width. Each process started with
an empty request cache and used six 262,144-position slots,
NVIDIA Qwen `dbb8f445`, DFlash2 `50307d4c`, and E4M3 target KV.
Each client ran three turns, with temperature zero, seed 42,
and a 96-token cap. All 156 native request and completion
records matched. The pinned vLLM results use the same requests
and differ on the greedy completions.

| Initial tokens | Clients | Control / layout aggregate tok/s | Control / layout / vLLM cold decode tok/s per stream | Control / layout cold SSE-gap p95 |
| ---: | ---: | ---: | ---: | ---: |
| 9,122 | 1 | 21.60 / 22.01 | 40.01 / 40.83 / 44.20 | 108.09 / 105.99 ms |
| 9,122 | 4 | 65.96 / 67.21 | 30.09 / 31.09 / 34.88 | 141.24 / 135.23 ms |
| 9,122 | 8 | 91.27 / 92.68 | 23.26 / 24.61 / 14.78 | 176.12 / 157.55 ms |
| 18,207 | 1 | 15.69 / 15.81 | 38.60 / 39.15 / 43.05 | 111.92 / 110.50 ms |
| 18,207 | 4 | 47.46 / 48.04 | 26.95 / 27.34 / 24.65 | 152.58 / 150.24 ms |
| 18,207 | 8 | 66.90 / 67.67 | 21.82 / 22.61 / 14.40 | 180.30 / 177.85 ms |

Native columns average the two paired results. Short four-client
cold decode improved in both pairs, from 30.57 to 31.68 tok/s
and from 29.61 to 30.50 tok/s. Eight-client aggregate throughput
at 9,122 tokens was 89.97 and 95.38 tok/s, with respective
controls of 91.55 and 90.99. SSE events may contain multiple
tokens. The full matrix includes TTFT, warm decode, and warm
event gaps. The one-client and short four-client cold rates
remain behind vLLM with the signed fork policy.

Nsight Systems measured 20 four-request verifier graphs for
the control and 19 for the integrated layout. Median graph
time fell from 127.70 to 124.69 ms. Within the target, median
FP8 projection time fell from 33.98 to 33.13 ms and NVFP4
from 47.86 to 45.90 ms. The traced FP8 prefill kernel used
104 registers per thread, up from 92, and NVFP4 used 126,
up from 80. Shared memory stayed at 24 and 27 KiB per block.
Both layouts reported zero per-thread local memory in these
traces. Active warps, stall counters, and achieved memory
bandwidth were outside the trace's coverage. Another 12
requests and completions matched in the traced pair.

The integrated sources passed strict Clippy and 26 Rust tests.
The two real-weight tests passed serial greedy parity and
batched fork verification with partial commit and continuation.
The live smoke probes covered Responses streaming, non-streaming,
function calls, and over-context rejection.

Raw results, compiler reports, binary and source digests, and
300-second bounded receipts are in `shortlist-study/packed-layout/`
under `results/autoresearch-qwen38-resident-admission-20261203/`.
The integrated CUDA and real-weight checks are in
`cycle-20261203-160010.json`, `cycle-20261203-160053.json`, and
`cycle-20261203-160112.json`. The opposite-order HTTP receipts
are `cycle-20261203-160314.json`, `cycle-20261203-160411.json`,
`cycle-20261203-160510.json`, and `cycle-20261203-160624.json`.
The traced pair used `cycle-20261203-160758.json` and
`cycle-20261203-160831.json`.

## 2026-12-03 Qwen streaming latency and prompt scheduling

The Spark trials used six 262,144-position slots, NVIDIA Qwen
`dbb8f445`, the DFlash2 draft `50307d4c`, and E4M3 target KV. The
coding replay measured three turns per client at greedy settings
with a 96-token cap. Client SSE emissions and worker events used
the same Spark clock. All 78 matched completions were identical
in the instrumented private and interleaved comparisons.

| Initial input tokens | Eight-client verifier | Aggregate tok/s | Warm SSE-gap p95 | Warm p95 gaps overlapping prefill / capture |
| ---: | --- | ---: | ---: | ---: |
| 9,122 | Private | 89.80 | 255.79 ms | 10 / 2 of 16 |
| 9,122 | Interleaved | 89.45 | 154.21 ms | 7 / 5 of 16 |
| 18,207 | Private | 65.67 | 267.44 ms | 9 / 2 of 16 |
| 18,207 | Interleaved | 68.78 | 309.21 ms | 9 / 3 of 16 |

The long interleaved replay's selected warm p95 gaps overlapped a
median 169.12 ms of prefill and 154.15 ms of verification. The
median overlap with graph capture was zero. Phases can overlap
because verification includes capture on a cache miss. The table
counts gaps with at least 1 ms of phase overlap. The short
replay reversed the previous short warm-tail result. The traced
ready batches and prefill overlap varied across the replays.

The layer-sliced prefill trial yielded after 32 of the 64 target
layers for cached final chunks up to 512 rows when at least two
other requests were ready. Each chunk kept its original token
geometry and reduction order, then committed its cache and draft
features after the last layer. The same binary ran the control
with complete layers and the candidate with two slices. All 39
matched long-run requests and completions were identical. There
were 64 slices across the sweep with an 84.89 ms median duration.

| Long-workload clients | Control / sliced aggregate tok/s | Control / sliced warm TTFT | Control / sliced cold SSE-gap p95 | Control / sliced warm SSE-gap p95 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 15.63 / 15.70 | 150.36 / 148.36 ms | 112.46 / 112.29 ms | 111.95 / 112.28 ms |
| 4 | 47.80 / 47.86 | 283.02 / 454.70 ms | 148.15 / 161.21 ms | 144.29 / 163.86 ms |
| 8 | 68.36 / 64.31 | 1,107.87 / 1,672.48 ms | 166.06 / 208.84 ms | 297.97 / 259.99 ms |

The lower eight-client warm gap came with about half a second of
additional median warm TTFT and lower aggregate throughput. The
layer-sliced scheduler stayed experimental.

An offline screen tested 882 rules routing the 13-node draft tree
between temperatures using the gap between its first two candidate
scores at the root and next depth. The three training trajectories
selected temperature 1.5 throughout. The cold turn stayed at 20
rounds and six held-out turns stayed at 119. Even selecting each
temperature with the target continuation in hand left the cold
turn at 20 rounds. That oracle was used only to bound the grid.

A second offline screen held the 16-candidate shortlist constant
and varied the tree from 9 to 24 nodes at three temperatures. The
smallest configuration that saved a round on the first cold turn
used 21 nodes at temperature 1.25. It took 19 cold, 50 training,
and 114 held-out rounds. The 13-node temperature-1.5 control took
20, 51, and 119. The replay used exact recorded continuations.

### Live single-client verifier width

The verifier scored 3,228,160 BF16 logit words at 13 nodes and
5,214,720 at 21 nodes for each prefix length. Every row and its
continuation after commit matched the independent chronological
path bit for bit. The fixture supplied deterministic tokens at
the replay's prefix lengths. A separate HTTP run used the
actual coding requests and independently checked completion parity.

| Prefix tokens | Production nine-row fork | 13-node depth-first tree | 21-node depth-first tree | 21 nodes with warp-level projections | 21 nodes with a 32-row NVFP4 tile |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 9,122 | 86.50–86.78 ms | 88.76 ms | 92.05 ms | 95.39 ms | 91.72 ms |
| 18,207 | 90.28–90.60 ms | 92.08 ms | 96.41 ms | 99.39 ms | 96.15 ms |

Each timing is the median of eight alternating target graph
replays with the fork as the within-binary control. The 21-node
graph paid 5.55 and 6.13 ms over its own fork. Reusing one weight
load across three eight-token tiles raised target time despite
zero spills. Using one 32-row NVFP4 shared-memory tile recovered
0.25–0.33 ms. That specialization used 128 threads, 126
registers per thread and 22.5 KiB shared memory. The original
64-row tile used 256 threads, 80 registers and 27 KiB. Both
reported zero spills. Active warps, hardware stalls and
achieved memory bandwidth were outside this timing's coverage.

The first live run used six resident slots and selected the
tree only when a single request occupied the worker. Each
process started with an empty request cache. Requests matched
the pinned provider receipts, including their input lengths.
The native arms produced identical completions, and the pinned
providers emitted different completions for the same requests.

| Initial tokens | Verifier or pinned provider | Aggregate tok/s | Cold decode tok/s | Warm decode tok/s | Cold SSE-gap p95 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 9,122 | Native fork | 21.69 | 40.05 | 27.81 | 108.05 ms |
| 9,122 | 13 nodes | 23.20 | 43.17 | 31.70 | 110.11 ms |
| 9,122 | 21 nodes | 23.71 | 44.89 | 32.85 | 112.86 ms |
| 9,122 | Pinned vLLM | 14.30 | 44.20 | 31.04 | 122.93 ms |
| 9,122 | Pinned llama.cpp | 12.98 | 31.24 | 28.98 | 133.64 ms |
| 18,207 | Native fork | 15.71 | 38.61 | 32.34 | 111.89 ms |
| 18,207 | 13 nodes | 16.52 | 41.89 | 37.64 | 113.50 ms |
| 18,207 | 21 nodes | 16.88 | 40.32 | 44.60 | 118.27 ms |
| 18,207 | Pinned vLLM | 10.81 | 43.05 | 28.92 | 117.64 ms |

Cold TTFT ranged from 3.51 to 3.52 seconds on the shorter native
replay and from 7.72 to 7.74 on the longer one. The pinned vLLM
times were 6.78 and 11.99 seconds. SSE event gaps can include
more than one emitted token.

The reverse-order run reproduced the short 21-node cold lead at
44.90 tok/s. The 32-row NVFP4 tile raised it to 45.06 tok/s,
with 23.82 aggregate tok/s, 33.06 warm decode tok/s and a
112.25 ms cold SSE-gap p95. The three turns used 47 speculative
rounds for either 21-node arm, 50 at 13 nodes and 57 with the
fork. The round counts exclude the serving smoke tests.

The 13-node tree led native cold decode on the longer repeat
at 41.98 tok/s, below the pinned vLLM result of 43.05. The
compact 21-node variant reached 40.47 cold and 44.76 warm tok/s,
with 16.90 aggregate tok/s. The longer repeat took 52 rounds
with the fork, 46 at 13 nodes and 42 with either 21-node arm.
The 21-node verifier remains experimental while concurrent
performance and full-window generation quality are open.

All 36 candidate request and completion checks against the
fork passed across the two runs. The experimental patches,
binary digests, compiler reports, comparison data and 22
successful bounded cycle receipts are in
`shortlist-study/wide-tree-study/` under
`results/autoresearch-qwen38-resident-admission-20261203/`.
The exact-path parity receipts are `cycle-20261203-152945.json`,
`cycle-20261203-153126.json`, `cycle-20261203-153601.json`,
and `cycle-20261203-153750.json`. HTTP receipts run from
`cycle-20261203-153235.json` through `cycle-20261203-154157.json`.

### Draft warm-up by batch width

Each slot mask and attention mode owns its CUDA graph. The first
capture at each packed draft width warms cuBLAS using DFlash2's
fixed stream and workspace. In the instrumented private-verifier
pair, the per-width policy executed six draft warm-ups per sweep,
down from 16 on the shorter workload and 17 on the longer one.
The pairs ran in opposite orders, and all 78 matched requests
and completions were identical.

| Initial input tokens | Eight-client median draft capture | Eight-client aggregate tok/s | Eight-client warm SSE-gap p95 |
| ---: | ---: | ---: | ---: |
| 9,122 | 37.20 / 12.63 ms | 93.60 / 93.19 | 225.94 / 159.44 ms |
| 18,207 | 31.33 / 9.08 ms | 66.39 / 67.83 | 197.19 / 181.20 ms |

Columns compare warm-up per mask with warm-up per width. The
instrumented warm-up receipts are `cycle-20261203-151041.json`,
`cycle-20261203-151154.json`, `cycle-20261203-151309.json`, and
`cycle-20261203-151407.json`.

The standalone native patch passed 26 Rust tests and both pinned
real-weight greedy tests, including the transition across the
attention-overlap limit. A fresh replay against signed `56692f3`
matched another 78 requests and completions. The candidate source
digest matched the source compiled on the Spark. The distinct
native binaries passed the Responses and tool-call smoke checks.

| Initial input tokens | Clients | Control / candidate aggregate tok/s | Control / candidate cold decode tok/s per stream | Control / candidate warm SSE-gap p95 |
| ---: | ---: | ---: | ---: | ---: |
| 9,122 | 1 | 21.61 / 21.54 | 39.92 / 39.79 | 108.68 / 108.72 ms |
| 9,122 | 4 | 67.00 / 67.92 | 29.97 / 30.30 | 138.99 / 138.85 ms |
| 9,122 | 8 | 90.99 / 91.80 | 24.22 / 24.36 | 161.78 / 208.87 ms |
| 18,207 | 1 | 15.59 / 15.61 | 38.21 / 38.51 | 112.19 / 112.24 ms |
| 18,207 | 4 | 47.13 / 47.04 | 26.03 / 25.67 | 153.30 / 152.51 ms |
| 18,207 | 8 | 65.99 / 66.49 | 21.91 / 22.04 | 194.89 / 254.16 ms |

Eight-client aggregate throughput improved at both input lengths
in the standalone replay. The eight-client warm gap improved in
the instrumented pair and increased in the standalone pair. The
native change retains the repeatable reduction in capture work.
Pinned vLLM still led standalone cold decode at one client on
both lengths and at four clients on the shorter workload.

The standalone build, unit, and real-weight receipts are
`cycle-20261203-151607.json`, `cycle-20261203-151646.json`, and
`cycle-20261203-151725.json`. Standalone HTTP receipts are
`cycle-20261203-151822.json`, `cycle-20261203-151919.json`,
`cycle-20261203-152017.json`, and `cycle-20261203-152131.json`
in `shortlist-study/tail-study/production/`.

The trace receipts are `cycle-20261203-150127.json`,
`cycle-20261203-150241.json`, `cycle-20261203-150356.json`, and
`cycle-20261203-150454.json`. The layer-sliced pair used
`cycle-20261203-150709.json` and `cycle-20261203-150823.json`.
Measurements are in `shortlist-study/tail-study/` under
`results/autoresearch-qwen38-resident-admission-20261203/`.
The offline tree receipts are `cycle-20261203-151156.json` and
`cycle-20261203-151701.json` in the shortlist study's
`cycles/results/`.

## 2026-12-03 Draft shortlist, FP8 split work, and shared KV reads

The control was signed revision `56692f3` on the fixed GB10 with
NVIDIA Qwen `dbb8f445`, DFlash2 `50307d4c`, full 262,144-token
capacity per slot, and E4M3 target KV. The candidate capture
expanded the DFlash2 shortlist from 16 to 64 using the existing
BF16 score inputs. Across 715 anchors, all original 16 candidates
and all predecessor-conditioned score values in the original
16-by-16 tables matched bit for bit. Native serial verification
also reproduced all recorded target tokens.

At 13 tree nodes and tree temperature 1.5, the width-16 replay took
20 rounds on the first cold coding turn, 51 across three training
turns, and 119 across six held-out turns. Widths 24, 32, and 48
took 21, 52, and 118 rounds. Width 64 took 21, 52, and 119. Using
32 or 64 candidates at the first two depths and 16 afterward took
20, 51, and 118 rounds. The correct first token was already present
in the top 16 at all 95 positions on the first cold coding turn.
Thirty additional replays varied tree temperature and multiplied
the score by a factor of 0.70 to 1.30 at each depth. None lowered
the first cold turn below 20 rounds. Selection on the three training
turns retained the original temperature and per-depth weighting.

The ordered FP8 trial assigned two, four, or eight warps to
independent 128-product groups and accumulated their scaled FP32
partials in the current order. The synthetic operator matched
10,106,880 BF16 outputs across 30 cases and three variants. Four
warps cut median operator time by 15.6–18.7% on the 5,120-by-6,144
output projection for 9, 13, and 16 rows. Gains varied on the
other two projection shapes. The four-warp two-tile kernel used
48 registers per thread and 4 KiB of shared memory with zero
spills. Active-warp, stall, and bandwidth counters were unavailable.

Dispatching four warps specifically for that projection matched
18,872,320 real-weight BF16 verification logits. Each graph had
12 paired repetitions at each combination of prefix and row count.

| Prefix tokens | Rows | Current graph median | Four-warp graph median |
| ---: | ---: | ---: | ---: |
| 9,122 | 9 | 85.749 ms | 85.382 ms |
| 9,122 | 13 | 87.604 ms | 87.398 ms |
| 9,122 | 16 | 88.605 ms | 88.573 ms |
| 18,207 | 9 | 88.053 ms | 87.577 ms |
| 18,207 | 13 | 90.223 ms | 90.027 ms |
| 18,207 | 16 | 91.314 ms | 91.231 ms |

The largest full target graph gain was 0.54%. The projection
dispatch stayed in the experiment.

The real-weight prefix probe used four requests with different
suffix lengths in a single packed 36-row one-fork verifier. It
compared four private copies with a shared read mapping introduced
after the exact E4M3 prefix copy. Branch writes and commits used
private pages. All 17,879,040 verification logits and 1,986,560
continuation logits matched bit for bit, including after a primary
commit, a fork commit, or zero accepted rows. The longer prompt
repeated the same coding token sequence to exercise the longer KV
working set. Each timing is the median of 12 paired graph replays.

| Shared prefix tokens | Private copies | Shared read mapping | Lower graph time |
| ---: | ---: | ---: | ---: |
| 9,088 | 104.517 ms | 103.019 ms | 1.43% |
| 18,112 | 119.458 ms | 117.742 ms | 1.44% |

The HTTP prototype kept a separate verification page table and
extended each alias only across contiguous byte copies from the
same physical source. It restored private mappings before slot
reassignment could overwrite either copy. The same release binary
ran twice with each setting in opposite orders. Each run used six
resident slots, three turns per client, seed 42, temperature zero,
and a 96-token cap. All 144 native request and completion records
matched the signed control across the two input lengths. On the
short replay, the alias runs applied 80 mapping updates and 11
invalidations. On the long replay they applied 144 updates and
six invalidations. Values are the means of the per-run metrics.

| Initial input tokens | Clients | Control / alias aggregate tok/s | Control / alias cold decode tok/s per stream | Control / alias cold SSE-gap p95 |
| ---: | ---: | ---: | ---: | ---: |
| 9,122 | 4 | 66.61 / 66.48 | 30.87 / 30.67 | 137.35 / 139.68 ms |
| 9,122 | 8 | 90.50 / 91.30 | 23.75 / 23.58 | 159.07 / 216.26 ms |
| 18,207 | 4 | 46.79 / 47.45 | 25.78 / 26.60 | 153.52 / 151.76 ms |
| 18,207 | 8 | 67.57 / 67.47 | 21.43 / 21.58 | 182.44 / 178.47 ms |

The eight-client short cold SSE-gap p95 increased in both replay
orders. The alias-only change stayed in the experiment. The four
short HTTP receipts are `cycle-20261203-143248.json`,
`cycle-20261203-143336.json`, `cycle-20261203-143423.json`, and
`cycle-20261203-143510.json`. The long HTTP receipts are
`cycle-20261203-143608.json`, `cycle-20261203-143707.json`,
`cycle-20261203-143807.json`, and `cycle-20261203-143906.json`.
Both matrices and the replay data are in `shortlist-study/http/`.

### Interleaved attention blocks

The CUDA probe grouped the attention blocks for four requests by
split and query pair. Each request kept its original 12 splits,
E4M3 bytes, and BF16 reduction order. Four synthetic layers
exercised distinct KV allocations. All 10,616,832 gated and
ungated BF16 words matched across the three trial variants. The
interleaved kernels used 80 to 90 registers per thread and about
47.2 KiB of shared memory without spills. Times below are paired
CUDA graph medians per layer across all four requests.

| Shared prefix tokens | Query rows per request | Sequential private | Sequential shared | Interleaved private | Interleaved shared |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 9,088 | 7 | 482.47 µs | 416.14 µs | 512.08 µs | 362.17 µs |
| 9,088 | 2 | 415.92 µs | 234.24 µs | 404.78 µs | 121.44 µs |
| 18,112 | 7 | 950.48 µs | 945.26 µs | 1,052.48 µs | 671.31 µs |
| 18,112 | 2 | 774.73 µs | 761.31 µs | 780.79 µs | 246.67 µs |

The interleaved attention build and operator receipts are
`cycle-20261203-144014.json` and `cycle-20261203-144019.json`.

The full real-weight verifier used the same packing and arm order
as the copied-KV probe. It compared the current private sequential
path with the interleaved shared path. All 17,879,040 verification
logits and 1,986,560 continuation logits matched. The interleaved
path was faster in all 12 paired replays at each length.

| Shared prefix tokens | Private sequential verifier | Shared interleaved verifier | Lower graph time |
| ---: | ---: | ---: | ---: |
| 9,088 | 104.923 ms | 102.445 ms | 2.36% |
| 18,112 | 119.611 ms | 109.941 ms | 8.08% |

The full verifier receipt is `cycle-20261203-144319.json`.

The grouped HTTP trial used the interleaved graph when a majority
of ready requests shared physical KV pages covering at least half
of the shortest active prefix. It used the private verifier for
other batches. Both arms ran from the same binary with six
full-context slots, three turns per client, a 96-token cap, and
greedy decoding. All 39 short requests and their completions
matched the signed control. No one-client batch used the
interleaved path.

| Initial input tokens | Clients | Control / interleaved aggregate tok/s | Control / interleaved cold decode tok/s per stream | Control / interleaved cold SSE-gap p95 | Control / interleaved warm SSE-gap p95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 9,122 | 1 | 21.38 / 21.85 | 40.05 / 40.31 | 108.13 / 107.56 ms | 112.57 / 107.17 ms |
| 9,122 | 4 | 66.44 / 67.23 | 30.09 / 30.60 | 137.87 / 143.02 ms | 138.52 / 138.32 ms |
| 9,122 | 8 | 89.83 / 93.19 | 23.54 / 24.80 | 166.48 / 156.99 ms | 177.75 / 223.43 ms |
| 18,207 | 1 | 15.62 / 15.72 | 38.40 / 38.46 | 111.77 / 111.56 ms | 111.61 / 111.51 ms |
| 18,207 | 4 | 47.36 / 48.87 | 26.70 / 28.30 | 153.26 / 143.98 ms | 152.83 / 143.19 ms |
| 18,207 | 8 | 67.91 / 70.38 | 21.35 / 22.49 | 180.24 / 168.78 ms | 253.76 / 277.88 ms |

The long rows average two opposite-order pairs. All 78 additional
long requests and completions matched the signed control. Four
and eight clients both improved long aggregate throughput and
cold decode rate in each replay order. At eight clients, warm
SSE-gap p95 went from 258.13 to 319.16 ms in the first long pair
and from 249.39 to 236.61 ms in the second. The rollout stayed
experimental because of the short and long eight-client warm tail.

Pinned vLLM reached 19.92 and 29.72 aggregate tok/s at four and
eight long-context clients. It still led the short one-client and
four-client cold decode at 44.20 and 34.88 tok/s per stream, and
the long one-client cold decode at 43.05 tok/s.

The grouped server build receipt is `cycle-20261203-144527.json`.
Short HTTP receipts are `cycle-20261203-144556.json` and
`cycle-20261203-144653.json`. Rex disconnected during the first
long candidate run. The fresh-server repeat and its reverse-order
pair produced `cycle-20261203-144752.json`,
`cycle-20261203-145147.json`, `cycle-20261203-145259.json`, and
`cycle-20261203-145411.json`. The HTTP trials also verified the
Responses lifecycle and function-call smoke workload. The patch,
raw metrics, and comparison matrices are in `shortlist-study/http/`.

Raw captures and replay outputs are in
`results/autoresearch-qwen38-resident-admission-20261203/shortlist-study/`.
The shortlist receipts are `cycle-20261203-141522.json`,
`cycle-20261203-141629.json`, `cycle-20261203-141655.json`, and
`cycles/results/cycle-20261203-141827.json`. The depth-weight
replay receipt is `cycles/results/cycle-20261203-143530.json`. The ordered FP8
operator and real-weight receipts are `cycle-20261203-142115.json`
and `cycle-20261203-142832.json`. The shared prefix graph receipt is
`cycle-20261203-142738.json`.

## 2026-12-03 Projection layout and wider verification tree

The Spark control was signed revision `56692f3` with six slots of
262,144 positions, NVIDIA Qwen snapshot `dbb8f445`, DFlash2 draft
`50307d4c`, and E4M3 target KV. Each service started on a free loopback
port with no other GPU jobs present. Each run started with a fresh
prefix cache and replayed three turns at 9,122 initial tokens, seed 42,
temperature zero, and an output cap of 96 tokens per turn.

Packing projection weights in the consuming CUDA lane order let each
lane load its four words as a vector. Both opposite-order replays
matched all 78 native request and completion records. The Nsight pair
matched another 15. These are the means of the two uninstrumented
replays, with single-run controls for the output-cap trial.

| Trial | Clients | Control / trial aggregate tok/s | Control / trial cold decode tok/s per stream | Control / trial cold SSE-gap p95 |
| --- | ---: | ---: | ---: | ---: |
| Lane-order weights | 1 | 21.75 / 21.91 | 40.21 / 40.29 | 107.55 / 107.42 ms |
| Lane-order weights | 4 | 66.70 / 67.42 | 29.89 / 30.57 | 141.74 / 138.48 ms |
| Lane-order weights | 8 | 90.50 / 89.12 | 24.11 / 23.38 | 158.10 / 174.27 ms |
| Mixed output caps | 4 | 66.22 / 67.52 | 29.67 / 30.37 | 140.89 / 137.70 ms |
| Mixed output caps | 8 | 93.30 / 91.41 | 24.42 / 23.51 | 188.40 / 162.02 ms |

The lane-order graph median changed from 104.28 to 104.32 ms at one
request and from 127.01 to 126.76 ms at four. At one request, FP8
target projections went from 33.41 to 33.25 ms and NVFP4 target
projections went from 45.91 to 46.09 ms. The mixed output-cap
trial allowed a greedy request on its final allowed token to stay
in a speculative batch serving other active suffixes. It matched
all 36 native completions. Both runtime trials were discarded after
their mixed throughput and latency results.

An isolated CUDA planner built a 13-node tree from 715 recorded
DFlash2 candidate score frames. Planning took 21.28 µs per CUDA
graph operation. The CPU and GPU replays agreed for all nine
trajectories. Compared with the current fork, the wider tree went
from 22 to 20 rounds on the first cold coding trace and from 137
to 118 over six held-out traces. Two policies that kept one
fork and reused the existing nine rows left the cold trace at
22 rounds or increased its count at the tested temperatures.

The tree attention operator paired query rows over their shared
prefix and processed divergent splits from private pages. It
matched 798,720 gated and ungated BF16 outputs against independent
causal paths, including a split-group crossing. The packed Gated
DeltaNet operator matched 159,744 BF16 outputs, 20,447,232 FP32
state values, and 798,720 BF16 convolution-history values against
serial execution and commit. Both operator probes used synthetic
inputs and the Spark's native layouts.

| Prefix tokens | One-fork attention per layer | Tree attention per layer |
| ---: | ---: | ---: |
| 9,122 | 149.97 µs | 236.93 µs |
| 9,213 | 149.96 µs | 215.14 µs |
| 18,207 | 353.78 µs | 456.54 µs |
| 65,533 | 1,430.64 µs | 1,436.15 µs |

The tree page table took about 2.8 µs per round to build. Tree
recurrent verification averaged 71.84 µs per layer versus 37.38 µs
for the one-fork path. The tree planner, paired attention, private
attention, and recurrent kernels used 40, 80, 70, and 128 registers
per thread, respectively, with zero spills. Scaling the timed
attention and recurrent layer deltas to the model suggests 3.0
to 3.3 ms in additional verification work per round at the two
coding lengths, before measuring projection, commit, and serving costs.
Active-warp, stall, and achieved-bandwidth counters were unavailable.

The raw trials are in
`results/autoresearch-qwen38-resident-admission-20261203/`. The paired
lane-order receipts are `cycle-20261203-132316.json`,
`cycle-20261203-132413.json`, `cycle-20261203-132535.json`, and
`cycle-20261203-132632.json`. The mixed output-cap receipts are
`cycle-20261203-132002.json` and `cycle-20261203-132050.json`.
The tree attention, recurrence, and planner receipts are
`cycle-20261203-133339.json`, `cycle-20261203-133558.json`, and
`cycle-20261203-133851.json`, respectively.

### Real-weight tree verification and serving

The native tree scored 6,456,320 BF16 logits at prefix positions
8,205 and 8,253. All matched independent causal verification.
Every accepted tree path also matched its independent continuation,
covering another 6,456,320 BF16 logits after committing recurrent
state, convolution history, and E4M3 KV. The real-weight target
graph took 89.12–89.17 ms, compared with 85.89–85.99 ms for the
nine-row control.

In the first serving trial the worker selected a tree when a
single request occupied it and had room for a full block. All
78 HTTP completions and request digests matched the signed native
control across both prompt lengths. The pinned vLLM runs used
the same requests and returned different completions. Each row
reports one cold-cache, three-turn replay per engine with a
96-token cap, temperature zero, and seed 42.

| Initial tokens | Clients | Control / tree / vLLM aggregate tok/s | Control / tree / vLLM cold decode tok/s per stream | Control / tree / vLLM cold SSE-gap p95 |
| ---: | ---: | ---: | ---: | ---: |
| 9,122 | 1 | 21.86 / 23.26 / 14.30 | 40.36 / 43.22 / 44.20 | 107.12 / 110.30 / 122.93 ms |
| 9,122 | 4 | 67.12 / 66.74 / 27.67 | 29.51 / 31.11 / 34.88 | 142.06 / 136.66 / 158.40 ms |
| 9,122 | 8 | 91.18 / 93.67 / 29.78 | 24.18 / 23.62 / 14.78 | 157.82 / 226.08 / 222.70 ms |
| 18,207 | 1 | 15.78 / 16.50 / 10.81 | 38.49 / 41.60 / 43.05 | 111.63 / 114.57 / 117.64 ms |
| 18,207 | 4 | 47.83 / 47.52 / 19.92 | 27.53 / 26.80 / 24.65 | 152.72 / 152.94 / 161.10 ms |
| 18,207 | 8 | 68.09 / 67.50 / 29.72 | 22.30 / 22.49 / 14.40 | 180.00 / 180.52 / 922.24 ms |

Short single-client warm decode reached 31.71 tok/s, compared
with 28.00 in the native control, 31.04 in pinned vLLM and 28.98
in pinned llama.cpp. The worker recorded 62 speculative rounds
across the short one-client replay, compared with 73 in the
control. The regular tree repeated at 31.56 tok/s for short
one-client warm decode and 158.04 ms for short eight-client cold
SSE-gap p95. The latency spread at eight clients keeps the
single-request tree in the experiment checkout.

Reordering the same tree depth first and keeping the exact FP32
state after the root cut the isolated target graph to
88.06–88.28 ms. Its real-weight and HTTP results matched the
regular tree. Short and long single-client cold decode reached
43.38 and 41.98 tok/s, compared with 43.11 and 41.60 in the
same-cycle regular-tree controls. Short eight-client aggregate
throughput fell from 92.92 to 88.60 tok/s. The depth-first
variant stays outside the serving default.

The real-weight tree and commit receipt is
`target-tree/cycle-20261203-134603.json`. The paired tree HTTP
receipts are `cycle-20261203-134949.json`, `cycle-20261203-135044.json`,
`cycle-20261203-135142.json`, and `cycle-20261203-135255.json`.
The depth-first parity receipt is
`tree-depth-root/trial/cycle-20261203-135525.json`. All are under
`results/autoresearch-qwen38-resident-admission-20261203/`.

The four-request tree trial packed 52 rows in one target projection
pass. It matched 12,912,640 real-weight logits and 993,280
continuation logits across four independent slot histories.
The measured target replay took 119.54 ms. The first HTTP run
exposed a one-row draft context append in the packed path,
which accepts a minimum of two rows per request. The corrected
build commits one-row updates through the single-request path.

| Initial tokens | Four-client metric | Single-request tree policy | Packed tree policy | Pinned vLLM |
| ---: | --- | ---: | ---: | ---: |
| 9,122 | Aggregate tok/s | 63.93 | 66.49 | 27.67 |
| 9,122 | Cold / warm decode tok/s per stream | 30.26 / 21.35 | 29.01 / 22.06 | 34.88 / 15.22 |
| 9,122 | Cold SSE-gap p95 | 145.26 ms | 149.42 ms | 158.40 ms |
| 18,207 | Aggregate tok/s | 47.30 | 47.63 | 19.92 |
| 18,207 | Cold / warm decode tok/s per stream | 26.58 / 23.18 | 26.46 / 25.55 | 24.65 / 15.52 |
| 18,207 | Cold SSE-gap p95 | 153.92 ms | 164.81 ms | 161.10 ms |

The corrected packed verifier matched all 78 native HTTP completions.
It improved four-client warm decode and lost ground in cold decode
and tail latency. The policy stays isolated. The four-slot parity
receipt is `packed-tree/initial/cycle-20261203-140052.json` and the
successful trial HTTP receipts are
`packed-tree/trial/cycle-20261203-140341.json` and
`packed-tree/trial/cycle-20261203-140646.json`.

Using two warps per block for both narrow projections reduced
single-client cold decode from 43.09 to 42.17 tok/s at 9,122
initial tokens and from 41.68 to 40.93 tok/s at 18,207.
All six native completions matched. The warp-count trial was
discarded. Its HTTP receipts are under `tree-warps/`, with the
short and long trial receipts `cycle-20261203-140925.json` and
`cycle-20261203-140948.json`.

## 2026-12-03 Six resident slots for NVIDIA Qwen DFlash2

Signed revision `56692f3` defaults to six resident DFlash2 requests, each
with 262,144 positions in the existing E4M3 target KV format. The
`--max-slots` option accepts one through six slots. Draft context commits split
larger updates into the groups of up to four used for the validated
BF16 projection reductions. The target verifier packs all six requests.

The clean signed build passed strict Clippy, 26 Rust tests, 25 formal
checks, and 31 expected mutations. The six-request fork test matched
13,409,280 verifier logits and 1,489,920 continuation logits bit for bit
against independent paths. Tests of the same source also compared
209,715,200 E4M3 cache bytes across five draft requests and 251,658,240
across six, with exact matches. Both 96-token generation fixtures and the
54-row sampling check passed.

The signed default matched all 78 native HTTP completions across the
9,122- and 18,207-token replays at one, four, and eight clients. Both
eight-client runs recorded batches of six and left at least 40.4 GiB
available after load. The HTTP smoke exercised streaming, non-streaming
Responses, function tools, and over-context rejection. Pinned vLLM
received the same requests and returned different completions.

| Initial tokens | Eight-client engine | Aggregate tok/s | Cold / warm TTFT | Cold / warm decode tok/s per stream | Cold / warm SSE-gap p95 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 9,122 | Four-slot control | 80.56 | 5.33 / 3.18 s | 29.52 / 21.28 | 138.84 / 139.04 ms |
| 9,122 | Signed six-slot default | 91.51 | 4.55 / 1.13 s | 23.10 / 19.06 | 161.07 / 216.81 ms |
| 9,122 | Pinned vLLM | 29.78 | 23.62 / 4.87 s | 14.78 / 7.14 | 222.70 / 1293.08 ms |
| 18,207 | Signed with explicit four slots | 60.73 | 10.24 / 3.75 s | 26.33 / 18.42 | 153.62 / 153.82 ms |
| 18,207 | Signed six-slot default | 69.20 | 8.94 / 1.32 s | 21.30 / 15.36 | 180.65 / 327.28 ms |
| 18,207 | Pinned warmed vLLM | 29.72 | 32.05 / 1.44 s | 14.40 / 9.56 | 922.24 / 1054.72 ms |

Aggregate throughput also led pinned vLLM at one and four clients on
both workloads. Pinned vLLM still led one-client cold decode at both
lengths, four-client cold decode at 9,122 tokens, and one-client warm
decode at 9,122 tokens. Pinned llama.cpp reached 28.98 tok/s against
27.82 on that same short, one-client warm measurement. Full-context
generation quality remains unverified.

The slot sweep used the same NVIDIA Sync target and draft, full per-slot
context, and matched three-turn coding workload as the signed replay.
Seven and eight resident slots increased aggregate short-context
throughput further in the initial sweep. Their cold SSE-gap p95 was
256 and 275 ms, respectively, versus 158 ms at six and 223 ms in pinned
vLLM. The six-slot build left roughly 37 to 41 GiB available after load.

Warming DFlash2 projections only once per batch size reduced median warm
TTFT from 1.09 to 0.84 s on one short eight-client replay and increased it
from 1.01 to 1.20 s on the longer replay. The separate warmup trial also
put the eight-slot short cold SSE-gap p95 at 274 ms. The warmup variant
was discarded after the mixed replay results.

The exact receipts, binary digests, and per-request comparison are in
`results/autoresearch-qwen38-resident-admission-20261203/verified-56692f3/`.
The signed HTTP receipts are `cycle-20261203-131124.json` and
`cycle-20261203-131418.json`. The exact signed fork receipt is
`cycle-20261203-131110.json`.

## 2026-12-03 Batched Qwen verifier sampling

The speculative target verifier now samples its BF16 logits in two
CUDA launches for the whole batch. A two-stage reduction keeps each
row's lowest token ID on a tie.

On the fixed GB10, the 36-row CUDA graph test matched the serial
sampler and the expected token for every row, including ties across
reduction stripes. The signed revision `13a0c0b` passed strict
Clippy, 26 Rust tests, 25 formal checks, and 31 expected mutations.
Both real-weight fixtures matched all 96 serial output tokens,
including the fixture that crosses the attention overlap cutoff.

| Requests per graph | Control / signed launches | Control / signed median sampling time | Control / signed graph median |
| ---: | ---: | ---: | ---: |
| 1 | 18 / 2 | 48.19 / 20.80 µs | 105.45 / 105.46 ms |
| 4 | 72 / 2 | 220.26 / 70.59 µs | 128.03 / 128.60 ms |

The Nsight trace measures the first sampling kernel through the last.
The medians cover 74 graphs on each side at one request and 25 control
and 26 signed graphs at four requests. The first stage used 23
registers per thread, down from 25, with zero local bytes in the trace.
At four requests, median gaps between sampling kernels fell from 35.84
to 0.51 µs. Active-warp, stall, and measured bandwidth counters were
unavailable at the current profiling access level.

The two opposite-order HTTP pairs matched all 30 native completions.
Mean aggregate throughput changed from 21.55 to 21.59 tok/s at one
client and from 65.32 to 65.59 at four. The one-client cold decode
rate was 39.71 / 39.73 tok/s per stream. The four-client rate was
30.02 / 30.39, and cold SSE event-gap p95 was 139.38 / 138.88 ms.

The signed build matched all 78 native requests and completions
against `e344251` across both prompt lengths. The HTTP workloads used
the same NVIDIA Sync target and DFlash2 draft snapshots, E4M3 KV,
four slots at 262,144 positions, temperature zero, seed 42, and up to
96 output tokens on each of three turns. The provider comparisons
matched the requests. Their generated completions differed.

| Initial tokens | Clients | Native / pinned vLLM aggregate tok/s | Native / pinned vLLM cold decode tok/s per stream |
| ---: | ---: | ---: | ---: |
| 9,122 | 1 | 21.62 / 14.30 | 39.76 / 44.20 |
| 9,122 | 4 | 65.24 / 27.67 | 30.07 / 34.88 |
| 9,122 | 8 | 80.90 / 29.78 | 28.34 / 14.78 |
| 18,207 | 1 | 15.65 / 10.81 | 38.02 / 43.05 |
| 18,207 | 4 | 47.52 / 19.92 | 27.30 / 24.65 |
| 18,207 | 8 | 60.10 / 29.72 | 27.37 / 14.40 |

Native warm time to first token at eight clients was 3.89 s on the
18,207-token replay. Warmed vLLM took 1.44 s. Across the 16 native warm
turns, median server prefill after admission took 172 ms and median TTFT
minus that prefill time was 3.72 s. On the shorter replay, native
one-client warm decode was 27.59 tok/s, pinned llama.cpp reached 28.98,
and pinned vLLM reached 31.04. Full-context generation quality remains
unverified.

### Wider verifier trial

The 13-row trial verified all eight proposed positions and a four-token
alternate branch. It matched both real-weight fixtures and all 78
native HTTP completions. One-client warm decode on the 18,207-token
replay rose from 32.15 to 40.00 tok/s, and aggregate throughput rose from
15.68 to 16.46 tok/s. The 9,122-token four-client aggregate rate fell
from 66.39 to 63.93 tok/s. The cold SSE event-gap p95 rose from 153.97
to 163.74 ms at four clients on the long replay.

The next trial selected the wider fork only when one long request
occupied the worker. On the two opposite-order long replays, one-client
warm decode averaged 40.00 tok/s, up from 32.10. Four-client warm decode
fell from 23.91 to 22.52 tok/s per stream.

The final trial used the larger fork only on requests that had occupied
the worker alone since admission. Both 96-token real-weight fixtures and
all 78 completions in the two matched long replays passed. Both
eight-client replays favored the nine-row verifier, so the stricter
policy was discarded.

| Clients at 18,207 tokens | Control / stricter trial aggregate tok/s | Control / stricter trial warm decode tok/s per stream | Control / stricter trial cold SSE-gap p95 |
| ---: | ---: | ---: | ---: |
| 1 | 15.49 / 16.38 | 31.90 / 39.94 | 113.42 / 114.87 ms |
| 4 | 46.92 / 47.00 | 23.21 / 23.00 | 157.46 / 154.88 ms |
| 8 | 60.07 / 58.48 | 17.47 / 17.08 | 156.11 / 159.06 ms |

An offline twelve-token candidate tree used 20 rounds on the first
cold coding trajectory and 118 across six held-out trajectories. The
signed fork used 22 and 137. The tree has only offline results.

The signed replays and validation receipts are in `verified-13a0c0b/`.
The signed HTTP receipts are `cycle-20261203-122323.json` and
`cycle-20261203-122422.json`. The signed Nsight receipt is
`cycle-20261203-122615.json`. The wider fork's real-weight receipt is
`wider-fork/cycle-20261203-121717.json`. The opposite-order long replay
comparisons are `adaptive-fork/paired-long.json` and
`exclusive-fork/reversed-pairs.json`. These directories are under
`results/autoresearch-qwen38-dflash-parity-20261203/`.

## 2026-12-03 Pinned DFlash2 operator parity

The signed `e344251` control matched 24 of 32 draft proposals from
the pinned vLLM image. After a complete rejection at 2,097 input
tokens it matched zero of eight. Running the native vocabulary head
and selector on vLLM's hidden states matched all 32 proposals.

The bounded capture repeated both original prompt cases at 64 and
2,097 tokens and matched the original vLLM output and proposal IDs.
The `--operators` capture saved 121 tensors per round, including the actual FP8 query and
context cache bytes. Replaying the pinned RMSNorm, BF16 context GEMM,
and RoPE reproduced the captured E4M3 cache bytes exactly. The native
2,097-token context normalization differed on 128 of 10,736,640 BF16
values, and its raw KV projection differed on 23,054 of 21,473,280
BF16 values. The vector reduction and explicitly rounded mean matched
both tensors exactly. The convolution trial followed the compiled
Triton program's contraction order by rounding the preceding tap
before fusing the current tap.

With those two changes the isolated layer operations matched, leaving
three E4M3 key-byte differences in each long active window. Matching
the reference query/key head reductions removed those differences.
Given exact operands, native attention differed on five of 737,280
isolated BF16 values. Separately rounding the two row-sum products
reduced the count to three and recovered all eight proposals in the
64-token rejection round. The combined head and attention trial
matched 27 of 32 proposals, including seven after the full rejection.
[Pinned FlashInfer XQA source](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.1/csrc/xqa/mha.cu).

The standard HTTP trials used the installed NVIDIA Sync target and
DFlash2 snapshots, E4M3 KV, four native slots at 262,144 positions,
and three turns starting at 9,122 tokens. The output cap was 96, with
temperature zero and seed 42. The two replays of the corrected RMSNorm
and convolution used 71 one-client verification rounds each. Both
controls used 73.

| Clients | Control / trial aggregate tok/s | Control / trial cold decode tok/s per stream | Control / trial warm decode tok/s per stream | Control / trial cold SSE-gap p95 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 21.65 / 22.18 | 39.90 / 39.99 | 27.71 / 29.59 | 108.50 / 108.32 ms |
| 4 | 65.60 / 65.87 | 29.84 / 28.95 | 20.78 / 20.68 | 142.52 / 138.28 ms |

In the isolated trials, RMSNorm alone reached 29.43 tok/s on the
one-client warm turn and 27.62 tok/s on the four-client cold turn.
The convolution correction alone reached 67.70 aggregate tok/s at
four clients in the first screen, then averaged 64.96 against 64.85
in the opposite-order pairs. Those pairs matched all 156 native request
and completion records at 9,122 and 18,207 initial tokens.

| Initial tokens | Clients | Control / convolution aggregate tok/s | Control / convolution cold SSE-gap p95 |
| ---: | ---: | ---: | ---: |
| 9,122 | 1 | 21.59 / 21.44 | 108.69 / 109.08 ms |
| 9,122 | 4 | 64.85 / 64.96 | 139.43 / 145.41 ms |
| 9,122 | 8 | 79.30 / 78.32 | 139.40 / 142.06 ms |
| 18,207 | 1 | 15.58 / 15.61 | 112.86 / 112.77 ms |
| 18,207 | 4 | 47.03 / 46.94 | 154.67 / 154.64 ms |
| 18,207 | 8 | 59.90 / 60.47 | 154.09 / 154.11 ms |

The arithmetic variants were discarded after the replay checks. The
convolution used 20 registers per thread with zero spills in both builds.
Active-warp, stall, and measured bandwidth counters were unavailable.

Artifact manifests, native operator comparisons, HTTP data, and cycle
receipts are under `results/autoresearch-qwen38-dflash-parity-20261203/`.
The initial live capture receipt is `cycle-20261203-113613.json` and
the pinned context operator replay receipt is `cycle-20261203-114245.json`.
The opposite-order HTTP summary is `convolution-matrix/summary.json`.

## 2026-12-03 Batched Qwen recurrent state commits

After DFlash2 verification, one CUDA launch commits the accepted
Gated DeltaNet updates for all 48 recurrent layers and ready requests.
Each accepted path applies the same FP32 updates in token order and
restores its final BF16 convolution history. A canceled request contributes
no path. The separate attention-cache commit still follows the chosen
branch.

The control was signed `f146e58`. The fixed GB10 used NVIDIA Sync target
`dbb8f445`, DFlash2 draft `50307d4c`, E4M3 KV, and four slots with
262,144 positions each. Each client ran three turns, starting with a
9,122-token prompt, with temperature zero, seed 42, and a 96-token output cap.
The two uninstrumented HTTP pairs ran in opposite orders. Each pair
matched all 15 native requests and completions. The vLLM and llama.cpp runs used
the same request records. The external engines generated different outputs.

| Requests per graph | Control / signed recurrent launches | Control / signed median state commit |
| ---: | ---: | ---: |
| 1 | 48 / 1 | 1.66 / 1.40 ms |
| 4 | 192 / 1 | 7.10 / 5.73 ms |

The Nsight measurement spans the first recurrent kernel through the last
recurrent or attention branch commit. The one-request medians each cover 68
graphs. The four-request medians cover 19 control and 22 signed graphs.
The batched kernel uses 40 registers per thread, up from 38, with zero
local memory reported in the trace. Active-warp, stall, and measured memory
bandwidth counters remain unavailable at the Spark's profiling access level.

| Clients | Control / trial aggregate tok/s | Control / trial cold decode tok/s per stream | Control / trial cold SSE-gap p95 |
| ---: | ---: | ---: | ---: |
| 1 | 21.61 / 21.64 | 39.76 / 39.83 | 108.85 / 108.74 ms |
| 4 | 65.35 / 65.62 | 30.10 / 29.62 | 140.45 / 139.44 ms |

The clean signed revision `e344251` passed strict Clippy, 26 Rust unit
tests, 25 formal checks, and 31 expected mutations. The mixed four-slot
test exercised reordered slots, a canceled slot, a full primary path,
and one- and two-token branch commits. All 8,939,520 verifier logits and
993,280 continuation logits matched independent execution. The 9,122-
and 12,279-token coding fixtures each matched all 96 serial output tokens.
The longer fixture crossed the CUDA attention overlap cutoff. The HTTP
smoke tests exercised streaming and non-streaming Responses, function
calls, and over-context rejection.

The signed replays matched all 78 native requests and completions across
the two prompt lengths. The long vLLM comparison used its warmed replay.

| Initial tokens | Clients | Control / signed / pinned vLLM aggregate tok/s | Signed / pinned vLLM cold decode tok/s per stream |
| ---: | ---: | ---: | ---: |
| 9,122 | 1 | 21.51 / 21.62 / 14.30 | 39.84 / 44.20 |
| 9,122 | 4 | 64.23 / 66.39 / 27.67 | 29.20 / 34.88 |
| 9,122 | 8 | 76.31 / 79.62 / 29.78 | 28.92 / 14.78 |
| 18,207 | 1 | 15.51 / 15.68 / 10.81 | 38.12 / 43.05 |
| 18,207 | 4 | 46.08 / 47.05 / 19.92 | 25.41 / 24.65 |
| 18,207 | 8 | 58.93 / 60.03 / 29.72 | 26.81 / 14.40 |

One-client warm decode on the shorter replay was 27.63 tok/s natively,
31.04 with pinned vLLM, and 28.98 with pinned llama.cpp. On the
eight-client long replay, warm time to first token was 3.88 s natively
and 1.44 s in warmed vLLM. The full-context quality check remains open.
Full metrics and request matching are in `verified-e344251/signed-matrix.json`.
The real-weight fork receipt is `cycle-20261203-112522.json`, and the
signed HTTP receipts are `cycle-20261203-112709.json` and
`cycle-20261203-112807.json`. The signed Nsight receipt is
`cycle-20261203-112923.json`.

### Projection and proposal trials

| Kernel trial | One-request graph | Four-request graph |
| --- | ---: | ---: |
| Signed control | 104.88 ms | 127.27 ms |
| Warp-local staged narrow projections | 103.87 ms | 128.53 ms |
| Streaming cache priority | 103.55 ms | 135.41 ms |
| Direct projection across 36 rows | 104.64 ms | 133.36 ms |
| Reuse-sensitive cache priority | 104.39 ms | 128.48 ms |

All four trials matched the 15 native HTTP completions for the instrumented
replays. The streaming hint increased four-request FP8 projection time
from 33.87 to 41.86 ms. Prioritizing reads of the FP8 tiles shared by two
row groups brought it to 35.09 ms. The staged single-request kernel used
up to 80 registers per thread and zero local memory, and yielded 21.41
aggregate tok/s against 21.43 in the traced control. The signed build keeps
the earlier projection kernels.

Safetensors headers account for 21.60 GB of FP8, NVFP4 with scales, and
BF16 projection weights referenced by one speculative graph. This count
includes the vocabulary head in both the draft and target passes. Reading
that volume at the Spark's rated 273 GB/s would take 79.13 ms, before
considering cache hits, repeated loads, or other traffic. [NVIDIA DGX Spark hardware guide](https://docs.nvidia.com/dgx/dgx-spark/hardware.html).

Offline replay tested 120 score calibrations against three coding trajectories.
The best tuning setting used 56 verification rounds and 136 on six held-out
trajectories, compared with 57 and 137 for the signed fork. Keeping all eight
draft positions and widening the verifier to four alternate positions used
56 and 127 rounds, with the cold tuning trajectory unchanged at 22 rounds.
That wider policy has only offline results.

The raw traces, checkpoint weight counts, HTTP comparisons, and
bounded receipts are under `results/autoresearch-qwen38-weight-streaming-20261203/`.

## 2026-12-03 Prompt checkpoints for queued Qwen requests

The server can import a checkpoint from a sibling slot when the
token prefix, chunk boundary, BA reduction class and attention
partition agree. Imported checkpoints keep the source shape for
subsequent compatibility checks. When prefill resumes from a
checkpoint that a queued request can reuse, it keeps the snapshot
as it writes the suffix. Queued prompts also inform the boundary
for new snapshots.

The four-slot trial used the NVIDIA Sync Qwen3.8 27B NVFP4 and
DFlash2 snapshots, 262,144 positions per slot, E4M3 KV, and the
same Cargo.lock as signed control `fa71cde`. Each client ran three
turns at temperature zero and seed 42, with a 96-token output cap.
The long trial ran before its control. The standard trial ran
after its control. All 72 native requests and completions matched.

| Initial prompt tokens | Clients | Control / trial aggregate tok/s | Control / trial warm TTFT | Control / trial cold decode tok/s per stream |
| ---: | ---: | ---: | ---: | ---: |
| 9,122 | 4 | 65.16 / 65.22 | 279 / 318 ms | 30.07 / 29.98 |
| 9,122 | 8 | 67.32 / 79.14 | 4.06 / 3.15 s | 27.34 / 27.72 |
| 18,207 | 4 | 47.36 / 47.00 | 293 / 291 ms | 27.09 / 25.98 |
| 18,207 | 8 | 41.96 / 59.23 | 7.87 / 4.01 s | 16.15 / 26.13 |

At eight clients, 16 of 16 warm turns reused 9,088 tokens in the
standard trial, up from four in the control. All 16 reused 18,112
tokens in the long trial, up from three. The long first-turn SSE
event-gap p95 was 155.61 ms in the control and 155.83 ms in the
trial.

Compatible cross-slot import alone completed the eight-client long
replay at 40.98 tok/s with two 18,112-token warm hits. Preserving
checkpoints for both admitted and queued peers reached 61.10 tok/s
and 3.88 s warm TTFT at eight clients. Keeping checkpoints for the
queue gives admitted peers room to take a deeper private snapshot
when the queue drains. In the measured four-client long runs the
two policies delivered 333 ms and 291 ms warm TTFT respectively.
The target model test matched 5,463,040 BF16 logits across 17
checkpoint and five coarse restores, including four shapes at the
16,384-token chunk boundary of the longer replay.

Trial receipts and request/cache data are in
`results/autoresearch-qwen38-queued-checkpoints-20261203/`.
The cross-slot trial, broader retention trial, and queued-only
trial are in `cross/`, `retained/` and `waiting/`. The fresh
control HTTP receipts are `cycle-20261203-103204.json` and
`cycle-20261203-103318.json`. The queued-only HTTP receipts are
`cycle-20261203-103101.json` and `cycle-20261203-103411.json`.

The signed revision `f146e58` matched all 78 native HTTP
completions through the same fixed checkpoint and lockfile. With
eight clients, median warm TTFT was 3.40 s at 9,122 initial tokens
and 3.89 s at 18,207 tokens. The fresh controls were 4.06 s and
7.87 s. All 16 warm turns at each length restored the extended
prefix. The signed four-client aggregate rates were 64.23 and
46.08 tok/s at the two lengths, compared with the fresh control
at 65.16 and 47.36 tok/s.

| Initial prompt tokens | Signed aggregate tok/s at 1 / 4 / 8 clients | Signed cold decode tok/s per stream at 1 / 4 / 8 clients |
| ---: | ---: | ---: |
| 9,122 | 21.51 / 64.23 / 76.31 | 39.67 / 29.31 / 27.41 |
| 18,207 | 15.51 / 46.08 / 58.93 | 38.03 / 25.24 / 26.31 |

The exact revision passed strict Clippy, 26 Rust tests, 25 formal
checks and 31 expected mutation checks. The conformance trace
exercised a cross-slot restore with different compatible shapes
and retained the original source shape. The real-weight restore
matrix matched all 5,463,040 BF16 logits. The HTTP smoke covered
streaming and non-streaming Responses and function calls. Signed
binary and lockfile digests, seven successful receipts and
comparisons are in `verified-f146e58/` under the experiment
directory. The signed HTTP receipts are
`cycle-20261203-104554.json` and `cycle-20261203-104658.json`.

### Eight-resident-slot experiments

An isolated build reserved all 262,144 positions in each of eight
slots. It kept the verified four-request draft-cache projection
geometry by processing larger commits in groups of up to four.
The later verifier trial used a 72-row tile for the FP8 and NVFP4
projections. Both builds matched 17,879,040 real-weight verifier
logits and 1,986,560 continuation logits. The packed target graph
median was 130.32 ms with the original tiles and 129.24 ms with
the 72-row tiles.

The following single replays matched all 48 native completions at
each of the two engine configurations. Request digests also matched
the pinned vLLM replays. The vLLM completions differed. The
eight-slot services reported 23.33 and 22.58 GiB available after
loading the long workload with the original and 72-row tiles.

| Initial prompt tokens | Engine | Aggregate tok/s | Cold / warm TTFT | Cold / warm decode tok/s per stream | Cold / warm SSE-gap p95 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 9,122 | Pinned vLLM | 29.78 | 23.62 / 4.87 s | 14.78 / 7.14 | 222.70 / 1293.08 ms |
| 9,122 | Eight slots | 98.41 | 4.58 / 0.373 s | 19.92 / 17.95 | 282.87 / 280.83 ms |
| 9,122 | Eight slots, 72-row tiles | 95.95 | 4.65 / 0.529 s | 21.01 / 16.19 | 182.82 / 285.12 ms |
| 18,207 | Pinned warmed vLLM | 29.72 | 32.05 / 1.439 s | 14.40 / 9.56 | 922.24 / 1054.72 ms |
| 18,207 | Eight slots | 70.29 | 8.98 / 0.506 s | 17.46 / 13.79 | 280.66 / 334.71 ms |
| 18,207 | Eight slots, 72-row tiles | 69.22 | 9.29 / 0.477 s | 17.90 / 12.69 | 258.72 / 333.74 ms |

The repeated 18,207-token replay with 72-row tiles reached 70.14
tok/s, 474 ms median warm TTFT and 266.23 ms cold SSE-gap p95.
Both eight-resident configurations led warmed vLLM on the measured
long-context latency and throughput metrics. At 9,122 tokens the
72-row tile's cold SSE-gap p95 varied from 182.82 to 285.31 ms
across three runs, against 222.70 ms for pinned vLLM. The original
tiles ranged from 221.49 to 282.87 ms across two runs. All 96 native
completions in the four repeats matched the prior native build.
The 72-row FP8 and NVFP4 kernels used 126 and 80 registers per
thread, respectively, with zero spills in the SM121a static build.
The compiler receipt is `dense/cycle-20261203-104832.json`.

The signed checkpoint change retains four physical slots. The
eight-slot source patches, executable digests and raw repeat
records are in `eight/` and `dense/` under the experiment
directory above. Full-context generation quality remains open.

## 2026-12-03 Concurrent DFlash2 context projections

The draft-cache commit keeps each request's BF16 context-in GEMM at
its original row count and runs the independent projections on separate
streams with dedicated 32 MiB cuBLAS workspaces. One row-wise
normalization and one context-KV GEMM cover the packed outputs. Each
slot then writes its accepted chronological rows to its own E4M3
ring. The path requires the validated cuBLAS and cuBLASLt 13.1.1.3
builds and enough unified memory for the extra workspaces. Single
updates use the existing projection path.
[NVIDIA cuBLAS reproducibility](https://docs.nvidia.com/cuda/archive/13.1.2/pdf/CUBLAS_Library.pdf#page=18)

The operator trial used the installed DFlash2 checkpoint's actual
BF16 projection weights and three seeded activation fixtures. The
following medians used four seven-row inputs and interleaved warm
CUDA graph replays on the fixed GB10.

| Draft projection | Independent | Retained strategy |
| --- | ---: | ---: |
| Context-in | 4.46 ms | 3.75 ms with independent streams |
| Context-KV | 1.76 ms | 0.46 ms with one packed GEMM |

The parallel context-in calls matched all 3,732,480 BF16 outputs
from the independent control. A wider context-in GEMM differed in
22,148 values. Strided batching had similar time to the control.
The retained context-KV path matched 115,752,960 BF16 values across
2,124 mixed-row cases, with 2 to 9 rows per input. A packed comparison
with single-row inputs produced 806 differing values. The real-weight
four-slot test matched all 167,772,160 E4M3 cache bytes, including
partial acceptance and updates across the ring wrap.

The paired HTTP trial kept four physical slots at 262,144 positions,
E4M3 KV and the same NVIDIA Sync checkpoint and DFlash2 draft. It
matched all 78 requests and completions from signed control
`9622a20`. The replays used three turns, greedy decoding and a
96-token output cap.

| Initial prompt | Clients | Control / trial aggregate tok/s | Control / trial cold decode tok/s per stream | Control / trial cold SSE-gap p95 |
| ---: | ---: | ---: | ---: | ---: |
| 9,122 | 1 | 21.69 / 21.84 | 40.02 / 40.16 | 108.10 / 107.82 ms |
| 9,122 | 4 | 65.93 / 66.42 | 29.06 / 29.22 | 141.45 / 139.74 ms |
| 9,122 | 8 | 70.75 / 74.39 | 27.84 / 28.47 | 141.45 / 139.70 ms |
| 18,207 | 1 | 15.69 / 15.64 | 38.23 / 38.15 | 112.25 / 112.32 ms |
| 18,207 | 4 | 46.90 / 47.50 | 25.13 / 26.61 | 157.19 / 156.02 ms |
| 18,207 | 8 | 41.26 / 39.37 | 23.94 / 17.94 | 156.07 / 155.60 ms |

The eight-client long replay ran twice more in opposite orders. The
trial reached 48.59 and 44.18 tok/s against 41.48 and 39.30. Across
all three runs, the means were 44.05 and 40.68 tok/s respectively.
The two repeats matched all 48 completions. The four physical
slots yielded different queue order and prefix reuse across runs.
In the first trial, four cold requests reused 18,112 tokens against
seven in its control. In both repeats, seven trial requests reused
that prefix against four in each control. The measured eight-client
gain includes the cache variation.

The operator receipts and trial evidence are under
`results/autoresearch-qwen38-draft-projection-20261203/`. The
operator timing receipt is `cycle-20261203-094701.json`, and the
mixed-row parity receipt is `cycle-20261203-095103.json`.
The four-slot ring receipt is `trial/cycle-20261203-095653.json`.
The long-context comparisons, raw completion digests and cache
counts are in `comparison.json`, `control/` and `trial/`.

The clean signed `fa71cde` build used the control's Cargo.lock.
It passed strict Clippy, 26 Rust tests, 25 formal configurations,
31 expected mutation checks, the four-slot E4M3 ring test and all 96
serial tokens on the 12,279-token cutoff fixture. The HTTP smoke
covered streaming and non-streaming Responses and function calls.
The signed replay matched all 78 native requests and completions.

| Initial prompt | Clients | Signed aggregate tok/s | Signed cold decode tok/s per stream | Signed warm TTFT |
| ---: | ---: | ---: | ---: | ---: |
| 9,122 | 1 | 21.67 | 39.93 | 127 ms |
| 9,122 | 4 | 67.29 | 29.90 | 309 ms |
| 9,122 | 8 | 68.55 | 28.05 | 3.76 s |
| 18,207 | 1 | 15.66 | 38.20 | 152 ms |
| 18,207 | 4 | 47.37 | 27.18 | 293 ms |
| 18,207 | 8 | 45.16 | 19.16 | 6.89 s |

The four-client long cold event-gap p95 went from 157.19 to 154.77 ms.
The signed eight-client long replay increased aggregate throughput
from 41.26 to 45.16 tok/s. Its median cold decode fell from 23.94 to
19.16 tok/s per stream.

The signed eight-client standard run was repeated twice with the
measurement order reversed. The three signed runs averaged 69.85
tok/s, compared with 69.90 for the three controls. Signed throughput
ranged from 67.52 to 73.47 tok/s. Between four and eleven of sixteen
warm turns reused at least 9,088 prompt tokens. All 48 repeat
completions matched the signed control. The repeat receipts are
`control/cycle-20261203-101547.json`,
`verified-fa71cde/cycle-20261203-101625.json`,
`verified-fa71cde/cycle-20261203-101700.json` and
`control/cycle-20261203-101738.json`.

Requests also matched the existing pinned vLLM replays. At 18,207
tokens and four clients, native reached 47.37 aggregate tok/s and
27.18 cold decode tok/s per stream, compared with warmed vLLM at
19.92 and 24.65. vLLM still leads single-client cold decode at both
lengths, four-client cold decode at 9,122 tokens and eight-client
warm time to first token at 18,207 tokens. Full-context generation
quality remains open.

The signed binary digest, dependency-lock digest and test receipts
are in `results/autoresearch-qwen38-draft-projection-20261203/verified-fa71cde/`.
The formal, Clippy, Rust, ring and cutoff receipts begin at
`cycle-20261203-101111.json` and end at `cycle-20261203-101203.json`.
The primary HTTP receipts are `cycle-20261203-101232.json` and
`cycle-20261203-101333.json`. The bounded locked build confirmation
is `cycle-20261203-101546.json`.

## 2026-12-03 Paired verification for long Qwen contexts

The signed `2beed97` control took 104.49 ms per speculative graph
with one ready request and 126.51 ms with four. The corresponding
draft phases took 18.39 and 20.88 ms. Attention in the target took
2.51 and 10.40 ms. The fixed GB10 trace includes 74 one-request
and 37 four-request graphs. It is preserved in
`results/autoresearch-qwen38-cold-rounds-20261203/signed-profile/`
with receipts `cycle-20261203-090158.json` and `cycle-20261203-090237.json`.

The new attention path shares E4M3 KV reads between chronological
queries with one page table at every context length. Each query keeps
its causal mask, BF16 probability rounding and split-reduction order.
At least seven verification rows also select the overlapped copies
beyond the L2 footprint. Longer two-row branches use immediate copies.

The isolated operator harness measured eight contexts from 9,122 to
262,144 tokens with 1, 2, 3, 7 and 9 query rows. Each alternative
matched 2,162,688 BF16 values from the original kernel, including
both ungated and gated results. At seven rows, these are the warm CUDA
graph medians in microseconds.

| Context | Prior kernel | Paired with immediate copies | Paired with overlapped copies |
| ---: | ---: | ---: | ---: |
| 12,289 | 287.92 | 167.62 | 123.96 |
| 18,207 | 419.24 | 242.80 | 214.53 |
| 32,769 | 744.69 | 447.25 | 377.01 |
| 65,537 | 1,491.26 | 825.23 | 727.78 |
| 131,073 | 2,960.85 | 1,609.53 | 1,406.11 |
| 262,144 | 5,945.14 | 3,209.84 | 2,893.03 |

At 18,207 tokens the two-row operator took 187.06 µs with immediate
copies and 192.53 µs with overlap. The four-query trial matched
bit for bit and took 269.30 µs at seven rows, compared with 243.75
µs for two-query immediate copies in that run. The two-query SM121a
kernels used 80 and 90 registers per thread for immediate and
overlapped copies. The four-query variants used 124 and 128.
All variants had zero spills. GPU stall, achieved bandwidth and
active-warp counters were outside the trace's coverage.
The raw operator runs and compiler data are in
`results/autoresearch-qwen38-cold-rounds-20261203/attention-micro/`.

The matched HTTP trial used the NVIDIA Sync Qwen3.8 27B NVFP4 and BF16
DFlash2 snapshots, E4M3 KV, four physical slots and 262,144 positions
per slot. Each client ran three turns with an 18,207-token initial
prompt, seed 42, temperature zero and a 96-token output cap. The
prototype and signed revision `9622a20` each matched all 39 requests
and completions from the prior signed control. Aggregate throughput
covers all three turns. Cold decode and SSE event-gap p95 are medians
over first turns.

| Clients | Prior / trial / signed aggregate tok/s | Prior / signed cold decode tok/s per stream | Prior / signed cold SSE-gap p95 |
| ---: | ---: | ---: | ---: |
| 1 | 15.50 / 15.78 / 15.73 | 37.09 / 38.16 | 115.63 / 112.48 ms |
| 4 | 45.38 / 46.96 / 46.91 | 23.98 / 24.80 | 169.26 / 156.92 ms |
| 8 | 41.87 / 44.05 / 43.94 | 17.55 / 25.04 | 169.09 / 156.38 ms |

The matched vLLM image was pinned to digest `d8686cc0da9d`. Its
engine used the same target and draft snapshots, FP8 KV, eight
DFlash2 proposals, a 262,144-token request limit and up to eight
sequences. It reported a shared KV capacity of 1,380,464 tokens
in the fresh run. The fresh run reached 10.19, 19.84 and 29.87
aggregate tok/s at one, four and eight clients. Inference-time
Triton compilation occurred during the one- and eight-client replays.
The fresh receipts are `cycle-20261203-092216.json` and
`cycle-20261203-092512.json` in
`results/autoresearch-qwen38-cold-rounds-20261203/vllm-long/`.

The repeated vLLM comparison primed all three request shapes and
successfully reset the prefix cache before each measured replay.
The timed service log recorded zero inference-time compilation warnings.
vLLM reported a shared capacity of 1,374,280 tokens. Native retained
four 262,144-position slots. All 39 requests matched, including their
input token counts. The greedy completions differed. Native and vLLM
emitted 219 / 217, 892 / 885 and 1,756 / 1,759 tokens across the
one-, four- and eight-client runs.
[vLLM serving documentation](https://docs.vllm.ai/en/stable/serving/openai_compatible_server/)

| Clients | Native / warmed vLLM aggregate tok/s | Native / warmed vLLM cold TTFT | Native / warmed vLLM warm TTFT | Native / warmed vLLM cold decode tok/s per stream |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 15.73 / 10.81 | 7.69 / 11.99 s | 0.146 / 1.026 s | 38.16 / 43.05 |
| 4 | 46.91 / 19.92 | 8.25 / 26.43 s | 0.320 / 2.468 s | 24.80 / 24.65 |
| 8 | 43.94 / 29.72 | 10.18 / 32.05 s | 6.336 / 1.439 s | 25.04 / 14.40 |

At eight clients, first-turn median SSE event-gap p95 was 156.38 ms
for native and 922.24 ms for vLLM. SSE events can carry multiple
tokens. The warmed receipts are `cycle-20261203-093114.json`
through `cycle-20261203-093805.json` in
`results/autoresearch-qwen38-cold-rounds-20261203/vllm-long-warmed/`.

The 9,122-token standard replay also matched all 39 native completions.
Signed aggregate throughput was 21.68, 65.86 and 73.01 tok/s at one, four
and eight clients. The existing pinned vLLM runs reached 14.30, 27.67 and
29.78 tok/s. The existing pinned llama.cpp runs reached 12.98 and 22.22
tok/s at one and four clients. Pinned vLLM still leads one- and four-client
cold decode (44.20 vs 39.92 and 34.88 vs 28.75 tok/s per stream) and
one-client warm decode (31.04 vs 27.73 tok/s). Pinned llama.cpp also leads
one-client warm decode at 28.98 tok/s. The comparison checked request
digests for both providers.

The signed build passed strict Clippy, 26 Rust tests, 25 formal
configurations and 31 mutation checks. It matched all 96 serial tokens
on the 12,279-token fixture crossing the L2 threshold, exercising two
captured graph variants. The HTTP smoke covered streaming and
non-streaming Responses and function calls. The long operator sweep
covered 262,144 positions. Full-context generation quality remains open.
The signed binary digest, comparison and seven receipts
(`cycle-20261203-091749.json` through `cycle-20261203-092039.json`) are
in `results/autoresearch-qwen38-cold-rounds-20261203/verified-9622a20/`.
The trial cutoff receipt is `cycle-20261203-091311.json`.
The paired HTTP receipts are `cycle-20261203-091404.json` and
`cycle-20261203-091529.json` in
`results/autoresearch-qwen38-cold-rounds-20261203/native-http/`.

Two offline replay experiments also evaluated the existing nine serial
trajectories. Reusing a prior draft's unverified candidate scores saved
13 draft passes in the best held-out configuration and added one
verification round. The same configuration added two verification
rounds on the tuning inputs. Prompt lookup with a six-token match
saved two draft passes across the three tuning trajectories and one
across the six held-out trajectories. The signed draft policy remains
the control for live comparisons. The offline traces and estimates
are in `results/autoresearch-qwen38-cold-rounds-20261203/`.

## 2026-12-03 Shared prompt checkpoints across Qwen slots

Signed revision `2beed974dc75a3f6fd414ba6f1623d5baa5085b5`
captures Gated DeltaNet state at a full tile boundary inside the original
prompt pass. It saves the FP32 recurrence, BF16 convolution history and
DFlash2 window and cursor. A sibling slot can import the target KV pages
and recurrent snapshot when the token prefix and original prompt
shape match. A later turn can restore within the measured BA
reduction class and attention partition. The worker checks the
loaded cuBLAS and cuBLASLt 13.1.1.3 builds and unified-memory headroom
before allocating the extra checkpoints. The existing coarse cache
serves other cases.

The signed build used the NVIDIA Sync target and DFlash2 snapshots,
E4M3 KV and four slots of 262,144 positions. Each client ran three
turns with 9,122 initial tokens, temperature zero, seed 42 and a
96-token output cap. Throughput is aggregate. TTFT and decode rates
are medians over the corresponding turns. The pinned vLLM replays
used a shared KV arena and produced different greedy completions.

| Clients | Previous native tok/s | Signed tok/s | Pinned vLLM tok/s | Signed cold / warm TTFT | Signed cold / warm decode tok/s per stream |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 20.36 | 21.62 | 14.30 | 3.51 s / 130 ms | 39.82 / 27.65 |
| 4 | 51.56 | 66.66 | 27.67 | 3.93 s / 266 ms | 29.44 / 19.56 |
| 8 | 59.41 | 67.51 | 29.78 | 5.78 s / 4.13 s | 29.39 / 19.25 |

The signed build matched all 39 native completions. At four clients,
cold decode rose from 23.60 to 29.44 tok/s per stream and warm TTFT
fell from 594 to 266 ms. Cold SSE-gap p95 rose from 141.97 to 148.28 ms.
vLLM leads cold decode at one and four clients with 44.20 and
34.88 tok/s per stream and leads one-client warm decode with
31.04 tok/s. Full-context generation quality remains open.

The 18,207-token replay matched all 15 native completions. At four
clients, throughput rose from 31.01 to 45.33 tok/s. Cold TTFT fell
from 9.40 to 8.25 s and warm TTFT fell from 1,150 to 301 ms.
One-client throughput rose from 13.90 to 15.49 tok/s, with warm TTFT
down from 984 to 149 ms. The four-slot process had 58.13 GiB
available after loading the model on the standard replay.

The real-weight test matched all 4,469,760 BF16 logits across 13
checkpoint and five coarse restores with different suffixes. The exact
signed revision passed strict Clippy, 26 Rust tests, 25 formal
configurations and 31 expected mutation checks. The scheduler
conformance traces exercise the same-shape import, compatible local
restore and incompatible-shape fallback. The live HTTP smoke covered
Responses streaming, non-streaming and function calls.

The signed build and GPU checks are in
`results/autoresearch-qwen38-decode-mix-20261203/verified-2beed97/`.
The build receipt is `cycle-20261203-084936.json`, the formal, Clippy
and unit receipts are `cycle-20261203-085009.json`,
`cycle-20261203-085010.json` and `cycle-20261203-085031.json`, and the
logit parity receipt is `cycle-20261203-085056.json`. The standard
and extended HTTP receipts are `cycle-20261203-085142.json` and
`cycle-20261203-085243.json`.

The SM121a compiler reported 239 registers per thread for checkpoint
capture with full tiles and 241 with a partial tail. Both variants had zero
spills. Achieved bandwidth, observed active warps and stall counters
remain unmeasured.

On the shared-checkpoint prototype, the first cold request populated
the 9,088-token prefix. The other three four-client requests each reused
896 more tokens than the private-checkpoint control. In the two shared
replays around that control, four-client throughput averaged 65.85
versus 61.80 tok/s, median cold TTFT averaged 3.94 versus 4.37 s, and
cold decode averaged 29.32 versus 25.07 tok/s per stream. The mean
four-client cold SSE-gap p95 rose from 140.79 to 144.15 ms. At eight
clients, the shared trials averaged 68.68 versus 65.18 tok/s and
5.75 versus 6.61 s cold TTFT. All 117 native completion records matched
the previous signed engine across the three replays. Raw data and
receipts are in `results/autoresearch-qwen38-decode-mix-20261203/shared-paired/`.

### Scheduling short cached suffixes

An isolated build tested up to three extra short prefills before the
next decode step. Only same-shape checkpoint imports with at most 64
tokens left in the prompt took the extra turn. Three four-client
control runs averaged 65.28 tok/s and 3.94 s cold TTFT. One extra
prefill reached 66.84 tok/s and 3.83 s. Two runs allowing three extra
prefills averaged 66.07 tok/s and 3.77 s. Mean cold decode was 29.47,
29.12 and 29.77 tok/s per stream, respectively.

The eight-client pair reached 66.91 and 67.90 tok/s. Cold TTFT fell
from 5.67 to 5.13 s and warm TTFT rose from 3.97 to 4.12 s. All 120
completions matched the signed `c14363f` native control. The scheduling policy
remains experimental. Raw data and receipts are in
`results/autoresearch-qwen38-decode-mix-20261203/short-prefill-trial/`.

## 2026-12-03 Cold decode scheduling and prompt checkpoints

The signed `c14363f` engine ran the same three-turn coding replay on
NVIDIA Sync Qwen3.8 27B NVFP4 and its BF16 DFlash2 draft. The native
arena kept four 262,144-position slots with E4M3 KV. The CUDA trace
covered the single-client replay, four-client cold traffic and early
warm traffic. The median speculative graph took 103.85 ms for one
ready request and 126.44 ms for four. FP8 and NVFP4 target projections
took 78.70 and 80.92 ms of those graphs, respectively. The four-client
trace showed three 930-token prompt passes after the first speculative
graph, with approximately 395 ms of GPU kernel time each. Achieved
DRAM bandwidth and warp stalls were outside this trace's coverage.

On one trial binary, running one, two, or four decode steps between
prefill passes produced 52.90, 51.87, and 49.54 tok/s at four clients.
Every trial matched all 12 signed completions. With four decode steps,
cold per-stream decode increased from 24.27 to 24.77 tok/s and cold
time to first token rose from 4.38 to 4.90 s. The signed scheduler
continues to advance one prefill pass per loop.

Splitting the final prompt chunk at a 64-token recurrent boundary
changed all 15 one- and four-client completions. Keeping the original
attention partition preserved the same completion mismatch counts.
Capturing the FP32 recurrent state inside the unmodified prefill pass
matched the five cold completions at one and four clients. It reused
9,088 and 9,152 tokens on warm turns and reduced four-client warm
median time to first token from 594 ms to 274 ms. It changed eight of
the 15 completions and eight of the 24 eight-client completions. The
trial is outside the signed runtime.

On a 100-token resumed suffix, the first Gated DeltaNet layer had
identical QKVZ projections, the same 817,152 convolution-history and
recurrent-state values at the checkpoint, and 12 differing BF16
values in its cuBLAS BA projection. The layer's recurrent operator
then had 2,126 differing BF16 outputs. Final logits differed at
247,315 vocabulary entries and both paths picked token 71,093.
Padding the resumed BA projection to the original 996 rows restored
all 65,536,000 hidden and residual BF16 values across 64 layers and
all 248,320 final logits for that suffix. The operator and shape-parity
receipts are `cycle-20261203-080302.json` and `cycle-20261203-080733.json`.

On the matched three-turn HTTP replay, the shape-preserving trial
matched all 39 signed completions. Each client count had one replay.

| Clients | Signed / trial end-to-end tok/s | Signed / trial warm TTFT | Signed / trial cold decode tok/s per stream | Signed / trial warm decode tok/s per stream |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 20.36 / 21.71 | 451 / 125 ms | 39.84 / 39.94 | 27.62 / 27.71 |
| 4 | 51.56 / 62.59 | 594 / 267 ms | 23.60 / 26.51 | 18.15 / 19.81 |
| 8 | 59.41 / 64.97 | 4.82 / 3.91 s | 22.29 / 26.59 | 18.61 / 16.84 |

The four-client trial improved end-to-end throughput 21.4%.
Pinned vLLM still leads cold decode on one and four clients. The
shape-preserving HTTP replays are `cycle-20261203-080858.json` and
`cycle-20261203-080935.json` under `reshape-trial/`.

The same checkpoint strategy then matched 13 of 24 complete logit
vectors across varying prompt tails and coarse prefixes up to 32,768
tokens. It changed the greedy first token in one case. That case
extended a 2,048-token coarse prefix from 65 to 129 tail tokens. The
shape-preserving checkpoint stays experimental. The shape matrix is
in `reshape-trial/reshape-shape-matrix.json`, with receipt
`cycle-20261203-081136.json`.

The cuBLAS 13.1.1.3 probe varied the BA projection from 64 to 2,048
rows and compared the first 64 output rows. Two activation fixtures
across all 48 recurrent layers yielded nine observed reduction
classes in ten contiguous row ranges. All 13 exact full-model cases
stayed within the same class. All 11 mismatching cases crossed a
class boundary. Raw classes and the comparison are in `reshape-trial/`
with receipt `cycle-20261203-081657.json`.

An isolated build checked the reduction class and attention partition
before using the checkpoint. In the 24-shape sweep, it reused the
checkpoint for 13 cases and used the coarse prefix for the other 11.
All 24 complete logit vectors then matched bit for bit. Its guard
receipt is `cycle-20261203-081907.json`.

All 39 coding completions matched in fresh HTTP replays of the guarded
build. Aggregate throughput for one, four, and eight clients was
21.77, 63.27, and 65.00 tok/s. Median warm TTFT was 128 ms at one
client and 317 ms at four clients. At eight clients, warm decode rose
from 18.61 to 22.79 tok/s per stream, and cold TTFT rose from 6.45 to
6.79 s. The results are in `guarded-trial/`, with HTTP receipts
`cycle-20261203-082109.json` and `cycle-20261203-082146.json`.

With 18,207 initial prompt tokens, the guarded build also matched all
15 one- and four-client completions against a fresh signed control.
Aggregate throughput rose from 13.90 to 15.56 tok/s at one client and
from 31.01 to 40.63 tok/s at four. Median warm TTFT fell from 984 to
148 ms at one client and from 1,150 to 303 ms at four. The comparison
is in `extended-trial/`, with receipts `cycle-20261203-082229.json`
and `cycle-20261203-082318.json`. The isolated build used cuBLAS
13.1.1.3.

The raw traces, trial patches, and output comparisons are under
`results/autoresearch-qwen38-decode-mix-20261203/`. The signed profiling
receipts are `cycle-20261203-074643.json` and `cycle-20261203-074735.json`.
The inline checkpoint receipts are `cycle-20261203-075409.json` and
`cycle-20261203-075446.json`.

### One FP8 tile for four verifiers

A 48-row tile across the four nine-row suffixes staged each FP8
weight tile once. The signed 32-row geometry used two CTAs for those
requests. Median packed verifier time fell from 105.14 to 104.23 ms.
All 8,939,520 BF16 verification logits and 993,280 continuation logits
matched independent execution. Both kernels used 92 registers per
thread and zero spills. Shared memory rose from 24,576 to 28,672 bytes
per block.

In the opposite-order HTTP replays, mean four-client end-to-end
throughput moved from 51.90 to 52.20 tok/s. Cold per-stream decode
fell from 24.36 to 23.37 tok/s and cold SSE-gap p95 rose from 141.0 to
147.0 ms. In the eight-client replay, aggregate throughput went from
58.99 to 59.49 tok/s and warm TTFT rose from 4.85 to 5.16 s. All
matched native completions agreed. The tile stays outside the signed
runtime. The real-weight receipt is `cycle-20261203-080100.json`,
and the opposite-order HTTP and compiler data are in `fp8-paired/`.

## 2026-12-03 Concurrent DFlash2 on the Spark

Signed revision `c14363fe19ab357711b302868c92959eebb0032c` keeps
speculative decoding active for ready requests while other requests
prefill or wait for a slot. On the fixed GB10, paired verification
queries share KV tile loads and retain their own causal masks. The
signed control was `5e1d90d59f9277074ad501de2d8665cbc9fd41d0`.

The native runs used the NVIDIA Sync Qwen3.8 27B NVFP4 checkpoint
and BF16 DFlash2 draft, E4M3 KV, and four slots with 262,144 positions
each. Each stream ran three turns with 9,122 initial prompt tokens,
temperature zero, seed 42, and a 96-token output cap. The one- and
four-stream competitor results use the earlier pinned replays. The
new eight-stream replay used the same vLLM image, eight sequence
slots, and a shared cache with 1,378,403 tokens of reported capacity.
All providers received matching requests at the compared client counts.
The competitor runs produced different greedy completions. Cold and
warm latency are medians across the first and the two later turns,
respectively. An SSE event may carry multiple tokens.

| Provider | Clients | End-to-end tok/s | Cold TTFT | Warm TTFT | Cold / warm decode tok/s per stream | Cold SSE gap p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native, signed control | 1 | 20.21 | 3.50 s | 0.45 s | 39.47 / 27.38 | 109.9 ms |
| Native, signed candidate | 1 | 20.36 | 3.49 s | 0.45 s | 39.84 / 27.62 | 108.7 ms |
| vLLM DFlash2, pinned | 1 | 14.30 | 6.78 s | 1.41 s | 44.20 / 31.04 | 122.9 ms |
| llama.cpp DFlash2, pinned | 1 | 12.98 | 8.87 s | 0.50 s | 31.24 / 28.98 | 133.6 ms |
| Native, signed control | 4 | 51.50 | 4.31 s | 0.60 s | 20.87 / 15.08 | 145.4 ms |
| Native, signed candidate | 4 | 51.56 | 4.35 s | 0.59 s | 23.60 / 18.15 | 142.0 ms |
| vLLM DFlash2, pinned | 4 | 27.67 | 13.25 s | 1.51 s | 34.88 / 15.22 | 158.4 ms |
| llama.cpp DFlash2, pinned | 4 | 22.22 | 24.37 s | 1.77 s | 19.31 / 16.74 | 179.6 ms |
| Native, signed control | 8 | 30.05 | 10.09 s | 11.75 s | 8.66 / 8.31 | 103.6 ms |
| Native, signed candidate | 8 | 59.41 | 6.45 s | 4.82 s | 22.29 / 18.61 | 140.8 ms |
| vLLM DFlash2, pinned | 8 | 29.78 | 23.62 s | 4.87 s | 14.78 / 7.14 | 222.7 ms |

Eight-client throughput rose 97.7% and median warm TTFT fell 59%.
Cold SSE gap p95 increased by 37.2 ms with speculative bursts. At
eight clients, the signed candidate reached 1.99 times vLLM's end-to-end
throughput and delivered first tokens 17.17 s sooner on the cold turn.
The native and vLLM runs emitted 1,720 and 1,734 tokens, respectively.
The vLLM endpoint omitted request-level cache counts and reported
151,616 prefix cache hits over 220,528 queried tokens in `/metrics`.
The one- and four-client replays changed aggregate throughput by less
than 1% against the native control. Four-client cold and warm decode
rose by 13% and 20% per stream. vLLM still leads cold decode at one
and four clients and warm decode at one client. llama.cpp also leads
warm decode at one client. Full-context generation quality remains
open, and the native 262,144 positions are below the repository's
500,000-token qualification floor.

All 39 signed native request and completion records matched, including
text, reasoning, finish reason, and token counts. Real-weight verification
matched 8,939,520 BF16 logits and 993,280 continuation logits. The
9,122-token coding fixture and the 12,279-token fixture that crosses the
attention overlap cutoff each matched all 96 serial output tokens. The
build, strict Clippy, 25 Rust unit tests, 25 formal specs, and 30 mutation
checks passed. Responses streaming, non-streaming, and function calls
passed the live smoke test.

The raw data and binary SHA are in
`results/autoresearch-qwen38-tree-20261203/verified-c14363f/`. The native
HTTP receipts are `cycle-20261203-070943.json`, `cycle-20261203-071025.json`,
`cycle-20261203-071134.json`, and `cycle-20261203-071215.json`.
The wrapper's interim updates to `results/latest.md` account for the
dirty markers in follow-on receipts. The clean build receipt
`cycle-20261203-070553.json` and binary SHA identify the executable.
The pinned vLLM weight-loading and live HTTP receipts are
`cycle-20261203-073436.json` and `cycle-20261203-073751.json`.
The three earlier starts reached their readiness deadlines during
GPU initialization. Their logs are in the `vllm-startup-*` directories.

## 2026-12-03 Draft width and paired verification queries

The trials used signed control `5e1d90d59f9277074ad501de2d8665cbc9fd41d0`
on the fixed GB10 with the NVIDIA Sync Qwen3.8 27B NVFP4 target and BF16
DFlash2 draft. Target and draft KV stayed E4M3, with 262,144 positions
reserved per target slot. The one- and four-stream HTTP coding workloads
used three turns, 9,122 initial input tokens, temperature zero, seed 42,
and a 96-token output cap. The paired attention trials ran in opposite
orders. Each wider draft ran once against the two replay controls.

### Draft selection and block width

Jointly optimizing the primary path and fork at the existing nine-row
budget used 58 verification rounds on the three tuning trajectories
and 132 on the six held-out trajectories. The signed policy used 57
and 137. Both needed 22 rounds on the first cold trajectory. An adaptive
linear fallback used 59 tuning rounds and 131 held-out rounds. The
offline results are in `fixed-cost-tree-policies.json`, with receipt
`cycle-20261203-062952.json`.

The width trials used the checkpoint's original weights and validated
its eight-proposal configuration. Their experimental runtime passed
10 or 12 mask positions through the draft and kept two fork rows in
the target verifier. The four-slot tests matched 10,926,080 and
12,912,640 BF16 logits with 44 and 52 target rows, respectively.
Each also matched 993,280 continuation logits and all 96 output tokens
on the serial coding fixture. Both widths finished that fixture in 21
verification rounds, down from 22. The initial ten-proposal HTTP run
hit the 36-row verifier capacity at four streams. The repeated test
raised the experimental CUDA workspace cap and completed all 15
requests for each width with the same native completion records.

| Draft proposals | Streams | End-to-end tok/s | Cold decode tok/s per stream | Warm decode tok/s per stream | Cold SSE gap p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8, control mean | 1 | 20.30 | 39.70 | 27.52 | 109.1 ms |
| 10 | 1 | 20.36 | 41.46 | 27.19 | 110.1 ms |
| 12 | 1 | 20.80 | 40.64 | 29.29 | 111.4 ms |
| 8, control mean | 4 | 51.61 | 22.11 | 16.42 | 146.6 ms |
| 10 | 4 | 51.24 | 23.71 | 14.90 | 149.9 ms |
| 12 | 4 | 50.02 | 20.82 | 17.93 | 154.5 ms |

Wider drafts improved individual single-stream measurements and
reduced four-stream end-to-end throughput. The signed eight-proposal
configuration remains the default. The four-slot parity receipts are
`cycle-20261203-064825.json` and `cycle-20261203-065025.json`.
The HTTP receipts are `cycle-20261203-064945.json` and
`cycle-20261203-065216.json`.

### Sharing KV tile loads across two query rows

The paired CUDA attention trial put two chronological query rows
in the two halves of the SM121a BF16 MMA fragment. The rows shared
the E4M3 KV tile load and kept independent causal masks, online
softmax state, and split reductions. In seven four-request graph
replays, attention time fell from 12.58 to 10.64 ms and the full
verification graph fell from 107.49 to 105.64 ms. The attention
kernel used 90 registers and 48,320 bytes of shared memory per block,
up from 80 registers and 42,336 bytes. Both versions used zero local
memory.

The paired and control kernels produced exactly the same 8,939,520
BF16 verification logits and 993,280 continuation logits. A second
byte-for-byte comparison used query pairs that crossed 64-token tile
boundaries and matched the same number of values. The native serial
test and all 30 paired HTTP completion records matched. Four-stream
end-to-end throughput rose from 51.61 to 52.15 tok/s and cold SSE
gap p95 fell from 146.6 to 145.0 ms. Cold and warm decode per-stream
medians moved from 22.11 and 16.42 to 21.42 and 15.19 tok/s.

The latest signed control Nsight trace measured 105.27 ms for a
single-stream speculative graph, including 18.36 ms for the draft
and 86.91 ms for target verification. The four-request HTTP graph
took 130.10 ms, including 21.00 ms for the draft and 109.03 ms
for the target. Four-request target attention and recurrence took
13.32 ms and 9.33 ms. The active-warp, stall, and achieved-bandwidth
counters remain unmeasured.

Raw traces and receipts are under
`results/autoresearch-qwen38-tree-20261203/`. The control breakdown
is in `baseline-profile/phase-summary.json`. The paired
measurements are in `pair-attention-trial/phase-comparison.json`
and `pair-attention-trial/paired-http-means.json`. The tile-boundary
receipts are `cycle-20261203-064722.json` and
`cycle-20261203-064749.json`.

### Scheduling ready requests during prefill and queueing

The scheduler advances one prefill chunk per loop and verifies the
ready requests together. A prefilling slot receives no speculative
commit. Waiting requests enter in FIFO order when a slot becomes free.
In the four-stream trials, enabling both the scheduler change and
paired attention raised mean end-to-end throughput from 51.71 to
52.89 tok/s and reduced cold SSE-gap p95 from 146.1 to 142.7 ms.
Median cold TTFT averaged 4.38 s, up from 4.34 s. The control used
three replays and the combined trial used two.

At eight clients on four full-context slots, all three trial
configurations completed the same 24 requests and generated the
same 1,720 tokens. Keeping speculation active for ready slots
raised throughput from 30.11 to 58.94 tok/s. Paired attention
brought it to 59.48 tok/s. Median warm TTFT fell from 11.79 to
4.75 s, and cold SSE-gap p95 rose from 103.8 to 141.3 ms as
the fallback's single-token events gave way to speculative bursts.
Seven of the eight first-turn requests reused 8,192 prefix tokens
in every configuration.

The raw four-stream factorial results are in
`mixed-prefill-trial/factor-comparison.json`. The eight-stream
results are in `queued-eight-trial/comparison.json`, with receipts
`cycle-20261203-065929.json`, `cycle-20261203-070038.json`, and
`cycle-20261203-070120.json`.

### Eight-slot capacity trial

An isolated build reserved eight slots at the model's native 262,144
positions and reported 25.19 GiB available after load. The 72-row
verification matched 17,879,040 BF16 logits and 1,986,560 continuation
logits. The same eight clients produced all 24 matching completions.
End-to-end throughput reached 69.17 tok/s and warm TTFT fell to 1.03 s.
Median per-stream cold and warm decode fell to 15.22 and 12.91 tok/s,
and cold and warm SSE gap p95 rose to 387.8 and 582.8 ms. The signed
server retains four slots for better streaming latency. The capacity
trial is in `eight-slot-trial/comparison.json`. The HTTP and parity
receipts are `cycle-20261203-071902.json` and `cycle-20261203-071945.json`.

### Final prompt snapshot trial

The token fixture shares 9,122 tokens between coding turns one and
two and 9,188 between turns two and three. The signed replay reused
8,192 tokens. A separate GPU snapshot of the target recurrent state
and draft context at the final prompt boundary reduced warm TTFT
from 451 to 116 ms for one client and from 594 to 245 ms for four.
It changed two one-client completions and six four-client completions,
so it failed the greedy parity gate. With eight clients queued on four
slots, the trial reused 8,192 tokens and matched all 24 completions.
The raw trial is in `warm-snapshot-trial/comparison.json` with HTTP
receipts `cycle-20261203-073240.json` and `cycle-20261203-073322.json`.

## 2026-12-03 Shared-prefix DFlash2 verification

Signed revision `5e1d90d59f9277074ad501de2d8665cbc9fd41d0` uses seven
target rows for the primary path, including the anchor, and two rows for
a second continuation. The draft selects the split from its
predecessor-conditioned scores. The verifier reuses both projections and
the causal prefix within the existing nine-row budget per request. Each
fork gets two private E4M3 pages per attention layer. On acceptance, one
Gated DeltaNet commit per layer applies the primary and fork updates in
token order and retains the corresponding attention and draft state.

The replay study evaluated the auxiliary MTP head stored in the NVIDIA
checkpoint. It saved two of 65 simulated target rounds. The extra layer
took 3.61 ms per warm single-row graph replay, or 6.74 ms including the vocabulary
head. The shared DFlash2 continuation saved eight of 65 simulated rounds
without that layer and reduced passes from 146 to 137 across six held-out
coding traces. In the live 9,122-token coding fixture, the shared fork
reduced verification rounds from 25 to 22 and produced all 96 serial
greedy tokens.

On the fixed GB10 with CUDA 13.0.88 and Rust 1.100.0, four simultaneous
forks matched all 8,939,520 BF16 logits against their independent paths
and all 993,280 continuation logits after committing one or two fork
rows. The 12,279-token prompt crossed the attention pipeline cutoff and
matched all 96 serial tokens. The existing packed-suffix rollback test,
strict Clippy, 25 Rust unit tests, 25 formal specifications and 30 mutation
checks passed.

The HTTP comparison used the NVIDIA Sync Qwen3.8 27B NVFP4 checkpoint,
its DFlash2 draft, and E4M3 target and draft KV. The native engine reserved
262,144 positions for each of four slots. Each replay ran the three coding
turns from `scripts/bench_qwen_match.py`, starting at 9,122 input tokens
with temperature zero, seed 42 and a 96-token output cap. The two signed
native revisions used distinct binaries and ran in opposite orders.
Three of four first-turn native requests reused 8,192 tokens of the
prompt. Both warm turns reused that prefix on every stream.

| Deployment | Streams | End-to-end tok/s | Cold TTFT | Warm TTFT | Cold decode tok/s per stream | Cold SSE gap p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native linear verifier, paired mean | 1 | 18.98 | 3.50 s | 0.45 s | 35.18 | 109.0 ms |
| Native shared fork, paired mean | 1 | 20.26 | 3.50 s | 0.45 s | 39.58 | 109.3 ms |
| NVIDIA Sync vLLM DFlash2, pinned | 1 | 14.30 | 6.78 s | 1.41 s | 44.20 | 122.9 ms |
| llama.cpp DFlash2 with BF16 draft KV, pinned | 1 | 12.98 | 8.87 s | 0.50 s | 31.24 | 133.6 ms |
| Native linear verifier, paired mean | 4 | 49.96 | 4.33 s | 0.59 s | 21.07 | 148.7 ms |
| Native shared fork, paired mean | 4 | 51.62 | 4.33 s | 0.60 s | 22.21 | 144.1 ms |
| NVIDIA Sync vLLM DFlash2, pinned | 4 | 27.67 | 13.25 s | 1.51 s | 34.88 | 158.4 ms |
| llama.cpp DFlash2 with BF16 draft KV, pinned | 4 | 22.22 | 24.37 s | 1.77 s | 19.31 | 179.6 ms |

End-to-end throughput includes prefill and all three turns. TTFT, decode,
and SSE gap use the per-replay medians over their corresponding turns
and streams. An SSE event can carry several tokens. The native fork
increased end-to-end throughput by 6.7% at one stream and 3.3% at four
streams. Four-stream cold SSE gap p95 fell 3.1%, while four-stream warm
TTFT rose 7.5 ms. Median warm decode at four streams rose from 14.92 to
17.66 tok/s per stream, compared with 15.22 for vLLM and 16.74 for
llama.cpp. The pinned providers used the same requests as native and
produced different greedy completions. All 30 native request and
completion records matched the signed control. The Responses smoke
passed streaming, non-streaming, and function calls.

vLLM still leads cold decode after the first token on one and four
streams. Both pinned providers lead warm decode on one stream.
Full-context generation quality is open. The 262,144-token allocation
remains below the repository's qualification floor.

Raw receipts and replay data are in
`results/autoresearch-qwen38-mtp-20261203/verified-5e1d90d/`, including
`paired-means.json` and `binary-digests.txt`. The fork parity receipt is
`cycle-20261203-061310.json`, the cutoff receipt is
`cycle-20261203-061406.json`, and the signed HTTP receipts are
`cycle-20261203-061541.json`, `cycle-20261203-061622.json`,
`cycle-20261203-061703.json`, and `cycle-20261203-061743.json`.

### Grouping recurrent verification across requests

The next trial grouped all active requests into one convolution launch
and one recurrent launch for each branch of each layer. In seven
four-stream CUDA graph replays, the median fell from 108.38 ms to
105.46 ms. Convolution and recurrence each fell from 384 to 96 launches.
The recurrence used 102 registers per thread, compared with 104 in the
control, and both variants reported zero bytes of local memory.
The four-slot reference and continuation logits matched bit for bit.
Active-warp, stall, and achieved-bandwidth counters remain unmeasured.

The paired HTTP trial matched all 30 native completions. Four-stream
end-to-end throughput rose from 51.46 to 51.96 tok/s, and cold decode rose
from 21.82 to 23.00 tok/s per stream. Warm decode fell from 17.60 to
15.64 tok/s per stream. The grouped variant remains an experiment.
Raw data, kernel traces and receipts are under `packed-gdn-trial/` in
the same results directory.

An offline search that allowed more than two continuations under the
same nine-row budget reached 55 rounds on the tuning trajectories and
130 on the held-out trajectories. The fixed fork used 57 and 137.
The replay is in `frontier-policy-summary.json` with Spark receipt
`frontier-replay-receipts/cycle-20261203-062521.json`. The larger tree
awaits live GPU measurement.

## 2026-12-03 Overlapping verifier attention copies for active prefixes

Signed revision `8b1c54138cce694750958418634b54c050776108` selects the
existing overlapping E4M3 attention pipeline using the active suffix
length. A sequence of up to 12,288 tokens fits the GB10's 24 MiB L2 by
KV footprint. Each replay graph handles a group of suffixes that all fit
or uses the immediate copy path. The full 262,144-token arena and its
split count still determine the reduction geometry.

| Requests per graph | Attention phase before | Attention phase after | Full graph before | Full graph after |
| --- | ---: | ---: | ---: | ---: |
| 1 | 4.48 ms | 3.31 ms | 106.54 ms | 105.61 ms |
| 4 | 16.16 ms | 12.09 ms | 109.94 ms | 105.95 ms |

Nsight Systems measured 25 single-request speculative graphs and seven
four-request target verification graphs per revision. The overlapped
kernel used 79 registers per thread versus 71 and zero bytes of local
memory. Active-warp, stall, and achieved-bandwidth counters require
administrative access on this Spark.

The four-slot and two-slot real-weight checks matched all 13,409,280 BF16
logits and 993,280 continuation logits. The serial test verified
235,339,776 state and history values across six acceptance cases.
At a 12,279-token prompt, all 96 greedy outputs matched serial decoding
as the verifier crossed the cutoff and captured both CUDA graph variants.
Strict Clippy, 24 Rust unit tests, 25 formal specifications and 30
expected mutation checks passed.

The clean signed HTTP replay matched all 15 native control requests and
completions. It reached 18.98 and 50.51 aggregate tokens/s on one and four
streams. An initial paired replay used a shared Cargo target directory
and selected the same binary for both checkouts. That run was stopped
and excluded. The replacement replay used distinct binary digests.

| Deployment | Streams | End-to-end tok/s | Cold TTFT | Warm TTFT | Cold decode tok/s per stream | Cold SSE gap p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native immediate copies, paired mean | 1 | 18.83 | 3.50 s | 0.45 s | 34.75 | 110.3 ms |
| Native overlapping copies, paired mean | 1 | 18.97 | 3.50 s | 0.45 s | 35.14 | 109.2 ms |
| NVIDIA Sync vLLM DFlash2, pinned | 1 | 14.30 | 6.78 s | 1.41 s | 44.20 | 122.9 ms |
| llama.cpp DFlash2 with BF16 draft KV, pinned | 1 | 12.98 | 8.87 s | 0.50 s | 31.24 | 133.6 ms |
| Native immediate copies, paired mean | 4 | 49.67 | 4.34 s | 0.70 s | 21.54 | 150.6 ms |
| Native overlapping copies, paired mean | 4 | 50.84 | 4.34 s | 0.78 s | 22.34 | 144.5 ms |
| NVIDIA Sync vLLM DFlash2, pinned | 4 | 27.67 | 13.25 s | 1.51 s | 34.88 | 158.4 ms |
| llama.cpp DFlash2 with BF16 draft KV, pinned | 4 | 22.22 | 24.37 s | 1.77 s | 19.31 | 179.6 ms |

The two isolated native runs per revision replayed the same three coding
turns in opposite order. All 30 signed request and completion records
matched the paired control. Four-stream aggregate throughput increased
2.3%, and the mean cold streaming p95 fell 4.1%. Mean four-stream warm
TTFT rose by 85 ms. The pinned providers used the same requests and
settings and produced different greedy outputs. vLLM still leads in
post-first-token throughput. Full-context generation quality is open.
The paired measurements are in `attention-isolated-http/means.json`.

Raw data are in `results/autoresearch-qwen38-branches-20261203/`.
Signed receipts live under `verified-8b1c541/`. The boundary receipt is
`cycle-20261203-051439.json`, the HTTP receipt is
`cycle-20261203-051524.json`, and the profiler receipt is
`cycle-20261203-051619.json`.

### Speculation during another request's prefill

One trial allowed ready greedy requests to verify while another request
was still prefilling. It preserved all 15 HTTP completions. Warm
four-stream TTFT was 637 ms versus 711 ms in the control, while aggregate
throughput was 50.44 versus 50.64 tokens/s and cold p95 was 147.5 versus
145.5 ms. The scheduler variant was discarded after this replay.
The formal and live-conformance checks and the matched HTTP runs are in
`mixed-prefill/` with `cycle-20261203-052330.json`,
`cycle-20261203-052428.json`, and `cycle-20261203-052509.json`.

The scheduler review found that a valid request near 262,144 tokens
could enter speculation with fewer than nine writable positions.
Signed revision `0707e06453c839f64ca3fbe31bd3a785a7be07b0` checks
the whole verification width and uses one-token decode near the arena
boundary. The boundary test covers the last position where a block
fits and the first position that falls back to one-token decode. Strict
Clippy, 25 Rust unit tests, 25 specifications and 30 mutation checks passed
on the signed build. Its HTTP replay matched all 15 completions from the
attention build and produced 19.03 and 49.99 aggregate tokens/s on one
and four streams. The signed checks are in `verified-0707e06/` with HTTP
receipt `cycle-20261203-052842.json`.

## 2026-12-03 Verifying a second DFlash2 continuation

The experiment used the fixed GB10, CUDA 13.0.88, and the NVIDIA Sync
Qwen3.8 27B NVFP4 target and BF16 DFlash2 draft. It reused the
`d2e4a66` engine, E4M3 KV, 262,144 positions per slot, three coding
turns, a 96-token cap, temperature zero, and seed 42. The first prompt
had 9,122 tokens. The HTTP replay used one cold turn and two warm
turns per stream and reused the same request and cache settings.

A probe recorded the draft's predecessor-conditioned scores for all
16 candidates per position across 65 rounds. At the recorded starting
positions, a six-proposal alternate picked by the lowest score gap plus
its depth added 24 matched proposals to the 152 on the primary paths.
This was a replay of fixed starting positions. The live verifier
scored both paths with the same target weights, gave the alternate
private E4M3 pages, and committed the longest verified prefix.

| Verification | Streams | End-to-end tok/s | Cold TTFT | Warm TTFT | Cold decode tok/s per stream | Cold SSE gap p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One path | 1 | 18.96 | 3.48 s | 0.45 s | 35.01 | 109.6 ms |
| Alternate for one active stream | 1 | 19.48 | 3.52 s | 0.45 s | 37.97 | 115.2 ms |
| Alternate for every active stream | 1 | 19.52 | 3.50 s | 0.45 s | 37.97 | 115.2 ms |
| One path | 4 | 49.34 | 4.31 s | 0.76 s | 23.25 | 146.4 ms |
| Alternate for one active stream | 4 | 49.25 | 4.34 s | 0.74 s | 22.75 | 146.6 ms |
| Alternate for every active stream | 4 | 49.12 | 4.30 s | 1.01 s | 21.09 | 169.6 ms |

The single-stream test matched native serial tokens across all three
prompts, including the stop token. Both HTTP variants matched all 15
control requests and completions. The number and sizes of reused prefixes
matched. Concurrent arrival order changed which stream first populated the
cache. The all-stream alternate increased four-stream p95 by 15.8%.
Both variants were discarded under the latency and concurrency goals.
The pinned vLLM run remains ahead in post-first-token throughput at
44.20 and 34.88 tokens/s per stream. Full-context generation quality is open.

Raw data and experiment sources are under
`results/autoresearch-qwen38-branches-20261203/`. The score traces are
`candidate-edges-turn*.json`, serial parity is in `two-path-turn*.json`,
and HTTP receipts are `http/cycle-20261203-045352.json`,
`http/cycle-20261203-045434.json`, and
`http/cycle-20261203-045708.json`.

### Packed verifier attention

A separate experiment packed the attention launches for multiple request
suffixes into one grid. Each query retained its page assignment and XQA
split order. The real-weight check matched 13,409,280 BF16 logits and
993,280 continuation logits after committing 0, 1, 6, and 9 inputs.
The four-request verifier took 110.00 ms at the median. On HTTP, packed
attention produced 50.03 tokens/s across four streams versus 50.05 for
per-request launches, and cold p95 was 150.6 versus 149.3 ms. All 15 HTTP
request and completion records matched. The experiment was discarded
after the HTTP replays.
The receipts are `packed-attention/cycle-20261203-050027.json`,
`packed-attention/cycle-20261203-050148.json`, and
`packed-attention/cycle-20261203-050229.json` in the same results directory.

### Recurrent verifier thread count

The 256-, 512-, and 1,024-thread blocks all matched the real-weight
verification and partial-commit logits. Nsight measured a reduction from
8.57 to 7.46 ms for the recurrent phase with 1,024 threads on four
requests. Registers per thread fell from 104 to 64 with zero spills.
Four-request graph time moved from 110.19 to 109.41 ms.

Two HTTP runs per width, in opposite order, averaged 49.29 and 49.34
aggregate tokens/s for 256 and 1,024 threads. Cold per-stream decode
averaged 22.30 and 22.11 tokens/s. All response records matched.
The wider launch was discarded after the HTTP replays.
The profiles and cycle receipts are in `gdn-width/`. The replay
summaries are in `gdn-width/http/summary.json`.

## 2026-12-03 Replaying accepted Gated DeltaNet updates

Signed revision `d2e4a6604be73a614483563b4b96228e179b1120` keeps recurrent
state live while scoring the suffix and records the normalized keys, FP32
deltas, decay, and BF16 convolution history. Commit applies the recorded
decays and fused multiply-adds to the accepted prefix in token order.
Verification storage for four slots and 36 rows fell from 5.16 GiB to
0.18 GiB. The service reserved 262,144 positions per slot and had 58.15 GiB
available after load, up from 53.11 GiB.

The direct serial comparison matched 235,339,776 FP32 state and BF16
history values after partial, full, and zero acceptance at widths 1, 2,
4, 7, 8, and 9. Four-slot verification matched 8,939,520 BF16 logits,
including packed suffixes from separate positions. The paired 96-token
test matched serial output. All 15 HTTP request and completion records
matched the preceding signed native run, including the four-stream
completions independently checked against serial decoding.

Nsight Systems measured 27.54 to 8.51 ms for the recurrent kernels in
the 36-row verification graph. Total graph time fell from 131.61 to
109.88 ms. The one-stream graph fell from 111.71 to 106.54 ms.
Earlier device copies for accepted state occupied 1.54 ms per round.
The new commit kernels occupied 1.52 ms with no state copies. Verification
used 104 registers per thread, down from 125, and commit used 41.
PTXAS reported zero spills for both. The Spark's profiling access setting
continues to restrict active-warp, achieved-bandwidth, and stall counters.

| Deployment | Streams | End-to-end tok/s | Cold TTFT | Warm TTFT | Cold decode tok/s per stream | Cold SSE gap p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native exact recurrent updates | 1 | 18.93 | 3.49 s | 0.45 s | 34.95 | 109.8 ms |
| NVIDIA Sync vLLM DFlash2 | 1 | 14.30 | 6.78 s | 1.41 s | 44.20 | 122.9 ms |
| llama.cpp DFlash2, BF16 draft KV | 1 | 12.98 | 8.87 s | 0.50 s | 31.24 | 133.6 ms |
| Native exact recurrent updates | 4 | 49.18 | 4.33 s | 0.60 s | 22.96 | 146.5 ms |
| NVIDIA Sync vLLM DFlash2 | 4 | 27.67 | 13.25 s | 1.51 s | 34.88 | 158.4 ms |
| llama.cpp DFlash2, BF16 draft KV | 4 | 22.22 | 24.37 s | 1.77 s | 19.31 | 179.6 ms |

The same three-turn replay exercised 48 full speculative batches. Four-stream
cold streaming p95 fell 13% from 168.4 ms and was 7.5% lower than vLLM.
vLLM still leads post-first-token throughput. Full-context generation quality
and the remaining pinned DFlash2 proposal-trace discrepancy are open.

Strict Clippy, 24 Rust unit tests, 25 formal specifications, and 30 expected
mutations passed, along with the real-weight and HTTP checks. The raw traces
and receipts are in `results/autoresearch-qwen38-recurrence-20261203/`.
The signed run is in `verified-d2e4a66/`. The exact-state and HTTP receipts
are `cycle-20261203-042244.json` and `cycle-20261203-042401.json`. The GPU
traces are covered by `cycle-20261203-042442.json`.

### Remaining decode gap

Sharing the draft-context projection took 1.71 ms versus 4.81 ms for
independent updates in the three-request replay. The ring test found
863 differing E4M3 bytes, so the trial was discarded. The raw receipt is
`packed-context-trial/context-rings.json`.

On the signed native build, the first turn of a fresh single-stream
replay recorded 24 draft rounds and 70 matched proposals across 95
post-first-token outputs. The earlier pinned vLLM baseline's first statistics interval
reported 20 rounds and 75 accepts, consistent with the 95 tokens generated
after the first token. The two fresh vLLM probes reached their readiness
limits during weight load and compilation. The native per-turn counters
are in `speculation-telemetry/native.json`, and the pinned historical log
is `results/autoresearch-20261202/nvidia-pinned.log`.

The native draft candidate probe replayed all three coding prompts against
serial generation. The true next token at the first mismatch appeared in
the 16 unary candidates in 43 of 59 rejected rounds. It appeared in the
top two in 22. These counts measure candidate coverage at the original
anchors. The candidate and serial traces are in `draft-lattice/`.

## 2026-12-03 Strided Gated DeltaNet projections

Signed revision `79ca25ef38eb6ee98f7098249eaa8ebbeb1e0d39` batches the BA
projections in target verification using one-row GEMMs with shared BF16
weights and FP32 accumulation. The packed 36-row target replay took 131.51 ms,
down from 140.34 ms. The 18-row replay fell from 109.40 to 104.76 ms. Across
widths 1, 2, 4, 7, 8, and 9, the single-request verifier reproduced serial
BF16 logits and rollback. The four-request verifier matched all 8,939,520
logits from independently verified suffixes.

The signed replay used the same NVIDIA Sync checkpoints and three-turn HTTP
workload as the concurrency experiment. The service ran 48 four-request
speculative batches. All 15 request digests, prompt counts, completion
digests, finish reasons, and output lengths matched the previous signed
native replay. Its four-stream completions also matched the serial control.

| Deployment | Streams | End-to-end tok/s | Cold TTFT | Warm TTFT | Cold decode tok/s per stream | Cold SSE gap p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native DFlash2 with strided BA | 1 | 18.39 | 3.47 s | 0.45 s | 33.30 | 115.5 ms |
| NVIDIA Sync vLLM DFlash2 | 1 | 14.30 | 6.78 s | 1.41 s | 44.20 | 122.9 ms |
| llama.cpp DFlash2, BF16 draft KV | 1 | 12.98 | 8.87 s | 0.50 s | 31.24 | 133.6 ms |
| Native DFlash2 with strided BA | 4 | 46.73 | 4.30 s | 0.83 s | 20.15 | 168.4 ms |
| NVIDIA Sync vLLM DFlash2 | 4 | 27.67 | 13.25 s | 1.51 s | 34.88 | 158.4 ms |
| llama.cpp DFlash2, BF16 draft KV | 4 | 22.22 | 24.37 s | 1.77 s | 19.31 | 179.6 ms |

Four-stream end-to-end throughput reached 69% above vLLM and 2.10 times
llama.cpp on this workload. vLLM leads post-first-token throughput and the
four-stream first-turn SSE gap. The warm four-stream TTFT rose from 0.62 s
to 0.83 s between the two signed native replays.

Strict Clippy, 24 Rust unit tests, all 25 formal specifications and 30 expected
mutations, four real-weight tests, and the HTTP smoke probe passed on the
clean signed checkout. The raw data is in
`results/autoresearch-qwen38-decode-20261203/verified-79ca25e/`. The serial
parity receipt is `cycle-20261203-040835.json` and the HTTP receipt is
`cycle-20261203-040908.json`.

## 2026-12-03 Concurrent DFlash2 decoding

Signed revision `5bf036a177c264bc839a48137dfd5f73b56af7d1` shares the draft
and target projections across up to four ready greedy requests. Each request
has its own draft window, causal target suffix, and recurrent state snapshots.
The one-token fallback uses the verifier's per-row arithmetic. An earlier
trial reused the standard packed fallback and matched only 5 of 12 concurrent
completions against independent serial decoding. Matching the fallback's
arithmetic restored all 12 completion digests and token counts.

The HTTP coding replay uses three turns per stream, four slots with 262,144
positions each, 2,048-token prefill chunks, greedy sampling with seed 42, and
up to 96 output tokens per turn. The NVIDIA target snapshot is
`dbb8f445b3145f8a4c18ddc769f032d57d32867c` with E4M3 target KV. The draft
snapshot is `50307d4c4cde6860d4eee73e2547cd786fe8e8a4`, with BF16 draft
weights and an E4M3 draft window in the native run. The comparison matches all
15 request digests and prompt lengths. vLLM and llama.cpp produced different
completions. The first two turns used the full 96-token allowance in every
run, and the last turn stopped at different output lengths.

| Deployment | Streams | End-to-end tok/s | Cold TTFT | Warm TTFT | Cold decode tok/s per stream | Cold SSE gap p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous native DFlash2 | 1 | 18.21 | 3.49 s | 0.45 s | 32.88 | 117.0 ms |
| Batched native DFlash2 | 1 | 18.18 | 3.49 s | 0.45 s | 32.82 | 117.3 ms |
| NVIDIA Sync vLLM DFlash2 | 1 | 14.30 | 6.78 s | 1.41 s | 44.20 | 122.9 ms |
| llama.cpp DFlash2, BF16 draft KV | 1 | 12.98 | 8.87 s | 0.50 s | 31.24 | 133.6 ms |
| Previous native DFlash2 | 4 | 30.07 | 4.29 s | 0.94 s | 9.85 | 93.5 ms |
| Batched native DFlash2 | 4 | 45.44 | 4.31 s | 0.62 s | 18.56 | 179.2 ms |
| NVIDIA Sync vLLM DFlash2 | 4 | 27.67 | 13.25 s | 1.51 s | 34.88 | 158.4 ms |
| llama.cpp DFlash2, BF16 draft KV | 4 | 22.22 | 24.37 s | 1.77 s | 19.31 | 179.6 ms |

End-to-end throughput includes prefill and all three turns. Cold decode and
SSE gap are the medians across first-turn streams. A speculative replay can
emit multiple tokens together. Four-stream end-to-end throughput improved
51% over the previous native run and 64% over vLLM. Median cold per-stream
decode and four-stream first-turn SSE gaps still favor vLLM. The full native
arena had 53.2 GiB of available unified memory after load. Generation quality
at the full context remains unverified.

On the previous signed build, Nsight Systems measured a 113.35 ms median
single-stream speculative GPU graph. Draft work occupied 18.11 ms and target
verification 95.21 ms. FP8 and NVFP4 projections together accounted for
81.53 ms. Recurrent-state copies after the graph occupied 1.56 ms. The
packed target scored 18 rows in 109.40 ms versus 190.20 ms independently, and
36 rows in 140.34 ms versus 379.38 ms independently. All 8,939,520 four-slot
BF16 logits matched. After retaining 0, 1, 6, and 9 inputs in separate
slots, all 993,280 continuation logits also matched. An FP8 tile covering
all 36 rows in one CTA row group kept parity and yielded 140.10 ms in a
separate trial. Replay time stayed within run-to-run variation.

The draft graph took 19.96 ms for four requests versus 72.98 ms for four
independent proposals. Packing reproduced 27 of 32 proposal IDs in the
isolated four-slot fixture. Changing one anchor changed its proposal sequence
and left the other three sequences identical. Target verification preserved
the final greedy output in the paired 96-token test. The signed four-stream
HTTP replay matched all 12 serial completions and exercised 47 full batches.
The pinned vLLM draft trace matched 24 of 32 native proposals and remains
open on the round after a complete rejection. The isolated selector scored
32 of 32 with the reference inputs.

Strict Clippy, 24 Rust unit tests, 25 formal specifications, 30 expected
mutations, and the real-weight verification and isolation tests passed.
The HTTP smoke probe covered Responses, streaming, functions, and
over-context rejection. The draft convolution and candidate selector used
20 and 40 registers per thread, respectively, with zero compiler spills.
Active-warps, stall, and achieved-bandwidth counters remain unmeasured with
the Spark's profiling access setting.

Raw receipts are in `results/autoresearch-qwen38-decode-20261203/`. The signed
run is under `verified-5bf036a/`, including the HTTP benchmark receipt
`cycle-20261203-035905.json`, the real-weight tests
`cycle-20261203-035820.json`, the pinned draft comparison
`cycle-20261203-035843.json`, and the independent HTTP replay
`cycle-20261203-035949.json`.

## 2026-12-03 Native DFlash2 HTTP serving

`qwen35-spark serve --nvfp4 --dflash2` uses the five-layer BF16 draft already
installed by NVIDIA Sync. It projects the target's five auxiliary layers into
a separate 2,048-token E4M3 window. The draft, candidate selector, target
verifier, and greedy sampler run in one CUDA graph. The worker advances both
models by the accepted input prefix. It uses packed decoding when requests
overlap. Saved and shared prompt prefixes carry the draft window with the
target's KV pages and recurrent state.

The matched three-turn HTTP coding workload used four admitted slots, 262,144
positions per slot, greedy generation with seed 42, and at most 96 output
tokens per turn. The engines used target snapshot
`dbb8f445b3145f8a4c18ddc769f032d57d32867c`, draft snapshot
`50307d4c4cde6860d4eee73e2547cd786fe8e8a4`, and E4M3 target KV on the fixed
GB10. The clean signed revision `f3d1e171318d151046192032c393b12dbabeac4e`
matched all 15 request digests and prompt counts against both providers and
all 15 completion digests against the native packed baseline. vLLM and
llama.cpp emitted different completions.

| Deployment | Streams | End-to-end tok/s | Cold TTFT | Warm TTFT | Cold decode tok/s per stream | Cold SSE gap p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native packed | 1 | 10.08 | 3.39 s | 0.44 s | 12.47 | 80.8 ms |
| Native DFlash2 | 1 | 18.21 | 3.49 s | 0.45 s | 32.88 | 117.0 ms |
| NVIDIA Sync vLLM DFlash2 | 1 | 14.30 | 6.78 s | 1.41 s | 44.20 | 122.9 ms |
| llama.cpp DFlash2, BF16 draft KV | 1 | 12.98 | 8.87 s | 0.50 s | 31.24 | 133.6 ms |
| Native packed | 4 | 30.60 | 4.23 s | 0.92 s | 10.04 | 91.8 ms |
| Native DFlash2 | 4 | 30.07 | 4.29 s | 0.94 s | 9.85 | 93.5 ms |
| NVIDIA Sync vLLM DFlash2 | 4 | 27.67 | 13.25 s | 1.51 s | 34.88 | 158.4 ms |
| llama.cpp DFlash2, BF16 draft KV | 4 | 22.22 | 24.37 s | 1.77 s | 19.31 | 179.6 ms |

Aggregate throughput includes all three turns. Decode and SSE gap columns
use the median first-turn per-stream measurements. One SSE event can contain
several tokens. The four-stream native trial reused 8,192 tokens in three
first-turn requests. Stream throughput ranged from 7.55 to 7.68 tok/s in the
native replay, 6.82 to 7.13 tok/s in vLLM, and 5.43 to 5.83 tok/s in llama.cpp.
On the second one-stream turn, llama.cpp decoded at 42.68 tok/s and the
native engine at 31.65 tok/s.

The llama.cpp baseline built revision `ee4671584cbb7da8a281e7ee846c61083fb63f58`
for `sm_121a`. Its converter repacked the same NVIDIA snapshots into temporary
GGUF files and retained the target's NVFP4 and FP8 weights. The server rejected
E4M3 draft KV for its DFlash architecture. The completed run used BF16 draft KV,
the same eight-proposal size, E4M3 target KV, and 262,144 positions per slot.
llama.cpp reused no prompt tokens during the four first-turn requests. The
two temporary GGUF copies were removed after the benchmark.

The in-process real-weight test emitted the identical 96 tokens as native
serial decoding after a 9,122-token prompt. Speculation reduced post-first-token
time from 7.78 s to 2.96 s. The target matched 71 draft tokens across 25
rounds. A separate pinned vLLM trace replay matched the isolated candidate
selector on all 32 proposals and the native full draft on 24 of 32. The
remaining round followed a complete rejection of the previous draft block.
The split attention contraction reduced first-layer BF16 mean absolute error
to at most 0.000020 across the four trace rounds. Reordering the tensor-core
fragments reproduced the same proposal IDs and was discarded. Draft-only CUDA
graph round medians were 17.6–17.9 ms, including the ID readback. The split
attention kernel used 70 registers per thread and 22,256 bytes of shared memory
per block. The draft kernels had zero compiler spills. Active warps, stall
counters, and achieved bandwidth require GPU profiling access. On this Spark,
`RmProfilingAdminOnly` is enabled.

Streaming and non-streaming Responses, function calls, and over-context
rejection passed the HTTP smoke probe. The scheduler model checked 3,023
states and caught the relaxed speculative context bound mutation. The live
Rust conformance trace exercised a multi-token commit. The model loads with
262,144 positions per slot. Generation quality at that length remains open.

Raw receipts are in `results/autoresearch-qwen38-dflash2-20261203/`. The clean
native replay is `verified-f3d1e17/cycle-20261203-030855.json`, the paired native
test is `verified-f3d1e17/cycle-20261203-030807.json`, and the pinned proposal
trace capture is `cycle-20261203-022703.json`. The llama.cpp comparison is
`llama-ee467158/cycle-20261203-031501.json`.

## 2026-12-03 NVIDIA Qwen speculative target verification

`Qwen38Decode::verify_suffix` scores a chronological suffix and reuses FP8 and
NVFP4 weight tiles across its rows. It retains the single-stream
RMS, BA projection, attention key normalization, and KV split order. Each
candidate writes K and V only at its own position. The recurrent kernel keeps
each head's FP32 state in registers across the suffix and saves one snapshot
per possible accepted prefix. Committing selects the snapshot and lets the
caller advance its visible KV length by the same number of tokens.

The checkpoint was `dbb8f445b3145f8a4c18ddc769f032d57d32867c` on the fixed
SM121a Spark. The test primed an 8,205-token prefix in an 8,707-position arena.
It compared the eager and captured verification logits, then compared all rows
against serial single-stream CUDA graph decode. Two subsequent serial steps per
trial tested state continuity after accepting none, part, or all of the suffix.
All 18,375,680 BF16 comparisons matched. The nine-row recurrent snapshots
reserve 1.29 GiB in addition to the existing model and KV allocations. A
second test matched the 24-token vLLM operator fixture with a 32-position
arena, including rescoring a partly accepted suffix.

| Tokens scored | Serial graph total (ms) | Verification before fusion (ms) | Fused verification (ms) | Commit (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 83.08 | 81.45 | 81.27 | 0.00 |
| 2 | 164.00 | 83.05 | 82.76 | 1.86 |
| 4 | 327.34 | 86.68 | 85.23 | 1.84 |
| 7 | 569.62 | 92.65 | 89.58 | 1.86 |
| 8 | 651.34 | 94.67 | 90.95 | 1.85 |
| 9 | 731.37 | 97.63 | 93.36 | 1.87 |

Verification times are medians of five warm replays including ID and length
upload and stream synchronization. The serial totals sum individual graph
steps on the same tokens. The fused recurrent kernel used 125 registers per
thread and had zero compiler spills. Hardware stall, achieved-bandwidth, and
active-warp counters were unavailable to the benchmark user. The block scores
supplied proposals. DFlash2 draft
generation and HTTP serving integration remain open. A trial with a single
packed BA GEMM changed 243,401 logits at width two and was discarded.

A separate one-stream control ran the pinned NVIDIA image with the same
checkpoint, FP8 KV, and output cap in eager text-only mode with speculation
disabled. It measured 6.10 tok/s end-to-end and 14.55 s cold TTFT. The three
request hashes and input counts matched the native and pinned DFlash2 runs.
All three completion hashes differed between each pair of deployments. This
control leaves the cross-provider runtime parity question open. The pinned
DFlash2 deployment remains the faster single-stream serving baseline at
14.30 tok/s end-to-end.

Raw timings and cycle receipts are in `results/autoresearch-qwen38-verifier-20261203/`.
The recurrent trial is `cycle-20261203-015231.json`. The eager vLLM control is
`cycle-20261203-014326.json`.

## 2026-12-03 NVIDIA Qwen HTTP serving

The native server loads the retained NVIDIA NVFP4 checkpoint from
`models/qwen38-nvfp4` at snapshot `dbb8f445b3145f8a4c18ddc769f032d57d32867c`.
It serves text through `/v1/responses` and
`/v1/chat/completions` using the snapshot tokenizer, the Qwen chat
formatter, and the shared Responses SSE machine. Each of four slots
reserves 262,144 text positions. Explicit output allowances beyond the
remaining context are rejected. The configured context remains
experimental under the repository's generative qualification floor.

Packed CUDA graphs address each request's recurrent state separately
from its row in the batch. The scheduler advances one prompt chunk
between packed decode steps. Idle slots retain a completed chunk and its
recurrent snapshot. A request can also copy whole KV pages and the
recurrent state from a different slot when the completed prefix tokens
match. The receiving slot owns the copies.

The Spark ran both native variants with four slots and the fixed
three-turn coding workload from `scripts/bench_qwen_match.py`. Turn one
uses 9,122 prompt tokens. Each turn requests greedy generation with seed
42 and up to 96 output tokens. The pinned NVIDIA Sync vLLM comparison
uses the same target checkpoint, E4M3 KV, eight admitted sequences, and
the eight-token DFlash2 draft described in the December 2 cycle below.
All 15 request digests and prompt token counts matched the pinned run.
Cold TTFT is the median time to the first SSE text or reasoning delta on
turn one. Warm TTFT is the median across turns two and three. A vLLM SSE
chunk can contain several draft tokens.

| Deployment | Streams | End-to-end tok/s | Per-stream tok/s | Cold TTFT | Warm TTFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native, private prefixes | 1 | 10.06 | 10.06 | 3.45 s | 0.44 s |
| Native, shared prefixes | 1 | 10.11 | 10.11 | 3.39 s | 0.44 s |
| NVIDIA Sync vLLM, DFlash2 | 1 | 14.30 | 14.30 | 6.78 s | 1.41 s |
| Native, private prefixes | 4 | 23.22 | 5.80–5.93 | 13.50 s | 0.93 s |
| Native, shared prefixes | 4 | 30.97 | 7.71–7.85 | 4.21 s | 0.92 s |
| NVIDIA Sync vLLM, DFlash2 | 4 | 27.67 | 6.82–7.13 | 13.25 s | 1.51 s |

Three of the four first-turn requests reused 8,192 tokens each.
Four-stream throughput rose 33% over private native prefixes and 12%
over the pinned vLLM run. The median first-turn SSE gap p95 was 91.5 ms
for the optimized native four-stream run and 158.4 ms for vLLM.
The repeated native trial reached 30.74 tok/s at four streams and
10.11 tok/s at one stream. Four-stream cold TTFT was 4.20 s.
Single-stream native throughput remains below the speculative baseline.

The two native variants matched all three single-stream output digests
and six of twelve four-stream digests. The shared native run emitted 868
four-stream output tokens, compared with 877 for private prefixes and
881 for vLLM. The pinned vLLM and native completion digests differed
across the workload. A controlled test copied live and saved prefixes,
then ran the same 65-token append and three teacher-forced decode steps.
All 993,280 prompt logits and 2,234,880 packed decode logits matched
at fixed batch shape. Changing the batch width from one to three changed
the logits in the same test. Runtime output parity and full-context
generation quality remain open.

The smoke run returned `391` through streaming and non-streaming
Responses, exercised a function call, and rejected an over-context
request. The scheduler spec checked 3,023 states and caught the foreign
prefix mutation. A Rust conformance trace covers actual slot transitions
and prefix imports. The snapshot tokenizer matched the pinned
Transformers chat IDs on six cases covering Unicode, tools, and coding
history.

See `results/autoresearch-qwen38-serving-20261203/` for raw timings,
receipts, and the fixed-width parity report. The private-prefix and
first shared-prefix benchmark receipts are `cycle-20261203-010647.json`
and `cycle-20261203-011443.json`. The repeat is `cycle-20261203-012521.json`.
Run the benchmark against
`qwen35-spark serve --nvfp4` with `scripts/bench_qwen_match.py --model
nvidia/Qwen3.8-27B-NVFP4` and a free loopback port.

## 2026-12-03 NVIDIA Qwen long-prefix rotary parity

The first real coding-prompt trial with an 8,192-token prefix exposed a
rounding mismatch at position 3,269. One BF16 rotary coefficient changed
43 query values, six key values, and one E4M3 cache byte at layer three.
The native attention kernel matched FlashInfer when both consumed the
same prepared inputs. The cache discrepancy propagated through later
recurrent layers and changed the final logits.

At initialization the native runner applies the 21 BF16 rounding
adjustments measured against the pinned vLLM Torch CPU table for this
checkpoint's fixed rotary geometry. All 16,777,216 words matched after
the change, covering all 262,144 text positions. The correction runs
before prefill or decode.

Both workloads advance four 2,048-token chunks before scoring the
append. The median of three warm CUDA graph replays covers the final
chunk through vocabulary logits at concurrency one. Prefix preparation,
serving, and tokenization run outside the timer. The reference uses the
same pinned snapshot and vLLM operator graph as the short-prompt cycle.

| Cached prefix tokens | Timed chunk tokens | Native (ms) | vLLM operators (ms) | Latency reduction |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 65 | 97.05 | 108.85 | 10.8% |
| 8,192 | 512 | 207.71 | 267.82 | 22.4% |

The 8,707-token arena passed all 3,973,120 BF16 logit comparisons,
including three teacher-forced decode steps after each eager and
captured prefill. Full-context whole-model validation and matched
serving benchmarks remain open.

Pass `--samples 3 --prefill 2048+2048+2048+2048+65
2048+2048+2048+2048+512` to the fixture capture below. The long-prefix
fixtures, raw samples, rotary comparisons, and diagnostic receipts are
under `results/autoresearch-qwen38-model-prefill-20261203/trials/long-prefix/`.
The vLLM capture, corrected rotary table, and corrected native long-prefix
trial receipts are `cycle-20261203-002125.json`,
`cycle-20261203-003804.json`, and `cycle-20261203-003817.json`.

## 2026-12-03 NVIDIA Qwen whole-model prompt execution

The native Rust runner now sends each prompt chunk through all 48 Gated
DeltaNet layers and 16 paged-attention layers. Prefill writes the recurrent
state, convolution history, and E4M3 pages read by decode. Earlier chunks can
populate the caches without scoring. The final chunk normalizes only its last
row using the reference reduction width and projects that row to 248,320
vocabulary logits.

Both paths used NVIDIA's retained NVFP4 snapshot
`dbb8f445b3145f8a4c18ddc769f032d57d32867c` and the same token IDs from a
synthetic coding prompt. The reference used vLLM
`0.30.1rc1.dev565+g8e58ac22a.d20261002` with FlashInfer `0.7.1` on the fixed
GB10 and CUDA 13.0.88. Each median uses eight warm CUDA graph replays at
concurrency one and measures host wall time from graph submission through
vocabulary logits. Earlier chunks, input staging, and graph capture run
outside the timer. The comparison measures the operator graph with Inductor
disabled. It excludes serving, tokenization, scheduling, and sampling.

| Prompt chunks | Timed chunk tokens | Native (ms) | vLLM operators (ms) | Latency reduction |
| --- | ---: | ---: | ---: | ---: |
| 17 | 17 | 82.50 | 92.25 | 10.6% |
| 63 | 63 | 86.99 | 102.01 | 14.7% |
| 65 | 65 | 88.58 | 102.78 | 13.8% |
| 64 + 65 | 65 | 89.89 | 103.00 | 12.7% |
| 129 | 129 | 98.08 | 117.46 | 16.5% |
| 512 | 512 | 170.11 | 233.76 | 27.2% |
| 2,048 | 2,048 | 692.96 | 1,082.40 | 36.0% |

All 13,905,920 BF16 logits matched bit for bit across the final prompt row
and three subsequent decode steps after both eager and captured prefill.
The first reference trial reused scratch between FA2 prefill and XQA decode.
Split-KV work caused the reference's own eager and captured handoffs to
diverge. The regenerated fixtures use separate workspaces and check both
reference handoffs before writing expected logits.

Strict Clippy, 22 library tests, and ten real-weight integration tests
passed. The SM121a static audit compiled 289 kernels across 14 translation
units. No API lifecycle or scheduler changes are part of this cycle.

The test allocated a 2,051-token arena. Prompt chunks can contain up to
2,048 tokens and use the decoder's configured position limit. Full-context
whole-model parity, server TTFT and inter-token latency, concurrent
throughput, and same-checkpoint llama.cpp measurements remain open.

Generate fixtures with `scripts/capture_qwen38_layer3.py --layers 64
--prefill 17 63 65 64+65 129 512 2048 --output <dir>` in the pinned vLLM image.
On the idle Spark, set `QWEN38_FULL_PREFILL_REFERENCE_DIR` to that directory
and run the ignored `qwen38_prefill` integration test through
`scripts/run_test_cycle.sh`. Set `QWEN38_FULL_PREFILL_TIMINGS` to collect
the native and reference samples. The trial and replay receipts are under
`results/autoresearch-qwen38-model-prefill-20261203/`. The corrected
reference and matched native trial receipts are `cycle-20261203-000924.json`
and `cycle-20261203-001214.json`. The regression and static audit
receipts are `cycle-20261203-001254.json` and `cycle-20261203-001327.json`.

## 2026-12-02 NVIDIA Qwen causal paged prompt attention

The Rust full-attention block can append up to 2,048 chronological tokens
to the same E4M3 pages used by decode. It uses the existing FP8 and NVFP4
projections. The prompt attention path fuses BF16 head normalization,
RoPE, output-gate sigmoid, and FP8 cache writes. Four warps prepare four
heads per block once the pinned normalization uses one warp per head.
The Rust page table keeps shared prefix pages immutable, including when
an append starts inside its first writable page.

Regular attention blocks expand each 64-key tile once into BF16 for all
four query warps. They start loading the next keys while consuming the
current tile. QK, the BF16 probability row sum, and PV use SM121 tensor
cores with FP32 accumulation. The short-query path matches the pinned
four-warp key reduction and both paths fuse the output gate. Native KV
splits use the same partition and BF16 merge boundaries as FlashInfer.

The first packed-cache trial differed by one BF16 rounding step in some
output words. Using the pinned `rcp.approx.ftz.f32` normalization removed
those differences. Repacking per block beat repeated FP8 expansion inside
each warp. One- and two-warp query tiling and keeping queries in registers
lost on the longer cases. The retained pipeline moved the next key copy
ahead of the current QK contraction and used one matrix load for both
halves of each 16-key fragment.

The fixed GB10 ran CUDA 13.0.88, the retained NVIDIA checkpoint
`dbb8f445`, vLLM `0.30.1rc1.dev565+g8e58ac22a.d20261002`, and FlashInfer
`0.7.1`. The comparison feeds the same layer-three QKV projections and
permuted 16-token pages into both paths. It runs one request at a time and
times from QKV preparation to the gated BF16 output. The reference calls
pinned vLLM normalization, RoPE and cache-write operators and FlashInfer
FA2, with the gate applied in BF16. Each median uses 12 interleaved samples
from warm CUDA graphs of five operations, or three for contexts of at
least 32,768 tokens. This operator harness uses eager PyTorch operators
inside the captured graph. It excludes the server's Inductor compilation,
projections, tokenization and scheduling.

| Chunk tokens | Prefix tokens | Native (µs) | vLLM operators (µs) | Latency reduction |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 0 | 15.20 | 41.54 | 63.4% |
| 128 | 0 | 26.24 | 125.68 | 79.1% |
| 512 | 0 | 270.34 | 635.32 | 57.4% |
| 2,048 | 0 | 2,086.21 | 4,340.22 | 51.9% |
| 17 | 63 | 19.74 | 45.23 | 56.3% |
| 65 | 64 | 24.06 | 76.55 | 68.6% |
| 64 | 8,192 | 335.51 | 324.75 | −3.3% |
| 512 | 8,192 | 2,708.76 | 2,498.28 | −8.4% |
| 2 | 32,768 | 304.74 | 337.29 | 9.7% |
| 2 | 262,142 | 2,283.21 | 2,321.19 | 1.6% |

Fourteen of the 16 preparation and attention cases ran faster. The
isolated attention kernel still trailed FA2 on larger chunks, including
1.586 ms versus 1.394 ms for 2,048 fresh tokens. Every BF16 comparison
matched bit for bit across 125,487,104 values, including randomized
query and KV inputs. The 646,250,496 FP8 cache bytes compared during
preparation also matched, including cached and unused pages. The
262,144-token test covers a two-token append through one layer.
Whole-model prompt execution and end-to-end serving remain open.

Strict Clippy, 22 library tests, and nine real-weight integration tests
passed. The Rust test covers permuted pages, shared-prefix write rejection,
an append inside a partial page, CUDA graph replay, and the next decode
step from the prompt's KV cache. The audit compiled 289 kernels across
14 SM121a translation units. The regular and short-query kernels used
236 and 226 registers per thread with zero spills and 96 and 64.5 KiB
of dynamic shared memory per block. Performance counters are restricted
by the Spark's driver settings.

Reproduce with `scripts/bench_qwen38_attention_prefill.py --prepare
--require-exact` and the layer-three capture from
`scripts/capture_qwen38_layer3.py`. Omit `--prepare` and use `--random`
for the isolated attention probe. The raw samples and retained trials
are under `results/autoresearch-qwen38-attention-prefill-20261202/`.
The prepared, long-prefix and randomized receipts are
`cycle-20261202-234522.json`, `cycle-20261202-234543.json`, and
`cycle-20261202-234557.json`. The Rust and static audit receipts are
`cycle-20261202-234659.json` and `cycle-20261202-234814.json`.

## 2026-12-02 NVIDIA Qwen recurrent transformer block prefill

The native Rust block advances a request slot with up to 2,048 chronological
tokens per chunk. It runs input RMS normalization, FP8 QKVZ and BF16 BA
projections, Gated DeltaNet, the FP8 attention output projection, residual
RMS normalization, and the NVFP4 feed-forward path. Subsequent chunks and
decode use the same FP32 recurrent state and BF16 convolution history.

The first 17-token replay differed by one BF16 BA gate. A workspace sweep
found that 32 and 64 MiB both matched the pinned PyTorch BA projection at
all 11 tested sizes. The prompt block uses PyTorch's 32 MiB workspace on
GB10 and installs it after setting the stream. Both the rounding path and
workspace are reused across calls. [Pinned PyTorch cuBLAS handle pool](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/cuda/CublasHandlePool.cpp) ·
[CUDA 13 cuBLAS stream and workspace contract](https://docs.nvidia.com/cuda/archive/13.0.0/cublas/index.html#cublassetstream)

The fixed GB10 ran CUDA 13.0.88 with checkpoint `dbb8f445` and NVIDIA Sync
vLLM `0.30.1rc1.dev565+g8e58ac22a.d20261002`. Both graphs ran real layer-zero
weights on the same BF16 coding-prompt embeddings and included the same
history reset. Each median uses 12 interleaved GPU event samples from warm
five-operation graphs. Each operation processes one request's chunk. The
timed region covers GPU work from the block input to the separate residual
and feed-forward outputs.

| Chunk tokens | Initial state | Native (µs) | vLLM operators (µs) | Latency reduction |
| ---: | --- | ---: | ---: | ---: |
| 17 | Fresh | 1,255.10 | 1,371.62 | 8.5% |
| 32 | Fresh | 1,280.55 | 1,419.03 | 9.8% |
| 64 | Fresh | 1,331.33 | 1,514.92 | 12.1% |
| 65 | Fresh | 1,350.06 | 1,523.18 | 11.4% |
| 128 | Fresh | 1,462.00 | 1,722.48 | 15.1% |
| 512 | Fresh | 2,723.46 | 3,420.48 | 20.4% |
| 2,048 | Fresh | 10,799.04 | 15,554.48 | 30.6% |
| 1 | After 64 tokens | 1,215.58 | 1,309.68 | 7.2% |
| 17 | After 64 tokens | 1,253.06 | 1,370.61 | 8.6% |
| 65 | After 64 tokens | 1,351.03 | 1,525.13 | 11.4% |
| 128 | After 64 tokens | 1,440.44 | 1,692.31 | 14.9% |
| 512 | After 64 tokens | 2,714.52 | 3,446.35 | 21.2% |
| 2,048 | After 64 tokens | 10,894.61 | 15,370.33 | 29.1% |

All 282,461,664 compared BF16 and FP32 values matched bit for bit. The
comparisons cover ten stages per size, including the residual, feed-forward
output, final recurrent state, and convolution history. The timing covers
the isolated recurrent block. Causal paged prefill, whole-model prompt
execution, and end-to-end serving comparisons remain open.

Strict Clippy, 21 library tests, and eight real-weight integration tests
passed. The Rust recurrent block matched vLLM in eager execution and CUDA
graph replay across four fresh chunk sizes and two cached-prefix sizes.
The next decode step after a 65-token prefill also matched. The static
audit compiled 284 kernels across 14 SM121a translation units. Hardware
performance counters remain restricted by the Spark's driver settings.

Reproduce the operator cycles with `scripts/bench_qwen38_gdn_block.py
--prefill` for fresh input and `--prefill --prefix 64 --rows 1 17 65 128
512 2048` for continuation. The workspace sweep and raw samples are under
`results/autoresearch-qwen38-gdn-block-prefill-20261202/`. The sweep,
fresh, and continuation receipts are `cycle-20261202-230715.json`,
`cycle-20261202-230853.json`, and `cycle-20261202-231004.json`.
The Rust and static audit receipts are `cycle-20261202-231241.json` and
`cycle-20261202-231348.json`.

## 2026-12-02 NVIDIA Qwen Gated DeltaNet prompt cycle

The native Gated DeltaNet layer consumes chronological BF16 QKVZ and BA
projections and updates one request slot. Convolution, Q/K normalization,
and gate preparation share a launch. Each recurrent block keeps one value
head's FP32 state in registers across 64-token tiles. It uses BF16
tensor-core products and the pinned FlashInfer FP16 inversion and rounding
order. Double-buffered Q/K loads overlap computation. The last tile skips
masked work, and the output kernel applies gated RMS normalization and
advances the BF16 convolution history. Initial and final recurrent state
use the same layout as decode. [Gated DeltaNet chunkwise algorithm](https://arxiv.org/abs/2412.06464)

The operator benchmark used the fixed GB10, CUDA 13.0.88, checkpoint
`dbb8f445`, and NVIDIA Sync vLLM
`0.30.1rc1.dev565+g8e58ac22a.d20261002`. Both graphs consumed identical
activations built from the checkpoint's coding-prompt embeddings and
weights from layers 0 and 1. The timed region began after the projections
and ended after normalization and the state update. It included the same
history reset copy in both paths. Each median uses six interleaved GPU
event samples from warm five-operation graphs, with one request at a time.

| Tokens | Initial state | Layer | Native (µs) | vLLM (µs) | Latency reduction |
| ---: | --- | ---: | ---: | ---: | ---: |
| 17 | Fresh | 0 | 23.23 | 33.31 | 30.3% |
| 64 | Fresh | 1 | 37.13 | 36.57 | −1.5% |
| 65 | Fresh | 0 | 42.86 | 43.22 | 0.8% |
| 512 | Fresh | 0 | 267.91 | 316.71 | 15.4% |
| 2,048 | Fresh | 0 | 1,161.31 | 1,455.47 | 20.2% |
| 1 | After 64 tokens | 0 | 15.32 | 31.28 | 51.0% |
| 65 | After 64 tokens | 0 | 42.65 | 43.36 | 1.6% |
| 2,048 | After 64 tokens | 0 | 1,161.49 | 1,465.58 | 20.7% |

Native latency fell in 18 of 19 measured cases. All 205,001,888 compared
BF16 and FP32 values matched bit for bit, including the prepared Q/K/V,
decay and beta, recurrence output, gated output, history and final state.
The layer-one experiment exposed subnormal decay gates that the initial
prototype flushed to zero. The retained implementation preserves those
gates, and its output and state parity includes both recurrent layers.

Strict Clippy, 21 unit tests, and seven real-weight integration executables
passed. The new Rust test exercises both request slots with eager launches
and CUDA graph replay, including continuation after a 64-token prefix.
The static audit compiled 284 SM121a kernels across 14 translation units.
The recurrent CUDA variants use 241–242 registers per thread, 97 KiB of
dynamic shared memory per block, and zero spills. The GB10 driver reserves
performance counters for administrators, so measured active warps, stalls,
and DRAM bandwidth remain unavailable.

Reproduce the operator and continuation cycles with
`scripts/bench_qwen38_gdn_prefill.py` using `--prefix 0` and
`--prefix 64`. Raw samples, trial code, and receipts are under
`results/autoresearch-qwen38-gdn-prefill-20261202/`. The paired operator
measurements are `cycle-20261202-224733.json` and
`cycle-20261202-224754.json`. The Rust and static audit receipts are
`cycle-20261202-224951.json` and `cycle-20261202-225055.json`. The
decoder still needs composed prefill blocks, causal paged attention, and
whole-prompt validation.

## 2026-12-02 NVIDIA Qwen native prefill projection cycle

The FP8 attention and NVFP4 feed-forward paths reuse the decoder's packed
weights and activation formats. Both paths stage two K tiles in shared
memory while warps run SM121 tensor-core instructions. FP8 scales each
128-product partial before updating the FP32 sum. NVFP4 supplies the stored
UE4M3 scales to MMA and applies the global scale before the BF16 output
conversion. The Rust APIs accept chunks of up to 2,048 rows in reusable
scratch. A longer prompt can use successive chunks.

The fixed GB10 ran CUDA 13.0.88 and checkpoint `dbb8f445` with no other
GPU compute active before either cycle. The pinned NVIDIA Sync image ran
vLLM `0.30.1rc1.dev565+g8e58ac22a.d20261002` with FlashInfer. Each
median below uses six interleaved CUDA event samples of warm five-operation
graphs. Each operation starts with BF16 activations and includes their
quantization. The MLP operation includes both projections and SwiGLU. The
vLLM MLP applies SwiGLU in BF16 before quantization, as the deployed
configuration had `fuse_act_quant=False`. The standalone fused vLLM
operator was also timed and returned different BF16 outputs.

| Prompt rows | Layer 0 FP8 input, native / vLLM (µs) | Layer 0 MLP, native / vLLM (µs) | Layer 3 MLP, native / vLLM (µs) |
| ---: | ---: | ---: | ---: |
| 17 | 368.46 / 390.58 | 674.59 / 694.67 | 666.38 / 698.96 |
| 32 | 370.84 / 399.58 | 688.71 / 715.55 | 674.33 / 734.03 |
| 33 | 368.43 / 393.27 | 675.98 / 718.04 | 675.60 / 719.14 |
| 128 | 392.09 / 422.23 | 770.01 / 827.19 | 750.53 / 819.26 |
| 512 | 624.50 / 579.72 | 1,302.38 / 1,494.31 | 1,337.48 / 1,489.84 |
| 2,048 | 2,406.81 / 2,064.58 | 5,252.30 / 5,899.42 | 5,444.82 / 5,711.64 |

Across the input and output FP8 projections from layers 0 and 3, native
latency was 5.7–12.7% lower through 128 rows and 5.4–26.2% higher at
512 and 2,048 rows. The two MLPs cut latency 2.9–12.8% across the six
sizes. All 226,918,400 FP8 projection outputs and 56,729,600 MLP outputs
matched the respective BF16 references bit for bit across deterministic and
wide-range inputs. The measured CPU workload was one graph at a time.
These operator cycles leave multi-request prefill, TTFT, and serving
throughput unmeasured.

Strict Clippy, 21 library tests, and all six real-weight integration
executables passed. The prefill tests cover eager execution and graph replay,
including ragged rows. The static audit compiled 279 SM121a kernels across
13 translation units. The five added kernels used 80–128 registers per
thread, zero spills and 18–48 KiB of shared memory per block. Nsight Compute
connected to the profiler process and reported `ERR_NVGPUCTRPERM`, so
active warps, stall reasons, and measured DRAM bandwidth remain unavailable.

The wider packed and row-major TMA variants left the long FP8 gap open.
The wider NVFP4 K tile did not improve both MLP projections at large sizes.
The persistent Gated DeltaNet trial took 3,055.37 µs at 2,048 rows versus
360.78 µs for FlashInfer and changed BF16 outputs. That trial stays outside
the runtime. The prefill decoder still needs a chunk-parallel recurrent
update, causal paged attention, and a validated handoff into decode.

Reproduce the operator cycles with `scripts/bench_qwen_fp8.py --prefill`
and `scripts/bench_qwen_nvfp4_mlp.py --prefill`. The raw samples, trial
code, and receipts are under
`results/autoresearch-qwen38-prefill-20261202/`. The paired measurements
are `cycle-20261202-220716.json` and `cycle-20261202-220730.json`. Rust
validation and the static audit are `cycle-20261202-220917.json` and
`cycle-20261202-221117.json`.

## 2026-12-02 NVIDIA Qwen native token-to-logit decode cycle

The Rust decoder loads the retained NVIDIA checkpoint, gathers BF16
embeddings by token ID, advances the 48 recurrent and 16 full-attention
layers, and applies the final normalization and NVFP4 vocabulary projection.
Each layer keeps its own state and uses the shared projection scratch.
Input token IDs and page lengths can change between CUDA graph launches
while the batch layout and device buffer addresses stay fixed.

The fixed GB10 used checkpoint `dbb8f445`, CUDA 13.0.88, and pinned NVIDIA
Sync vLLM `0.30.1rc1.dev565+g8e58ac22a.d20261002`. A 12-position trace matched
the hidden and residual tensors from every layer and all 2,979,840 BF16
logits. A separate 24-position run started from checkpoint token IDs and
matched all 5,959,680 logits in each of eager execution and CUDA graph
replay, including the first 16-token page rollover. Reproduce the fixtures
with `scripts/capture_qwen38_layer3.py --layers 64 --steps 24 --output DIR`.

The timing comparison used the same token IDs, weights, FP8 cache and
positions in both graphs. Each row replayed the same 24-position prompt
with a private cache. Device buffers and graphs were warm, and timing
started after staging the next IDs and positions. It ended when the
vocabulary projection completed. The median uses 72 host-observed
latencies from three repeated sequences after warm-up. Throughput is the
row count divided by median step latency.

| Rows | Native step (ms) | vLLM operator step (ms) | Native tok/s | vLLM operator tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 79.52 | 84.40 | 12.58 | 11.85 |
| 4 | 85.91 | 90.81 | 46.56 | 44.05 |

Median latency fell 5.8% at one row and 5.4% at four rows. Logits read
after timing matched all 29,798,400 BF16 values from both cases. Long-prompt
prefill, DFlash2, serving and the same-workload llama.cpp comparison remain
open.

Strict Clippy, 21 library tests and six real-weight test executables passed.
The SM121a static audit compiled 274 kernels across 13 translation units.
The reference and Rust receipts are `cycle-20261202-212551.json` and
`cycle-20261202-212955.json` under
`results/autoresearch-qwen38-full-decode-20261202/`. The directory also holds
`comparison.json`, timing samples, the comparison harness, the static
audit receipt `cycle-20261202-213737.json`, and the paired logit comparison
receipt `cycle-20261202-213812.json`.

## 2026-12-02 NVIDIA Qwen paged full-attention decoder cycle

The native layer uses BF16 queries and an E4M3 cache for NVIDIA Qwen3.8.
It appends keys and values in 16-token pages, uses
BF16 tensor cores for the query-key and value contractions, and fuses the
BF16 output gate. The Rust block shares the existing FP8 projections, residual
normalization, and NVFP4 feed-forward path with the recurrent block.

The first composed replay found one BF16 normalization difference at token
nine. It changed the recurrent state and reached the layer-zero output
at token ten. The retained implementation matches the pinned FP32 mean's
vectorized accumulation and batch-dependent reduction tree before BF16
rounding. Shared-memory staging keeps the unrounded sums available for
both passes. In the 16-row residual-normalization probe it reduced median
latency from 30.91 µs to 5.82 µs, including the input residual copy. The
corrected recurrent block matched its real-weight fixtures and remained
5.7–7.9% faster than the pinned operator path at 1, 4, 9 and 16 rows.
The 24-token replay through the first three recurrent layers and
the first full-attention layer matched the final hidden and residual tensors
bit for bit in eager execution and CUDA graph replay.
[Pinned PyTorch reduction](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/cuda/Reduce.cuh)

Both implementations used checkpoint `dbb8f445`, the fixed GB10, CUDA
13.0.88 and about 110–117 GiB available before measurement. The reference
composed the pinned NVIDIA Sync image's vLLM
`0.30.1rc1.dev565+g8e58ac22a.d20261002` operators with FlashInfer XQA. Eight
interleaved GPU-event samples timed warm 16-step CUDA graphs for the full
block. Both paths used the same input BF16 activations, weights, cache bytes,
position and context. The 24-token cases filled the cache from real checkpoint
activations before timing replay at position 23. The longer cases used seeded
synthetic cache bytes and real hidden inputs. The native timing includes
restoring the input residual for each replay. The comparison excludes weight
upload, tokenization, prefill, sampling and serving.

| Rows | Context | Native block (µs) | vLLM operator block (µs) | Latency reduction |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 24 | 1,182.96 | 1,308.55 | 9.60% |
| 4 | 24 | 1,190.29 | 1,306.27 | 8.88% |
| 1 | 512 | 1,176.38 | 1,276.20 | 7.82% |
| 4 | 2,048 | 1,260.49 | 1,382.17 | 8.80% |
| 1 | 8,192 | 1,252.40 | 1,368.32 | 8.47% |
| 4 | 8,192 | 1,547.76 | 1,644.85 | 5.90% |
| 1 | 9,122 | 1,280.40 | 1,398.89 | 8.47% |
| 4 | 9,122 | 1,551.58 | 1,644.76 | 5.67% |
| 1 | 32,768 | 1,481.28 | 1,587.94 | 6.72% |
| 4 | 32,768 | 2,502.04 | 2,490.24 | −0.47% |

At 24 tokens, attention and its output gate took 3.32 µs for one row and
4.01 µs for four rows, compared with 7.33 µs for XQA plus the same gate.
The retained kernel overlaps key and value copies when the batch's KV
footprint fits in GB10's L2 capacity. Two-stage prefetch used more shared
memory and regressed cases above L2. The immediate copy path remains
selected above that footprint. The 128-byte and 256-byte L2 prefetch
hints showed no consistent gain in paired trials. XQA remains faster for attention alone at
the longer measured contexts. The static audit covered 273 kernels across
13 translation units. The attention tile kernels used 71–79 registers with
zero spills. Hardware stall and bandwidth counters were unavailable.

The real 24-token attention trace matched queries, keys, cache bytes,
gate values, and raw and gated outputs through the first page transition.
All complete block cases matched the BF16 hidden and residual outputs.
At four rows and 8,192 tokens, one intermediate gated value differed by
7.63e-6 without changing the output projection. The 17 synthetic
attention cases through 262,144 tokens matched 233,471 of 233,472 BF16
outputs, with a maximum absolute difference of 9.54e-7. Six extra ragged
batches of 4, 9 and 16 rows matched all 356,352 attention outputs. The full native
rotary table differs from the pinned Torch CPU table in 21 of 16,777,216
BF16 values, with a maximum absolute difference of 0.00390625. These
checks cover incremental text decode. Full-context prompt quality and
same-checkpoint end-to-end serving performance remain open.

Strict Clippy, 21 Rust library tests and all five real-weight test
executables passed. The Rust receipt is `cycle-20261202-211413.json`, the
attention and block timing receipts are `cycle-20261202-210851.json` and
`cycle-20261202-211450.json`, and the static audit receipt is
`cycle-20261202-211542.json`. The final block timings are in
`complete-block-final.json`. These receipts and raw results are in
`results/autoresearch-qwen38-layer3-20261202/`. Reproduce the fixtures
with `scripts/capture_qwen38_layer3.py` and the measurements with
`scripts/bench_qwen38_attention.py` and
`scripts/bench_qwen38_full_attention_block.py`.

## 2026-12-02 NVIDIA Qwen recurrent decoder block cycle

The Rust block composes BF16 embedding or residual normalization, FP8 QKVZ,
BF16 B/A, the stateful Gated DeltaNet update, FP8 output projection, and the
NVFP4 feed-forward path. The residual sum stays in FP32 for normalization
while its separate BF16 value carries forward to the next block. The B/A
projection uses the pinned reference's cuBLAS BF16 reduction behavior.

The first composition exposed a precision dependency between projections.
Scaling the FP8 dot product after the final sum changed a few QKVZ values
and pushed later activations across quantization thresholds. The retained
kernel applies the combined scale when it adds each 128-product partial sum,
matching the reference SM121 CUTLASS blockwise path.

Layer zero used the retained snapshot `dbb8f445`, the fixed GB10 and CUDA
13.0.88. The reference composed the NVIDIA Sync image's vLLM
`0.30.1rc1.dev565+g8e58ac22a.d20261002` operators with the same inputs,
weights, precision, and state progression. Twelve interleaved GPU-event
samples timed warm 16-step CUDA graphs. The benchmark used a single recurrent
state group and streaming stores, as selected for the full decoder's working set.

| Rows | Native median (µs) | vLLM operator median (µs) | Latency reduction |
| --- | ---: | ---: | ---: |
| 1 | 1,207.94 | 1,310.27 | 7.8% |
| 4 | 1,357.42 | 1,445.07 | 6.1% |
| 9 | 1,463.66 | 1,580.29 | 7.4% |
| 16 | 1,679.34 | 1,787.61 | 6.1% |

Every BF16 hidden value, residual, and layer sum matched bit for bit across
eight sequential steps and four batch sizes, for 3,686,400 checked output
values. The revised FP8 projections separately matched all 2,457,600 BF16
outputs in 32 real-weight cases with deterministic and wider-range inputs.
The four-warp FP8 layout kept all 16 measured projection medians at or below
the reference, with one effectively tied case. Its two kernel variants used
40 registers with zero spills. The alternatives covered one or two warps
and a layout that packs all four weight fragments for each lane.
Strict Clippy, 21 Rust library tests, and the four real-weight Rust suites
passed, including complete block and FP8 eager and graph execution.
The SM121a audit covered 265 kernels across 12 translation units. The two
normalization kernels used 40 registers with zero spills. The Rust and
compiler receipt is `cycle-20261202-202553.json`.
Benchmark fixtures and comparisons come from
`scripts/bench_qwen38_gdn_block.py`. Raw results are in
`results/autoresearch-qwen38-layer0-20261202/qwen38-gdn-block-final.json` and
`cycle-20261202-202507.json`. The FP8 comparison is `fp8-blockwise-final.json` in
`results/autoresearch-fp8-20261202/`. The comparison covers one decoder block.
Full-attention decode, native prefill, DFlash2 and same-checkpoint serving
benchmarks remain open.

## 2026-12-02 NVIDIA Gated DeltaNet decode cycle

The native layer validates the convolution and recurrent parameters across
all 48 Gated DeltaNet layers. Each decode row advances its own BF16 convolution
history and FP32 recurrent matrix. The convolution rounds each tap product
to BF16 before FP32 accumulation. The recurrent implementation uses aligned
16-byte state transactions and preserves vLLM's reduction order and the BF16
rounding before gated RMS normalization. It uses streaming stores when the
recurrent working set reaches the GB10's 24 MiB L2 capacity.
[Pinned vLLM recurrent kernel](https://github.com/vllm-project/vllm/blob/8e58ac22a/csrc/libtorch_stable/gdn/fused_gdn_decode_kernel.cu)

Both implementations used checkpoint `dbb8f445`, the fixed GB10, CUDA
13.0.88, and about 117 GiB available before the run. The reference used the
NVIDIA Sync image `0.30.1rc1.dev565+g8e58ac22a.d20261002`, Triton causal
convolution, and the fused CUDA Gated DeltaNet decode operator. Each step
processed one token per row. Twelve interleaved GPU-event samples measured
the complete convolution and recurrent update in captured CUDA graphs.
The larger working sets rotated through independent, warmed states totalling
48–96 MiB of recurrent state per implementation.

| Rows | One state group native / vLLM (µs) | Larger working set native / vLLM (µs) |
| --- | --- | --- |
| 1 | 9.19 / 8.21 | 31.26 / 32.93 |
| 4 | 60.12 / 55.02 | 104.15 / 119.82 |
| 9 | 203.90 / 228.39 | 233.45 / 263.59 |
| 16 | 415.15 / 466.26 | 437.89 / 466.61 |

For the larger working sets, latency fell 5.1–13.1% across all four row counts.
One-group latency with one row varied across runs. The four-row one-group
case was slower in both retained comparisons. At 16 rows the larger set
processed 96 MiB of logical state reads and writes per step at about 230 GB/s.
Hardware counters for measured DRAM traffic and stalls remained unavailable.

The real-weight checks used eight sequential layer-0 tokens with independent
input sequences across rows. All 1,474,560 BF16 gated outputs and 23,592,960
final FP32 state values matched bit for bit. Convolved values and convolution
histories also matched. The Rust tests exercised single-slot reset, eager
execution and CUDA graph replay. Strict Clippy, 21 library tests and all
three real-weight test executables passed. PTXAS reported 18 registers for the
convolution and 40 for both recurrent variants, with zero spills.
The SM121a static audit covered 263 kernels across 11 translation units
in `cycle-20261202-200311.json`.

`scripts/capture_qwen38_layer0.py` reproduced the pinned vLLM fixtures from
the model. `scripts/bench_qwen38_gdn.py` reproduced the comparisons. Raw
measurements are in
`results/autoresearch-qwen38-layer0-20261202/qwen38-gdn-confirmed.json`
and `qwen38-gdn-integrated.json` in the same directory. The benchmark receipt
is `cycle-20261202-200131.json` and the Rust receipt is
`cycle-20261202-195809.json`. The measurements cover the stateful attention
operation. Complete native decoder and same-checkpoint serving results remain
open.

## 2026-12-02 NVIDIA NVFP4 feed-forward cycle

The native feed-forward block merges gate and up weights at upload. Decode
uses one input quantizer and one gate/up projection. The fused CUDA kernel
rounds SiLU and the product to BF16 as in the configured vLLM reference,
packs the result into E2M1 and UE4M3 scale bytes, and feeds the down projection.
The block reuses its activation scratch across both quantizers. The experimental
vLLM activation-quantization fusion changed 557,819 BF16 output words on the same
fixture matrix and was timed as a separate control.

Both implementations used snapshot `dbb8f445` on GB10 with CUDA 13.0.88 and
about 118 GiB available before the cycle. The configured reference used the
NVIDIA Sync image `0.30.1rc1.dev565+g8e58ac22a.d20261002`, BF16 SiLU and multiply,
and its FlashInfer CUTLASS FP4 projections. The table reports GPU-event medians
for the whole feed-forward block in µs. The samples interleaved six orderings
of warm 24-operation CUDA graphs. Input batches were 1, 4, 9, and 16 rows.

| Layer | Native µs at 1 / 4 / 9 / 16 rows | Configured vLLM µs | Fused vLLM control µs |
| --- | --- | --- | --- |
| 0 | 654.6 / 652.9 / 666.2 / 665.0 | 675.5 / 681.8 / 688.3 / 702.6 | 679.8 / 674.5 / 687.8 / 686.9 |
| 3 | 624.3 / 612.6 / 644.5 / 654.2 | 683.3 / 676.9 / 689.3 / 692.2 | 685.9 / 669.4 / 683.9 / 683.0 |

Latency was 3.1–9.5% lower than the configured reference. BF16 gate/up outputs,
down-projection E2M1 activation and scale bytes, and all 11,141,120 final BF16
values matched in 256 cases across every text layer. The stress cycle used
one- and sixteen-row inputs with both deterministic and wider-range fixtures.
The Rust real-weight tests matched reference digests in eager and graph execution.

The fused quantizer used 33 registers with zero spills. Strict Clippy and 21
library tests passed. The SM121a static audit covered 260 kernels across 10
translation units. Hardware counters were unavailable to the benchmark user.
Raw files are `nvfp4-mlp-integrated.json` and `nvfp4-mlp-stress.json` under
`results/autoresearch-nvfp4-20261202/`. The timing and stress receipts are
`cycle-20261202-193418.json` and `cycle-20261202-193436.json`. The Rust
real-weight receipt is `cycle-20261202-193753.json`.

## 2026-12-02 NVIDIA FP8 attention projection cycle

The Rust checkpoint loader validates the 208 FP8 weight tensors for the input
and output projections across all 64 text layers. For merged QKVZ and QKV,
the CUDA loader uses the same maximum scale and FP16 dequantization as the
pinned `ModelOpt` loader. The decode kernel multiplies native E4M3 fragments,
adds a partial sum in FP32 every 128 products, and rounds the output to BF16.
[NVIDIA CUDA 13.0 PTX ISA](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)

The fixed GB10 ran with CUDA 13.0.88 and about 118 GiB of available memory
before the cycle. Both sides used snapshot `dbb8f445`. The reference was the
pinned NVIDIA Sync vLLM image `0.30.1rc1.dev565+g8e58ac22a.d20261002`, using its
FlashInfer FP8 path. Times are GPU-event medians in µs for warm CUDA graphs
that include static input quantization and projection. Weight upload and packing
are excluded. Each graph replayed 24 operations. Six measurements alternated
the native and reference paths. Rows count tokens within one projection call.
[vLLM ModelOpt quantization](https://docs.vllm.ai/en/stable/features/quantization/modelopt/)

| Projection | Shape (N × K) | Native µs at 1 / 4 / 9 / 16 rows | Reference µs at 1 / 4 / 9 / 16 rows |
| --- | --- | --- | --- |
| Layer 0 Gated DeltaNet input | 16,384 × 5,120 | 369.0 / 362.7 / 375.6 / 368.0 | 386.4 / 385.0 / 396.2 / 382.1 |
| Layer 0 Gated DeltaNet output | 5,120 × 6,144 | 104.6 / 105.7 / 116.4 / 118.7 | 135.8 / 133.4 / 130.8 / 124.6 |
| Layer 3 full-attention input | 14,336 × 5,120 | 318.7 / 318.9 / 322.9 / 334.8 | 354.6 / 345.0 / 344.0 / 355.9 |
| Layer 3 full-attention output | 5,120 × 6,144 | 110.1 / 111.0 / 121.5 / 122.1 | 135.5 / 133.6 / 132.7 / 129.2 |

Measured latency was 3.7–10.1% lower for merged inputs and 4.7–23.0% lower
for outputs. All 220,200,960 packed FP8 weight bytes and all measured
activation bytes matched the reference. All 2,457,600 BF16 outputs across
32 deterministic and wider-range fixtures passed `rtol=0.0079, atol=0.0002`.
The 315 differing BF16 words had a maximum absolute difference of 0.125.
The Rust path passed real-weight comparison on every output value at 1 and
16 rows and ran bit-identical replays of its eager results. This verifies
projection arithmetic. Whole-model token and response quality checks remain open.

PTXAS reported 52 and 62 registers for the two decode variants and zero spills
across the five FP8 kernels. The SM121a static audit covered 259 kernels across
10 translation units. Strict Clippy, 21 library tests, and both real-weight
FP8 and NVFP4 integration tests passed. The driver restricts hardware stall,
memory-bandwidth, and active-warp counters for this benchmark user. Raw results are in
`results/autoresearch-fp8-20261202/fp8-integrated.json`. The measurement cycle
receipt is `cycle-20261202-192308.json` and the real-weight Rust test receipt is
`cycle-20261202-192819.json`. `scripts/bench_qwen_fp8.py`
emits the comparative timings and can write the reference fixtures for
the ignored Rust FP8 integration test.

## 2026-12-02 NVIDIA NVFP4 projection cycle

The native Rust/CUDA path opens `models/qwen38-nvfp4` and validates the 193
W4A4 projections in `nvidia/Qwen3.8-27B-NVFP4` at `dbb8f445`. SM121a packs
the stored E2M1 weights and UE4M3 scale bytes into tiles, quantizes BF16 inputs
using the checkpoint input scale, and accumulates in FP32 before rounding to
BF16. The final kernel uses one warp per block and accumulates the full K dimension
in order. [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)

The benchmark ran on the fixed GB10 with CUDA 13.0.88. It used the pinned
NVIDIA Sync image `0.30.1rc1.dev565+g8e58ac22a.d20261002` and its FlashInfer
CUTLASS W4A4 path. Both sides used the same checkpoint tensors, BF16 inputs,
and output precision. The table reports GPU event medians in µs per warm replay
of activation quantization plus projection, excluding weight load and packing.
Each graph replayed 24 operations. Six measurement orderings interleaved the
retained kernel, a four-warp control, and CUTLASS.
[vLLM ModelOpt quantization](https://docs.vllm.ai/en/stable/features/quantization/modelopt/)

| Projection | Shape (N × K) | Native µs at 1 / 4 / 9 / 16 rows | CUTLASS µs at 1 / 4 / 9 / 16 rows |
| --- | --- | --- | --- |
| Layer 0 down | 5,120 × 17,408 | 216.7 / 218.0 / 219.8 / 226.3 | 229.0 / 230.0 / 231.0 / 235.8 |
| Layer 0 gate | 17,408 × 5,120 | 233.8 / 225.9 / 229.8 / 225.6 | 231.0 / 227.5 / 231.6 / 227.6 |
| Output head | 248,320 × 5,120 | 3,050.6 / 3,082.0 / 3,083.7 / 3,118.2 | 3,125.9 / 3,150.9 / 3,176.1 / 3,211.0 |

Down projection latency was 4.0–5.4% lower than CUTLASS. The output head was
2.2–2.9% lower in the retained run. The gate was within 1.3% in that run.
Earlier repeats showed slower native gate cases at small row counts. The
one-warp layout improved the down projection in both allocation orders.
Prefetch and vectorized loads produced mixed results. Splitting K improved the
first down fixtures and was discarded after five BF16 words differed on a
wider activation-range test. Initial empty-graph timings were caught and excluded.

The retained path matched activation bytes, scales, and BF16 output bits in
all 12 timing cases. A wider activation fixture matched all 5,570,560 BF16
outputs across 64 down projections at 1 and 16 rows. Rust also verified
the reference digests for eager execution and CUDA graph replay. The compiler
reported 55 and 76 registers for the decode kernels and zero spills. Strict
Clippy and the release suites for `ds-config`, `ds-weights`, and `qwen35-spark`
passed. Real GGUF and DeepSeek checks exited through their checkpoint availability
guards. The SM121a static audit covered 254 kernels across nine translation
units, with zero spills in the four NVFP4 kernels. Hardware
stall, achieved bandwidth, and active-warp counters were unavailable to the
benchmark user because the driver restricts performance counters to administrators.

Raw timings and parity receipts are in `results/autoresearch-nvfp4-20261202/`.
`scripts/bench_qwen_nvfp4.py` records the shared libraries' SHA-256 digests and
compares them against the pinned vLLM kernel. The 12-case timing receipt is
`cycle-20261202-185613.json`. The 128-case parity receipt is
`cycle-20261202-185715.json`. Row counts describe one projection invocation.
Same-checkpoint serving and quality measurements require native FP8 attention,
prefill, and DFlash2 execution.

## 2026-12-02 autoresearch cycle

The NVIDIA Sync deployment is the retained Qwen provider on the GB10. Its pinned
vLLM image ran `nvidia/Qwen3.8-27B-NVFP4` at revision `dbb8f445`, with
`z-lab/Qwen3.8-27B-DFlash2` at `50307d4c` and up to eight draft tokens.
The JetBrains blend and its inactive Junie launcher were moved into a rollback
archive. The archived Q5_K_M file matched the SHA-256 recorded before testing.
The operator then authorized archive cleanup. A live check confirmed
`~/.local/share/retired-models` was absent and the NVIDIA checkpoint was present.
[NVIDIA Sync Model Launcher](https://docs.nvidia.com/sync/latest/models.html)

Every workload used the same three fixed-history coding turns, 9,122 input tokens
on turn one, greedy sampling with seed 42, and up to 96 output tokens per turn.
C=1 and C=4 used distinct prefixes. Both GGUF engines used the identical Q5_K_M
checkpoint with MTP, FP16 KV and four 262,144-token slots. The NVIDIA recipe
used its own NVFP4 checkpoint, FP8 KV and DFlash2, with eight admitted sequences,
a 262,144-token request limit and 1,348,169 tokens of reported shared KV capacity.
Its vLLM version was `0.30.1rc1.dev565+g8e58ac22a.d20261002`.

| Deployment | C=1 end-to-end tok/s | C=4 aggregate end-to-end tok/s | C=4 per-stream tok/s | C=1 first-turn TTFT | C=1 warm TTFT p50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVIDIA Sync vLLM, NVFP4 | **14.30** | **27.67** | **6.82–7.13** | **6.78 s** | 1.41 s |
| Native `ds serve` `ca954e9`, JetBrains Q5_K_M | 9.47 | 19.33 | 4.79–5.01 | 11.24 s | 0.61 s |
| llama.cpp `f3586e6`, JetBrains Q5_K_M | 10.62 | 12.81 | 3.21–3.47 | 10.80 s | **0.49 s** |

The NVIDIA deployment produced 51% more end-to-end tokens per second at C=1
and 43% more at C=4 than the native GGUF engine. The native engine was 51%
faster than llama.cpp on the matched four-stream GGUF workload. For C=4, the
median first-turn SSE chunk-gap p95 was 158 ms on NVIDIA, 381 ms on native, and
1,037 ms on llama.cpp. A chunk can contain multiple speculative tokens.

The NVIDIA recipe ran in an isolated loopback container. It reached health
385 seconds after launch, after a bounded readiness cycle expired during
first-use compilation and graph capture. Each workload ran in its own cycle.
`/v1/models` listed the expected model and context limit. Streaming
`/v1/responses` returned `391` with a completed event, and a Chat Completions tool
call returned the same value as an integer argument. The benchmark container
was removed afterward and the GPU reported zero compute processes. The saved
Sync deployment's status verification returned `cannot_verify`.

The native experiment restricted MTP prefill catch-up and accepted-draft cache
refresh to the K/V writes consumed by future drafts. All 15 response hashes
matched the baseline. End-to-end throughput changed from 9.47 to 9.50 tok/s
at C=1 and from 19.33 to 19.36 tok/s at C=4. The change was discarded because
the single-run deltas below 0.4% did not demonstrate a repeatable gain. The
Nsight trace contained no CUDA kernel timings. The native engine's NVIDIA NVFP4
execution and the 500,000-token generative qualification remain open.

The benchmark client accepts `--model` and records digests of the matched
request and streamed output. Local run receipts and metrics are in
`results/autoresearch-20261202/`. The previous milestone is retained below.

## Milestone 2E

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
