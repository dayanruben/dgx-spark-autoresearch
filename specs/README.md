# Formal State-Machine Specs (`everystate` / TLA+)

This directory holds executable TLA+ specifications verified with
[`everystate`](https://github.com/mattzcarey/everystate) (`cargo install everystate`),
covering GPU scheduling, Qwen prefix reuse, streaming APIs, structured output,
and CLI state machines. The verifier checks 26 safety and liveness configurations
across 19 modules and 33 expected mutations. The shared-KV conformance test
additionally checks real CUDA page tables on the fixed GB10.

## Quick Run

```bash
# Exhaustively verify the specs and broken mutations:
./scripts/verify_specs.sh
# or via Just:
just verify-specs

# Run the Rust trace-conformance tests (`everystate conform` inside `cargo test`):
just test-conform
```

## Specs & Code Mapping

| Spec | Rust implementation | Promises verified | Broken-mutation check |
| --- | --- | --- | --- |
| `Qwen35MtpScheduler.tla` | `crates/qwen35-spark/src/engine.rs` (`run_scheduler_loop`, `decode_step_mtp_single`, `decode_step_mtp_batch`, `save_snapshot_from_slot`) | `PosWithinContext`, `SyncedImpliesExactMtpPos`, clean admit, snapshot restore, `B=1` MTP accept/rollback, `B>=2` batched desync invalidation (13,311 states, depth 17) | `Qwen35MtpSchedulerBrokenStaleSync.cfg` (exit 12: stale `mtp_synced=TRUE` after `B>=2` step), `Qwen35MtpSchedulerBrokenRollback.cfg` (exit 12: stale `mtp_pos` after rollback) |
| `Qwen38Scheduler.tla` | `crates/qwen35-spark/src/nvfp4_server.rs` | Bounded speculative commits, exact prefix identity, and compatible prompt-checkpoint restoration | `Qwen38SchedulerBrokenPrefix.cfg`, `Qwen38SchedulerBrokenDraft.cfg`, `Qwen38SchedulerBrokenCheckpoint.cfg` |
| `Qwen38SharedKv.tla` | `crates/qwen35-spark/src/nvfp4_server.rs` | Shared verifier reads match the private prefix across imports and slot reuse | `Qwen38SharedKvBroken.cfg` |
| `Gb300Engine.tla` | `crates/ds-cuda/src/lib.rs` (`UvaAtsBuf::bind_range_node0`), `crates/ds-engine/src/model/` (`forward_real_prefill_large`, `flush_async_prefill`) | `NoHbmExhaustion`, `NoColdStageOverwrite`, `NoAsyncPrefillDecodeRace`, `NoEngramSpinDeadlock`, deadlock-freedom (29,120 states at 3 slots × 3 layers), plus liveness | `Gb300EngineDeadlock.cfg` (exit 11 deadlock: ATS overflow draining Node 1 HBM3e), `Gb300EngineCurrent.cfg` (exit 12: cross-layer `bi=0` cold-stage bank clobber) |
| `SchedulerLane.tla` | `crates/ds-engine/src/lane.rs`, `crates/ds-engine/src/scheduler.rs`, `crates/ds-engine/src/kv_block.rs` | `KvAccountingExact`, `NoDecodeStarvation`, `DsparkSyncSoundness`, `CleanIdleSlots`, deadlock-freedom | `SchedulerLaneBroken.cfg` (exit 12: KV reservation leak on abort) |
| `ResponsesSse.tla` | `crates/ds-server/src/sse_fsm.rs`, `crates/ds-server/src/lib.rs` (`stream_responses_sse`) | `SingleOpenItem`, `NoEmitAfterTerminal`, `AllItemsClosedOnTerminal`, `IndexAccounting`, exact wire `seqNum`, deadlock-freedom | `ResponsesSseBroken.cfg` (exit 12: legacy dual-open reasoning + message item bug) |
| `StreamPrinter.tla` | `crates/ds-cli/src/ui.rs` (`printer_fsm`, `StreamPrinter`) | `NoFormatViolation`, `NoRailOpenDuringAnswerOrFinish`, `HiddenThinkingNeverOpensRail`, deadlock-freedom | `StreamPrinterBroken.cfg` (exit 12: legacy `think_started` blocking second thinking rail) |
| `PrefixCacheThinking.tla` | `crates/ds-frontend/src/template.rs`, `crates/ds-engine/src/scheduler.rs` | `CachedPrefixExactMatch`, `EvenAlignedPartialRestore`, `NeverMissPriorPromptOnNextTurn`, `ToolContinuationHitsPostDecode`, `PreThinkSnapStopsBeforeThink`, deadlock-freedom | `PrefixCacheThinkingBrokenSnap.cfg` (exit 12: caching `<think>` at `plen` instead of `plen - 1`), `PrefixCacheThinkingBrokenEvict.cfg` (exit 12: losing odd-boundary hit on Turn 3) |
| `ChatCompletionsSse.tla` | `crates/ds-server/src/chat.rs` (`stream_chat_completion_sse`, `StopSequenceMatcher`) | `RoleChunkFirst`, `FinishReasonSound`, `UsageChunkContract`, `DoneOnlyAfterTerminalFinish`, `EngineRxClosedAtTerminal`, deadlock-freedom | `ChatCompletionsSseBroken.cfg` (exit 12: emitting usage chunk when `include_usage = FALSE`) |
| `HttpApiSurface.tla` | `crates/ds-server/src/{lib,chat,bootstrap}.rs` (routes, admission validation, metrics middleware, `SIGHUP` graceful drain) | `HttpMetricsExactAccounting`, `InFlightBoundedAndClean`, `InvalidRequestNeverEntersEngine`, `UsageBoundsExact`, `GracefulReloadNeverDropsActiveStream`, plus `DrainingAlwaysCompletesReload` liveness | `HttpApiSurfaceBrokenReload.cfg` (exit 12: forced `SIGHUP` exec while `inFlight > 0`), `HttpApiSurfaceBrokenValidation.cfg` (exit 12: admitting invalid request to engine) |
| `KvCachePool.tla` | `crates/ds-engine/src/{kv_block,kv_cache}.rs` (`PagedKvAllocator`, `IntrusiveFreeList`) | `NeverEvictPinned`, `FreeListUnique`, `FreeListMatchesZeroRef`, `BlockConservation`, `SeqRefCountsExact`, `HashIndexExact`, deadlock-freedom | `KvCachePoolBrokenEvictPinned.cfg` (exit 12: evicting a `refCount > 0` pinned block), `KvCachePoolBrokenStaleHash.cfg` (exit 12: leaving stale prefix hash in `hashIndex`) |
| `ExpertHotSwap.tla` | `crates/ds-engine/src/scheduler.rs`, `crates/ds-engine/src/model/` | `EveryExpertAlwaysValidPtr`, `EvictedExpertAlwaysBackedInUva`, `SpareUvaSlotsNeverOverflow`, `HbmMaskMatchesTable`, `WarmupNeverSwaps`, plus liveness | `ExpertHotSwapBrokenPatchOrder.cfg` (exit 12: starting H2D DMA before patching evicted expert to UVA), `ExpertHotSwapBrokenNoLazyBack.cfg` (exit 12: evicting unbacked hot expert) |
| `DsmlParser.tla` | `crates/ds-frontend/src/parser.rs` (`DeepSeekV41OutputParser`) | `ReasoningClosedBeforeTextOrTool`, `ChatModeNeverEmitsReasoning`, `NoDroppedInvokeAtEof`, `CleanTerminalBuffer`, deadlock-freedom | `DsmlParserBrokenEof.cfg` (exit 12: dropping final `<｜DSML｜ invoke>` at EOF without closing tag) |
| `IdleWarmup.tla` | `crates/ds-engine/src/{scheduler,model}.rs` (`idle_warmup_queue`, `in_warmup`) | `RequestPreemptsWarmup`, `Slot0CleanBeforeServe`, `WarmupQueueBounded`, plus `AllRequestsAlwaysComplete` & `WarmupDrainsWhenIdle` liveness | `IdleWarmupBrokenNoPreempt.cfg` (exit 12: running warmup ahead of waiting requests), `IdleWarmupBrokenDirtySlot0.cfg` (exit 12: serving request with dirty slot 0) |
| `StructuredOutput.tla` | `crates/ds-engine/src/structured.rs` (`StructuredConstraint`, `ConstraintPhase`) | `MaskOnlyWhenActive`, `ThinkNeverMasked`, `TerminalAbsorbing` | `StructuredOutputBroken.cfg` (exit 12: applying JSON grammar logit mask inside `<think>`) |
| `VisionCache.tla` | `crates/ds-engine/src/vision.rs` (`VisionScratchArena`, LRU image cache) | `CacheBounded`, `NoDuplicateKeys`, `ArenaExclusive`, `PinnedAlwaysValid` | `VisionCacheBrokenCap.cfg` (exit 12: missing LRU `pop_front` when full), `VisionCacheBrokenArena.cfg` (exit 12: forgetting arena reset/release) |
| `DecisionEndpoint.tla` | `crates/d1-decision/src/server.rs` (`ds-d1` `/v1/decisions` admission & bounded concurrency) | `InvalidNeverAdmitted`, `InFlightBounded`, plus liveness | `DecisionEndpointBrokenValidation.cfg`, `DecisionEndpointBrokenCapacity.cfg` |
| `D1Sidecar.tla` | `crates/ds-server/src/d1_proxy.rs` + `crates/d1-decision/src/server.rs` (lazy sidecar spawn, GPU isolation, 15m idle unload) | `ZeroVramUntilDemand`, `StrictGpuIsolation`, `IdleUnloadOnlyWhenQuiescent`, `VramMatchesSidecarState`, plus liveness | `D1SidecarBrokenGpuMix.cfg` (exit 12: inheriting ATS modality), `D1SidecarBrokenUnloadBusy.cfg` (exit 12: idle-exiting while `inFlight > 0`) |
| `RtxSidecarMux.tla` | `crates/ds-server/src/d1_proxy.rs` (`RtxSidecarMux` mutually-exclusive `ds-d1` ↔ `ds-embed` sidecar swap) | `MutualExclusionNoOom`, `SwapDrainsBeforeUnload`, `ZeroVramUntilDemand`, `StrictGpuIsolation`, plus liveness | `RtxSidecarMuxBrokenOom.cfg`, `RtxSidecarMuxBrokenKillBusy.cfg`, `RtxSidecarMuxBrokenGpuMix.cfg` |

## Trace Conformance (`everystate conform`)

The Rust trace-conformance tests in `just test-conform` check emitted JSONL traces
directly against the corresponding spec using `everystate conform`.

- `qwen35-spark`: `engine::tests::everystate_conform_qwen35_mtp_scheduler_trace` → `specs/Qwen35MtpScheduler.tla`
- `qwen35-spark`: `nvfp4_server::tests` exercises coarse sharing, same-shape checkpoint import, compatible local restore, and coarse fallback against `specs/Qwen38Scheduler.tla`. The fixed-GB10 test `everystate_conform_shared_kv_reuse` checks real CUDA page tables and the shared-KV trace.
- `ds-frontend`: `template::tests::everystate_conform_prefix_cache_thinking_trace` → `specs/PrefixCacheThinking.tla`
- `ds-frontend`: `parser::tests::everystate_conform_dsml_parser_trace` → `specs/DsmlParser.tla`
- `ds-engine`: `model::tests::everystate_conform_engine_protocol_trace` → `specs/Gb300Engine.tla`
- `ds-engine`: `lane::tests::everystate_conform_scheduler_lane_trace` → `specs/SchedulerLane.tla`
- `ds-engine`: `kv_cache::tests::everystate_conform_kv_cache_pool_trace` → `specs/KvCachePool.tla`
- `ds-engine`: `scheduler::tests::everystate_conform_expert_hot_swap_trace` → `specs/ExpertHotSwap.tla`
- `ds-engine`: `scheduler::tests::everystate_conform_idle_warmup_trace` → `specs/IdleWarmup.tla`
- `ds-engine`: `vision::tests::everystate_conform_vision_cache_trace` → `specs/VisionCache.tla`
- `ds-engine`: `structured::tests::everystate_conform_structured_output_trace` → `specs/StructuredOutput.tla`
- `ds-server`: `sse_fsm::tests::everystate_conform_responses_sse_trace` → `specs/ResponsesSse.tla`
- `ds-server`: `tests::everystate_conform_chat_completions_sse_trace` → `specs/ChatCompletionsSse.tla`
- `ds-server`: `tests::everystate_conform_http_api_surface_trace` → `specs/HttpApiSurface.tla`
- `ds-server`: `d1_proxy::tests::everystate_conform_d1_sidecar_trace` → `specs/D1Sidecar.tla`
- `ds-server`: `d1_proxy::tests::everystate_conform_rtx_sidecar_mux_trace` → `specs/RtxSidecarMux.tla`
- `d1-decision`: `everystate_conform_decision_endpoint_trace` → `specs/DecisionEndpoint.tla`
- `ds-cli`: `ui::printer_fsm_tests::everystate_conform_stream_printer_trace` → `specs/StreamPrinter.tla`

## Bounds & Scope

Exhaustive verification covers finite small-model bounds (2–3 slots, 2–3 layers, 2 staging
banks, 4–6 KV blocks, up to 4 SSE output items per stream). Model checking proves design-level
interleaving safety and liveness within those bounds; numerical kernel parity and full-scale
GPU behavior are still gated separately by `./scripts/run_test_cycle.sh` and `evals/`.
