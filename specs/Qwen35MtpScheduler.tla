---- MODULE Qwen35MtpScheduler ----
\* Formal TLA+ safety model of the Qwen3.5 hybrid (GDN + FullAttn + blk.64 MTP)
\* multi-slot scheduler, B=1 speculative rollback sync, B>=2 batched decode
\* desynchronization invalidation, and prefix snapshot coherence (`engine.rs`).
\*
\* Verifies:
\*   1. `PosWithinContext`: no slot ever exceeds `MaxCtx`.
\*   2. `SyncedImpliesExactMtpPos`: whenever an active slot is marked `mtp_synced`,
\*      `mtp_pos` equals `pos` across clean admit, snapshot restore, MTP accept/rollback,
\*      single-step fallback, and batched B>=2 decode transitions.
\*   3. Broken-mutation configs catch missing `mtp_synced = FALSE` on `B>=2` batching
\*      and missing `mtp_pos` update after MTP rollback.

EXTENDS Naturals

CONSTANTS
  MaxCtx,
  AllowStaleSyncBug,
  AllowRollbackDesyncBug

ASSUME MaxCtx >= 6

VARIABLES
  s1Active,
  s1Pos,
  s1MtpPos,
  s1Synced,
  s2Active,
  s2Pos,
  s2MtpPos,
  s2Synced,
  snapValid,
  snapPos,
  snapSynced

vars == <<
  s1Active, s1Pos, s1MtpPos, s1Synced,
  s2Active, s2Pos, s2MtpPos, s2Synced,
  snapValid, snapPos, snapSynced
>>

TypeOK ==
  /\ s1Active \in BOOLEAN
  /\ s1Pos \in 0..MaxCtx
  /\ s1MtpPos \in 0..MaxCtx
  /\ s1Synced \in BOOLEAN
  /\ s2Active \in BOOLEAN
  /\ s2Pos \in 0..MaxCtx
  /\ s2MtpPos \in 0..MaxCtx
  /\ s2Synced \in BOOLEAN
  /\ snapValid \in BOOLEAN
  /\ snapPos \in 0..MaxCtx
  /\ snapSynced \in BOOLEAN

PosWithinContext ==
  /\ s1Pos <= MaxCtx
  /\ s2Pos <= MaxCtx
  /\ snapPos <= MaxCtx

SyncedImpliesExactMtpPos ==
  /\ (s1Active /\ s1Synced) => s1MtpPos = s1Pos
  /\ (s2Active /\ s2Synced) => s2MtpPos = s2Pos

Init ==
  /\ s1Active = FALSE
  /\ s1Pos = 0
  /\ s1MtpPos = 0
  /\ s1Synced = FALSE
  /\ s2Active = FALSE
  /\ s2Pos = 0
  /\ s2MtpPos = 0
  /\ s2Synced = FALSE
  /\ snapValid = FALSE
  /\ snapPos = 0
  /\ snapSynced = FALSE

AdmitClean1 ==
  /\ ~s1Active
  /\ s1Active' = TRUE
  /\ s1Pos' = 1
  /\ s1MtpPos' = 1
  /\ s1Synced' = TRUE
  /\ UNCHANGED <<s2Active, s2Pos, s2MtpPos, s2Synced, snapValid, snapPos, snapSynced>>

AdmitClean2 ==
  /\ ~s2Active
  /\ s2Active' = TRUE
  /\ s2Pos' = 1
  /\ s2MtpPos' = 1
  /\ s2Synced' = TRUE
  /\ UNCHANGED <<s1Active, s1Pos, s1MtpPos, s1Synced, snapValid, snapPos, snapSynced>>

AdmitSnap1 ==
  /\ ~s1Active
  /\ snapValid
  /\ snapPos + 1 < MaxCtx
  /\ s1Active' = TRUE
  /\ s1Pos' = snapPos + 1
  /\ s1MtpPos' = IF snapSynced THEN snapPos + 1 ELSE 0
  /\ s1Synced' = snapSynced
  /\ UNCHANGED <<s2Active, s2Pos, s2MtpPos, s2Synced, snapValid, snapPos, snapSynced>>

AdmitSnap2 ==
  /\ ~s2Active
  /\ snapValid
  /\ snapPos + 1 < MaxCtx
  /\ s2Active' = TRUE
  /\ s2Pos' = snapPos + 1
  /\ s2MtpPos' = IF snapSynced THEN snapPos + 1 ELSE 0
  /\ s2Synced' = snapSynced
  /\ UNCHANGED <<s1Active, s1Pos, s1MtpPos, s1Synced, snapValid, snapPos, snapSynced>>

MtpSpecStep1(k, acc) ==
  /\ s1Active /\ ~s2Active
  /\ s1Synced
  /\ s1MtpPos = s1Pos
  /\ acc <= k
  /\ s1Pos + 1 + k < MaxCtx
  /\ s1Pos' = s1Pos + 1 + acc
  /\ s1MtpPos' = IF AllowRollbackDesyncBug THEN s1MtpPos ELSE s1Pos + 1 + acc
  /\ s1Synced' = TRUE
  /\ UNCHANGED <<s1Active, s2Active, s2Pos, s2MtpPos, s2Synced, snapValid, snapPos, snapSynced>>

MtpSpecStep2(k, acc) ==
  /\ s2Active /\ ~s1Active
  /\ s2Synced
  /\ s2MtpPos = s2Pos
  /\ acc <= k
  /\ s2Pos + 1 + k < MaxCtx
  /\ s2Pos' = s2Pos + 1 + acc
  /\ s2MtpPos' = IF AllowRollbackDesyncBug THEN s2MtpPos ELSE s2Pos + 1 + acc
  /\ s2Synced' = TRUE
  /\ UNCHANGED <<s2Active, s1Active, s1Pos, s1MtpPos, s1Synced, snapValid, snapPos, snapSynced>>

FallbackSingleStep1 ==
  /\ s1Active /\ ~s2Active
  /\ s1Pos < MaxCtx
  /\ s1Pos' = s1Pos + 1
  /\ s1Synced' = FALSE
  /\ UNCHANGED <<s1Active, s1MtpPos, s2Active, s2Pos, s2MtpPos, s2Synced, snapValid, snapPos, snapSynced>>

FallbackSingleStep2 ==
  /\ s2Active /\ ~s1Active
  /\ s2Pos < MaxCtx
  /\ s2Pos' = s2Pos + 1
  /\ s2Synced' = FALSE
  /\ UNCHANGED <<s2Active, s2MtpPos, s1Active, s1Pos, s1MtpPos, s1Synced, snapValid, snapPos, snapSynced>>

BatchedMtpSpecStep(k1, acc1, k2, acc2) ==
  /\ s1Active /\ s2Active
  /\ s1Synced /\ s2Synced
  /\ s1MtpPos = s1Pos
  /\ s2MtpPos = s2Pos
  /\ acc1 <= k1
  /\ acc2 <= k2
  /\ s1Pos + 1 + k1 < MaxCtx
  /\ s2Pos + 1 + k2 < MaxCtx
  /\ s1Pos' = s1Pos + 1 + acc1
  /\ s2Pos' = s2Pos + 1 + acc2
  /\ s1MtpPos' = IF AllowRollbackDesyncBug THEN s1MtpPos ELSE s1Pos + 1 + acc1
  /\ s2MtpPos' = IF AllowRollbackDesyncBug THEN s2MtpPos ELSE s2Pos + 1 + acc2
  /\ s1Synced' = TRUE
  /\ s2Synced' = TRUE
  /\ UNCHANGED <<s1Active, s2Active, snapValid, snapPos, snapSynced>>

BatchedDecodeStep ==
  /\ s1Active /\ s2Active
  /\ s1Pos < MaxCtx
  /\ s2Pos < MaxCtx
  /\ s1Pos' = s1Pos + 1
  /\ s2Pos' = s2Pos + 1
  /\ s1Synced' = IF AllowStaleSyncBug THEN s1Synced ELSE FALSE
  /\ s2Synced' = IF AllowStaleSyncBug THEN s2Synced ELSE FALSE
  /\ UNCHANGED <<s1Active, s1MtpPos, s2Active, s2MtpPos, snapValid, snapPos, snapSynced>>

SaveSnap1 ==
  /\ s1Active
  /\ s1Pos >= 1
  /\ snapValid' = TRUE
  /\ snapPos' = s1Pos
  /\ snapSynced' = s1Synced
  /\ UNCHANGED <<s1Active, s1Pos, s1MtpPos, s1Synced, s2Active, s2Pos, s2MtpPos, s2Synced>>

SaveSnap2 ==
  /\ s2Active
  /\ s2Pos >= 1
  /\ snapValid' = TRUE
  /\ snapPos' = s2Pos
  /\ snapSynced' = s2Synced
  /\ UNCHANGED <<s1Active, s1Pos, s1MtpPos, s1Synced, s2Active, s2Pos, s2MtpPos, s2Synced>>

Finish1 ==
  /\ s1Active
  /\ s1Active' = FALSE
  /\ s1Pos' = 0
  /\ s1MtpPos' = 0
  /\ s1Synced' = FALSE
  /\ UNCHANGED <<s2Active, s2Pos, s2MtpPos, s2Synced, snapValid, snapPos, snapSynced>>

Finish2 ==
  /\ s2Active
  /\ s2Active' = FALSE
  /\ s2Pos' = 0
  /\ s2MtpPos' = 0
  /\ s2Synced' = FALSE
  /\ UNCHANGED <<s1Active, s1Pos, s1MtpPos, s1Synced, snapValid, snapPos, snapSynced>>

Next ==
  \/ AdmitClean1
  \/ AdmitClean2
  \/ AdmitSnap1
  \/ AdmitSnap2
  \/ \E k \in {1, 2}, acc \in {0, 1, 2} : MtpSpecStep1(k, acc)
  \/ \E k \in {1, 2}, acc \in {0, 1, 2} : MtpSpecStep2(k, acc)
  \/ FallbackSingleStep1
  \/ FallbackSingleStep2
  \/ \E k1, k2 \in {1, 2}, acc1, acc2 \in {0, 1, 2} : BatchedMtpSpecStep(k1, acc1, k2, acc2)
  \/ BatchedDecodeStep
  \/ SaveSnap1
  \/ SaveSnap2
  \/ Finish1
  \/ Finish2

Spec == Init /\ [][Next]_vars

====
