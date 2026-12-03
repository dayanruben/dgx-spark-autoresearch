---- MODULE Qwen38Scheduler ----
\* A prompt key abstracts equality of the tokens in a complete prefix.
\* Each slot owns its KV pages and recurrent snapshots. Packed decode advances
\* all ready slots. Speculative decode commits one prefix per ready slot.
\* A slot still prefilling receives no speculative commit.
\* Cancellation and completion both release the slot.
EXTENDS Naturals, Sequences

CONSTANTS Slots, Chunk, Context, PromptLengths, AllowForeignPrefix, DraftWidth, AllowDraftOverflow,
          CheckpointAlign, MinSuffix, CompatibleFrom, CompatibleTo, AllowIncompatibleCheckpoint
VARIABLE arena

EmptyCheckpoint == [pos |-> 0, key |-> 0, shape |-> 0]
Idle == [stage |-> "idle", key |-> 0, pos |-> 0, len |-> 0,
         saved |-> 0, savedKey |-> 0, restoredKey |-> 0,
         checkpoint |-> EmptyCheckpoint, resumed |-> EmptyCheckpoint]
Keys == 1..2
ChunkStart(e) == IF e = 0 THEN 0 ELSE ((e - 1) \div Chunk) * Chunk
NextBoundary(pos) == (pos \div Chunk + 1) * Chunk
CapturePositions == {0} \cup {p \in Chunk..Context : p % CheckpointAlign = 0 /\ p % Chunk # 0}

CheckpointCompatible(cp, len) ==
    LET boundary == NextBoundary(ChunkStart(cp.shape))
        finish == IF len < boundary THEN len ELSE boundary
    IN  /\ cp.pos > ChunkStart(cp.shape)
        /\ cp.pos + MinSuffix <= finish
        /\ (cp.shape = finish \/ (cp.shape = CompatibleFrom /\ finish = CompatibleTo))

Init == arena = [i \in 1..Slots |-> Idle]

Bounded ==
    \A i \in 1..Slots :
        /\ arena[i].pos \in 0..Context
        /\ arena[i].saved \in 0..Context
        /\ (arena[i].stage = "prefill" => arena[i].pos < arena[i].len)
        /\ (arena[i].stage = "decode" => arena[i].pos >= arena[i].len)

RestoreOwnPrefix ==
    \A i \in 1..Slots :
        /\ (arena[i].restoredKey = 0 \/ arena[i].restoredKey = arena[i].key)
        /\ (arena[i].saved = 0 \/ arena[i].savedKey \in Keys)

CheckpointMatches ==
    \A i \in 1..Slots :
        LET slot == arena[i]
        IN /\ (slot.checkpoint.pos = 0 \/
                /\ slot.checkpoint.pos % CheckpointAlign = 0
                /\ slot.checkpoint.pos <= slot.checkpoint.shape
                /\ slot.checkpoint.key \in Keys)
           /\ (slot.resumed.pos > 0 =>
                /\ slot.resumed.key = slot.key
                /\ CheckpointCompatible(slot.resumed, slot.len))

Admit(i, key, len) ==
    LET previous == arena[i]
        cp == previous.checkpoint
        resume == /\ cp.pos > previous.saved
                  /\ cp.pos < len
                  /\ cp.key = key
                  /\ (CheckpointCompatible(cp, len) \/ AllowIncompatibleCheckpoint)
        reuse == /\ previous.saved > 0
                 /\ previous.saved < len
                 /\ (previous.savedKey = key \/ AllowForeignPrefix)
    IN
        /\ previous.stage = "idle"
        /\ len < Context
        /\ arena' = [arena EXCEPT ![i] =
            [stage |-> "prefill", key |-> key, len |-> len,
             pos |-> IF resume THEN cp.pos ELSE IF reuse THEN previous.saved ELSE 0,
             saved |-> IF reuse \/ resume THEN previous.saved ELSE 0,
             savedKey |-> IF reuse \/ resume THEN previous.savedKey ELSE 0,
             restoredKey |-> IF resume THEN cp.key ELSE IF reuse THEN previous.savedKey ELSE 0,
             checkpoint |-> IF resume THEN cp ELSE EmptyCheckpoint,
             resumed |-> IF resume THEN cp ELSE EmptyCheckpoint]]

Prefill(i, checkpointPos) ==
    LET current == arena[i]
        boundary == NextBoundary(current.pos)
        end == IF boundary < current.len THEN boundary ELSE current.len
        save == /\ end < current.len
                /\ current.len - end <= Chunk
    IN
        /\ current.stage = "prefill"
        /\ (checkpointPos = 0 \/
             (end = current.len /\ current.pos < checkpointPos /\ checkpointPos <= end))
        /\ arena' = [arena EXCEPT ![i] =
            [current EXCEPT !.pos = end,
                !.stage = IF end = current.len THEN "decode" ELSE "prefill",
                !.saved = IF save THEN end ELSE current.saved,
                !.savedKey = IF save THEN current.key ELSE current.savedKey,
                !.checkpoint = IF checkpointPos = 0 THEN current.checkpoint ELSE
                    [pos |-> checkpointPos, key |-> current.key, shape |-> end]]]

Import(i, j, saved) ==
    LET dst == arena[i]
        src == arena[j]
        end == IF saved THEN src.saved ELSE src.pos
        key == IF saved THEN src.savedKey ELSE src.key
        save == dst.len - end <= Chunk
    IN
        /\ i # j
        /\ dst.stage = "prefill"
        /\ (saved \/ src.stage = "prefill")
        /\ dst.pos < end /\ end < dst.len
        /\ (dst.key = key \/ AllowForeignPrefix)
        /\ arena' = [arena EXCEPT ![i] =
            [dst EXCEPT !.pos = end, !.restoredKey = key,
                !.saved = IF save THEN end ELSE dst.saved,
                !.savedKey = IF save THEN key ELSE dst.savedKey]]

ImportCheckpoint(i, j) ==
    LET dst == arena[i]
        cp == arena[j].checkpoint
    IN  /\ i # j
        /\ dst.stage = "prefill"
        /\ cp.pos > dst.pos
        /\ dst.pos = ChunkStart(cp.shape)
        /\ cp.key = dst.key
        /\ (CheckpointCompatible(cp, dst.len) \/ AllowIncompatibleCheckpoint)
        /\ arena' = [arena EXCEPT ![i] =
            [dst EXCEPT !.pos = cp.pos, !.restoredKey = cp.key,
                !.checkpoint = cp, !.resumed = cp]]

PackedDecode ==
    /\ \E i \in 1..Slots : arena[i].stage = "decode"
    /\ \A i \in 1..Slots : arena[i].stage = "decode" => arena[i].pos < Context
    /\ arena' = [i \in 1..Slots |->
        IF arena[i].stage = "decode" THEN [arena[i] EXCEPT !.pos = @ + 1]
        ELSE arena[i]]

Speculate(committed) ==
    /\ \E i \in 1..Slots : arena[i].stage = "decode"
    /\ \A i \in 1..Slots :
        IF arena[i].stage = "decode"
        THEN /\ committed[i] > 0
             /\ arena[i].pos + DraftWidth <= Context \/ AllowDraftOverflow
        ELSE committed[i] = 0
    /\ arena' = [i \in 1..Slots |-> [arena[i] EXCEPT !.pos = @ + committed[i]]]

Release(i) ==
    /\ arena[i].stage # "idle"
    /\ arena' = [arena EXCEPT ![i] =
        [Idle EXCEPT !.saved = arena[i].saved, !.savedKey = arena[i].savedKey,
            !.checkpoint = arena[i].checkpoint]]

Next ==
    \/ \E i \in 1..Slots, key \in Keys, len \in PromptLengths : Admit(i, key, len)
    \/ \E i \in 1..Slots, p \in CapturePositions : Prefill(i, p)
    \/ \E i \in 1..Slots : Release(i)
    \/ \E i \in 1..Slots, j \in 1..Slots :
           (\E saved \in BOOLEAN : Import(i, j, saved)) \/ ImportCheckpoint(i, j)
    \/ PackedDecode
    \/ \E committed \in [1..Slots -> 0..DraftWidth] : Speculate(committed)

Spec == Init /\ [][Next]_<<arena>>
====
