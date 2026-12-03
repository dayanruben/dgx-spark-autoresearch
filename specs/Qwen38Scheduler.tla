---- MODULE Qwen38Scheduler ----
\* A prompt key abstracts equality of the tokens in a complete prefix.
\* Each slot owns its KV pages and recurrent snapshot. Packed decode advances
\* all ready slots. Speculative decode commits one prefix per ready slot.
\* A slot still prefilling receives no speculative commit.
\* Cancellation and completion both release the slot.
EXTENDS Naturals, Sequences

CONSTANTS Slots, Chunk, Context, PromptLengths, AllowForeignPrefix, DraftWidth, AllowDraftOverflow
VARIABLE arena

Idle == [stage |-> "idle", key |-> 0, pos |-> 0, len |-> 0,
         saved |-> 0, savedKey |-> 0, restoredKey |-> 0]
Keys == 1..2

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

Admit(i, key, len) ==
    LET previous == arena[i]
        reuse == /\ previous.saved > 0
                 /\ previous.saved < len
                 /\ (previous.savedKey = key \/ AllowForeignPrefix)
    IN
        /\ previous.stage = "idle"
        /\ len < Context
        /\ arena' = [arena EXCEPT ![i] =
            [stage |-> "prefill", key |-> key, len |-> len,
             pos |-> IF reuse THEN previous.saved ELSE 0,
             saved |-> IF reuse THEN previous.saved ELSE 0,
             savedKey |-> IF reuse THEN previous.savedKey ELSE 0,
             restoredKey |-> IF reuse THEN previous.savedKey ELSE 0]]

Prefill(i) ==
    LET current == arena[i]
        end == IF current.pos + Chunk < current.len THEN current.pos + Chunk ELSE current.len
        save == /\ end < current.len
                /\ current.len - end <= Chunk
    IN
        /\ current.stage = "prefill"
        /\ arena' = [arena EXCEPT ![i] =
            [current EXCEPT !.pos = end,
                !.stage = IF end = current.len THEN "decode" ELSE "prefill",
                !.saved = IF save THEN end ELSE current.saved,
                !.savedKey = IF save THEN current.key ELSE current.savedKey]]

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
        [Idle EXCEPT !.saved = arena[i].saved, !.savedKey = arena[i].savedKey]]

Next ==
    \/ \E i \in 1..Slots, key \in Keys, len \in PromptLengths : Admit(i, key, len)
    \/ \E i \in 1..Slots : Prefill(i) \/ Release(i)
    \/ \E i \in 1..Slots, j \in 1..Slots, saved \in BOOLEAN : Import(i, j, saved)
    \/ PackedDecode
    \/ \E committed \in [1..Slots -> 0..DraftWidth] : Speculate(committed)

Spec == Init /\ [][Next]_<<arena>>
====
