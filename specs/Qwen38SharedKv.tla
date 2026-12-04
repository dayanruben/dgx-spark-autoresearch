---- MODULE Qwen38SharedKv ----
EXTENDS Naturals, Sequences

CONSTANTS Slots, Pages, KeepStaleAlias
VARIABLE cache

SlotIds == 1..Slots
PageIds == 1..Pages
Keys == 1..2
NoAlias == [source |-> 0, end |-> 0]

Init == cache = [position |-> [i \in SlotIds |-> 0],
                 words |-> [i \in SlotIds |-> [p \in PageIds |-> 0]],
                 aliases |-> [i \in SlotIds |-> NoAlias]]

\* A source reset invalidates remote readers before its slot can overwrite
\* pages. A destination reset invalidates its own shared read mapping.
Reuse(i, start) ==
    /\ start \in 0..cache.position[i]
    /\ cache' = [cache EXCEPT !.position[i] = start,
        !.aliases = [slot \in SlotIds |->
            LET alias == cache.aliases[slot]
            IN IF ~KeepStaleAlias /\ (slot = i \/ alias.source = i) /\ start < alias.end
               THEN NoAlias ELSE alias]]

Append(i, key) ==
    LET next == cache.position[i] + 1
    IN /\ next <= Pages
       /\ cache' = [cache EXCEPT !.position[i] = next, !.words[i][next] = key]

Import(dst, src, end) ==
    LET start == cache.position[dst]
        alias == cache.aliases[dst]
        continues == IF alias = NoAlias THEN start = 0
                     ELSE alias.source = src /\ alias.end = start
    IN /\ dst # src
       /\ start < end /\ end <= cache.position[src]
       /\ cache' = [cache EXCEPT !.position[dst] = end,
            !.words[dst] = [p \in PageIds |->
                IF start < p /\ p <= end THEN cache.words[src][p] ELSE cache.words[dst][p]],
            !.aliases[dst] = IF continues THEN [source |-> src, end |-> end] ELSE alias]

\* Private copies are kept on import. Verifying the aliased prefix must
\* read exactly the words it would read through the destination's own pages.
AliasMatches ==
    \A dst \in SlotIds :
        LET alias == cache.aliases[dst]
        IN alias # NoAlias =>
            \A p \in 1..alias.end : cache.words[dst][p] = cache.words[alias.source][p]

Next ==
    \/ \E i \in SlotIds, start \in 0..Pages : Reuse(i, start)
    \/ \E i \in SlotIds, key \in Keys : Append(i, key)
    \/ \E dst \in SlotIds, src \in SlotIds, end \in PageIds : Import(dst, src, end)

Spec == Init /\ [][Next]_<<cache>>
====
