# First-pick forecast weight: pre-registration (2026-12-21)

Frozen before any holdout board is scored. Nothing below was chosen after seeing a holdout outcome.

## Why

A Legendary player was offered Doug as the first pick on Flaring Phoenix (Knockout). On the live site
the opener score is `FIRST_PICK_WEIGHTS`: map 0.40 (small-sample discounted), reply-aware forecast `p`
0.25, neutral role 0.10. Doug's forecast was the lowest of the top six (0.519 against Edgar's 0.538
and Pearl's 0.546). His map rate (0.545) plus a +0.9-point personal-history nudge still put him first.
In a model check, Doug lost more win chance than Edgar, Pearl or Brock to the enemy's best two-pick
reply.

The question: **should the reply-aware forecast outweigh the raw map rate on the first pick?**

## Prior evidence (stated so the result can be read against it)

[Opening map evidence](../Opening%20map%20evidence/plan.md) (#77) compared these weights on 22,637
Dec 12–13 lobbies. More map weight ranked winners higher: map .25 → .40 gained +0.09 pts later,
+0.13 pts on development. Expected result here: C − P ≈ −0.1 pts, i.e. **fail**.

**Structural bias of the metric.** Battle logs have no pick order, so every played brawler is
scored as if it had opened. A brawler that is usually picked late, into a board that suits it, has a
map rate and holdout outcomes that both carry the same selection. That favours the map term over
any reply-aware term. A pass would therefore be strong evidence. A fail is weak evidence against
counter-awareness itself: it shows only that this metric cannot reward it.

## Data

- Snapshot of the rank-forward cache (`rank_forward.json`, sha `11bab819…f830`, 125,319 solo
  Mythic+ lobbies, one decisive round each, still being appended by its own study; read-only copy).
- **Holdout: blocks 29–95**, arriving after 2026-12-15 03:44:55 UTC (the last time covered by the
  cache that #77 and its exploratory checks read) through 2026-12-21 15:40:50 UTC. Boards whose map
  and both lineups also appear in that older cache (`opening_forward.json`, sha `bb7ce50c…d431`) are
  dropped. `holdout.py` freezes the result with its sha.
- Frozen inputs, all strictly before the holdout: stats `857c6ecb…`, archive stats `8cb1b56b…`,
  model `b964226b…` (through Dec 11 01:25), forecast bundle `67d4aa7b…` (through Dec 11 01:25).
  Same pins as #76/#77. Balance era unchanged (2026-11-11).
- Population: boards with a supported production forecast (Mythic/Legendary/Masters, map in the
  bundle, every pool and ban id known). Unsupported boards fall back to the old scorer in
  production and are excluded and counted.

## Arms (role neutral at 0.5, no personalization)

| Arm | Opener score | Role |
|---|---|---|
| **P** | (.05 + .40 r1 + .25 p) / .75 | production control |
| **C** | (.05 + .25 r1 + .40 p) / .75 | **primary challenger**: forecast outweighs map |
| F | p | forecast only (descriptive) |
| M | r1 | map only (descriptive) |
| X | (.05 + .40 r1 + .25 p + .10 x) / .85 | production + dormant stats `exposure` (descriptive) |

`r1 = r − max(r − .5, 0)·400/(n + 400)` with the bracket map rate `r` and weighted games `n`, as in
production. `p` is the production first-pick forecast for that brawler, with the same pool, seed,
256 draws and integration as `Opening map evidence/sample.py`. It is checked against
`late_strength.project` every 500th board. `x` is `scoring._exposure` exactly as the open group
would compute it.

## Metric and gate

- Per lobby: of the 9 winner-vs-loser pairs among the six played brawlers, the share where the arm
  scores the winner's brawler higher; ties count half. Average over lobbies.
- Paired difference vs P, 10,000-draw lobby bootstrap, seed 43807, percentile 95% interval.
- **Gate: ship C (set `FIRST_PICK_WEIGHTS` to map .25 / model .40) only if C − P has a lower bound
  > 0 on all scored holdout lobbies.** Otherwise production stays unchanged.
- F, M, X and the by-rank and Flaring Phoenix splits are descriptive. None of them can ship from
  this test, even with a positive bound; a change based on them needs its own fresh holdout.
- Scored once.

**Harness parity, before freezing.** Run on #77's own 7,500 development lobbies, which that study
had already used. The harness reproduces #77's published P (0.5459259) and C (0.5441333) exactly. That run also
showed, on that already-used sample: C − P −0.18 pts, F −0.60 pts, M −0.03 pts, X −0.02 pts.
`exposure` is inactive on 1,301 of those lobbies: the bracket counter table is below the
median-games floor. There X equals P, as in production, where an inactive signal drops out of the blend.

## Caveats

Observational, no pick order, shared players across lobbies narrow the intervals, and the
metric ranks observed picks. It cannot measure the wins gained by following a different suggestion.
