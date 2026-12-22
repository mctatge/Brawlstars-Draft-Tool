# Bracket effect shrinkage: pre-registration (2026-12-22)

Frozen before any holdout lobby is scored for this question. Nothing below was chosen after seeing
a holdout outcome.

## Why

A Legendary player was offered Shelly as the first pick on Hideout (Bounty). Unfiltered she ranked
9th of 109 at 51.4%; in every other bracket she sits in the bottom half (all ranks: 91st). Two
things lifted her: a 57.0% Legendary map rate on 144 weighted games (already discounted to 51.9% by
#77), and the first-pick forecast, which rose from 0.464 at Mythic to 0.513 at Legendary.

The forecast's rise is the **bracket effect**: `late_strength.npz` stores, per rank bracket, one
ridge-regularised strength offset per brawler (prior sd 0.15 log-odds, fit on 75,090 lobbies from
Dec 4–11; `rank_strength.npz`, sha `889a73d1…7db9`). It applies on every map. Shelly's Legendary
offset is +0.169 against −0.040 at Mythic, the second-largest Legendary-over-Mythic gap, from
roughly 400 picks. The prior sd was carried over from an earlier diagnostic, not tuned.

The question: **are the bracket effects too large, and does shrinking them predict later games better?**

## Development evidence (blocks 1–28, Dec 11 – Dec 15 03:44 UTC, 28,715 lobbies; `dev.py`)

These lobbies arrived after the fit and before the holdout. Full-lineup log loss of the pack's own
win model, bracket effects multiplied by a scale:

| Scale | 0 | 0.25 | 0.5 | 0.75 | 1 (production) |
|---|---|---|---|---|---|
| Log loss | 0.664106 | 0.663565 | 0.663360 | 0.663489 | 0.663950 |

Fitted calibration slope on the effect term: 0.53 overall (Mythic 0.66, Legendary 0.37, Masters
0.31). The effects point the right way but are about twice too large. The over-statement is not
confined to rarely picked brawlers: slopes split by training support gave no stable pattern, and
shrinking by support, `e·n/(n+K)`, was best at K = 3000 with log loss 0.663427, worse than the
uniform 0.5. So the original idea, a usage-based shrink, is **not** the challenger.

On the same development lobbies Shelly won 48.7% of 156 Legendary games and 50.6% of 407 Mythic
games. The Legendary lift did not reappear.

## Data

- **Holdout: blocks 29–95** of the rank-forward snapshot (`rank_forward.json`, sha `11bab819…f830`),
  Dec 15 03:44:55 – Dec 21 15:40:50 UTC, as frozen by
  `First-pick forecast weight/holdout.py` (board file sha `c0befe75…7788`, 96,537 lobbies).
- That holdout was scored once before, on 2026-12-21, for a different question (the map/forecast
  weight split, #96). No bracket-effect arm has been scored on it, and no outcome from it was read
  in choosing the arms here. It is reused because nothing later is large enough yet.
- Frozen inputs, all strictly before the holdout: stats `857c6ecb…`, archive stats `8cb1b56b…`,
  model `b964226b…`, forecast bundle `67d4aa7b…`, bracket effects `889a73d1…`.

## Arms

Every arm replaces the pack's strength with `base + s·effect` for all brawlers and both teams.

| Arm | Bracket effect | Role |
|---|---|---|
| **P** | × 1 | production control |
| **H** | × 0.5 | **primary challenger** |
| Z | × 0 | no bracket effect (descriptive) |
| U | × n/(n + 3000), n = approximate training picks | usage shrink (descriptive, log loss only) |

## Metrics and gate

1. **Full-lineup log loss** on supported holdout lobbies: the pack's win probability for the
   opening team from the six played brawlers, `team(A) − team(B) + Σ opponent`. This is the quantity
   the last-pick path (`late_strength.complete`, #76) serves directly and the one every forecast
   integrates. Paired difference vs P, 10,000-draw lobby bootstrap, seed 43807, percentile 95%.
2. **Opener pair order**, exactly as in `First-pick forecast weight/compare.py`: production score
   `(.05 + .40 r1 + .25 p)/.75` with `p` recomputed under the arm's strength (same pool, seed, 256
   draws); share of the 9 winner-vs-loser pairs ordered correctly, ties half. Same bootstrap.

**Gate: ship H (rebuild `late_strength.npz` with the effects halved) only if both hold on all
scored holdout lobbies:**

- log loss H − P has a 95% upper bound < 0, and
- opener pair order H − P has a 95% upper bound ≥ 0 (H is not measurably worse as an opener score).

The opener metric cannot be the primary: battle logs carry no pick order, the forecast has weight
.25 in the score, and #96 showed that metric moves by hundredths of a point for much larger changes.
A scale between 0.5 and 1, Z, U, per-bracket scales and the by-rank splits are descriptive. None can
ship from this test. Scored once.

## Caveats

Observational; shared players across lobbies narrow the intervals. A halved effect is a fix to
calibration, not a claim about which brawler to open with: the opener metric scores every played
brawler as if it had opened.
