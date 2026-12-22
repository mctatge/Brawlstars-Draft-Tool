# Bracket effect shrinkage: results (scored 2026-12-22)

**Decision: ship H.** `late_strength.npz` is rebuilt with the per-bracket strength offsets
multiplied by 0.5 (`late_pack.RANK_EFFECT_SCALE`). Both gates in [DESIGN.md](DESIGN.md) pass. The
design was frozen at `a5aee4c` before any holdout lobby was scored for this question.

## Holdout

96,537 solo Mythic+ lobbies from blocks 29–95 of the rank-forward cache, Dec 15 03:44:55Z – Dec 21
15:40:50Z; 96,535 supported. The same boards #96 scored once for a different question.

## Gate 1: full-lineup log loss (lower is better)

Paired differences vs production, 10,000-draw lobby bootstrap, seed 43807.

| Arm | All (96,535) | Δ vs P [95%] | Mythic (48,350) | Legendary (44,260) | Masters (3,925) |
|---|---|---|---|---|---|
| **P** effect × 1 | 0.665401 | — | 0.661961 | 0.668144 | 0.676853 |
| **H** effect × 0.5 | **0.664632** | **−0.00077 [−0.00100, −0.00054]** | −0.00111 [−0.00150, −0.00072] | −0.00033 [−0.00055, −0.00009] | −0.00160 [−0.00294, −0.00030] |
| Z effect × 0 | 0.665179 | −0.00022 [−0.00068, +0.00023] | −0.00029 [−0.00107, +0.00048] | −0.00004 [−0.00049, +0.00042] | −0.00147 [−0.00413, +0.00113] |
| U usage shrink, K = 3000 | 0.664612 | −0.00079 [−0.00108, −0.00050] | −0.00119 [−0.00167, −0.00070] | −0.00029 [−0.00058, −0.00000] | −0.00145 [−0.00362, +0.00067] |

H − P upper bound −0.00054 < 0. **Pass**, and the bound is below zero in each rank.

## Gate 2: opener pair order (higher is better)

Production score `(.05 + .40 r1 + .25 p)/.75`, forecast `p` recomputed under each arm. Scale 1
reproduced #96's stored production forecast exactly on all 96,535 lobbies.

| Arm | All | Δ vs P, pts [95%] | Mythic | Legendary | Masters |
|---|---|---|---|---|---|
| **P** | 0.54533 | — | 0.55050 | 0.54079 | 0.53294 |
| **H** | 0.54531 | −0.003 [−0.036, +0.030] | −0.014 [−0.065, +0.035] | +0.003 [−0.036, +0.042] | +0.079 [−0.130, +0.286] |
| Z | 0.54523 | −0.010 [−0.058, +0.039] | −0.014 [−0.090, +0.062] | −0.023 [−0.079, +0.035] | +0.184 [−0.122, +0.495] |

H − P upper bound +0.030 ≥ 0. **Pass**: no measurable change in opener ordering, as expected for a
metric that moved by hundredths of a point in #96. Halving changed a played brawler's forecast by
0.58 points on average.

## Reading it

- **The offsets carry signal but were twice too large.** Removing them (Z) is no better than
  keeping them; halving them is better than either, in every rank. That matches the development
  slope of 0.53.
- **A usage-based shrink is not better than the uniform one.** U ties H overall, is worse in
  Legendary and Masters, and needs a second parameter. The over-statement is not a rare-brawler
  problem, which is what this study set out expecting.
- **What it does to the board that prompted it.** On the live Legendary Hideout first-pick board
  Shelly's forecast falls from 0.513 to 0.506 and her opener score from 0.5143 to 0.5118, 9th to
  10th of 109 unfiltered. For the account in question (several higher picks banned or under Power
  11) she moves from a tie for first to third, behind Ollie and Mandy. She stays close to the top
  because the other half of her score, a 57.0% Legendary map rate on 144 weighted games, still
  earns 51.9% after the #77 discount. That discount was not tested here.
- **Dry Season (#77's example).** Ash's Legendary forecast rises from 0.5231 to 0.5352 and Brock's
  from 0.5248 to 0.5289, so with those four bans Ash again scores above Brock (0.5250 vs 0.5234).
  The map discount still removes Ash's map lead; the forecast now separates them.
- The last-pick path (`late_strength.complete`, #76) serves this log loss quantity directly, so it
  gains the most.

## Reproduce

At `a5aee4c` plus the scripts in this folder, before the pack is replaced (the harness pins the
old bundle `67d4aa7b…`):

```bash
export PYTHONPATH="backend:research_notes/Bracket effect shrinkage"
dir="research_notes/Bracket effect shrinkage"
fp="data/processed/first-pick-forecast"            # #96's frozen holdout and inputs
rank="<research checkout>/data/processed/counterpick-corrections/rank_strength.npz"
python "$dir/dev.py" "$fp/inputs" "$rank"
python "$dir/logloss.py" "$fp/holdout.json" "$rank" > "$dir/logloss_results.json"
python "$dir/opener.py" "$fp/holdout.json" "$fp/inputs" "$rank" opener.npz --cutoff-utc 2026-12-15T03:44:55+00:00
python "$dir/compare.py" "$fp/holdout_scored.npz" opener.npz > "$dir/opener_results.json"
```

The inputs are private and stay outside git.
