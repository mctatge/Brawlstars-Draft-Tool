# First-pick forecast weight: results (scored 2026-12-21)

**Decision: no change.** A forecast-led opener score (map .25, forecast .40) ranks winning lineups'
brawlers *worse* than production (map .40, forecast .25), so the gate fails and
`FIRST_PICK_WEIGHTS` stays as shipped in #77. The design is in [DESIGN.md](DESIGN.md), frozen at
`188e8da` before any holdout board was scored.

## Holdout

96,537 solo Mythic+ lobbies, one decisive round each, from blocks 29–95 of the rank-forward cache.
They arrived Dec 15 03:44:55Z – Dec 21 15:40:50Z, after every input and every earlier opener study.
67 boards that matched the older cache were dropped. 96,535 had a supported production forecast. Board file sha
`c0befe75…7788`, scored rows `d3b7c8e0…a784` (local, `data/processed/first-pick-forecast/`).

## Results

Within-lobby pair order: the share of the 9 winner-vs-loser pairs in which the arm scores the
winner's brawler higher as an opener (ties count half). Paired differences vs production, 10,000-draw lobby
bootstrap, seed 43807.

| Arm | All (96,535) | Δ vs P, pts [95%] | Mythic (48,350) | Legendary (44,260) | Masters (3,925) |
|---|---|---|---|---|---|
| **P** production (.40 map / .25 forecast) | **0.54533** | — | 0.55050 | 0.54079 | 0.53294 |
| **C** forecast-led (.25 / .40) | 0.54451 | **−0.082 [−0.126, −0.039]** | −0.105 [−0.163, −0.046] | −0.053 [−0.120, +0.011] | −0.139 [−0.422, +0.142] |
| F forecast only | 0.54156 | −0.378 [−0.451, −0.302] | −0.438 [−0.543, −0.339] | −0.301 [−0.411, −0.194] | −0.490 [−0.931, −0.040] |
| M map only (discounted) | 0.54480 | −0.053 [−0.114, +0.008] | −0.037 [−0.121, +0.045] | −0.048 [−0.140, +0.041] | −0.294 [−0.733, +0.147] |
| X production + `exposure` .10 | 0.54519 | −0.014 [−0.040, +0.011] | −0.015 [−0.050, +0.021] | −0.015 [−0.054, +0.024] | = P (inactive) |

Gate: C − P lower bound −0.126 pts, not > 0. **Fail.** This matches the pre-registered
expectation (≈ −0.1 pts, from #77).

Flaring Phoenix, descriptive (4,116 lobbies): P 0.54487, C −0.16 pts, F −0.34 pts, M +0.05 pts,
X −0.02 pts.

## Reading it

- **Production is the best of these blends on this metric.** Moving weight from the map rate to
  the counter-forecast loses ordering in every rank. The forecast alone is clearly worst. The map rate
  alone is close to production but no better. Adding the dormant stats `exposure` changes nothing
  measurable, so it stays dormant.
- **What this does not show.** Battle logs have no pick order, so every played brawler is scored
  as if it had opened. A brawler usually taken late, into a board that suits it, carries that
  selection in both its map rate and its holdout outcome. This metric therefore favours the map
  term, and it cannot reward counter-safety specifically. The result says "no evidence for more
  counter weight"; it is not evidence that counters don't matter for a real first pick.
- **The Doug case.** On the live board Doug's meta opener score was fifth (0.530). His forecast was
  the lowest of the top six. He reached first only through a +0.9-point personal-history
  nudge (59% over ~9 weighted games) while Edgar (−2.0) and Pearl (−1.6) were docked. Even
  arm C would have left him first for that player, by about 0.3 points. The recommendation
  is a near-tie decided by personal history, not a weighting error.
- A real first-pick test needs recorded lock order: opted-in drafts from the board itself, or a
  tournament feed. See [Observed draft order](https://github.com/mctatge/Brawlstars-Draft-Tool/tree/codex/ordered-counter-risk/research_notes/Observed%20draft%20order)
  on the `codex/ordered-counter-risk` branch for what is and isn't available.

## Reproduce

```bash
export PYTHONPATH=backend
dir="research_notes/First-pick forecast weight"
in="data/processed/first-pick-forecast/inputs"   # pinned snapshots + frozen control
out="data/processed/first-pick-forecast"
python "$dir/holdout.py" "$in" "$out/holdout.json"
python "$dir/score.py" "$out/holdout.json" "$in" "$out/holdout_scored.npz" --cutoff-utc 2026-12-15T03:44:55+00:00
python "$dir/compare.py" "$out/holdout_scored.npz" > "$dir/results.json"
```

The inputs are private and stay outside git. `holdout.py` refuses to run unless both cache
snapshots match their pinned hashes.
