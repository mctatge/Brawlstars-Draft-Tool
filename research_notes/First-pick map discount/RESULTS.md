# First-pick map discount: results (scored 2026-12-22)

**Decision: no change.** A stronger small-sample discount (half credit at 1,600 weighted games
instead of 400) does not order played picks better, so the gate fails and
`FIRST_PICK_HALF_CREDIT` stays at 400. The design is in [DESIGN.md](DESIGN.md), frozen at `8f6fe4d`
before any holdout lobby was scored for this question. The expected result was a fail.

## Holdout

96,535 supported solo Mythic+ lobbies, Dec 15 03:44:55Z – Dec 21 15:40:50Z (blocks 29–95; third use
of this holdout, first with K varied). Forecasts from the halved-offset pack shipped in #103.

## Opener pair order

Paired differences vs production in points, 10,000-draw lobby bootstrap, seed 43807.

| Arm | All (96,535) | Mythic (48,350) | Legendary (44,260) | Masters (3,925) | Lobbies with a pick under 400 games (11,796) |
|---|---|---|---|---|---|
| **P** K = 400 | **0.54531** | 0.55035 | 0.54082 | 0.53373 | 0.54559 |
| **S** K = 1,600 | **−0.007 [−0.024, +0.010]** | +0.001 [−0.020, +0.021] | −0.019 [−0.045, +0.006] | +0.037 [−0.116, +0.190] | −0.038 [−0.105, +0.027] |
| W K = 100 | −0.007 [−0.019, +0.005] | −0.006 [−0.020, +0.008] | −0.003 [−0.020, +0.014] | −0.059 [−0.198, +0.079] | −0.031 [−0.089, +0.028] |
| N no discount | −0.009 [−0.024, +0.007] | −0.013 [−0.030, +0.004] | −0.001 [−0.022, +0.020] | −0.040 [−0.255, +0.176] | −0.017 [−0.102, +0.067] |

Gate: S − P lower bound −0.024 pts, not > 0. **Fail.** No arm is distinguishable from production;
K = 400 has the highest point estimate overall.

## Do thin above-even records hold up? (descriptive)

| Weighted games | Picks | Mean rate | Won | Realised share | Credited at K = 400 |
|---|---|---|---|---|---|
| < 100 | 1,017 | 53.8% | 52.9% | 0.43 | 0.12 |
| 100–200 | 934 | 53.1% | 53.0% | 0.93 | 0.27 |
| 200–400 | 3,350 | 53.0% | 51.5% | 0.79 | 0.44 |
| 400–800 | 9,581 | 53.7% | 52.8% | 0.66 | 0.59 |
| 800–1,600 | 9,581 | 52.5% | 51.5% | 0.81 | 0.74 |
| 1,600–3,200 | 10,385 | 52.5% | 51.5% | 0.73 | 0.85 |
| ≥ 3,200 | 284,909 | 53.3% | 53.0% | 0.98 | 0.98 |

Records like Shelly's (55–58% on under 400 weighted games; 868 picks, mean 56.4%) won 55.9% ± 1.7.
K = 400 credits them 52.3%. Log loss of the credited rate on above-even picks: K = 400 0.690118,
K = 100 0.690119, no discount 0.690142, K = 1,600 0.690170.

## Reading it

- **The discount is already conservative.** When a thin above-even record is played, it mostly
  holds up: under 400 games the later result realises roughly half to nine tenths of the recorded
  excess, and the discount credits 12–44%. A stronger discount moves further from the data.
- **Nothing here supports weakening it either.** W and N are no better on ordering, and the
  discount exists as a product choice (#77) to keep thin records from leading boards.
- **What this does not show.** The picks behind a thin record are self-selected: the people who
  play Shelly at Legendary chose her, often late and into a board that suits her. Her record and
  her later results share that selection. "Shelly wins when Shelly players pick her" is supported;
  "Shelly is a sound opener for anyone" is not testable from battle logs, which carry no pick order.
- **The Shelly board.** After #103 she sits 10th of 109 unfiltered on Legendary Hideout at 51.2%,
  and third for the account that prompted this, in a three-way spread of 0.4 points. That is a
  near-tie resolved by which higher picks were banned or under Power 11, not a mis-weighted signal
  that either test could find.

## Reproduce

```bash
export PYTHONPATH=backend
dir="research_notes/First-pick map discount"
fp="data/processed/first-pick-forecast"          # #96's frozen inputs and scored holdout rows
python "$dir/score.py" "$fp/inputs/rank_forward.json" "$fp/inputs" dev_scored.npz --blocks 1 29 --cutoff-utc 2026-12-12T23:10:00+00:00
python "$dir/dev.py" dev_scored.npz > "$dir/dev_results.json"
python "$dir/compare.py" "$fp/holdout_scored.npz" data/processed/bracket-effect-shrinkage/opener.npz > "$dir/results.json"
```

`opener.npz` is #103's forecast rerun (`Bracket effect shrinkage/opener.py`, scale 0.5). The inputs
are private and stay outside git.
