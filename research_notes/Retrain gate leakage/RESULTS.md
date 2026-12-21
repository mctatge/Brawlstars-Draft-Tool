# Retrain gate leakage: results (2026-12-20)

**Verdict.** The unattended gate never measured regression. Its paired delta was mostly the
incumbent's in-sample edge, so it could neither stop a real loss nor tell one apart from noise.
The crawler-to-crawler chain did **not** ratchet down: on games no model had seen, each step was
flat or slightly better. The real loss was a single step on 12-11: a crawler-only model replaced
the 11.5M-game archive model `f746d4e9…`. On games played after their training data, crawler
models are **0.0018–0.0039 logloss worse than f746**, although they tie it on a random in-period
split. **Recommendation: roll back to f746 now (commands at the end) and merge the forward gate
in this PR.** Without the gate fix, the next retrain would replace f746 again.

## Q1. Published models since f746

Every `retrain-model.yml` run since 12-03 (logs: `scan_ci_runs.sh`). Δ is the gate's best-of-3
paired full-comp delta vs the model it replaced, on that run's random val split.

| Published (UTC) | Run | Replaced | Train rows | Gate Δ logloss / AUC | Allowance |
|---|---|---|---|---|---|
| 12-03 00:15 | 47001331750 | f746 (11,482,633) | 76,167 | +0.0030 / −0.0094 | 0.0035 (before #44); rolled back by hand |
| 12-11 01:45 | 48691748816 | f746 | 419,145 | **−0.0006** / +0.0021 | 0 (row guard fired) |
| 12-13 21:00 | 49162614166 | b964226b | 586,002 | +0.0035 / −0.0086 | 0.0035 |
| 12-13 23:15 | 49177089988 | 2f54cb02 | 593,041 | +0.0026 / −0.0059 | 0.0035 |
| 12-16 02:07 | 49697424736 | 75ca89cf | 664,274 | +0.0035 / −0.0080 | 0.0035 |
| 12-16 21:17 | 49904630184 | 21de1885 | 676,429 | +0.0035 / −0.0085 | 0.0035 |
| 12-20 05:02 | 50583154557 | c70fe03f | 805,443 | +0.0033 / −0.0080 | 0.0035 |
| 12-20 22:01 | 50685002696 | decebdb9 | 812,019 | +0.0032 / −0.0074 | 0.0035 |
| 12-21 00:42 | 50701557064 | 72d3ad00 | 816,381 | +0.0030 / −0.0074 | 0.0035 |
| 12-21 01:16 | 50705455072 | 29856753 | 816,381 | **+0.0000** / +0.0001 | 0.0035 |

Live now: `0a95f001…` (816,381 rows, `end_ts` 1797813109). The intermediate artifacts are gone
(the release asset is overwritten in place); only f746 (local) and the live model survive.

Between the publishes, about 50 runs were refused. Against f746 (12-04..12-09, allowance 0) the
deltas were +0.0033 → +0.0002, shrinking as crawler data grew. Against crawler incumbents
(12-11..12-20) they were **+0.0035..+0.0051**, about +0.004 on average. The eight crawler-vs-
crawler publishes are the draws that landed at or under 0.0035.

## Q2. Did the row-count guard fire?

Yes, as designed: 13 refusals at allowance 0 from 12-04 to 12-09, then on 12-11 a candidate
scored −0.0006 against f746 and replaced it with allowance 0. That comparison was biased toward
the candidate (Q4: in-period rows flatter a model trained on the same weeks). From then on every
incumbent was a crawler model trained on fewer rows than its successor, so the 0.0035 allowance
applied each time.

## Q3. Can +0.003 steps add up?

Arithmetically yes: each run was compared only with its predecessor, with no anchor. Empirically
they did not, because the +0.003 was not regression. **The gate's delta was the incumbent's
in-sample edge.** `train.py` drew the val split as `np.random.permutation(n)` with seed 0, so any
change in `n` reshuffled it. The incumbent had then trained on most of the new run's val rows
and the candidate on none.

- **The 01:08Z run is a natural control.** Its dataset size equalled the incumbent's
  (960,448), so the permutation was identical and the incumbent had trained on none of the val
  rows. The delta was +0.0000 / +0.0001 / +0.0003 for the three seeds.
- **The 2026-08-23 "seed-noise floor" of 0.0035 (`gate_experiment.py`) was this edge.** With the
  incumbent's own split (seed 0, same n) the deltas were +0.00001 / −0.0002 / −0.0001. With seeds
  1 and 2, or with the same seed and n changed by 4k, they were +0.0022..+0.0035. The incumbent's
  score moved from 0.6656 to 0.6623..0.6634, while the candidates stayed at 0.6650..0.6663.
  Within one run the three seeds differ by ≤0.0005 (every log above).
- **Reproduced.** Three production-recipe retrains on the local snapshot, cut at growing dates:
  A (807k games, ts ≤ 1797395608), B (837k), C (867k, ts ≤ 1797612974), with the pre-fix
  trainer and `--class-synergy --candidates 3`.

| Step | Gate view (random val) | Rows the incumbent trained on | Rows it never trained on |
|---|---|---|---|
| A → B | +0.0024 [+0.0019, +0.0029] | +0.0047 (n=72,927) | **−0.0008** [−0.0016, −0.0000] (n=52,649) |
| B → C | +0.0034 [+0.0029, +0.0038] | +0.0056 (n=75,196) | **+0.0003** [−0.0004, +0.0010] (n=54,879) |

On the 96,353 games after C's cutoff, C − A = −0.0006 [−0.0012, +0.0001] and B − A = −0.0004.
The chain improved slightly. The incumbent's gate score also stayed flat across the real chain
(0.6645–0.6660 over seven steps); it would have climbed by ~0.02 if the steps were real.

## Q4. Live model vs f746 on common held-out games

95% intervals: 2,000 bootstrap resamples of games.

| Games (none in either model's training) | n | Crawler model | f746 | Δ logloss (crawler − f746) |
|---|---|---|---|---|
| After 1797612974 (12-18), model C | 96,353 | 0.6714 / AUC 0.616 | 0.6696 / AUC 0.621 | **+0.0018 [+0.0010, +0.0027]** |
| After 1796860800 (12-10), model E (472k games) | 491,475 | | | **+0.0039 [+0.0035, +0.0043]** |
| After 1797744646 (the replaced 72d3ad00's end), model C | 7,529 | 0.6791 | 0.6774 | +0.0017 [−0.0014, +0.0047] |
| After 1797813109 (live end), live `29856753` | 591 | 0.6739 | 0.6724 | +0.0015 [−0.0093, +0.0121] |

C and the live model score the same on the 591 games (0.6739 / 0.6739). The live model is a
crawler model of the same recipe with ~95k more games, so the C row is the usable estimate.

**In-period, the same models tie f746.** On their own random val rows after f746's cutoff: C −
f746 = −0.0001 [−0.0008, +0.0006], E − f746 = +0.0002 [−0.0008, +0.0014]. Forward, the gap
opens on the first day (C, first 24 h: +0.0017; E, first 3 days: +0.0034, days 3–10: +0.0041).
No match records are duplicated (0 of 963,525 under an orientation-free key), so this is not
duplicate leakage. A random in-period split rewards a model trained on the same weeks, and
f746's 14× data matters more for later games. The 12-11 swap (−0.0006 in-period) was a false
pass.

## The fix (this PR)

`backend/scripts/train.py`:

1. **Forward holdout.** The newest `--gate-frac` 0.10 of games (at least 10,000, at most half)
   stay out of training. The gate scores the incumbent and the winner on those played after the
   incumbent's recorded `end_ts`, games neither model saw, which is the job the live model does.
   Below `MIN_GATE_ROWS` = 10,000 such games, `--wait-for-data` exits 75 and the workflow
   retries.
2. **A drift budget.** The allowance is shared across consecutive retrains. `gate_drift` in each
   model's `_analysis` is the running sum of accepted losses since the last model that was no
   worse, floored at 0, and the next run may spend only `max_full_delta − gate_drift`. Replaying
   the real chain against a 0.0035 budget accepts one step, not seven. An incumbent with no
   `gate_drift` (every model before this PR) is treated as having spent its budget.
3. **Allowance 0.001** (`retrain-model.yml`, `collect.py`) instead of 0.0035. True seed spread
   is ~0.0005, and the paired SE on 96k held-out games is ~0.0003.
4. The in-window val split (early stopping, best-of-N) is a hash of battle time, the same in
   every run. The row guard (#44) is unchanged.

End-to-end on the 963,525-game snapshot (`--epochs 3`, `--candidates 1`):

| Incumbent | Gate games | Δ | Outcome |
|---|---|---|---|
| f746 | 96,353 | +0.0015 | refused (allowance 0: incumbent larger) |
| A (older end) | 96,353 | −0.0008 | passes |
| same-window retrain | 96,353 | −0.0001 | passes, drift 0 → 0 |
| live `29856753` (end after the cut) | 591 | — | refused / waits: too few clean games |

**Cost.** The published model never trains on the newest ~10% of games (~2.5 days at the
current crawl rate). From the chain, 60k fresher games are worth about 0.0006 on later games.

## After merging

- **Recommended: roll back to f746 first.** The gate then holds f746 (allowance 0 against a
  larger model) until a crawler model beats it on held-out later games. Each refusal updates the
  `model-stale` issue. That is expected, and it will keep happening until the crawler data
  catches up.

  ```bash
  cd ~/"Projects/Brawl Draft"                        # main checkout: data/processed/winprob.npz is f746
  shasum -a 256 data/processed/winprob.npz           # must print f746d4e9…
  PYTHONPATH=backend python -m bsdraft.collect.publish --only-model
  ```

  The API picks it up on its next `REFRESH_SECONDS` tick. Then check that the release asset's
  sha256 is `f746d4e9…`.
- **Without the rollback**, the live crawler model stays. Retrains wait until 10,000 held-out
  games postdate its `end_ts` (1797813109), and from then on they must not be worse than it.

## Reproduce

```bash
PYTHONPATH=backend python "research_notes/Retrain gate leakage/cache_dataset.py" data/raw/matches.jsonl /tmp/gate/ds.npz
mkdir -p /tmp/old_trainer && git show 3656e0a:backend/scripts/train.py > /tmp/old_trainer/train.py
TRAINER_DIR=/tmp/old_trainer PYTHONPATH=backend python "research_notes/Retrain gate leakage/train_cut.py" /tmp/gate/ds.npz 1797395608 /tmp/gate/A -- --class-synergy --candidates 3 --max-full-delta -1
# … B at 1797539964 (--baseline /tmp/gate/A/winprob.pt), C at 1797612974 (--baseline B), E at 1796860800
TRAINER_DIR=/tmp/old_trainer PYTHONPATH=backend python "research_notes/Retrain gate leakage/evaluate.py" /tmp/gate/ds.npz /tmp/gate data/processed/winprob.npz LIVE.npz 1797395608 1797539964 1797612974
TRAINER_DIR=/tmp/old_trainer PYTHONPATH=backend python "research_notes/Retrain gate leakage/in_period_vs_forward.py" /tmp/gate/ds.npz /tmp/gate/C/winprob.pt data/processed/winprob.npz 1797612974
bash "research_notes/Retrain gate leakage/scan_ci_runs.sh" /tmp/gate-logs
```

Each model takes ~5 min on the home Mac. `results_chain.json` is `evaluate.py`'s output.
