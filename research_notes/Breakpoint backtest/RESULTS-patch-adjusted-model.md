# Patch-adjusted model after an era bump: results (2026-12-21)

**Verdict: SHIP.** P1 and P2 both pass (pre-registration: `PREREG-patch-adjusted-model.md`).

3,356,544 archive games over 9 evaluation days (Nov 4–10 after the Nov 3 bump, Nov 12–13 after
Nov 11). Held-out (leave-one-day-out) mean log loss, lower is better:

| Stack | All | Nov 3 era (2.09M) | Nov 11 era (1.26M) | Games with a changed brawler (1.52M) | No changed brawler (1.84M) |
|---|---|---|---|---|---|
| S_E: new-era stats only (today) | 0.67400 | 0.67337 | 0.67506 | 0.67245 | 0.67529 |
| S_0: + previous-era model | 0.67198 | 0.67172 | 0.67241 | 0.67105 | 0.67275 |
| S_1: + previous-era model with patch offsets | **0.67177** | **0.67156** | **0.67211** | **0.67063** | 0.67270 |

Hourly cluster bootstrap, 2,000 resamples, one-sided:

| Test | Log-loss gain | p |
|---|---|---|
| **P1** S_1 vs S_E | +0.00224 | < 0.0005 |
| **P2** S_1 vs S_0 | +0.00021 | < 0.0005 |
| S_0 vs S_E (reported) | +0.00202 | < 0.0005 |
| Raw P_adj vs raw P_M, no stacking (reported) | +0.00160 | < 0.0005 |

What this says:

- Most of the gain is from **keeping** the previous era's model at all (+0.0020). Thin new-era stats
  are a worse predictor for days.
- The offsets add a further +0.0002 overall. On games with a changed brawler they add +0.0004 stacked
  and +0.0035 raw (0.68632 → 0.68280). Games without one are unchanged by construction.
- Both patches move the same way. Nov 11 gains more, as it adds the two largest nerfs (Wendy, Amber).

## Deviation from the pre-registration
The pre-registration says E is "built only from post-bump games before day d. On day 1 it is 0".
The two parts conflict, because the bump day itself has post-bump games (Nov 3: 259k; Nov 11: 485k).
The main rule was followed: the first evaluation day's E uses the bump day's games, as the live
system would. This makes the baseline S_E stronger, so it works against shipping.

## Release-notes reader (for automation, not part of the test)
`bsdraft.data.patch_changes.changes_from_lines` reproduces all 11 hand-entered Nov 3 / Nov 11
changes. Over the June, August and November 2026 pages it credits no change to the wrong brawler.
It misses four lines: two names glued to their bullets (Crow and Starr Nova, Aug 4), a typo'd name ("Grey") and one Nori line. A miss leaves that brawler unshifted. It also reads three
changes that were hand-excluded as reworks for the breakpoint test (Wendy 09-16 health, Chuck 09-01
health, Amber 11-11 damage), plus reload lines, which the breakpoint test ignored. Offsets are capped
at ±5 points per brawler.

## Files
`code/eval_patch_model.py` builds per-game features. Its outputs are E, logit P_M and logit P_adj;
it loads the stale model through `bsdraft.models.serve`. `code/eval_tests.py` runs the stacks and
the bootstrap; results are in `patch_model_results.json`. `code/archive_games2.py` adds map and mode
to the archive set expansion. Paths point at the session scratchpad; the inputs are the season-55
archive parquet (sha256 bd25b965…) and a model trained in a throwaway worktree with
`train.py --min-ts 1789516800`.
