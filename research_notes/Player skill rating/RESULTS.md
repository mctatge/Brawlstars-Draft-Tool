# Player skill rating vs Ranked tier — results (2026-12-06)

**Verdict.** A rating built from match results tells strong players from weak ones **better than Ranked tier on its own**, and **the two together beat either one**. The early-season hypothesis is **not supported**: tier says the most in the first week after a reset. The earlier tier-based finding that some brawlers depend less on their teammates (Bibi least, Melodie most) **does not survive** the better skill measure. Under the rating the two swap ends, so per-brawler teammate dependence is not reliable enough to ship.

The plan and gate were written before scoring: [DESIGN.md](DESIGN.md). Two problems surfaced after the first scoring, and the robustness checks below correct for both. They were **not** pre-registered.

## Data

- 4,450,825 labeled 3v3 matches and 7,048,760 players (June → 2026-12-06), sorted by game time.
- Test window: 2026-11-25 onward, 282,109 Ranked matches.
- The chosen rating config: β = 25/6, τ_day = 0.5. All four grid configs were within 0.0005 validation log-loss, so the choice barely matters.

## Pre-registered test, as designed

| Arm (test, n = 282,109) | Log-loss | AUC |
|---|---|---|
| A — tier gap | 0.69133 | 0.5325 |
| B — rating | 0.68965 | 0.5768 |
| C — both | 0.68807 | 0.5813 |

- ΔLL(B − A) = −0.00167, 95% [−0.00258, −0.00081]: **pass**.
- ΔLL(C − A) = −0.00326, 95% [−0.00418, −0.00230]: **pass**.
- With all six players having 5+ prior games (n = 33,318), B − A = −0.00509 and C − A = −0.00582. Both pass.

## Two problems found after scoring

1. **The validation window is nearly empty.** It has only 1,806 Ranked matches, because the crawler collected almost nothing from 11-11 to 11-25. The calibrations and the config choice rest on very few games.
2. **Ranked sets leak set-level information.** 25.8% of matches are game 2 or 3 of a set with the same six players. Before such a game, the rating has already learned who won game 1. That is real information, but it reflects this set, not skill.

## Robustness: first game of each set, calibration cross-fit on the two halves of the test window

| Subset | Tier AUC | Rating AUC | Both AUC | ΔLL(B − A) | ΔLL(C − A) |
|---|---|---|---|---|---|
| First games, n = 190,370 | 0.5260 | 0.5516 | 0.5567 | −0.00299 [−0.00348, −0.00249] | −0.00403 [−0.00446, −0.00359] |
| First games, all six with 5+ prior games, n = 12,760 | 0.5548 | 0.5443 | **0.5736** | **+0.00275** [+0.00042, +0.00503] | −0.00286 [−0.00415, −0.00155] |
| All games (for comparison), n = 282,109 | 0.5320 | 0.5767 | 0.5820 | −0.00733 [−0.00788, −0.00679] | −0.00876 [−0.00924, −0.00826] |

- **About half of the rating's apparent edge came from within-set information.** The AUC gain over tier drops from +0.045 to +0.026 on first games.
- **Among well-known players, rating alone is worse than tier, but together they are clearly best.** The two carry different information: tier reflects current season standing, and the rating reflects results across seasons.
- **AUCs are low across the board.** Matchmaking pairs players of similar skill, so skill differences within a lobby are small.

## Season timing

Resets were found from players' own tier drops, not the crawl-biased daily mean. They fall on 06-18 (data start), 07-16, 08-20, 09-17 and 10-14. Across 10-14, 68% of returning players dropped 3 or more tiers (mean −3.3).

A reset on 11-11 fits the 4-week cadence but cannot be seen: only 23 player pairs straddle it, because of the crawl gap. The table below therefore uses 09-17 → 11-10, which is bounded by two observed resets. These are first games with raw features, no fitting.

| Days since reset | n | Tier AUC | Rating AUC | Gap |
|---|---|---|---|---|
| 0–6 | 422,947 | **0.5440** | 0.5870 | +0.043 |
| 7–13 | 248,634 | 0.5336 | 0.5637 | +0.030 |
| 14–20 | 330,524 | 0.5280 | 0.5647 | +0.037 |
| 21–27 | 204,171 | 0.5306 | 0.5719 | +0.041 |

Tier is most informative right after a reset, and the rating's edge is about the same all season. The hypothesis that tier is weakest early is not supported.

## Teammate dependence, redone

Per brawler, a logistic fit of the win on the player's own skill gap and the teammates' skill gap, both measured against the enemy. Estimates are shrunk to a common mean (empirical Bayes) before ranking.

| | Tier version (all games, [tier_team_dependence.py](tier_team_dependence.py)) | Rating version (first games, [robustness.py](robustness.py)) |
|---|---|---|
| Pooled effect | +4.8 pts per tier | +3.8 pts per SD of rating |
| Spread across brawlers (τ) | 0.054 logit; Q 303 on 91 df | 0.038 logit; Q 361 on 94 df |
| Bibi | 3 / 92 (least dependent) | 63 / 95 (≈ +4.2 pts per SD) |
| Melodie | 87 / 92 (most dependent) | 25 / 95 (≈ +3.2) |
| Most dependent | Angelo, Vince, Chester, Lou, Meeple | Frank (+6.2), Crow, Meg, Sandy, Berry, Shelly |
| Least dependent | Bonnie, Dynamike, Bibi, Jessie, Kenji | Vince (+1.7), Meeple, Gray, Nani, Chuck, Thunder Frogs |

Both versions find real differences between brawlers. But **which** brawlers come out team-dependent flips with the skill measure: Vince and Meeple go from most dependent to least. Do not ship a per-brawler "needs a good team" tag on this evidence.

## Reproduce

Intermediate files are large and contain player tags, so keep them outside the repo.

```bash
PYTHONPATH=backend .venv/bin/python "research_notes/Player skill rating/load_all.py" data/raw/matches.jsonl $TMP/matches_compact.npz   # ~10 min
for b in 4.1666667 8.3333333; do for t in 0 0.5; do
  .venv/bin/python "research_notes/Player skill rating/rating.py" $TMP/matches_compact.npz $TMP/r_${b}_${t}.npz --beta $b --tau-day $t
done; done                                                                                         # ~2 min each
.venv/bin/python "research_notes/Player skill rating/evaluate.py" $TMP/matches_compact.npz data/reference/brawlers.json $TMP/r_*.npz
.venv/bin/python "research_notes/Player skill rating/robustness.py" $TMP/matches_compact.npz data/reference/brawlers.json $TMP/r_4.1666667_0.5.npz
```
