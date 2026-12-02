# Archive-fed signals: results (scored 2026-12-02)

**Decision.** Ship the merged stats (the 11.5M-game archive merged into live) with the unchanged `DEFAULT_WEIGHTS`. The fitted stage weights and the two new stage signals (`exposure`, `response`) stay **off**. Their code ships dormant: with zero weight it never runs.

This follows the v3 gate in [DESIGN.md](DESIGN.md). It was committed at `11be27b` before any test board was scored. At run time the test verified both the frozen weights (sha `3f11ec71…`) and all 79 pinned files.

## The test

**Holdouts.** Games played after the published model went live (Nov 30 16:33Z), grouped one row per lobby-board. The primary holdout comes from the home crawler; the supplemental one from player-log searches and a club archive, with every crawler-sourced battle excluded:

| Holdout | Lobby-boards | Snake | Blind |
|---|---|---|---|
| Primary | 2,756 | 2,585 | 171 |
| Supplemental | 1,358 | 724 | 634 |

None of these games fed the fit or any stats table. Their lobbies were also embargoed from the crawler stats, and a scan of the archive found no overlap with them.

**Metric.** For each board, D is the expected percentile of the winning team's actual picks minus the losing team's, averaged over all 72 snake pick orders. The score is the AUC of D across boards: how often a blend ranks the winning draft's picks higher. 0.5 is chance. Each comparison uses a paired, lobby-clustered bootstrap with 1,000 reps.

**Arms.** Each arm is a pick-scoring blend:

| Arm | Blend |
|---|---|
| a | **live**: `DEFAULT_WEIGHTS` on crawler-only stats, 8,660 games (production today) |
| b | `DEFAULT_WEIGHTS` on **merged** stats: live + 11,482,633 archive games, archive factor 0.862 |
| c | Frozen stage weights + exposure/response, merged stats |
| d | Model marginal alone, merged candidates |
| e | Popularity: map use-rate |
| f | Stage weights refit without exposure/response, merged stats |

| AUC | a | b | c | d | e | f |
|---|---|---|---|---|---|---|
| Primary | 0.6028 | **0.6362** | 0.6354 | 0.6357 | 0.5338 | 0.6364 |
| Supplemental | 0.5827 | **0.6295** | 0.6283 | 0.6307 | 0.5456 | 0.6281 |

| Paired ΔAUC [95%] | Primary | Supplemental | Supplemental, snake only |
|---|---|---|---|
| **b − a** (archive merge) | **+0.0334** [+0.0169, +0.0489] | **+0.0467** [+0.0228, +0.0702] | +0.0556 [+0.0215, +0.0887] |
| **c − b** (stage weights) | −0.0008 [−0.0051, +0.0033] | −0.0012 [−0.0056, +0.0030] | −0.0022 [−0.0100, +0.0062] |
| c − f (new signals) | −0.0011 [−0.0039, +0.0016] | +0.0002 [−0.0025, +0.0027] | +0.0007 [−0.0040, +0.0056] |
| c − d (vs model alone) | −0.0004 [−0.0060, +0.0048] | −0.0024 [−0.0103, +0.0056] | — |
| c − a | +0.0325 [+0.0159, +0.0479] | +0.0456 [+0.0209, +0.0693] | +0.0534 [+0.0207, +0.0876] |
| e − a (popularity) | −0.0690 [−0.0961, −0.0424] | −0.0371 [−0.0733, +0.0020] | — |

| v3 gate | Check | Result |
|---|---|---|
| Archive merge | primary b−a lower bound > 0 | pass (+0.0169) |
| | supplemental b−a lower bound > −0.01 | pass (+0.0228) |
| | popularity e−a lower bound not > 0 | pass (−0.0961) |
| Stage weights | primary c−b lower bound > 0 | **fail** (−0.0051) |
| | primary c−d ≥ −0.005 | pass (−0.0004) |
| | supplemental c−b lower bound > −0.01 | pass (−0.0056) |

The v2 gate as originally designed would have **passed**, shipping the stage weights on the merge's improvement alone. That is why it was split before scoring.

## What the outcomes say about draft stages

These numbers are reported, not gating. They come from the primary holdout, order-weighted over the 72 snake orders.

| Stage | Arm | Winners' picks, mean percentile | Losers' | Gap | Top-3 share | Top-3 lift |
|---|---|---|---|---|---|---|
| Open (enemy still to pick) | a live | 0.621 | 0.579 | +0.042 | 7.1% | +6.4 pts |
| | b merged | 0.705 | 0.659 | +0.046 | 7.8% | +6.2 pts |
| Last pick | a live | 0.632 | 0.579 | +0.054 | 7.8% | +6.3 pts |
| | b merged | 0.705 | 0.650 | **+0.055** | 7.9% | **+8.4 pts** |
| Blind (Diamond, Gold, Silver) | a live | 0.628 | 0.589 | +0.039 | 7.3% | +10.0 pts |
| | b merged | 0.652 | 0.603 | +0.049 | 4.5% | +9.0 pts |
| Open | e popularity | 0.887 | 0.880 | +0.007 | 32% | +2.6 pts |

Top-3 lift is P(win | the actual pick was in the blend's top 3) − P(win | it was not).

- **Among snake seats, the last pick is where suggestions separate winners most.** On the merged stats, the percentile gap is +5.5 points at the last pick, against +4.9 on blind boards and +4.6 in open seats. A pick from the top 3 wins 8.4 points more often at the last pick, against 6.2 in open seats (blind boards: +9.0, on a smaller top-3 share). The last picker sees the whole enemy comp, so matchup information is most usable there.
- **Fitted stage weights.** On the fit boards, the stage-weight fit put the model at 0.39 in open seats and 0.57 at the last pick:

  | Group | model | synergy | counter | role | exposure | response | map |
  |---|---|---|---|---|---|---|---|
  | Open | .39 | .15 | .11 | .10 | .08 | .12 | .05 |
  | Last | .57 | .19 | .11 | .10 | — | — | .03 |

  Read plainly: lean harder on the model as the board fills, and lean least on raw map rate. But this reweighting ranks no better than `DEFAULT_WEIGHTS` on new games: c−b and f−b are within ±0.002. The weights are also weakly identified, and an all-snake-board refit gives materially different ones. At this sample size, **how the signals are weighted by stage does not matter; what data feeds them does.**
- **Popularity is not quality.** Players overwhelmingly take popular brawlers: in open seats, 44% of picks are in popularity's top 5. But popularity barely separates winners from losers (+0.7 points). It ranks winning drafts *worse* than every blend (e−a = −0.069).
- **The blend ≈ the model.** On merged stats, `DEFAULT_WEIGHTS` (b) and the model marginal alone (d) are within 0.001 AUC. This continues the August trend in [`docs/model-evaluation.md`](../../docs/model-evaluation.md). It is a finding, not acted on here.

## Caveats

- **Observational.** Better players also draft better. Every arm faces the same confound, so only comparisons between arms are meaningful.
- **Holdout reuse.** Six arms share one holdout, so the CIs are somewhat optimistic. b−a clears zero by a wide margin. c−b is centred on zero.
- **Disclosures** are in DESIGN v3:
  - the fit phase saw the test label marginal
  - the fit-window arm (a) was degenerate
  - supplemental mixes in blind boards, where b = c = f by construction
- **Production archive factor.** The production live artifact carries no `ts_max` until the home exporter runs this code. Until then the archive merges at factor 1.0 (the test used 0.862). Rates barely move, since the archive is ≥ 99.8% of games either way. `/api/health` shows `live_ts_max: 0` while this holds.

## What ships, what doesn't

**Ships**
- The archive stats artifact (`stats_archive.json.gz`, Release `data-latest`) and the API-side merge (`ARCHIVE_STATS_URL`).
- `/api/health` fields: `stats_sources`, `archive_factor`, `live_ts_max`, `stats_archive`.
- Request fields `blind` and `we_pick_first`.
- Dormant `exposure`/`response`, with a bounded draftability cache.
- Frontend wiring. SAFE/ANS stay hidden while the API returns null. ROLE shows the blend's confidence-scaled value and hides when flat.
- Copy crediting the archive (Eli Fried, MIT).

**Does not ship**
- `engine/stage_weights.json`.

  Re-enabling stage weights needs three things:
  1. a **new** holdout, because this one is spent
  2. (c) beating (b) with a lower bound above zero
  3. re-centring `response` and `exposure` against a reference that does not depend on the candidate set

  On their current shape, `response` sits below 0.5 for nearly every pick, mean 0.41, because it is a soft minimum, and `exposure` leans low too. So SAFE/ANS would read "their best answers hurt it" almost everywhere.
- **Ban counter value** (the design's §3 bans item): deferred, as in v2.

## Reproduce

```bash
PYTHONPATH="<worktree>/backend" "<repo>/.venv/bin/python" \
  "<worktree>/research_notes/Archive-fed signals/eval_draft_quality.py" --phase fit   # refuses: frozen
PYTHONPATH="<worktree>/backend" "<repo>/.venv/bin/python" \
  "<worktree>/research_notes/Archive-fed signals/eval_draft_quality.py" --phase test  # refuses: scored once
```

The inputs are byte-identical copies in `data/processed/archive-signals/inputs/`, outside git. The outputs are `fit_results.json` and `test_results.json` in `data/processed/archive-signals/`. Both commands now refuse to run, by design. A rerun needs a new `--out` (fit) or a new pre-registration and holdout (test).
