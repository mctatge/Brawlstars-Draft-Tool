# Post-fix challenger vs live model — 2026-12-01

Challenger: `WinProbNet` (production config, class synergy, p_full 0.70) trained on 4,414,901 solo Ranked **sets** played after the Nov 12 Wendy fix (archive in `data/raw/ranked-balance-2026-12-01/since-wendy-fix/`). Live model: release asset 813507345 (published 2026-11-30 16:33 UTC), whose current-era training had 4,968 labeled games.

Holdout: games played after the live model was published, none in either training set. Primary = next 10,000 home-crawler rows (6,224 games / 2,483 reconstructed Mythic+ sets). Supplemental = player-log + club games from lobbies not in the primary (2,346 / 702). Bootstrap = 1,000 paired resamples by six-player lobby.

| Holdout, board | Live AUC | Challenger AUC | Live acc | Challenger acc | Log loss | Calibration error |
|---|---:|---:|---:|---:|---|---|
| Primary games, 3v3 | 0.540 | **0.607** | 52.2% | **57.4%** | 0.715 → 0.679 | 0.093 → 0.036 |
| Primary sets, 3v3 | 0.558 | **0.636** | 53.2% | **59.3%** | 0.705 → 0.665 | 0.083 → 0.018 |
| Supplemental games, 3v3 | 0.537 | **0.626** | 52.9% | **58.4%** | 0.717 → 0.671 | 0.082 → 0.033 |
| Supplemental sets, 3v3 | 0.544 | **0.664** | 54.0% | **61.0%** | 0.713 → 0.653 | 0.072 → 0.037 |

All primary-holdout differences (3v3, 2v2, 1v1; games and sets) have 95% intervals excluding zero. Supplemental 1v1 games and some supplemental calibration intervals cross zero. Challenger wins in all six modes (largest: Brawl Ball 0.519 → 0.639, Hot Zone 0.571 → 0.653; smallest: Heist 0.577 → 0.585). Set↔round conversion (independent-rounds assumption) leaves the gap intact: primary dAUC +0.063 [0.044, 0.084] on games, +0.078 [0.052, 0.106] on sets.

## Caveats
- The challenger predicts **set** winners; the live model and the UI treat output as one game. Publishing it as-is would make the displayed % mean "win the best-of-three".
- The archive has no bans or pick order and is sampled toward a target rank range.
- MPS training is not bit-deterministic: Codex's killed run chose 5 epochs, the completed rerun chose 3 (validation loss 0.6559 vs 0.6558).
- The set model was not published; the per-game model below was.

Full numbers: `data/processed/post-fix-comparison/comparison.json`, `comparison_supplemental.json`. Training log: `challenger-training.json`.

## Per-game model — published 2026-12-02 00:22 UTC

The set challenger predicts best-of-three winners, so the published model was retrained on **games**: `prepare_games.py` expands every decided Ranked set since the live era start (Nov 11, `2026-11-11`) into one row per decisive round. Output: 11,482,633 games from 4,973,878 sets (11,272,438 train / 210,195 validation). Training ran `train_challenger.py --start-ts 1794355200 --era-id 2026-11-11 --unit ranked_game`. It chose 8 epochs (mixed validation log loss 0.6695), export parity was 7.4e-8, and the model passes the API's `validate_current_era` check.

| Holdout, 3v3 | Live AUC | Set model | **Game model** | Live acc | Game acc | Game ECE |
|---|---:|---:|---:|---:|---:|---:|
| Primary games | 0.540 | 0.607 | **0.612** | 52.2% | **58.3%** | 0.093 → 0.011 |
| Primary sets | 0.558 | 0.636 | **0.643** | 53.2% | **61.0%** | 0.083 → 0.025 |
| Supplemental games | 0.537 | 0.626 | **0.623** | 52.9% | **58.4%** | 0.082 → 0.018 |
| Supplemental sets | 0.544 | 0.664 | **0.656** | 54.0% | **61.5%** | 0.072 → 0.030 |

Primary games, 3v3, game model minus live, 95% interval: dAUC +0.053 to +0.091, log loss −0.050 to −0.032. The model beats live in every mode (Bounty 0.509 → 0.577, Brawl Ball 0.519 → 0.643, Gem Grab 0.543 → 0.601, Heist 0.577 → 0.591, Hot Zone 0.571 → 0.657, Knockout 0.519 → 0.601). Supplemental 1v1 game intervals cross zero.

Published `winprob.npz` sha256 `f746d4e9…498d` to release `data-latest`. Rollback: copy `data/processed/post-fix-comparison/incumbent.npz` (sha `a0bc5aaf…`, the previous live model) to `data/processed/winprob.npz` and run `PYTHONPATH=backend python -m bsdraft.collect.publish --only-model`. The September git-tracked local copy is saved as `winprob.local-pre-2026-12-01.npz`. Results: `games/comparison.json`, `games/comparison_supplemental.json`, `games/challenger-training.json`.

**Open risk.** `.github/workflows/retrain-model.yml` runs `train.py`, whose regression gate compares against `data/processed/winprob.pt`. That file is not in git or in the release, so the gate is skipped on CI. A drift-triggered retrain there would train on the small home-crawler set and overwrite this model unchecked.
