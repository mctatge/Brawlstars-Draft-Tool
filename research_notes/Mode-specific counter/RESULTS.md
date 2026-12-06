# Mode-specific matchup (counter) table — results (scored 2026-12-03)

**Verdict.** The mode-specific table passes the pre-registered gate ([DESIGN.md](DESIGN.md)), but
only by removing harm: inside the production blend, today's pooled counter makes rankings slightly
**worse** than no counter at all, and the mode-specific one is about equal to no counter. Given
the archive model, the matchup table adds essentially no information.

**Data.** Tables: 11,482,633 archive games (Nov 11–26). Scored on 130,253 home-crawler games
(93,950 lobbies) played after the archive model's training cutoff. Model: `f746d4e9…`, the archive
model, not the crawler-only retrain that was live on Dec 3 (see the 2026-12-03 note in the
Post-fix model comparison folder). Global table only, no rank brackets.

| Blend (DEFAULT_WEIGHTS, counter swapped) | AUC |
|---|---|
| V0 pooled counter (production) | 0.6269 |
| **V1 mode-specific counter** | **0.6275** |
| V2 pooled lift (exploratory) | 0.6275 |
| V3 mode-specific lift (exploratory) | 0.6278 |
| No counter (weight renormalized away) | 0.6276 |
| Model alone | 0.6268 |

| Paired ΔAUC, lobby-clustered bootstrap (1,000 reps) | Δ [95%] |
|---|---|
| **V1 − V0 (primary)** | **+0.0007 [+0.0005, +0.0009]** — passes (lower bound > 0) |
| V0 − no counter | −0.0007 [−0.0009, −0.0005] — the pooled counter hurts |
| V1 − no counter | −0.0000 [−0.0002, +0.0001] — neutral |
| V3 − V0 | +0.0009 [+0.0007, +0.0011] |

- **Standalone, the mode table is much better:** counter AUC 0.588 → 0.613. Biggest gains in
  Bounty (0.560 → 0.598) and Knockout (0.561 → 0.600), where pooling imports Brawl Ball / Gem Grab
  strength.
- **Conditionally it adds ~nothing.** Cross-validated logistic on [model logit, map, synergy]:
  AUC 0.6277; adding V0 0.6279 with a *negative* coefficient (−0.06); adding V1 0.6278 (+0.06);
  adding V3 0.6287 (+0.08). The model already prices matchups; the pooled table double-counts
  overall strength from the wrong modes.
- **Per mode (V1 − V0 in the blend):** Bounty +0.0017 [+0.0013, +0.0022], Knockout +0.0013
  [+0.0007, +0.0018], Brawl Ball +0.0008 [+0.0004, +0.0011]; Gem Grab, Hot Zone and Heist within
  noise.
- **On the motivating board** (Hideout, Pearl + Squeak vs Colt + Bolt, Mythic, archive model) the
  top six goes from Melodie, Damian, Bibi, Edgar, Gale, Ollie to Melodie, Bibi, Damian, Buster,
  Edgar, Janet. Still 3 tanks. CTR compresses: Bibi vs Colt 58.8 pooled → 53.3 Bounty-only
  (779 games), Damian 55.7 → 48.8 (189 games).

## Caveats

- Match-level (full 3v3), not pick-level. Result 4 in `docs/model-evaluation.md` found the last
  pick is where matchup information is most usable; a board-level test needs a fresh holdout.
- Global table only. Production scores on rank-bracket tables; mode × bracket cells would be thinner.
- 130k games give tight intervals, so "significant" here means real but very small: +0.0007 AUC.

## Reproduce

```bash
PYTHONPATH=backend .venv/bin/python "research_notes/Mode-specific counter/eval_mode_counter.py"
```

The run needs `data/processed/winprob.npz` to be sha `f746d4e9…` and the archive in
`data/raw/ranked-balance-2026-12-01`. Output: `data/processed/mode-counter/results.json`, ~4 min.
