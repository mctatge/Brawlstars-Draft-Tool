# Mode-specific matchup (counter) table — design (pre-registered 2026-12-03, before scoring)

**Question.** The `counter` signal (weight .20) reads a head-to-head win rate pooled over every
Ranked mode, so a Bounty board borrows ~97% of a tank's matchup record from other modes. Does a
mode-specific table rank real outcomes better inside the production blend?

**Data (leakage-free).**
- Tables: the pinned Ranked archive (`data/raw/ranked-balance-2026-12-01`), era start
  (1794355200) to 1795668913 inclusive — the archive model's (`winprob.npz` sha `f746d4e9…`)
  training cutoff. Built with `stats_tables.build_tables` (production smoothing PRIOR=20,
  21-day recency), global table only (no rank brackets).
- Evaluation: every home-crawler game in `data/raw/matches.jsonl` with ts > 1795668913, on a
  Ranked map of the six modes, all six brawlers known. Neither the tables nor the model saw them.
- Model term: `f746d4e9…` full-comp P(A wins) — the archive-trained model, not the Dec 3
  crawler-only retrain that is live at the time of writing (see RESULTS).

**Arms (counter table only; map/synergy/model fixed).**
- **V0 pooled** — production: all-mode cell, smoothed toward 0.5.
- **V1 mode** — the cell from that mode's games only, smoothed toward the pooled cell (PRIOR=20),
  exactly like a rank-bracket table backs off to the global one.
- V2 pooled-lift, V3 mode-lift — exploratory: the cell minus what the two brawlers' overall
  (resp. per-mode) win rates predict, in log-odds, mapped back to a rate.

**Features (antisymmetric, team-A advantage).** map = mean map-WR(A) − mean map-WR(B);
synergy = mean pair-WR(A) − mean pair-WR(B); counter = mean over the 9 cross pairs − 0.5;
model = P − 0.5. Blend = DEFAULT_WEIGHTS (.40 model / .25 map / .20 counter / .05 synergy).

**Primary endpoint.** ΔAUC (V1 − V0) of the DEFAULT_WEIGHTS blend, paired bootstrap clustered by
lobby (six player tags), 1,000 reps. **Ship-worthy only if the 95% lower bound > 0.**
Secondary (reported, not gating): standalone counter AUC per arm; cross-validated logistic on
[model logit, map, synergy, counter] with vs without counter; per-mode ΔAUC; V2/V3.
