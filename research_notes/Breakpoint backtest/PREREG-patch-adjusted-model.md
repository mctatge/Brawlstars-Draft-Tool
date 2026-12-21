# Patch-adjusted model after an era bump: pre-registration (2026-12-21, before any prediction was made)

**Context.** After a balance-era bump the live API refuses the previous era's model
(`WinProbModel(validate_current_era=True)`) and scores from thin new-era stats until a retrain
passes its gate. Proposal: keep serving the previous era's model, shifted per brawler by the power
index for the numeric changes since its training window.

**Question.** In the first days after a patch, does the patch-adjusted previous-era model improve
game predictions over (a) today's behaviour (new-era stats only) and (b) the same model unadjusted?

## Setup
- Stale model M: trained with `train.py --min-ts 2026-09-16` on crawler games Sep 16 – Nov 2
  (1,440,913 matches; no data after Oct 19 exists), no gate, default recipe.
- Offsets: delta_b = 0.17451 * x_power_b (the slope frozen from the first 23 units, no intercept),
  clipped to ±0.05; logit offset o_b = logit(0.5 + delta_b).
  logit P_adj = logit P_M + sum_{a in A} o_a - sum_{b in B} o_b.
  Nov 3 games use the Nov 3 changes (9 brawlers); Nov 11 games use the Nov 3 + Nov 11 changes (11).
- Eval games: external archive (season 55), simulated era bumps at Nov 3 (days Nov 4–10) and
  Nov 11 (days Nov 12–13). Set expansion as in PREREG-power-index.md, plus map and mode; archive map
  names resolve to official ids via the Dec 1 snapshot's battle log, else the catalog.
- Empirical signal E for a game on day d: the team map-rate advantage (mean over team of the
  brawler's map rate, shrunk with PRIOR = 20 toward its global rate, which is shrunk toward 0.5),
  built only from post-bump games before day d. On day 1 it is 0.
- Stacks (logistic, leave-one-day-out over the 9 eval days):
  S_E = [E]  (today's behaviour);  S_0 = [E, logit P_M];  S_1 = [E, logit P_adj].

## Tests (SHIP iff P1 and P2)
- **P1:** mean log loss S_1 < S_E, one-sided p < 0.05 by cluster bootstrap over UTC hours (2,000 resamples).
- **P2:** mean log loss S_1 < S_0, same test. (The offsets themselves must help, not just keeping the model.)
- Reported: raw log loss of P_adj vs P_M with no stacking; each patch separately; games containing a changed brawler.

## Known weaknesses
- The stale model is crawler-trained (all ranks); eval games are archive games (Diamond III+).
- The Ranked Refresh and two patches inside 9 days; only 2 eval days after Nov 11.
- Most games contain no changed brawler, so P2's effect is diluted by design.
