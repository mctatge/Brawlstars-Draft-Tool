# Reply-aware open seats — fresh-holdout re-test (pre-registered 2026-12-06)

## Question

PR #63 switched on `exposure` and `response` for open snake seats (our picks with an enemy pick
still to come), with the 2026-12-02 fitted open-seat weights renormalized to counter 0. It shipped
on a neutral 12-02 result (ΔAUC −0.0008, 95% [−0.0051, +0.0033]) and was reverted in #64 under the
rule that a change ships only if it measurably helps. Does it beat the current blend on drafts
it has never seen?

## Arms (same model, same stats)

- **b — current production.** `DEFAULT_WEIGHTS` (map .25, model .40, counter 0, synergy .05,
  role .10) on every seat.
- **c — PR #63.** Open seats: map .052, model .435, counter 0, synergy .173, role .113,
  exposure .092, response .135, signals re-centred per board as #63 served them. Last pick and
  blind pick: `DEFAULT_WEIGHTS`. The enemy pool is #63's `enemy_pool_for` rule (pickable, unused,
  data-backed on the global table).
- **d — model alone** (guard). **a** (crawler-only stats) and **e** (popularity) are computed by
  the harness and reported only.

Model: the published archive model `f746d4e9…` (trained through 2026-11-26), the model production
serves. Stats: crawler rows 2026-11-11 → 2026-12-02 00:00Z minus every test lobby, merged with
the 11.5M-game archive exactly as production merges it.

## Data

- Fresh window: games with 2026-12-02 00:00Z < ts ≤ 2026-12-07 00:00Z from `data/raw/matches.jsonl`
  (all `soloRanked`). Every 12-02 holdout game ended by 2026-12-01 22:31Z.
- Lobbies (six-tag sets) with any game in the 12-02 fit or test window (2026-11-26 → 12-02) are
  dropped, so no board shares players-as-a-lobby with what the weights were fit or judged on.
- Boards are the 12-02 harness's lobby-boards (all rounds of one draft grouped, majority label,
  ties dropped), each scored over all 72 snake orders: D = winner's expected pick percentile minus
  the loser's. Score = AUC of D.
- Scored: a deterministic sample of **12,000 boards** (sha256 of salt + board id, lowest first),
  fixed before any scoring. 4.3× the 12-02 primary holdout, so the CI half-width should be ≈0.002.

## Gate (decided before scoring)

Primary population: **snake boards** (Mythic and above). Blind boards score identically in b and c
by construction (no snake position, so no reply signals), so they can only dilute the contrast.

1. **Ship** iff the paired lobby-bootstrap (1,000 reps) 95% interval of AUC(c) − AUC(b) on snake
   boards has its **lower bound > 0**, and
2. guard: AUC(c) − AUC(d) ≥ −0.005 on snake boards.

Anything else — including a positive point estimate whose interval crosses zero — is a no-ship,
and the weights stay off. All-board AUCs, b − d and b − a are reported, never gating. The holdout
is scored once (`retest.py score` refuses if results exist).

## Amendment v2 (2026-12-06, after `build`, before any scoring)

The build found 152,386 fresh boards, 62% of them blind (Diamond and below; the crawler now reaches
far more low-rank games than the 12-02 holdout did). The 12,000-board sample therefore held only
4,555 snake boards, short of the ≈0.002 precision the sample size was chosen for. Since b and c
score blind boards identically by construction, the sample is now **12,000 snake boards** (same
salt and hash order, blind boards skipped). No arm had been scored and no outcome had been read:
the build reports board counts by bracket only. The gate is unchanged. All-board AUCs are dropped
from the report (blind boards are not scored); the v1 build is kept unscored as
`data/processed/reply-aware-retest/build_v1_unscored/`.
