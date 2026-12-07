# Reply-aware open seats — fresh-holdout re-test: no gain, stays off (2026-12-07)

Pre-registered in [DESIGN.md](DESIGN.md) (commits 7850014, amendment aab6f00, both pushed before
scoring). Scored once by `retest.py score`; raw output in
`data/processed/reply-aware-retest/results.json`.

## Data

12,000 snake boards (Mythic, Legendary, Masters) played 2026-12-02 → 12-06, drawn by a fixed hash
order from 58,668 fresh snake boards, each scored over all 72 snake orders: 732,000 open-seat
states. `response` was active in all of them, `exposure` in 92% (thin bracket tables leave it
off). Stats: 48,376 crawler games to 12-02 plus the 11.5M-game archive, every test lobby excluded.
Model `f746d4e9…`.

## Result

| Arm (snake boards) | AUC |
|---|---|
| a — `DEFAULT_WEIGHTS`, crawler-only stats | 0.620 |
| **b — `DEFAULT_WEIGHTS`, merged stats (production)** | **0.646** |
| c — PR #63 reply-aware open seats, merged stats | 0.645 |
| d — model alone, merged stats | 0.642 |
| e — popularity | 0.544 |

| Contrast | ΔAUC | 95% (paired lobby bootstrap) |
|---|---|---|
| **c − b (gate: lower bound > 0)** | **−0.0004** | **[−0.0024, +0.0017]** |
| c − d (guard: ≥ −0.005) | +0.0036 | [+0.0010, +0.0065] |
| b − d | +0.0040 | [+0.0012, +0.0069] |
| b − a | +0.0257 | [+0.0190, +0.0319] |

**Gate: fail. The reply-aware weights do not ship.** The re-test reproduces the 12-02 holdout
(−0.0008) with an interval half as wide. A gain larger than +0.0017 AUC is ruled out.

## What else it shows

- **Scoring for the enemy's replies does not rank winning drafts higher.** A likely reason, not
  tested here: the model is trained on partial drafts, so its marginal already reflects what the
  open slots tend to become.
- **The production blend now measurably beats the model alone** (+0.004, interval above zero). On
  12-02 they were tied (counter was then .20; it is 0 since 12-06). Which change drove it is not
  separated here.
- **The archive merge still pays.** It adds +0.026 over crawler-only stats on fresh games
  (+0.033 on 12-02).
