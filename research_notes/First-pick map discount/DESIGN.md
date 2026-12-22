# First-pick map discount: pre-registration (2026-12-22)

Frozen before any holdout lobby is scored for this question.

## Why

Halving the forecast's rank offsets (#103) moved Shelly on the Legendary Hideout first-pick board
only from 9th to 10th of 109. The rest of her score is the map term: a 57.0% Legendary map rate on
144 weighted games, credited at 51.9% by the opening discount from #77,
`r1 = r − max(r − .5, 0)·K/(n + K)` with K = 400.

The question: **should a thin above-even map record earn less first-pick credit than K = 400 gives it?**

## Development evidence (rank-forward blocks 1–29, Dec 12 23:10 – Dec 15 03:44 UTC, 28,715 lobbies; `dev.py`)

Forecasts use the pack shipped in #103 (sha `939c28e8…`). Played picks with an above-even record,
grouped by weighted games: the share of the recorded excess over 50% that the later result
realised (least squares), against the share K = 400 credits.

| Weighted games | Picks | Mean rate | Won | Realised share | Credited at K = 400 |
|---|---|---|---|---|---|
| < 100 | 928 | 54.3% | 52.7% | 0.65 | 0.12 |
| 100–200 | 930 | 53.5% | 52.2% | 0.65 | 0.27 |
| 200–400 | 2,173 | 53.5% | 52.0% | 0.84 | 0.43 |
| 400–800 | 5,900 | 53.5% | 51.9% | 0.75 | 0.59 |
| 800–1,600 | 7,176 | 52.5% | 51.8% | 0.82 | 0.74 |
| 1,600–3,200 | 3,229 | 52.4% | 52.7% | 0.86 | 0.84 |
| ≥ 3,200 | 71,136 | 53.2% | 53.4% | 1.05 | 0.98 |

Records like Shelly's (55–58% on under 400 games; 716 picks) won 57.7% ± 1.8, where K = 400 credits
52.1%. Log loss of `r1` on above-even picks is best near K = 60 and rises steadily with K. Opener
pair order of the production blend is flat: 0.54576 at K = 400, 0.54554 at 1,600, 0.54535 at 3,200,
0.54567 at 100.

So development does not support a stronger discount. It suggests the current one already
under-credits thin records as predictors of *played* picks. **Expected result: fail.**

**The bias that cuts the other way.** Battle logs have no pick order. A rarely picked brawler is
played by people who chose it, often late and into a board that suits it. Both its map record and
its later results carry that selection, so "thin records hold up" is true of played picks and says
nothing about recommending that brawler as an opener to someone else. This test can show that a
stronger discount does not order played picks better. It cannot show that opening Shelly is sound.

## Data

- **Holdout: blocks 29–95** as frozen by `First-pick forecast weight/holdout.py` (96,537 lobbies,
  Dec 15 03:44:55 – Dec 21 15:40:50 UTC; 96,535 supported). Map rate and games per played pick from
  #96's scored rows; forecast `p` from the halved-offset arm scored for #103, which equals the
  shipped pack to rounding.
- This is the holdout's third use (#96 weights, #103 rank offsets). Neither earlier test varied K,
  and no holdout outcome was read in choosing the arms. Nothing later is large enough yet.

## Arms (score `(.05 + .40 r1 + .25 p)/.75`, role neutral, no personalization)

| Arm | K | Role |
|---|---|---|
| **P** | 400 | production control |
| **S** | 1,600 | **primary challenger**: stronger discount |
| W | 100 | weaker discount (descriptive) |
| N | 0 | no discount (descriptive) |

## Metric and gate

- Opener pair order as in #77/#96/#103: share of the 9 winner-vs-loser pairs the arm orders
  correctly, ties half; paired difference vs P, 10,000-draw lobby bootstrap, seed 43807.
- **Gate: ship S (`FIRST_PICK_HALF_CREDIT = 1600`) only if S − P has a 95% lower bound > 0 on all
  scored holdout lobbies.** Otherwise the discount stays at 400.
- Descriptive: W, N, by-rank splits, lobbies containing a pick with under 400 weighted games, the
  realised-share table above, and log loss of `r1` on above-even picks. None can ship from this
  test. The discount was a product choice in #77 to keep thin records from leading boards;
  weakening it would need its own decision and a fresh holdout.
- Scored once.
