# Breakpoint backtest: results (2026-12-21)

Pre-registration: [PREREG.md](PREREG.md) (written before outcomes). Change table: [changes.json](changes.json).
Per-unit numbers: [rows.json](rows.json). Code: [code/](code/) (extract → backtest → tests; paths point at the session scratchpad, edit to rerun).

## Verdict: FAIL. Shots-to-kill adds nothing over the smooth percent change.

| Test | Result | Pre-registered rule | Outcome |
|---|---|---|---|
| H1: dWR ~ x_smooth | +11.7 pp per log-unit (+1.1 pp per +10%), robust SE 4.4, **perm p = 0.059** | slope > 0, p < 0.05 | FAIL (narrowly) |
| H2: x_bp beyond x_smooth | c = **-17.8** (wrong sign), robust SE 14.4, perm p = 0.73 | c > 0, p < 0.05 | FAIL |
| Leave-one-patch-out c | +3.0, -33.5, -17.4, -23.3, -16.1 | (robustness) | negative in 4/5 |
| Horse race (weighted corr with dWR) | smooth +0.67, breakpoint +0.58 | (robustness) | smooth wins |

By the pre-registered rule, an H1 failure makes H2 uninformative rather than a refutation. But H2's
point estimate is the wrong sign in 4 of 5 patch drops, so there is no hidden breakpoint signal either.

**Sample.** 23 of 33 units. Dropped by the 200-game rule: all 9 November units (the home crawler
recorded no games Oct 20 – Nov 26; the local external archive covers only Nov 11–13 and Nov 19–26)
and Bolt 06-30 (0 games before the patch). The two predictors correlate at 0.95, so the test has
little leverage to tell them apart.

## What the data did show (descriptive)
- **Direction is near-certain.** Every buff moved its brawler's win rate up (17/17) and every
  Supercell-labelled nerf down (6/6), though a few moves sit inside noise (Ollie, Hank, Crow 06-30).
  Crow 06-30 is the one sign x_smooth gets wrong: more damage but less health, slower reload and
  shorter poison. Supercell filed it under Nerfs; the win rate moved -0.25 ± 0.29 pp.
- **Magnitude is not damage/health.** The big misses were driven by reload changes that neither
  predictor counted: Willow +9.9 pp (reload 2000→1800 too), Sprout +7.0 (1700→1500), Starr Nova 08-04 -5.3 (1400→1600).

## Exploratory, NOT pre-registered (do not ship on this)
Adding reload to the smooth index, x_power = ln(D'/D) + ln(H'/H) + ln(reload/reload'):
weighted corr with dWR 0.67 → **0.88**, slope +17.5 pp per log-unit (**+1.7 pp per +10% power**),
perm p = 0.0004. This was chosen after looking at the residuals, so it needs a fresh pre-registered
test: the November patches (needs season 54/55 of the external archive) or the next balance patch.

**Follow-up done the same day:** the power index passed a pre-registered out-of-sample test on 14 fresh changes. See [RESULTS-power-index.md](RESULTS-power-index.md).

## Implication for the mechanics layer
A smooth power-budget index (damage x health / reload) is the promising prior for patch deltas;
discrete breakpoint tables are not worth building on this evidence.
