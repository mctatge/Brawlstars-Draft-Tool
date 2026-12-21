# Power-index follow-up: results (2026-12-21)

Pre-registration: [PREREG-power-index.md](PREREG-power-index.md), written before the November data was
downloaded. Per-unit numbers: [power_results.json](power_results.json). Code: `code/archive_games.py`, `code/power_test.py`.
Data: EliF77/brawlstars-ranked @ `7779ecf`, `season=season55/data.parquet` (sha256 `bd25b965…`, the same
file as the Dec 1 snapshot's source). Season 54 was downloaded too (`790b4049…`) but has no sets in the window.
Both were kept only in the session scratchpad; re-fetch by commit + sha256.

## Verdict: PASS

The frozen model is dWR = 0.383 + 17.451 × [ln(D'/D) + ln(H'/H) + ln(R/R')]. It was fit on the first test's 23 units and never refit.
On 14 changes it had never seen:

| Test | Result | Rule | Outcome |
|---|---|---|---|
| P1: beats "no change" | weighted MSE 35.7 vs 49.9 (unweighted 14.1 vs 23.5), sign-flip p = 0.001 | p < 0.05 | PASS |
| P2: slope on fresh units | +41.3 pp per log-unit, perm p = 0.032 | > 0, p < 0.05 | PASS |

Robustness (not pre-registered): P1 still holds without Shade (p = 0.003), without Shade and Chuck (p = 0.006),
unweighted (p = 0.005), and on November only (p = 0.001). Direction matched in 12 of 14 units.

| Unit | dWR (pp) | predicted |
|---|---|---|
| 11-03 Shade hp −8% | **−12.9** ± 0.1 | −1.1 |
| 11-03 Chuck reload −10% | +6.2 ± 0.3 | +2.2 |
| 11-03 Hank hp +9% | +5.4 ± 0.5 | +1.9 |
| 11-11 Wendy dmg −20% | −5.0 ± 0.4 | −3.5 |
| 11-11 Amber dmg −14% | −4.8 ± 0.2 | −2.3 |
| 11-03 Shelly dmg +13% | +4.5 ± 0.4 | +2.6 |
| 11-03 Ziggy dmg +10% | +3.4 ± 0.5 | +2.1 |
| 11-03 Maisie dmg −9% | −2.7 ± 0.3 | −1.3 |
| 11-03 Squeak dmg +10% | +2.5 ± 0.2 | +2.1 |
| 06-30 Dynamike reload −13% | +1.5 ± 0.5 | +2.7 |
| 11-03 Melodie dmg +8% | +1.0 ± 0.2 | +1.8 |
| 11-03 Cosmo hp +6% | +0.5 ± 0.5 | +1.4 |
| 09-01 Clancy reload −10% | −0.1 ± 0.8 | +2.2 |
| 06-30 Tara reload −10% | −0.6 ± 0.8 | +2.2 |

## What it means
- **Direction is solid; size is off by about 2×.** Over all 37 changes (both tests), signs agree in 34 and
  the correlation is 0.77. On November the fresh slope (41) is 2.4× the frozen one (17.5): the model
  under-predicts big packages. Likely the index stands in for the whole patch, because Supercell bundles
  same-direction changes (Shade's −8% health came with Super, gadget and star-power nerfs).
  A pooled fit gives **about +2.5 pp per +10% power**, with that size varying about 2× between patches.
- **The reload term is NOT independently confirmed.** Among the 4 reload-only units, Chuck moved strongly
  (but his patch also buffed his Super), Dynamike moved partly, and Tara and Clancy did not move. The
  reload-only MSE win is Chuck.
- **Use:** a cheap post-patch prior (direction + rough size) for the days before data arrives, shrunk per
  cell as data accrues. It is not a replacement for data, and it should carry a wide error bar on magnitude.

## Caveats
November coincided with the Ranked Refresh (P11 floor at every rank). Archive games inherit the set's
final brawlers and final-game time. Wendy's Super-charge fix landed inside her post window. The archive
has no sets Nov 14–18, so the Nov 11 post window is Nov 12–13 only.
