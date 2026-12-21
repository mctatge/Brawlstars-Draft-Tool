# Power-index follow-up: pre-registration (2026-12-21, written before the November data was downloaded)

**Question.** The exploratory finding in RESULTS.md: a smooth power index tracked patch win-rate
shifts (corr 0.88). Does that model, frozen, predict changes it has never seen better than "no change"?
If so, it is usable as the post-patch prior for numeric tweaks.

## Frozen model (fit on the 23 units of the first test, weights 1/SE^2)
x_power = ln(D'/D) + ln(H'/H) + ln(R/R')   (D damage, H health, R reload time; + = stronger)
dWR_hat = 0.383 + 17.451 * x_power        (points)
Comparison model, smooth without reload: dWR_hat = 0.116 + 11.702 * x_smooth

## Fresh units (outcomes never computed before this file)
A. November, from the external ranked-set archive (EliF77/brawlstars-ranked @ 7779ecf, seasons 54-55):
   Nov 3: Hank hp 5500→6000 · Shelly dmg 300→340 · Ziggy dmg 950→1050 · Chuck reload 2000→1800 ·
   Melodie dmg 460→500 · Shade hp 3700→3400 · Maisie dmg 1500→1360 · Cosmo hp 3400→3600 · Squeak dmg 1160→1280
   Nov 11: Wendy dmg 1000→800 · Amber dmg 2100→1800
B. Reload-only changes in the crawler era, never analysed: Tara 06-30 reload 2000→1800 ·
   Dynamike 06-30 reload 1600→1400 · Clancy 09-01 reload 2000→1800
Excluded in advance: Angelo (charge time), Surge (unload speed), Pierce/Damian (one component of an
attack), Draco/Darryl (Super only), Thunder Frogs (no pre-patch window).

## Outcomes
- Windows and the 200-game minimum exactly as PREREG.md. Patch days Nov 3 and Nov 11 (UTC).
- Group A: each set expanded to one game per decisive token of `record`, following
  `bsdraft/data/archive.py` (first-to-two, draws dropped, lone T1/T2 kept only when all six elo are
  1-12, dedupe on final-game time + six tags). Every game takes the set's final-game time and brawlers.
- Group B: `matches.jsonl` solo Ranked, as before. dWR and SE as before, mirror games excluded.

## Tests (PASS iff P1 and P2)
- **P1:** weighted MSE of the frozen power model < weighted MSE of predicting 0. One-sided sign-flip
  permutation on per-unit loss differences, p < 0.05.
- **P2:** across fresh units, weighted slope of dWR on x_power > 0, permutation p < 0.05.
- Reported, not pass/fail: power vs the smooth comparison model on the 4 reload-only units
  (Tara, Dynamike, Clancy, Chuck: the only real test of the reload term); unweighted versions; sign agreement.

## Known weaknesses
- The November update also brought the Ranked Refresh (Power 11 floor at every rank) and possibly
  a season boundary inside a window; both shift who plays.
- Wendy's Super-charge fix (Nov 12, 18:34 UTC) lands inside her post window.
- Set expansion gives earlier games in a set the final game's brawlers.
- The archive has no sets Nov 14-18, so the Nov 11 post window is effectively Nov 12-13.
- Only 4 units test the reload term at all.
