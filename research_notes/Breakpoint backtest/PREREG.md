# Breakpoint backtest: pre-registration (2026-12-21, written before any outcome was computed)

**Question.** When a patch changes a brawler's main-attack damage or max health, does the
discrete *shots-to-kill* change predict its win-rate shift better than the smooth percent change?
If yes, a mechanics layer can price numeric patch tweaks analytically, without a simulator.

## Data
- `data/raw/matches.jsonl`, `queue_type == soloRanked`, deduped by `match_key`.
- Units: the 33 (patch, brawler) rows in `changes.json`, fixed before outcomes were looked at.
- Patch days (UTC): 06-30, 07-08, 08-04, 09-01, 09-16, 11-03, 11-11 (wiki history dates
  for the main updates; maintenance-section titles for the rest).
- Windows: pre = [t-7d, t); post = [t+1d, t+8d), both clipped so they never contain another
  patch day (pre starts no earlier than previous patch +1d; post ends at the next patch day).
- Outcome: dWR = WR_post - WR_pre in points, mirror games excluded; SE from the two binomials.
  A unit needs >= 200 games in each window or it is dropped (reported).

## Kit numbers
- Health H and damage per attack D from the wiki infobox (cache 2026-12-08), rolled back through
  the later rows of `changes.json` to the state just before each patch.
- D = per-projectile damage x projectile count (first integer of AttackBullets, default 1). If the
  second attack field is labelled max/max-range, use it. Attacks labelled "per second" or with
  >= 20 bullets are continuous: they are left out of shots-to-kill sums (weights renormalized).
  Brawlers with no parsable infobox are left out the same way.
- STK(attacker a, defender d) = ceil(H_d / D_a). All values at base power; ranked is P11 vs P11,
  so the ratio is unchanged.

## Predictors (signed so + = stronger for the unit's brawler)
- x_smooth = ln(D'/D) + ln(H'/H) over the unit's changed stats.
- x_bp = sum_j w_j ln(STK_ij / STK'_ij)  (own damage change)
       + sum_j w_j ln(STK'_ji / STK_ji)  (own health change),
  w_j = global soloRanked pick share in the pre window, renormalized over brawlers with usable D/H.

## Tests
- **H1 (sanity, gate for reading H2):** weighted (1/SE^2) regression dWR ~ x_smooth, slope > 0,
  one-sided p < 0.05. If H1 fails, patch effects are not measurable at this resolution and H2 is
  read as uninformative, not as a refutation.
- **H2 (primary):** dWR ~ a + b x_smooth + c x_bp (same weights). PASS iff c > 0 and one-sided
  permutation p < 0.05 (10,000 shuffles of x_bp's residual on x_smooth among units, x_smooth fixed).
- Robustness (reported, not part of pass/fail): leave-one-patch-out sign of c; horse race of
  weighted correlation of dWR with x_smooth vs x_bp.

## Known weaknesses (accepted in advance)
- Most units have other same-patch changes (gadgets, reload, Super). They add noise to both predictors.
- Full-hit D overstates real hits for spread attacks; one STK per matchup ignores healing, shields, gears.
- ~33 units, 7-day windows: low power. A FAIL is weak evidence against breakpoints, not proof.
