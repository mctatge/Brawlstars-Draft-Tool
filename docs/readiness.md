# Readiness: what an under-leveled brawler actually costs

Since the November 2026 Ranked refresh every bracket requires Power 11. The power-deficit
estimates below describe matches played under the earlier rules. Current recommendations
use the eligibility gate before scoring, and still account for missing items on eligible
copies. [Supercell's Ranked rules](https://support.supercell.com/brawl-stars/en/articles/intro-to-ranked.html)

The served win rates are Power 11 win rates. 97.3% of collected player-slots are Power 11, so
`map_winrate` and the model's marginal both describe a maxed brawler with a full loadout. Scoring
a Power 9 brawler off that table is unmeasured extrapolation.

`engine/mastery.py` used to assert the opposite — *"the dataset's win rates already fold real power
in"* — and excluded power from the mastery score on that basis. This document is the measurement
that retired that claim.

**Owner:** `backend/bsdraft/data/readiness_build.py` (home-only, numpy) →
`backend/scripts/export_readiness.py` → `data/reference/readiness.json` (checked in, stdlib-loadable).

**Buffy availability:** `data/reference/buffies.json` (curated from official release notes). The
live player roster supplies ownership; the reference file supplies whether those three gameplay
Buffies actually exist for that brawler.

```bash
PYTHONPATH=backend python backend/scripts/export_readiness.py
```

Two full passes over `data/raw/matches.jsonl`; multi-minute. Nothing on the serve path imports the
build module — the serve side reads only the small JSON artifact.

---

## Why the obvious estimator is wrong

Three estimators, on the same corpus, in increasing order of trustworthiness:

| Estimator | Power 9 result | What's wrong with it |
| --- | --- | --- |
| Naive cross-player | ≈ −16 pp | Players who bring a Power 9 brawler into a Diamond lobby are *worse players*. Most of this is skill, not power. |
| Within-player | −8.1 pp | Better — the player is their own control — but brawler choice still rides along: which brawlers you happen to leave under-leveled is not random. |
| **Within-player, residualized** | **−9.4 pp** | Ships. Outcomes are residualized against an all-Power-11 population table before contrasting, so brawler choice and bracket are removed first. |

The gap between the first row and the last is the entire reason this needed a real design. Anyone
re-deriving this number and getting −16 has measured matchmaking, not power.

Note the residualized estimate is *larger* than the un-residualized one, not smaller. Players bring
their under-leveled brawlers out on better-than-average picks, which had been masking part of the
deficit — the confound was working in the flattering direction.

## The design

**Unit of observation.** One player-slot in one decided ranked 3v3.

**Clean lobbies only.** An appearance counts only when all five *other* players are Power 11, so the
sole power anomaly on the board is the slot being measured. Two under-leveled players in one lobby
would otherwise contaminate each other's contrast.

**Strata = (player tag × Ranked bracket).** The player is their own control: their under-11
appearances are contrasted against *their own* Power 11 appearances. Skill cancels within the
stratum. Bracket enters the key because a player crosses brackets within a season.

**Residualized outcome.** Each appearance contributes `won − p_pop(brawler, bracket)`, where
`p_pop` is built in a separate first pass **from all-Power-11 lobbies only** (smoothed with 50
pseudo-games, backing off to the brawler's all-bracket rate, then 0.5). Building the baseline at
full power is deliberate: letting sub-11 games into it would drag the reference toward the effect
being estimated.

**Per-player cap.** A player contributes at most 30 appearances to any one (stratum, arm), so a
grinder cannot dominate a pool.

**Combine.** Mantel-Haenszel over strata present in *both* arms, weight `n_t·n_c/(n_t+n_c)`.

**Standard error.** A robust across-stratum weighted-mean SE, not a binomial formula — the outcomes
are residuals in [−1, 1] rather than 0/1, and both the residualization and the cap break the
binomial assumption. The across-stratum spread absorbs all of it.

## The placebo is a gate, not a footnote

Relabel a random half of all-Power-11 clean appearances as "treated" and run the identical
pipeline. Everything is held fixed except the thing being tested, so a design that manufactures an
effect shows it here.

`export_readiness.py` **refuses to write the artifact** when `|placebo RD| > 0.005`, when the
deficit is not monotone in power, or when Power 9 misses the strata / |z| bars. `--force` writes
anyway and stamps `"forced": true` into the artifact so a reader can see the gate was overridden.

The per-level `shippable` bar (≥200 paired strata **and** |z| ≥ 3) does real work, and the sub-9
bucket is the standing demonstration: it reports an absurd risk difference — around −100 points, on
*two* strata — because a residualized difference of means lives in [−2, 2] and two observations
constrain nothing. It is correctly never shipped, and Power ≤ 8 inherits Power 9's constant
instead. Treat a wild `le8` line in the report as the gate working, not as a finding.

## The shipping rule

The constant shipped is not the point estimate. It is the magnitude shaved by a safety margin and
floored to a **0.5-point grid** (`_ship_value`).

The margin is `max(2 · se, methodology_margin)` — whichever uncertainty dominates governs. On this
corpus that is emphatically **not** the sampling error. Four specifications of this estimator have
returned:

| Specification | Power 9 | Power 10 | Placebo | Placebo strata |
| --- | --- | --- | --- | --- |
| Replication A | −7.5 | −3.3 | −0.10 | — |
| Replication B | −9.9 | −6.2 | −0.01 | 8,284 |
| Within-player, no residualization | −8.1 | −4.0 | +0.07 | 897,188 |
| **Ships** (residualized) | **−9.4** | **−5.9** | **+0.07** | 993,149 |

All four agree on sign, ordering and magnitude class, and every placebo is clean. The ~2.4-point
spread is driven by stratum, cap and residualization choices — it is **methodological**, not
sampling. A single run's SE is ~0.45 points, so keying the haircut to the SE alone would absorb
about a fifth of the uncertainty it claims to cover. `methodology_margin` (1.5 points) names the
real quantity in the units it lives in; the SE term takes over only when a future rebuild is thin
enough for sampling error to dominate.

Applied to the shipping run: Power 9 is `9.4 − 1.5 = 7.9` → **0.075**, Power 10 is
`5.9 − 1.5 = 4.4` → **0.040**.

Direction of the error is deliberate: under-claiming a real effect is recoverable, because the
number rises the next time this runs. Over-claiming re-creates the over-personalization that the
2026-08-17 de-weighting was fighting.

## Artifact schema

```jsonc
{
  "schema": 1,
  "meta": {
    "built_ts": 1755749000,
    "newest_match_ts": 1755739000,   // stale rebuild detector — see below
    "matches": 1425659,
    "clean_appearances": 7626490,
    "power_hist": {"11": 8272654, "10": 123500, "9": 106250},   // 97.30 / 1.45 / 1.25 %
    "params": { /* DEFAULTS, so retuning needs no code change */ }
  },
  "placebo": {"rd": 0.0007, "se": 0.0004, "z": 1.68, "tol": 0.005, "ok": true},
  "levels": {
    "9":  {"rd": -0.0944, "se": 0.0045, "z": -21.07, "n_strata": 12526,
           "ship": 0.075, "shippable": true},
    "10": { /* rd -0.0587, ship 0.040 */ },
    "le8": { /* reported, never shipped as its own constant */ }
  },
  "monotone": true,
  "power_deficit": {"11": 0.0, "10": 0.040, "9": 0.075, "8": 0.075, /* ...1..8 */},
  "ok": true
}
```

`power_deficit` is the only key the serve path needs: **magnitude in win-rate points, subtracted**
from the base score. Power ≤ 8 inherits Power 9's constant — it is 0.005% of slots and below the
Ranked floor in every bracket, so it is unfieldable rather than merely weak.

### `newest_match_ts` is the stale-rebuild detector

The crawler has a documented silent-stall mode: an IP-lock 403 logs "+5000 matches" while
`matches.jsonl` is frozen. A rebuild against a stalled crawler would look completely healthy —
same match count, same estimates, passing placebo. Compare `newest_match_ts` against wall-clock
before trusting a re-derived constant.

## How the constant reaches a score

`engine/readiness.py` is the pure-stdlib serve-side reader. It never imports the numpy estimator
above; it loads `readiness.json` if present and falls back to the code defaults if not, so a
missing artifact degrades rather than erroring a request.

The fusion in `engine/scoring.py` is now two stages instead of one:

$$\text{base} = \frac{\sum_{k \in A} w_k v_k}{\sum_{k \in A} w_k}, \qquad
\text{score} = \operatorname{clamp}_{[0,1]}\big(\text{base} - \Delta_{\text{ready}} + \Delta_{\text{items}} + \Delta_{\text{hist}}\big)$$

with $A$ the five ablation-tuned objective signals. `base_score` therefore does not depend on
whether a roster is loaded, which is what makes the two blind-pick columns comparable — previously
the personalized read renormalized over a larger denominator and printed a higher number for the
same board.

| Adjustment | Cap | Provenance |
| --- | --- | --- |
| `readiness` | 0.12 | **measured** (power) + **estimated** (loadout and Buffies) + **unpriced** (hypercharge) |
| `item_edge` | 0.05 | measured — inert, the table does not exist |
| `history_edge` | 0.02 | shrinkage **fitted** ([below](#personal-history)); the cap is a product knob |

Two sizing rules hold the labels honest, both pinned by tests:

- **No declared prior outranks a measurement.** A missing Buffy is 0.010; even the complete
  three-Buffy package (0.030) and the largest ordinary-loadout prior (a missing star power,
  0.021) sit below the smallest non-zero measured deficit (Power 10, 0.040).
- **The unvalidated knob stays well under the measured one.** `HISTORY_CAP` is 0.02 against a
  Power 9 deficit of 0.075. A personal win rate is confounded with when you played, who you queued
  with, and meta drift since; a power level is not.

### Two traps worth knowing about

**Gear slots are power-gated.** Ranked opens the two gear slots at Power 8 and Power 10, so a
Power 9 copy has exactly one. Charging it for an empty second slot would bill the same shortfall
twice — once as power, once as a missing gear. `Fielded.gear_slots` charges only for slots the
power level has actually unlocked.

**Buffy ownership is not Buffy availability.** The player endpoint returns the same all-false
`buffies` object for a player who owns none and for a brawler whose Buffies do not exist. The scorer
therefore interprets those booleans only for ids in the cumulative `buffies.json` policy. Missing,
partial, or old-schema ownership remains unknown and neutral; an explicit `false` on an available
slot is a 0.010 estimated deficit. A Hyper Buffy is still shown below Power 11, but is not priced
until the copy can field Hypercharge, so the measured power penalty is not charged twice. The
newer cosmetic Buffy never enters the policy or scoring.

**The player's overall win rate is a header fact, not a per-pick adjustment.** A difference-in-
differences that nets a player's global rate out of each brawler's edge looks principled and is
useless: the term is a per-player constant, so it shifts every candidate identically and cannot
reorder anything. All it does is move the level — on a 40%-overall account it silently added ~5.5
points to every row. `PersonalStats.overall_rate()` exists for display; scoring deliberately does
not call it.

## Personal history

`history_edge` is the player's own win rate on the candidate minus the population rate on the
drafted map, capped at `HISTORY_CAP`. The cap is a product decision; the shrinkage under it is
fitted. With $w, g$ the player's recency-weighted wins and games on the brawler (pooled across
maps) and $p$ the population rate on this map:

$$\hat p = \frac{w + \kappa\,p}{g + \kappa}, \qquad
\Delta_{\text{hist}} = \operatorname{clip}_{\pm 0.02}\big(\hat p - p\big)
= \operatorname{clip}_{\pm 0.02}\!\Big(\tfrac{g}{g+\kappa}\big(\tfrac{w}{g} - p\big)\Big),
\qquad \kappa = 50$$

$\kappa$ (`personal.PERSONAL_PRIOR`) comes from `backend/scripts/calibrate_personal_prior.py`: split
every (player, brawler) record by alternate calendar days, shrink one half with $\kappa$, score it
against the other half's outcomes. Days, not games, because one Ranked set's games share a matchup —
consecutive-game outcomes agree ~60% of the time, not 50% — and a game-level split leaks that into
both halves. On the 2026-11-11 era (244k matches, 21.9k records with games in both halves), loss
relative to ignoring personal history:

| Design | Loss vs. no personal signal |
| --- | --- |
| Old: $\kappa = 20$ (the population tables' `PRIOR`) + per-map split shrunk toward the all-maps record | **+33.1** (worse than nothing) |
| $\kappa = 20$, pooled across maps | +6.1 (worse than nothing) |
| $\kappa = 40 / 50 / 60$, pooled | −30.5 / **−30.9** / −29.5 |
| $\kappa = 40$ + per-map split, $\kappa_{\text{map}} = 20 \to \infty$ | −14.5 → −30.5 (the split never helps) |

Bootstrap over players puts $\kappa^*$ at 40 / 50 / 60 (5 / 50 / 95%). The implied spread of true
per-player brawler rates is $\tau \approx 6$–$10$ points, wider than intuition suggests, so personal
history is a real signal; it was the prior and the double-counted map level that made it noise.

What moved: a 2-0 set on El Primo (Pinball Dreams, 2026-12-05) used to earn the full +2.0 and float
it over a meta pick 3.8 points better; under the fit, a first-ever 2-0 on a 55% brawler reaches
+1.7, and that account's 5-3 El Primo record +0.9. `confidence` ($g/(g+\kappa)$) also fades the
readiness deficit, so it now fades by the same share of the estimate the record actually carries.

Re-run the script after a big change in data volume; it streams the current era of `matches.jsonl`.

## What this does not measure

**Buffy effect size.** Availability and account ownership are known, but battle logs do not say
which Buffy-powered ability was present in a match. The 0.010-per-slot value is therefore a
declared, equal prior—not a Gus-specific or item-specific win-rate estimate. It is deliberately
small enough that all three missing Buffies together remain below the measured Power 10 effect.
The recommendation response exposes each line as `estimated`, and a future ownership-linked
estimator can replace the prior without changing the wire shape.

*Coverage audit, 2026-12-05: no game in the data has a known Buffy state, so the effect cannot be
measured.* `profiles.jsonl` holds one 500-player batch from 2026-09-13. That batch predates the
`bf` field, and nothing collects profiles on a schedule. The current balance era (from 2026-11-11)
has 244,734 ranked matches and 864,655 appearances on Buffy brawlers by 392,806 players. None of
them can be joined to Buffy ownership. Measuring the effect would take four things:

- **Scheduled profiles with a fetch time on each row.** Today every row of a run carries the run's
  start time. Ownership must be observed live, so each day without profiles cannot be recovered.
- **One-sided classification.** Buffies are never lost. A slot owned at fetch time $t$ was owned in
  every later game, and a slot missing at $t$ was missing in every earlier game. Only those games
  enter the estimate; the rest stay unknown.
- **The power design unchanged:** strata = player × bracket, residualized outcomes, a per-arm cap,
  Mantel-Haenszel weights and the placebo gate. Treated appearances have $k \ge 1$ known-missing
  slots; controls are the same player's Buffy-brawler games with every slot known to be owned.
- **Enough strata.** SE scales like the power run's, which was 0.45 points on 12.5k paired strata.
  A 1-point effect therefore needs about 23k paired strata to clear $|z| \ge 3$. This era has only
  31,163 players with five or more Buffy-brawler games and 10,968 with ten or more, before requiring
  both arms. Even profiling every one of them would probably fall short within a single era.

The shipping rule creates an asymmetry. With `methodology_margin` at 1.5 points, a measured
per-slot effect below 1.5 points ships as **0.0**. The declared 0.010 prior gets no such haircut,
so it bills more than a measurement of the same size would be allowed to. A measurement can replace
the prior only after the margin is derived again from replications of the Buffy estimator.

**Hypercharge.** Battle logs carry no hypercharge field — an appearance is
`{tag, brawler_id, brawler_name, power, trophies}` — so no estimator exists on data in hand. It
ships displayed-and-unpriced. `collect/profiles.py` now records `hc`, tri-state `bf`, and `ht` per
brawler because Hypercharge/Buffy ownership is only observable *live*: those contrasts can never
be reconstructed from the match log retroactively, so every un-profiled day is unrecoverable.

**Per-map or per-mode slices.** The strata key has no map component and the effect is estimated
globally. Power is a stat multiplier, not a matchup property, so a global constant is the right
shape; a per-map slice would also thin the already-thin sub-11 tail past usefulness.

**Item ownership.** Handled separately — see [item-winrate.md](item-winrate.md). Note that table
has never been built (no `profiles.jsonl`, no `ITEMSTATS_URL`), so it currently contributes nothing
anywhere.

## Related

- [MODEL_CARD.md](MODEL_CARD.md) — the model conditions on brawler ids, map and mode only; power is
  collected and then dropped in feature construction.
- [model-evaluation.md](model-evaluation.md) — the held-out ablation behind the five objective
  weights. Readiness sits *outside* that blend as an additive post-adjustment and makes no accuracy
  claim about those five.
- [item-winrate.md](item-winrate.md) — the other half of "how built is this brawler".
