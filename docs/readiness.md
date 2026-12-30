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
| `readiness` | 0.12 | **measured** (power, gear slots, Buffies) + **estimated** (star power, gadget) + **unpriced** (hypercharge) |
| `item_edge` | 0.05 | measured — inert, the table does not exist |
| `history_edge` | 0.01 | shrinkage **fitted** ([below](#personal-history)); the cap is a product knob |

Two sizing rules hold the labels honest, both pinned by tests:

- **No declared prior outranks a measurement.** The largest ordinary-loadout prior (a missing star
  power, 0.021) sits below the smallest non-zero measured power deficit (Power 10, 0.040). The
  Buffy constant is measured ([below](#buffy-effect-size)). If its block is missing or fails its
  gates, the 0.010-per-slot fallback prior takes its place, and the three-slot package (0.030) must
  then also stay below Power 10.
- **The unvalidated knob stays well under the measured one.** `HISTORY_CAP` is 0.01 against a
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
slot costs the measured per-slot deficit (0.009, [below](#buffy-effect-size)). A Hyper Buffy is
still shown below Power 11, but is not priced until the copy can field Hypercharge, so the measured
power penalty is not charged twice. The newer cosmetic Buffy never enters the policy or scoring.

**The player's overall win rate is a header fact, not a per-pick adjustment.** A difference-in-
differences that nets a player's global rate out of each brawler's edge looks principled and is
useless: the term is a per-player constant, so it shifts every candidate identically and cannot
reorder anything. All it does is move the level — on a 40%-overall account it silently added ~5.5
points to every row. `PersonalStats.overall_rate()` exists for display; scoring deliberately does
not call it.

## Personal history

`history_edge` compares the player's smoothed win rate on the candidate with its population
rate on the drafted map. The fitted rate uses recency-weighted wins $w$ and games $g$ across
maps and the population rate $p$ on the drafted map. The board shows the rate separately
from the score adjustment.

$$\hat p = \frac{w + \kappa\,p}{g + \kappa}, \qquad \kappa = 50, \qquad
s = \min\left(1,\frac{g}{20}\right), \qquad
\Delta_{\text{hist}} = \operatorname{clip}_{\pm 0.01s}\big(\hat p - p\big)$$

The ranking policy allows at most 0.05 score points per weighted game in either direction.
The one-point limit applies in full at 20 games. Smaller adjustments below the limit pass
through unchanged. The readiness discount also uses $s\,g/(g+\kappa)$ so even a neutral short
record has little effect on missing-item costs. The 20-game ramp is a product choice.
Opposite four-game streaks can move two fully built picks by at most 0.4 points relative to
one another, and two established records by at most 2. A first 2–0 on a 55% brawler raises
the displayed estimate by 1.7 points and the pick score by just 0.1.

**Why one point (2026-12-21).** The December 13 policy capped the edge at two points. On a
Legendary Flaring Phoenix opener that let one player's records (an 81% Doug over nine weighted
games, a 49.5% Edgar over 36) swing the pair 2.9 points against a 2.5-point meta gap, so Doug
led a board where no rank's meta list puts him first. Halving the cap keeps history as a
tie-breaker: it reorders picks within about two points of each other and no longer overturns a
clear meta lead. Like the December 13 change this is a product decision, not a measured gain —
on the check below the tighter cap gives up a little predictive signal.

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

**Tradeoff.** An exploratory check using crawler games from November 11 through December 6
compared map rates plus each history rule against 88,525 later player appearances from
December 7 at 01:00 through December 12 UTC. It required prior play on the brawler and at
least 100 earlier games in the map cell. In 29,053 same-player comparisons between different
brawlers with at most four weighted games each and a map gap of at least one point, the
fixed cap reversed 1,485 orderings and the December 13 ramp reversed none. Across all eligible
comparisons, the probability of ranking a later win above a loss for the same player was
53.46% with map rates alone, 53.81% under the fixed cap and 53.69% under the ramp
(ties count half). The tighter cap prioritizes stability and gives up some predictive signal
on this check. These comparisons can span different maps and repeated players. They omit
team lineups, forecasts and build effects and cannot measure the win gain from a draft choice.

Re-run the script after a big change in data volume; it streams the current era of `matches.jsonl`.

## Buffy effect size

Battle logs never say which Buffies were on the board, and ownership is only observable live. Two
estimators get around that. The first ships today. The second removes its one known bias, but it is
too noisy to pass its gates so far.

### Release difference-in-differences (shipping)

**Owner:** `backend/bsdraft/data/buffy_release.py` → `backend/scripts/export_buffy.py --method
release` → the `buffie` block of `data/reference/readiness.json`.

Each Buffy batch went live on one day, and the data shows it: the August batch's pick share jumps
from 3% to 8% on 2026-09-01. Profile today everyone who played a batch brawler both before and
after (`collect/profiles.py`, 23,864 players on 2026-12-06). For each (player, brawler):

$$\Delta = \bar r_{\text{post}} - \bar r_{\text{pre}}, \qquad r = \text{won} - p(\text{brawler},
\text{bracket}, \text{period})$$

The slope of $\Delta$ on the number of slots owned today is the effect of one slot. Who buys
Buffies, and how good they already were with that brawler, cancels inside $\Delta$. The rework that
shipped with the Buffies changed the brawler for owners and non-owners alike, so it cancels between
them. Newest 30 games per side, weight $n_{\text{pre}} n_{\text{post}} / (n_{\text{pre}} +
n_{\text{post}})$, SE clustered by player. Post-release games after the player's profile are
dropped.

| | Per owned slot | SE | z | Units |
| --- | --- | --- | --- | --- |
| **Pooled (ships)** | **+1.81 pp** | 0.44 | +4.1 | 15,231 |
| 2026-09-01 batch only | +1.87 | 0.47 | +4.0 | 13,389 |
| 2026-11-11 batch only | +1.47 | 1.15 | +1.3 | 1,842 |
| Cap 10 games per side | +1.81 | 0.44 | +4.1 | 15,231 |
| Baseline without bracket | +2.06 | 0.44 | +4.7 | 15,231 |
| *Placebo:* pre-trend, Sep batch | −0.58 | 0.79 | −0.7 | 3,334 |
| *Placebo:* pre-trend, Nov batch | −0.73 | 0.66 | −1.1 | 5,235 |
| *Placebo:* same players' non-Buffy brawlers, Sep | −0.52 | 0.50 | −1.0 | 2,977 |
| *Placebo:* same players' non-Buffy brawlers, Nov | −1.66 | 1.28 | −1.3 | 308 |

Mean change by slots owned is monotone and close to linear: −4.3, −1.6, −0.4, +1.5 points for 0,
1, 2, 3 owned. The pre-trend placebo repeats the contrast between two windows that are both before
the release. The other-brawler placebo asks whether owners were simply improving players. Both are
clean, and both lean negative, which would bias the main estimate down rather than up. A run outside
the shipping code (2026-12-06) found the effect larger, not smaller, among players with more
pre-release games on the brawler: +2.85 ± 0.85 with three or more. That is the opposite of what a
learning-curve artifact would produce. Splitting the post window at the 2026-09-16 balance patch
gives +1.77 (first two weeks) and +1.91 (after).

**Why it is a floor.** A slot missing today was missing at every earlier game, so non-owners are
classified exactly. A slot owned today may have been bought after some of those post-release
games, and ownership ramps fast: 44% of profiled November-batch copies had all three Buffies within
four weeks. Those owner games played without the Buffy pull the slope toward zero, so +1.81 is an
intent-to-treat effect, a lower bound on what a Buffy does for a copy that has it.

**What ships.** The power rule, with the margin derived from this estimator's own replications as
the 2026-12-05 audit required: $1.81 - \max(2 \times 0.44,\ 0.50) = 0.93$, floored to a 0.1-point
grid, gives **0.009 per missing slot**, labelled `measured`. The margin floor is 0.5 points; the
replication spread is 0.26. The grid is 0.1 points rather than the power constants' 0.5 because a
per-slot value near 1 point would lose up to half of itself to a half-point floor. The power
constants lose 6–12%. The constant is a floor on a floor, by design: under-claiming is recoverable,
and the panel below was built to raise it. So far it agrees with 0.9 and is too noisy to do more.

The gate refuses the write when any placebo with 30+ units has $|z| \ge 2$, or when the pooled slope
misses 2,000 units or $z \ge 3$. The serve path (`engine/readiness.buffie_deficit`) uses the block
only when `ok` is true and the block was not `--force`d. Otherwise it falls back to the declared
0.010 prior, labelled `estimated`.

The data limits the November batch. The crawler collected almost nothing from 2026-10-26 to
2026-11-22, so that batch's post window is 2026-11-23 onward, and few players appear on both sides.

### Daily ownership panel (does not ship)

**Owner:** `backend/bsdraft/collect/buffy_panel.py` (launchd `com.bsdraft.buffypanel`,
`deploy/com.bsdraft.buffypanel.plist`) → `backend/bsdraft/data/buffy_build.py` →
`export_buffy.py --method panel`.

A cohort of recent Buffy-brawler players, each missing at least one Buffy on a brawler they play, is
visited once a day for 28 days: profile plus battle log, two API calls each. Buffies are never lost,
so two visits bracket every acquisition and every game is classified exactly. A game up to the last
visit that showed a slot missing counts as missing. A game from the first visit that showed it owned
counts as owned. Games in between are dropped. The estimate is a random-effects regression:

$$\text{won} = d_{\text{day}} + c_{\text{bracket}} + b_{\text{brawler}} + g_{\text{cohort}} +
\beta\,k_{\text{missing}} + f(\text{days since purchase}) + u_{\text{player}} + u_{\text{player, brawler}}
+ u_{\text{set}} + \varepsilon$$

Each buyer is compared with up to two never-buyers who get a pretend purchase on the same day of their
stay, matched on days since they last played the brawler and games played so far. Both share the path
$f$, so $\beta$ is what is left for a real purchase. The cohort is buyer, control or other, by week of
purchase and by slots missing at the start and end; ownership is read daily whether or not someone
plays, so it never depends on how long they kept playing.

The first cohort was seeded on 2026-12-06 with the 15,000 most active recent Buffy-brawler players.
On 2026-12-30 the 9,689 still active were extended to 2027-02-18 and the next 15,000 were added with
the same end date; 9,005 of them stayed. A full pass over all 18,694 takes about 2.6 hours.

**It cannot replace the 0.9-point value yet, and probably will not.** On 2026-12-30 it read −0.98
points per missing slot (SE 0.51, z −1.9, 3,584 buyers with games on both sides). That agrees with the
live value, and it is also within reach of zero and of the release estimate's 1.81.

| Check (2026-12-30) | Per slot | SE | Verdict |
| --- | --- | --- | --- |
| Main estimate | −0.98 | 0.51 | misses \|z\| ≥ 3 |
| Replications (five) | −0.69 to −1.18 | ~0.5 | stable |
| Buyers 3–7 days before purchase | −0.28 | 0.83 | passes, \|z\| < 2 |
| Placebo: never-buyers as pretend buyers | −0.16 | 1.56 | near zero, too noisy to count |
| Placebo: buyers' other brawlers, same date | +1.04 | 0.79 | not significant, too noisy to count |

Gates: both placebos within 0.5 points or \|z\| < 2, and with an SE of at most 0.7; the pre-purchase
test; at least 500 buyers; \|z\| ≥ 3. The estimator and gates were fixed before the real buyers were
run. One change came after: each placebo now averages three draws of controls like the main
estimate, because a single draw moved the sibling placebo between 0.0 and +1.5. The first run's
single draws were −0.80 (SE 1.12) and +1.51 (SE 0.71). It failed the gates either way.

When the second cohort finishes its 28 days on 2027-01-27 there should be about 7,000 usable buyers
and an SE near 0.37. The shipping rule subtracts two SEs, so the panel would have to read about 1.7
points or more to raise the live value, and the pretend-buyer placebo would still be too noisy
(SE near 1.1) to pass. One more run then is worth having as a check on the live value. Keep the
release block either way unless the gates pass.

#### Why the first design's placebo failed

The first design used player-brawler fixed effects. Its placebo gave never-buyers a fake purchase date
and read +2.0 points per slot (z 7.5) where the truth is zero.

**Cause: players drop a brawler after losing with it.** After winning their first set on a brawler,
69% play another; after losing it, 60%. The last set on a brawler is won 40% of the time, the others
46%. A fixed effect compares early games with an average that already contains the losing exit, so
win rates seem to fall over time although nobody got worse.

| Test on never-buyers | Placebo, points per slot |
| --- | --- |
| As it was | +2.3 (SE 0.27) |
| Same games, order shuffled within each player-brawler (rules out a code bug) | 0.0 |
| Simulated, constant skill, real quitting pattern | +2.2 (12 runs) |
| Simulated, same quitting rate but ignoring results | +0.3 (12 runs) |
| Real, the units the simulation copies | +2.6 (SE 0.32) |
| Fake date drawn from the whole stay, not between first and last game | +0.6 (SE 0.43) |
| Exact lobby tier held fixed (climbing) | +2.0 |
| Only games after the first visit (selection for recent activity) | +2.1 |
| No games cap / oldest 30 instead of newest 30 | +1.9 / +2.3 |

Climbing, activity selection and the games cap each move it by 0.4 points or less. The placebo's
own date rule made it look worse than it was for real buyers: a date between the first and last game
always sits just before the losing exit. The old design reads −1.08 (SE 0.46) on real buyers, close to
the new one.

Quitting that depends only on results we can see does not bias a random-effects fit. On synthetic
panels with constant skill and loss-driven quitting, the old placebo reads about +9 points and the new
estimate averages +0.1 with no effect planted (16 panels) and −3.35 for a planted −3 (8 panels). If
buying is strongly tied to skill it reads about 0.5 points too negative. Two rules matter when
changing this code: assign pretend dates in day order, since any other order picks units about
to quit, and never cap a unit at its newest games.

**This estimate reads only each player's first 28 days** (`window_days`), however long they stay.
`--extend-to YYYY-MM-DD` keeps active players for other measurements, such as the gadget win test, and
`--seed N` with it gives new players the same end date. The window was set for the old design's
newest-30-games cap. The new one has no such cap, but a longer window has not been tested. New
players pass the same "missing a Buffy they play" check, so adding them does not change the design.

## Gear slots

**Owner:** `backend/bsdraft/data/gear_build.py` → `backend/scripts/export_gear.py` → the `gear` block
of `readiness.json` → `readiness.gear_slot_deficit()`.

The declared prior charged 0.7 points per empty slot. Measured, an owned Power 11 copy with **no
gears** plays **4.0 points** worse than the same players' copies with both slots filled
(2026-12-17: RD −4.04pp, SE 0.71, z −5.7, 1,882 paired strata; placebo +0.03pp). The shipping rule
is the power one, $|RD| - \max(2\,SE,\ 1.5\text{pp})$ floored to half a point, so the two-slot
charge is 2.5 points: **1.25 per empty unlocked slot**.

**Data.** The daily Buffy panel's inventory history (`data/raw/buffy_panel/inventory.jsonl.gz`,
written by `collect/panel_inventory.py` with keyed hashes in place of player tags).
Each visit holds per-brawler ownership *with power* and the player's own recent ranked games.

**Classification is one-sided.** Gears are never lost. A visit at or after a game that shows zero
gears proves zero gears in that game (treated). A visit at or before a game that shows both slots
filled proves them filled (control). Both arms also need the game at Power 11 and a visit at or
before it showing the player's *own* copy at Power 11.

**Why the panel and not `profiles.jsonl`.** That file records no power, so it cannot tell an owned
unbuilt copy from a **free Ranked loan**. A loan fields at Power 11 while the player's own copy is
low and empty. A profile-only read put a no-star-power, no-gear copy at −2.6pp; on the panel with
loans excluded the same contrast reads −5.4 to −8.7pp. Loans dilute any "missing item" contrast
toward zero.

**Diagnostic, not shipped.** A copy with *one* gear measures about the same as one with none
(−4.0pp vs full). The per-slot linear charge therefore under-bills a one-gear copy (1.25 against a
shippable 2.5), which errs in the recoverable direction. The effect behaves like "fully built vs.
not", which partly measures how much the player mains the copy. The deficit fades with the
player's own record on the copy, so it bites hardest where no record exists yet.

**Star power stays a prior.** The same panel puts a missing star power at −4.7pp (SE 1.9, z −2.5).
That misses the |z| ≥ 3 bar, so the 2.1-point prior remains. The point estimate is above the prior,
so the prior under-charges rather than over-charges.

Re-run `export_gear.py` as the panel grows. It writes only the `gear` block.

## What this does not measure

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
