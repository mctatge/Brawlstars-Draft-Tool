# Per-item win rates (data-driven loadout advice)

How `/api/loadout` upgrades from the effect **heuristic** (Phase 1) to **measured** gadget / star
power picks. Battle logs never record the equipped item, so per-item win rates can't be read
directly — we infer them from *ownership*, the way community stats sites do, and gate hard on sample
size + significance so the served ranking never chases noise. Until the table is built + synced the
whole path stays on the heuristic; a cell only flips a `LoadoutItem` to `source:"winrate"` once it
clears the gate.

## The estimand

For a brawler **X** and item type **T** (gadget / star power / gear), among players who currently
own **exactly one** item of type T on X, attribute X's recent matches to that one owned item. The
per-item score is that item's win-rate edge over the brawler's **other single-item owners** (not vs
zero-owners): an *investment-matched* contrast — both cohorts own exactly one item, differing only in
*which* — which cancels most of the "players who unlock things play better" confound. Skill is
further controlled by stratifying on the appearance's **Ranked tier** (Mantel–Haenszel).

## Estimator (build side, `data/itemstats_build.py`)

Runs off-box on the home machine (needs the ownership profiles); numpy-heavy, never imported on the
serve path. Per `(X, T, item i)`:

1. **Window + recency** — matches within `window_days` (35) of the newest, weighted
   `0.5 ** (age / halflife)` (21 d), matching `engine/stats.py`. Draws (`a_won is None`) are dropped
   (variance-consistent for the test).
2. **Aggregate to one weighted record per player** before anything else — kills grinder domination
   and the correlated-rows problem. A single player's share of a pool is capped at 5% (iterated to a
   fixed point).
3. **Pool stats** per tier stratum for the item cohort and the REST cohort. The independent unit is
   the **player**, not the game: `n_eff = S1²/Σgₚ²` is Kish's effective *player* count, so one
   player's many correlated games don't count as independent evidence. The variance is the **larger
   of** the binomial-at-`n_eff` floor `p̂(1−p̂)/n_eff` (the i.i.d.-player minimum; also keeps a
   homogeneous pool from claiming zero uncertainty) **and** the robust between-player sandwich
   `Σ gₚ²(p̂ₚ − p̂)² / S1²` (which takes over under genuine overdispersion) — never the naive
   per-game binomial, which would treat the ~1,200 games behind 60 players as 1,200 independent
   trials and wildly over-reject.
4. **Mantel–Haenszel risk difference** of item-vs-REST across tier strata (a stratum enters only if
   both pools clear a small `n_eff` floor): `RD = Σ uₖ(p1ₖ−p0ₖ)/Σ uₖ`, `uₖ = n1ₖn0ₖ/Nₖ`, with a
   variance combined from the pools' clustered variances. Empty REST (single-item type) or all-thin
   strata → **no cell**, and the item stays on the heuristic (never a divide-by-zero).
5. **Empirical-Bayes shrinkage** toward zero effect: `delta = RD · n_eff/(n_eff + K1)` (K1 = 30).
   This is the served `delta` ("+X.X%"). The absolute `item_winrate` is anchored on the **REST**
   rate (`rest_rate + delta`), never the pooled rate that already contains i (which double-counts).
6. **Significance gate** — a cell earns `source:"winrate"` only if `n_eff ≥ 50` (item **and** rest),
   `≥ 30` distinct single-owners, it survives **Benjamini–Hochberg FDR** at q ≤ 0.05 over the
   **de-duplicated** test family (for a 2-item type the two mirror contrasts are one hypothesis,
   sharing a q), it isn't implausibly large on thin data, and the brawler isn't season-boosted.

## Players' choice (2026-12-06)

The measured path above has served **0 cells**: 92.5% of player-brawler pairs own both gadgets
(84.3% both star powers), so single-owner cohorts are too thin at Ranked tiers to clear the gate.
The same profiles still answer a different question: when a player owns only one of the two,
*which one did they buy?* Across hundreds of players per brawler that is revealed preference.

- **Build:** `backend/scripts/export_loadout_usage.py` reads `data/raw/profiles.jsonl` (latest
  profile per tag), counts single owners per item, and writes `data/reference/loadout_usage.json`
  (counts only, no tags; ships with the code). Re-run and commit to refresh.
- **Ownership rule.** An item qualifies when the Wilson 95% lower bound on its ownership
  share exceeds 50%. The API uses this fallback after considering measured results and the
  specific gadget matchups below. It returns `source:"usage"`, `usage_share` and `usage_n`.
  The popover shows the share. The preferred item's fit is lifted above its sibling for
  older clients that order the results by score.
- **Check against the 52 pro loadouts** (`research_notes/Drage draft review/`, with enemy comps):

  | | Heuristic | Preference alone | Rule (LB > 50%) |
  |---|---|---|---|
  | Gadgets | 29 / 51 | 24 / 51 | **33 / 51** |
  | Star powers | 25 / 51 | 34 / 51 | **37 / 51** |

  Gadgets alone do worse than the heuristic: gadget choice is more mode-dependent (Lou's Ice
  Block in Knockout, Brock's Rocket Fuel), which purchase order can't see. The significance rule
  keeps those near-even splits on the heuristic. Star powers gain clearly.
- **Coverage (11,440 profiles, Sep 13–Dec 6):** 83 of 112 brawlers get a players' gadget pick,
  66 a star-power pick, in every mode.
- **Limits.** Purchase order, not equip: a player may buy the first item a guide named, or the
  cheaper path, and later switch. Mode-blind. Single owners skew toward less-invested accounts.
  One pro, 51 rows: the benchmark is small. Bibi in Heist is the motivating fix: Vitamin Booster
  (78% of 554) and Home Run (58% of 238), the pro's loadout, where the heuristic had Extra Sticky
  and Batting Stance.

## Serve side

`engine/itemstats.py` (pure stdlib) loads `itemstats.json[.gz]` with an mtime-keyed cache;
`engine/loadout.py` looks up `f"{brawler}:{item_id}"` (gears resolve via `meta.gear_ids_by_name`,
since gears carry no catalog id) and, on a significant cell, overlays `source:"winrate"`, a
delta-derived `fit`, and a measured `why`. Everything else — the response shape, the owned-item
overlay on the user's seat — is unchanged.

## Pipeline

```bash
# home box, IP-locked key:
PYTHONPATH=backend python -m bsdraft.collect.profiles --limit 500 --recent-days 35            # collect a bounded profile batch
PYTHONPATH=backend python backend/scripts/export_itemstats.py                          # -> data/processed/itemstats.json.gz
PYTHONPATH=backend python -m bsdraft.collect.publish --only-itemstats                  # -> GitHub Release asset
```

For the long-running home daemon, add `--itemstats` to the crawler command. It profiles a bounded
batch each cycle (defaults: 500 new profiles, players seen in the last 35 days, re-profiled after
21 days), rebuilds the table, and publishes it alongside the other release artifacts when
`--publish` is enabled. The standalone `profiles` command remains useful for a larger one-off
backfill.

Set `ITEMSTATS_URL` on the API to the Release asset; it syncs on the refresh loop and the loadout
loader picks up the new file on the next request. Build against the **same reference snapshot** as
`stats.json` so item ids and the brawler baseline line up.

## Limitations (surfaced honestly; the number is labelled "among single-item owners")

- **Associational, not causal.** Even MH-stratified and investment-matched, single-owner cohorts are
  self-selected; the delta is a correlation of owning-i with winning, not the item's causal lift.
- **External-validity gap.** It's estimated on players who own *exactly one* item of a type; the
  tool's users own everything and run 2 gears. The **ranking** is safer than the absolute level, and
  item×(star power/gear/hypercharge) interactions only maxed players see are invisible.
- **Own ≠ equip.** Ownership proxies equipping; for gadgets/star powers owning one almost always
  means equipping it (mostly attenuation noise), but it's unverifiable — the battle log can't confirm.
- **Temporal.** Profiles are a current snapshot vs historical matches; a player who unlocked/refunded
  i after the windowed games is misclassified — bounded by the 35 d window + recency + shrinkage, not
  eliminated (fetch timestamps are stored so stale profiles can be expired).
- **Gears are the weakest leg** — "owned" not equipped, two slots, uncontrolled level, ids only from
  live profiles, and the 2026 Epic/Mythic→Buffies phase-out churns the schema. Restricted to the six
  universal gears; expect mostly heuristic fallback.
- **Coverage builds slowly.** Off-meta brawlers and most gear cells stay below the floor and remain
  heuristic; needs an ongoing profile crawl (hundreds of thousands of tags) on the home key.
- **Crawl survivorship + meta-following.** The corpus is a snowball of active, higher-skill players;
  tier stratification and the item-vs-item contrast net out most of the "good players own the meta
  item" loop, but residual skill not captured by tier can survive — sanity-check the top pick isn't
  merely the most-owned item.
- **No map/mode split (yet).** The primary estimate pools modes; where ownership correlates with
  mode-of-play a pooled delta can mislead (Simpson risk). Mode can be added as an extra MH stratum
  where sample allows.

## Scope: mode-level, not per-map — but live to the actual draft

The effect heuristic (and the comp overlay below) score against **game mode** (Bounty, Gem Grab,
…), not the specific map. `loadout_advice()` accepts `map_id` but doesn't use it yet — reserved
for a future per-map slice once there's a reason to believe modes aren't a good-enough bucket.
So a brawler's gadget/star power/gear isn't a fixed per-map answer; what actually varies it
mid-draft is the **comp overlay**: once opponents are known, `enemies=<csv>` overlays live
class-count reads on top of the mode score. That's the mechanism behind e.g. Tick's *Last
Hurrah* gadget picking up a `+ vs poke` chip only once 2+ ranged enemies are drafted — the same
brawler on the same map/mode scores differently depending on who's actually in the enemy team
slots, not on a static per-map table.

## Gadget choices against revealed opponents (2026-12-08)

| Brawler | When a diver can reach the backline | When two ranged lanes are revealed |
|---|---|---|
| Piper | Auto Aimer knocks the diver back. One recognized threat such as Edgar, Bonnie or Bolt takes priority over two ranged teammates. Two assassins also qualify. | Homemade Recipe helps land the next long-range shot. |
| Amber | Dancing Flames damages a diver who stays close. | Fire Starters places an oil barrel to control the lane. |
| Gus | Knockback Spirit creates room when a diver commits. | Use the usual mode and ownership recommendation. |

The eight base-kit dive profiles in `engine/tactics.py` apply to all three brawlers. Piper
also recognizes a wider set of close-range threats including cannon launches, rolls and
stealth approaches. The ranged check includes long-range damage dealers and supports.
Dynamike, Thunder Frogs and Lou qualify as ranged lanes even though Frogzilla can jump once
its Super is available. An incomplete draft can already reveal a diver. Ambiguous boards
fall back to the existing recommendation. [Thunder Frogs' abilities](https://supercell.com/brawlstars/en/blog/game-updates/release-notes-november-2026/)

The rule requires the catalog gadget pair it was written for. A significant measured gadget
cell goes through the usual win-rate selection first. Otherwise a matching rule selects the
gadget ahead of pooled purchase preference. The API sets `source:"matchup"`, attaches a reason
in `comp_why`, and keeps the mode and effect rating in `fit`. Use `recommended` to select the
item. The board highlights that item when owned, then falls back to the best available item
if the recommendation is locked.

### Equipment replay

We compared the December 8 production recommendations with the rules above on the same
opponents, modes and maps. Worlds and APAC count each player once per set. These examples
informed the rules, so the results measure retrospective agreement with equipped gadgets.
The effect on ranked win rate remains unmeasured.

| Recorded gadgets | Previous matches | Updated matches | Choices |
|---|---:|---:|---:|
| World Finals | 381 | 387 | 540 |
| Battle of Drafts APAC #29 | 319 | 330 | 456 |
| Filmed Drage ranked drafts | 33 | 36 | 51 |

Piper improved from 3 to 14 matches in 15 choices, Amber from 23 to 28 in 32, and Gus
from 24 to 28 in 46. The two new misses were Gus using Kooky Popper against Byron, Gene
and Edgar, and Amber using Fire Starters against Stu, Buzz and Surge. Gale had a different
issue. The ownership rule picked Twister in all 15 tournament appearances, while players
equipped North Wind Wall in 14 across different kinds of opponents. This comparison supports
investigating Gale's default separately. [Worlds records](https://www.leafstats.net/officials/?t=10652003391&match=370814303569) · [APAC bracket](https://www.leafstats.net/matcherinos/?t=227810) · [Filmed New Horizons draft](https://www.youtube.com/watch?v=ZF1_jtbiJyU&t=100s)

## Comp-aware overlay (heuristic, Phase 1 — 2026-08-18)

`/api/loadout` accepts an optional `enemies=<csv>` param (ids of the queried brawler's opponents;
the frontend resolves the seat flip and mirrors blind-pick zeroing). Enemy **class counts** fire
coarse reads (`dive-heavy`, `2 Tanks`, `poke-heavy` — all thresholded at ≥2 picks) that add small
per-effect deltas shaped like `_MODE_EFFECT`, summed and clamped at ±0.15 — calibrated so the
heuristic can never claim more than a strong measured signal (+5% ≡ +0.15 fit via
`_FIT_PER_DELTA`). Composition policy:

- **Measured stays authoritative.** The comp delta folds into `fit` *after* `_apply_measured`,
  recorded on `comp_delta` (`fit − comp_delta` = comp-blind fit); `why`/`source` are never
  rewritten. `_mark_best`'s measured-better test runs on the comp-blind base fit, so a comp bump
  can't launder a measured-negative item into the pick.
- **Flips are labeled, not suppressed.** When the winner differs from the comp-blind winner the
  item carries `comp_flipped` and the UI badges `★ PICK · COMP`; signed chips (`+ vs dive`)
  explain each adjusted item. No hysteresis — the clamp restricts flips to near-ties.
- **Skew-safe by shape.** No `enemies` → byte-identical comp-blind output (the overlay is absent,
  not defaulted); junk CSV degrades silently; old clients/backends interoperate unchanged.
- **Unvalidatable by construction** (logs never record the equipped item) — the table
  (`_COMP_EFFECT` in `engine/loadout.py`) is capped opinion, honestly labeled in `note`.
  The measured path here is unchanged.

Phase 2 (2026-08-18) added two reads on top:

- **`cc_heavy`** — fires when **all three** enemies carry real enemy-targeted CC in their
  gadget/SP kits (`_cc_kit_ids`: the control-bucket keyword scan corrected by
  `_CC_KIT_OVERRIDES`). The overrides come from a full-roster audit of every kit description
  (item-level FP rate 8%): Carl/Janet denied (their "pull/push" moves themselves), 17 brawlers
  added whose pulls/knock-ups/sleeps/silences the first-match-wins scan bucketed elsewhere
  (Frank, Gene, Sandy, Ollie, El Primo, Finx…). Corrected base rate is ~54% of the roster —
  which is why the threshold is the full team, not 2-of-3 (2-of-3 would fire in most drafts).
  Overrides are name-keyed and degrade to the raw scan on unknown names. Re-run the audit when
  the catalog refresh adds brawlers or reworks descriptions.
- **Gear comp offsets** — `gears.json` gears may carry a sparse `"vs": {read: delta}` dict
  (Shield vs `aggro`/`cc_heavy`, Damage vs `tanky`, Health/Speed vs `poke`), summed over fired
  reads and clamped like the accessories, with the same `comp_delta`/chips/`comp_flipped`
  contract: the top-two selection rank-caps measured-worse gears at their comp-blind base fit
  (no comp laundering), and a gear in the picks only because of the comp is flagged. Junk `vs`
  (or `base`/`modes`/`roles`) values degrade to zero/defaults per the guide's fail-safe contract.
  `cc_heavy` fires strictly on the whole `enemies` list (a hand-crafted 5-id call can't fire it
  at 3-of-5).

### Heuristic calibration against pro loadouts (2026-12-02)

52 pre-match loadouts read from 7 pro (Drage) ranked videos — method and per-row data in
`research_notes/Drage draft review/loadouts.md` — drove three fixes to the Phase 1 heuristic:

- **Gears.** `gears.json` now leans on `base`: Shield .70 > Damage .58 > Vision .40, with small
  mode/role boosts (Vision +.30 in Gem Grab only). Health had been winning slot two on mode
  boosts that pros don't share (2 of 52 ran it). Gear-slot agreement 58 → 94 of 104.
- **Classifier.** Phrase patterns (`_EFFECT_PATTERNS`: "runs faster", "damage taken is reduced",
  "increases … range") replace bare `range`/`longer`/`reach` keywords; inflected control verbs,
  hypnotize, fear and charm were added; ammo *cost* text ("Consumes ammo", "Spend ammo to …") is
  stripped before matching. 45 of 448 items moved bucket; the raw CC-kit scan grew 52 → 61
  (overrides unchanged).
- **Tie-break.** `_effects()` returns every matched bucket; `fit` adds `_SECONDARY_WEIGHT`
  (0.035) × the best secondary effect's mode value, ≤0.03. Same-bucket pairs used to fall to
  catalog order. Gadget agreement 25 → 29 of 51; star powers 25 → 24 (Kit's Overly Attached
  only matched before because "longer" misread it as range).
- **Inflections (2026-12-06).** Whole-word matching missed "shields"/"recovers": 13 items (Bibi's
  Batting Stance, Lola's Stunt Double, Leon, Nita, Rosa, Emz, Sam, Meg, …) fell to damage or
  utility. Sustain now lists the inflections. Star powers 24 → 25 of 51 (Bibi Heist: Home Run);
  gadgets unchanged at 29 of 51. Two options per slot, so gadget/SP picks remain near a coin flip
  against pros; gears (94 of 104) are the reliable part.
