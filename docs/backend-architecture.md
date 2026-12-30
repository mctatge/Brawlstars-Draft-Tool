# Backend Architecture — layers, data flow, and the design decisions that constrain changes

How `backend/bsdraft` is structured (collect → data → models → engine → api), and the four
cross-cutting design decisions you must not break when editing backend code.

## Data flow

**Data → stats/model → engine → API → board.** A snowball crawler (`collect/`) works around
the player-centric official API: it seeds top players, harvests all 6 tags from each ranked
match, and dedupes by a stable match key (`battleTime` + sorted tags) into `data/raw/`.
`data/dataset.py` builds training rows; `models/winprob.py` trains the embedding net; the
engine fuses the model with empirical stats. Live stats and training use the reviewed
active-balance cutoff in `data/reference/balance_eras.json`; the raw match archive remains
available to the separate drift/research paths. The deployed API loads those stats from the
current-era artifact the crawler publishes hourly (`stats.json.gz`); without it, the API
rebuilds them from the matches at startup. Either way it then merges in the one-off
Ranked-archive stats (`stats_archive.json.gz`), each table discounted to its live counterpart's
recency clock once the live artifact carries `ts_max` (at full weight until then). The archive
covers solo-queue Ranked from Diamond III to Masters, Nov 11 to 26, 2026. It is over 99.8% of
the merged games, so the served rates are mostly the archive's until a balance-era bump drops it. Details:
[deployment-topology.md](deployment-topology.md#archive-stats-merge-archive_stats_url).

## Layers (`backend/bsdraft/`)

- `collect/` — async client, crawler, match parser, publish. The normalized player record
  keeps optional `banned_brawler_id` and `banned_brawler_name` with the player who banned
  them, including bans repeated across teams. Optional `stats` contains reported kills,
  deaths, damage dealt/taken, healing and `mode_stat: {type, value}`. Absent values stay
  absent and a measured zero is retained. These post-match observations are available
  for analysis. Draft-time scoring uses the existing inputs.
- `data/` — reference loaders, encoders, dataset builder, runtime release sync in `data/sync.py`,
  and the in-process per-tag line index behind personal stats in `data/tagindex.py` (see
  [deployment-topology.md](deployment-topology.md#balance-era-boundary)).
- `models/` — train (`winprob.py`) + serve (`serve.py`). Serving alone can add per-brawler patch
  offsets to a previous-era model after a balance bump (`data/patch_changes.py`,
  [deployment-topology.md](deployment-topology.md#patch-adjusted-model-across-an-era-bump)).
- `world/` — strict, patch-pinned mechanics/map schema plus dependency-free geometry and
  factorized offline evaluation. It is synthetic-only and intentionally disconnected from pick
  scoring until verified production data passes the gate in
  [`spatial-world-model.md`](spatial-world-model.md).
- `engine/` — the draft brain. `engine/state.py`'s `DraftState` is the object threaded
  through nearly everything. Core: `engine.py` (the `DraftEngine` facade) / `scoring.py`
  (pick scoring) / `bans.py` (ban valuation) / `stats.py` / `mastery.py` /
  `personal.py`. Also: `playerrank.py` (tier resolution + rank index), `tiers.py`
  (Diamond/Masters bracket labels), `stats_store.py` (saves and loads the precomputed stats
  artifacts, and merges the archive stats into the live ones), `stats_tables.py` (builds the
  same tables from numpy arrays, for the 11.5M-game archive export),
  `rank_store.py` (loads the precomputed rank-index artifact into a compact NumPy lookup),
  `drift.py` (staleness/liveness), and `composition.py` + `gameplan.py` (team-composition
  reasoning surfaced through the API). `gameplan.py` is two layers: a rule-based strategic plan
  with deterministic per-brawler opening jobs from `positioning.py` (curated exact geometry for
  profiled maps, honest mode-level fallbacks elsewhere), plus a data-backed read (head-to-head
  grid, per-map form, ally pairs, the model's win prob for the finished draft) that takes the
  bracket `DraftStats` and the model from `DraftEngine`. Both halves degrade independently — no
  stats/model yields exactly the rule-based plan, and each data section drops out when its cells
  fall under its sample floor.
- `api/` — FastAPI app (`api/main.py`).

The rule-based game plan uses reviewed base-kit abilities in `engine/tactics.py` to name
an objective carrier in Gem Grab or Brawl Ball and a defender against a revealed dive.
When a turn-based draft still has enemy seats open, it can name available replies that
would change how the allies play. These examples depend on the current picks and bans.
They carry no estimated probability. Opening assignments use the same roles, with
map-specific rotations preserved. The measured matchup tables and neural estimate remain
separate from these instructions.

## Four cross-cutting design decisions

1. **Two model implementations that must stay in sync.** `models/winprob.py` is the PyTorch
   training model; `models/serve.py` reimplements its `forward()` in **pure NumPy**, loading
   the exported `winprob.npz`. The deployed API runs inference with no torch. **If you change
   the model architecture, update both** — the docstring in `serve.py` pins the exact forward
   formula (antisymmetric strength diff + low-rank counter term). `winprob.npz` is tiny
   (~50 KB) and committed; `winprob.pt` is not.

2. **Three dependency tiers.** `requirements.txt` (full: train + collect + serve),
   `requirements-collect.txt` (crawler only), `requirements-serve.txt` (deployed API —
   **no torch/sklearn/pandas**, NumPy serving only, fits Render's 512 MB free tier).
   Adding an import to a serve-path module can break the deploy build.

3. **Dependency-free core layers.** `constants.py` and `data/reference.py` are pure stdlib
   so they run without installing anything (`python -m bsdraft.data.reference`). `config.py`
   (needs `pydantic-settings`) is deliberately *not* imported by the reference layer. Keep
   third-party imports out of these two modules.

4. **Objective blend first, account adjustments second.** `engine/scoring.py` builds a
   renormalized weighted average over only the active objective signals (synergy needs allies;
   counters need a revealed enemy), using the held-out `DEFAULT_WEIGHTS`. It then applies signed,
   capped account adjustments in win-rate points: fielded-copy readiness (power, loadout, and
   released Buffy ownership), measured item quality when available, and a small personal-history
   edge. Mastery remains display-only. Keeping the stages separate makes the meta and personal
   scores comparable and keeps every estimate visible with its provenance. For eligible solo picks one through five, the model
   signal uses [predicted continuations](model-evaluation.md#predictive-counters)
   from `engine/late_strength.py`. On covered candidates the scorer then applies
   [early pressure](model-evaluation.md#early-pressure) once to the resulting
   forecast, before the objective blend and account adjustments. For eligible sixth picks and the final
   game plan, the optional [sixth-pick blend](model-evaluation.md#sixth-pick-experiment)
   averages the direct lineup estimate with the network. Other picks keep the network's masked
   board estimate, with team completion for legacy artifacts. See [readiness.md](readiness.md).

## Ranked debuts

The [pending list](../data/reference/ranked_pending.json) records catalog IDs seen
as Ranked bans before anyone could confirm a Ranked pick. Rey and Ruby appeared
in ban slots from December 12. Even if their general release status changes,
`/api/reference` keeps them in `ban_only_brawlers` until the live stats include a
labeled Ranked appearance. The next stats refresh moves each qualifying ID into
`brawlers` independently. Existing tabs check every ten minutes while visible.
Neither a ban nor an archived game qualifies. Retired and unreviewed unreleased
entries stay hidden.

Players can record that first pick on either team. Pick and ban advice wait for
the usual 20 effective games in the live global table, even on thin rosters.
The board reads these counts from each current-era stats snapshot, so activation
works with the existing publisher and needs no new model or restart. A new
balance era requires fresh evidence for IDs still staged. The separate crawler
drift alert reports a staged ID while its first pick is in the recent window.

Keep an ID staged until its general release, the frozen counterpick fit and the
deployed and rollback models all cover it. See [forecast coverage](model-evaluation.md#predictive-counters)
and [training evidence](MODEL_CARD.md#inputs--features).

## Bans are valued, not ranked by threat

`engine/bans.py` answers a different question from `scoring.py`. A pick is scored on how good
the brawler is; a ban is scored on **what removing it costs**, which depends on the rest of the
ban set — so the list re-ranks as your teammates ban, and a brawler's own numbers never change.
Three things drive it, none of which a threat table can express:

- **Substitutes absorb a ban.** Denial is measured as the drop in a side's *soft maximum* over
  every comp the pool can still field, weighted by the odds that side ends up holding all three.
  Brawlers covering the same job rarely appear in a strong comp together, so each holds only part
  of the mass and neither is expensive to lose — until one is banned and the survivor inherits it.
- **Bans are global, so who picks first matters.** Draft order gives the odds each brawler lands
  on their side or ours. `ban_value = deny(them) − SELF_COST_W · deny(us)`; a brawler the draft
  hands *us* is advice about our pick, so it drops below every real ban and is flagged
  `self_deny` (still returned, so an obvious threat is never silently missing).
- **Roster.** A brawler we can't field can never be one of our picks, so banning it costs nothing.
- **Their three bans are never visible in time.** You only ever see your two teammates' bans
  before choosing, so all three enemy bans stay priced as unseen for the whole phase (and the
  list can only re-rank twice per draft). Each brawler's holding odds are scaled by the odds it
  survives them: their comps get built from the board that will actually exist, and a brawler
  they were always going to ban carries almost no weight for either side — so spending our ban
  on it comes out worthless without a rule saying so, and the ban they *aren't* making rises.

Two deliberate constraints. **No argmax anywhere** — a projected draft line ("take the best, then
the next best") is a step function whose flipped picks cascade into wholly different boards; it
reads as sophisticated and behaves like a coin toss, so everything aggregates over comps instead.
And it needs a **partial-draft artifact**: every quantity is a comp or a lone brawler read against
an *unknown* board, which is what the mask row scores and a legacy export cannot express at all —
those keep the old threat ordering (`ban_value: null`) rather than a half-built version of this.

### Historical ban rates

For solo Mythic, Legendary and Masters ban boards, [ban_rates.py](../backend/bsdraft/engine/ban_rates.py)
reads a small [snapshot](../data/reference/ban_rates.json) of earlier complete drafts. Each
map and bracket stores the number of drafts and each brawler's team ban slots, drafts closed
by either team, and picks. A double ban counts twice for team frequency and once for
availability. A team's estimated ban probability is its share of the possible team slots
for that name, with two teams per draft. Survival retains the 25% floor. A friendly ban
removes the candidate and leaves three opposing bans hidden. The ban board's USE IF OPEN
estimate divides picks by available drafts, adding 20 opportunities at the served map use
rate for smoothing. The candidate pools remain at 20 and 12. Pick scoring and shared stats
are unchanged.

Use the existing threat estimate on other boards, with missing or invalid data, or when the
era, bracket or cutoff does not match. New brawlers with no Ranked picks in the snapshot
also keep the original calculation. A dated snapshot rolls forward only on a reviewed
[refresh](dev-commands.md#ban-rate-snapshot). It is independent of the live stats release.

The initial snapshot contains 205,324 solo drafts across 24 maps in the active November
era before the December 17 reset. In 1,158 later Masters and Pro lobbies from December
25–28, opponent-ban Brier error on the same 20 threats per map fell from 0.11714 to
0.07462. The 12-row board covered 58.51% of recorded bans, up from 46.71%, averaging
the two possible first-pick assignments. These figures measure behavior. The denial
weights remain hand-set and a different ban's effect on wins is unknown.

## Legendary ranking confidence

The stats builder counts one Legendary solo draft per map and set of six
players in the seven days ending at the latest labeled match. The live
Legendary table carries only counts of open drafts and selections per map
and brawler in `recent_open_picks`. Rounds with the same roster count once.
The archive never adds to these counts. Older artifacts and capped fallbacks
without complete draft data retain the previous order.

[The ranking rule](model-evaluation.md#legendary-ranking-confidence) applies
after prediction on supported turns 1–6. It leaves the model, historical
ban rates, simulations of future picks and the Masters shortlist unchanged.
A normal full stats publish refreshes the counts.

## Masters pick shortlist

On ordered solo Masters turns, both recommendation endpoints score every legal
candidate as before. The engine selects the 36 most frequently picked options
when unbanned on this map from the same [historical counts](../data/reference/ban_rates.json).
This uses the raw fraction, breaking ties alphabetically. A new entrant with no
recorded opportunities uses the current map use rate. The ban board retains its
separate smoothing rule. Eligibility, including the roster on personalized turns,
comes first. With 36 or fewer candidates the original order already satisfies the rule.

The first 12 positions go to the highest final scores among those 36. Every remaining
choice stays in score order behind those 12. Requests for fewer picks get a prefix of
the same list. Scores, win probabilities, reply simulations and manual picks are
unchanged. Blind boards, gaps flagged by the client, off-turn boards, custom weights
and unsupported snapshots retain the original ordering. A [snapshot refresh](dev-commands.md#ban-rate-snapshot)
now affects both pick and ban advice.

In a 46-draft replay the list included 21 of the player's choices, up from 12. In
1,157 later Masters lobbies, fifth-pick coverage rose from 34.7% to 51.5%. The
difference in coverage between winning and losing picks moved by +0.23 percentage
points and by −0.04 in 726 earlier validation lobbies. Both intervals included zero.
The tests averaged every possible fifth-pick assignment because pick order was
missing. These comparisons cannot establish an improvement in player win rate.

### Masters Knockout ordering

On supported solo Knockout turns 2–6, [the ranking rule](model-evaluation.md#knockout-ranking)
adjusts the objective pick score before personalization and shortlist promotion.
It leaves the model component and win probability unchanged. It requires a
successful continuation forecast or final-lineup blend. A missing kit keeps its
original score. A missing or altered snapshot, unsupported map or replacement
forecast skips the rule. The opener, ban recommendations and game plan bypass it.

## The two recommend endpoints are intentionally distinct

`/api/recommend` personalizes to the player's roster + history (fielded readiness, personal win-rate),
while `/api/top_picks` is the pure population meta — every brawler at a full loadout,
**no roster filtering**. Mastery is loadout-forward — it ranks *investment* (which star powers /
gadgets / gears / released Buffies you own, plus comfort), not power level, and is display-only.
Every Ranked pick requires Power 11. The board and API filter owned brawlers against this
floor in every bracket and add verified temporary loans at full power. Older roster clients
that omit power retain their existing unknown-power behavior.

Buffy ownership crosses the home-roster/public-score split in roster schema 3 as an optional
snake-case object. `None` means old/unknown and is neutral; explicit false flags are interpreted
only when the candidate id appears in `data/reference/buffies.json`. The policy is cumulative and
fails closed, so a stale list under-prices a newly released Buffy instead of inventing missing
items for every ineligible brawler.

The draft board, recommender, and purchase advisor use the same dated loan list in
`data/reference/ranked_boosted.json`. The seasonal strip shows only the rotation.
Two watchers propose updates to it as PRs, and both need review. `collect/boosted.py` scrapes
the release notes in CI. `collect/boosted_detect.py` runs on the home machine and infers the set
from live profiles after a season flip (see
[deployment-topology.md](deployment-topology.md#ranked-loan-detector-season-flips)).
Independent time-bounded grants can also count for eligibility. Match power no longer
identifies loans because every Ranked entrant is maxed. The live API ignores the legacy
`free_brawler_ids` field even when an older stats artifact supplies it.

Bronze through Gold pick blind without bans. Diamond bans before a blind pick. Mythic
and above ban before alternating picks. Masters and Pro require solo queue.
[Supercell Ranked rules](https://support.supercell.com/brawl-stars/en/articles/intro-to-ranked.html)

## See also

- [MODEL_CARD.md](MODEL_CARD.md) — the win-probability model's math, training, calibration.
- [model-evaluation.md](model-evaluation.md) — signal-weighting ablations behind `DEFAULT_WEIGHTS`.
- [deployment-topology.md](deployment-topology.md) — how artifacts reach the cloud API and
  why the serve path is so constrained.
