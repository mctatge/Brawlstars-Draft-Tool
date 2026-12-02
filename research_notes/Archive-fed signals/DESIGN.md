# Archive-fed draft signals: design (2026-12-01)

Goal: make every suggestion signal use the 11.5M-game Ranked archive, not only the win-prob model, and choose how much each signal counts **at each draft stage** using outcomes. Publish only if the top suggestions win more often than today's live blend on games neither blend has seen.

## 1. Data

| Source | Unit | Window | Notes |
|---|---|---|---|
| Archive parquet sets `data/raw/ranked-balance-2026-12-01/ranked-sets/*.parquet` | per decisive game, expanded from sets as in `research_notes/Post-fix model comparison/prepare_games.py` | era start 2026-11-11 00:00Z (1794355200) to 2026-11-26 04:55:13Z (1795668913) | 11,482,633 games. Diamond I to Pro only, solo queue, no bans, no pick order. Tier per game = int(median of the six `*_elo`), the same rule as `tiers.match_bracket`. Official ids come from names via the same canonical/map_lookup helpers. |
| Crawler `data/raw/matches.jsonl` | per battle | era rows | Production still builds `stats.json.gz` from this hourly, via the home checkout. The crawler has been stalled since 2026-12-01 15:37Z with HTTP 403 invalidIp. |
| Fit window | crawler battles | ts in (1795668913, 1796056424], i.e. Nov 26 04:55Z to Nov 30 16:33Z | Out of sample for the published model, which trained up to 1795668913. Used only to choose weights. |
| Test window | primary holdout `holdout_battles.jsonl` (6,224 games, 2,783 lobbies) and supplemental `holdout_supplemental_battles.jsonl` (2,346) | after 1796056424 | Never used for fitting. Bans are recovered by joining raw rows on `match_key` where present. |

Leakage rules:
- Stats used to score fit-window games contain only rows with ts ≤ 1795668913.
- Stats used to score test games contain only rows with ts ≤ 1796056424, for both the live and new blends. The live `stats.json.gz` contains the holdout, so it is rebuilt, never reused.
- Both blends use the published model `winprob.npz` (sha f746d4e9…), trained up to 1795668913.

## 2. Archive stats artifact + API-side merge (no crawler change)

The crawler republishes `stats.json.gz` every hour from code in the home checkout, whose sync is a pending decision for the user. An archive-fed artifact uploaded under that name would be overwritten within the hour. So:

- **Build once, at home.** `backend/scripts/export_archive_stats.py` writes `data/processed/stats_archive.json.gz` in the existing stats_store v2 format, plus `ts_max` and `source`. The build is vectorized with numpy bincount over dense brawler and map indices. Per-row Python dicts would need about 17 GB for 11.5M rows.
  - Recency weight: `0.5 ** ((ts_max - ts) / 21d)`, anchored at the archive's own newest game.
  - Tables: `b_*`, `bm_*`, `syn_*`, `cnt_*`, `map_games`.
  - `map_games_recent` and `free_brawler_ids` stay empty. Rotation liveness comes only from the crawler.
  - Bracket tables are built for brackets with at least 300 games.
  - Era stamp: 2026-11-11 / 1794355200.
- **Publish** as release asset `stats_archive.json.gz` and point a new `ARCHIVE_STATS_URL` env var at it in `render.yaml`.
- **Merge at load and on every hot-swap** with `stats_store.merge_stats(live, archive)`:
  - Every additive table: `merged = live + archive * 0.5 ** ((anchor - archive.ts_max) / 21d)`.
  - `anchor` is `live.ts_max` when serialized. Otherwise it is the live artifact's sync mtime, clamped to at least `archive.ts_max`.
  - `n` = the sum of both. `map_games_recent` and the free set come from live. Bracket tables are merged per name, and their fallback is the merged global table.
  - The archive is dropped with a warning if its era id, era start or half-life differs from live's.
  - `stats_n` in `/api/health` becomes the merged count, which drives the site's MATCHES counter. Health also reports `stats_sources`.
- **Accepted imprecision.** About 107 archive sets also appear in crawler battles, roughly 250 of 11.5M games. They are double-counted, and that is documented.
- **Memory.** A fully dense dict table is about 10 MB. Global plus five brackets is about 60 MB, with a load peak of about 80 MB, on the 512 MB Render box.

## v2 amendments after review (these override sections 2–4 where they conflict)

**Merge anchor.**
- Never use file mtime.
- Per table: if `live_t.ts_max > 0`, `factor_t = 0.5 ** ((max(live_t.ts_max, archive_t.ts_max) − archive_t.ts_max) / (21·86400))`. Otherwise `factor_t = 1.0`. A bracket table without a live counterpart uses the global table's factor.
- Health reports `stats_sources`, `archive_factor` and `stats_archive` status.
- The archive effectively covers Diamond III to Masters. There is no Pro table (3 games).
- Known near-duplicates (569 set pairs, about 1.4k games) and crawler overlap (177 rows) are documented, not removed.

**Draft position, not counts.**
- `draft_position(state)` returns `pos = len(our) + len(their)` only when all of these hold:
  - not blind
  - our side not full
  - the counts match a 1-2-2-1 snake prefix for our seat
  - `PICK_ORDER[pos]` is our seat
- Otherwise it returns `None`: blind pick, an enemy turn, off-snake manual entry, or our side full.
- `r(pos)` = enemy picks after pos.
- Blind = request flag `blind`, or `rank_bracket ∈ BLIND_PICK_BRACKETS = NO_BAN_BRACKETS ∪ {Diamond}` when the flag is absent.
- Weight groups:
  - `OPEN`: position valid, r > 0
  - `LAST`: position valid, r = 0
  - `DEFAULT_WEIGHTS` for everything else (unchanged behavior)
- `/api/top_picks` takes `we_pick_first` and `blind` so the rail and the list agree.

**Signals (OPEN group only; `None`, i.e. inactive, elsewhere).**
- Enemy pool E = pickable − picked − banned, data-backed, never roster-filtered.
- Enemy pick likelihood π_e = the softmax of bans.py's draftability, using bans.py's temperature convention.
- **exposure** (stats):
  - Lift `L[e,c] = conf_ec · (logit cnt(e,c) − (logit b(e) − logit b(c)))`, where `conf_ec` is the cnt cell confidence.
  - `L` and `conf` are dense |B|×|B| matrices, cached per stats table.
  - `Threat(c) = Σ_e w_e L[e,c]`, with `w_e ∝ π_e · exp(L[e,c]/τ)`, `τ = TEAM_TEMP_SD · sd_e(L[·,c])`, and e ≠ c.
  - `exposure(c) = σ(−Threat(c))`.
  - Inactive when the table is too thin (median cnt_games over pickable pairs < 200).
- **response** (model, residual):
  - `P[c,e] = P(our+c vs their+e)` via a factorized `WinProbModel.prob_cross`, matching prob_batch to within 1e-6. e = c is masked.
  - `R(c) = Σ_e w_ce P[c,e]`, with `w_ce ∝ π_e · exp(−r_eff · (P[c,e] − min_e P[c,e]) / τ_c)`, `τ_c = TEAM_TEMP_SD · sd_e(P[c,·])` and `r_eff = min(r, 2)`.
  - `response(c) = 0.5 + (R(c) − m(c))`, where `m(c)` is the model marginal.
- Both are win-rate-shaped, enter the renormalized blend, and appear as `PickScore` and `PickRec` fields `exposure` and `response`.

**Bans.** These get archive stats through the merge. The counter-value term is deferred until the pick side ships, because it has no outcome validation.

**Evaluation (replaces section 4).**
- **Unit: one row per lobby-board.** The label is the majority winner of that board's decisive rounds; 1–1 ties are dropped.
- **Score:**
  - `D = E_orders[Σ_A pct − Σ_B pct]`, averaged exactly over all 72 snake orders (first picker × both within-team orders).
  - Each pick's percentile is computed among legal candidates at its state: pickable − known picks − recovered bans. Each arm uses its production data-backed filter, and the actual pick is always kept.
  - Blind boards (median tier ≤ 12): known theirs = ∅, known ours = a within-team prefix, `DEFAULT_WEIGHTS`, new signals inactive.
- **Windows:**
  - Fit: crawler boards in (1795668913, 1796056424]. Primary fit uses boards with recovered bans; all boards is a sensitivity check.
  - Test: the primary and supplemental holdouts.
  - Lobby embargo: holdout lobbies are dropped from fit rows and from test-time stats. Assert the lobby sets are disjoint.
  - Stats: fit scoring uses archive + crawler ≤ 1795668913. Test scoring uses crawler-only (≤ 1796056424, embargoed) for the live arm, and archive + that for merged arms. Never `stats.json.gz` or `replay-stats.json.gz`.
- **Arms:**
  - (a) live: `DEFAULT_WEIGHTS`, crawler-only stats
  - (b) `DEFAULT_WEIGHTS`, merged stats
  - (c) new: fitted weights, merged stats, exposure and response
  - (d) model marginal only
  - (e) popularity control (map use-rate)
  - (f) fitted weights, merged stats, no exposure/response
- **Metric:** AUC of D via `evaluate.Metrics`, with a paired lobby bootstrap (`evaluate.compare`, 1,000 reps).
- **Fit:**
  - Antisymmetric board features `E_orders[Σ_A z_k − Σ_B z_k]`, where `z_k` is within-state standardised against a pooled per-group sd.
  - Components are split by group: OPEN gets {map, model, counter, synergy, exposure, response}; LAST gets {map, model, counter, synergy}.
  - L2 logistic with no intercept, C chosen by 5-fold lobby-grouped CV.
  - `w_k ∝ max(β_k, 0) / sd_k`, normalized per group with role fixed at 0.10.
  - Weights are frozen to JSON with a sha before the test runs once.
- **Gate:**
  - primary (c)−(a): 95% lower bound > 0
  - (c)−(d) ≥ −0.005
  - supplemental (c)−(a): 95% lower bound > −0.01
  - popularity (e)−(a): must not pass
- **Reported, not gating:** (b)−(a), (c)−(b), (c)−(f), per-group descriptives and top-k. Wording: "ranks winning drafts higher", not "top suggestion wins". Only logged follow-through in production can show that.

## 3. Stage-aware signals

States when it is our turn to pick, in the 1-2-2-1 snake (known ours, known theirs): **(0,0) (0,1) (1,1) (1,2) (2,2) (2,3)**. Existing signals stay:
- map win rate
- model marginal
- counter vs revealed enemies
- synergy
- role, confidence-gated
- the personal adjustments after the blend: readiness, item_edge (inert, no loadout data exists anywhere), history_edge

New outcome-derived signals, all win-rate-shaped (higher = better for us):
- **exposure (stats safety).** r = enemy picks still to come. If r = 0, the signal is inactive. The pool is pickable minus picked, minus banned, minus the candidate, restricted to data-backed brawlers. Threat(c) = the mean of the top r values of `counter(e, c).winrate` over e in the pool, i.e. how well the enemy can still answer c. Exposure = 1 − threat. Banned counters, and counters already taken by our side, leave the pool, so a candidate whose counters are gone rises automatically.
- **response (model safety).** If r > 0: for the enemy's top M likely picks (M = 30, ranked by the model's view of e on this map), compute `p_c(e) = P(our + c vs their + e)`. Response(c) = the mean of the r lowest `p_c(e)`: our win chance after the enemy's best answers. This captures map-specific counters that the global counter table cannot.
- **Stage weights.** `STAGE_WEIGHTS[(known_ours, known_theirs)]` over {map, model, counter, synergy, role, exposure, response}. The blend still renormalizes over the active signals. `DEFAULT_WEIGHTS` stays as the fallback for states outside the snake, e.g. manual entry.

**Bans.** The ban engine reads no ban logs today. Its map win rate and use-rate inputs become archive-fed automatically through the merged tables. New: a ban's **counter value** is how much banning X raises our best available pick's response-adjusted value (max over c of exposure/response with X removed from the enemy pool, minus the same with X present), plus X's own strength. It is outcome-validated where possible: the about 9.9k holdout battles with bans are scored as "did higher-value bans win more".

## 4. Measuring "does the top suggestion win more often"

Instances:
- Each game is replayed in snake order.
- Who picked first is unknown, so it is assigned by a hash coin per lobby.
- Within-team order is unknown, so it uses a seeded permutation per lobby (as in `evaluate.masked_team`), averaged over K = 4 seeded orders.
- Each team gets 3 pick instances, each at the state just before its pick.
- Candidates are the legal picks given picks known so far plus recovered bans.

Per blend, per instance:
- the percentile of the actually-picked brawler among the candidates
- whether it is in the top 1, top 3, or top 5

Label: the picking team won.

Metrics, per stage and pooled:
- **pick-quality AUC**: percentile predicting the win
- **top-k lift**: P(win | actual ∈ top-k) − P(win | not)
- the existing match-level antisymmetric blend AUC at full comp, for continuity with `docs/model-evaluation.md`

Uncertainty: paired, lobby-clustered percentile bootstrap, 1,000 reps, reusing `evaluate.compare`.

**Fitting**, on the fit window only, per stage:
- L2-regularised logistic regression of the win on the actual pick's within-instance standardised component deviations. Weights ∝ positive coefficients.
- Also a small grid of fixed candidates, for robustness.
- The weights are frozen before the test window is scored.

**Publish gate:**
- primary holdout pooled pick-quality ΔAUC (new − live) 95% CI lower bound > 0
- supplemental holdout point estimate > 0
- recommend latency p95 on the production box within budget
- serving memory within the Render limit
- the test suite green

**Caveat (stated, not hidden):** this is observational. Players who choose well are also better players. Both blends face the same confound, so the comparison is relative.

## v3 amendments, recorded 2026-12-02 after the fit and before any test board was scored

These override the v2 gate. They respond to the harness and serving reviews of the frozen fit. Nothing here was informed by a test-board score: the only test-set quantity seen so far is the label marginal (see "Disclosures").

**Why the gate changes.** In the fit window (out-of-fold, primary boards), all of (c)−(a) came from the archive merge:

| Comparison | ΔAUC | 95% CI |
|---|---|---|
| (b)−(a) | +0.0475 | [0.0228, 0.0697] |
| (c)−(b) | 0.0000 | [−0.0056, 0.0059] |
| (c)−(f) | −0.0003 | [−0.005, 0.0043] |
| (c)−(d) | −0.0010 | [−0.0107, 0.0077] |

The v2 primary condition, (c)−(a), could therefore pass on the merge alone and ship stage weights and two new signals that no evidence supports. v3 makes two separate decisions.

**Decision 1: archive merge.** Ship the merged stats with `DEFAULT_WEIGHTS`, arm (b), only if all of these hold:
- primary (b)−(a): 95% lower bound > 0
- supplemental (b)−(a): 95% lower bound > −0.01
- popularity, (e)−(a) primary: 95% lower bound **not** > 0, unchanged from v2

**Decision 2: stage weights + exposure/response.** Ship the frozen `stage_weights.json`, arm (c), only if decision 1 passes and all of these hold:
- primary (c)−(b): 95% lower bound > 0. This is superiority. The stage-aware blend must measurably beat the default blend on the same stats, or it stays off.
- primary (c)−(d): point estimate ≥ −0.005, unchanged from v2
- supplemental (c)−(b): 95% lower bound > −0.01

The v2 gate is still computed and reported unchanged, as `v2_as_designed`. The decision uses v3.

**Pins.** The test phase refuses to score unless both of these hold:
- `stage_weights.frozen.json` hashes to the hard-coded `FROZEN_SHA256` (`3f11ec71…35fa`).
- Every file in `test_pins.json` (pins sha `8910cfe8…1e47`) hashes to its recorded value.

`test_pins.json` covers 79 files:
- the archive artifact, `crawler_era.jsonl` and the four holdout files
- the model
- the `dq_*.py` scripts, `evaluate.py` and `build_holdout.py`
- every `.py`/`.json` under `backend/bsdraft/`, and any unpinned file there also refuses
- `data/reference/*.json`

The test only runs on the default output folder and is scored once: `--force` and `--expect-sha` are removed. The fit refuses to run while a frozen file or test result exists. The frozen bytes are hashed and parsed from a single read.

All mtimes predate the fit start (03:22:25Z), and the fit-recorded hashes match, so the pins equal the fit-time state. Byte-identical durable copies of the two scratch inputs are in `data/processed/archive-signals/inputs/`.

**Archive embargo.** The archive artifact cannot be lobby-filtered after the fact. Instead, the harness review scanned all 4,992,078 era sets in the archive parquet against the primary, supplemental and fit lobby digests and found 0 overlaps. The same scan finds 75 crawler lobbies, so the method works.

**Disclosures**
- **Label marginal seen.** The fit phase wrote the test boards' `a_won` counts (1,395/2,756 primary, 708/1,358 supplemental) into `fit_results.json`. This is the label marginal only, and the weights were already fitted when it was written.
- **Fit arm (a) is degenerate.** In the fit window, arm (a) has 310 crawler games: no bracket tables, and the data-backed filter is off. The test-window arm (a) has 8,660 games, four bracket tables, and keeps 105 of 109 brawlers. So the fit-window (b)−(a) overstates the expected test gap, and the fit's power/MDE numbers do not describe the test.
- **Supplemental mixes blind boards.** 634 of 1,358 supplemental boards are blind, where (b), (c) and (f) are identical by construction. Snake-only paired results are reported beside the pooled ones.
- **Weakly identified weights.** The all-snake-boards sensitivity fit gives materially different weights: counter 0, OPEN exposure 0.27, LAST model 0.86.

**Serving, after scoring.** Response is biased below 0.5 because R(c) is a soft-minimum. Exposure leans the same way. Both will be re-centred per pick state (signal − state median + 0.5) so the SAFE/ANS chips and the displayed percentages read correctly. Every candidate in a state shares the same active signals, so a per-state constant shift leaves every rank, and therefore every percentile and D, unchanged. A replay check on test states will confirm this before anything ships. The unbounded draftability cache gets an LRU bound. Neither change runs unless stage weights are nonzero.

## Outcome (scored 2026-12-02)

The archive merge passed. The stage weights failed (c−b −0.0008 [−0.0051, +0.0033]), so they stay off. Full numbers are in [RESULTS.md](RESULTS.md).
