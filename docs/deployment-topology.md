# Deployment Topology — home crawler, GitHub Release artifacts, Render hot-swap, Cloudflare Tunnel

How the system is deployed and why: the Supercell API key is IP-locked to the home machine,
so collection runs at home and the public cloud API consumes published artifacts. Read this
before touching `deploy/`, `data/sync.py`, `render.yaml`, artifact export scripts, the
keepwarm workflow, or any `*_URL` / `REFRESH_SECONDS` env var — and when debugging the
live site.

## Home machine (has the key)

The crawler runs on a home machine via launchd plists under `deploy/`: crawler
(`com.bsdraft.crawler`), API (`com.bsdraft.api`), tunnel (`com.bsdraft.tunnel`), the
IP-lockout watchdog (`com.bsdraft.watchdog`, below), the daily Buffy panel
(`com.bsdraft.buffypanel`, see [readiness.md](readiness.md)), and the Ranked loan detector
(`com.bsdraft.boosteddetect`, below). It publishes `matches.jsonl.gz` +
`winprob.npz` + precomputed stats, rank-index, meta-drift-report, and itemstats artifacts
to a GitHub Release.

The crawler agent runs with `--dispatch-retrain-on-shift`, so a detected meta shift dispatches
`.github/workflows/retrain-model.yml` instead of training on the laptop. That workflow downloads
the published `matches.jsonl.gz`, trains with the same production command the old local retrain
used (`train.py --class-synergy --candidates 3 --max-full-delta 0.001`), exports
`winprob.npz`, and uploads only that model asset when the train/export gates pass. The
newest 10% of games (by battle time) are held out of training, and the gate scores the live
model and the candidate on the held-out games played after the live model's `end_ts`: games
neither has seen, from after both training windows (at least 10,000 are held out, at most half
of the data). Below 10,000 such games the run exits 75
("waiting for games") and retries. So the published model always lags the newest ~10% of
games. The 0.001 allowance is a budget shared by consecutive retrains: `gate_drift` in
`_analysis` carries the loss already accepted since the last model that was no worse, so small
losses cannot add up. When the live model records a larger training set than the retrain
(`training_rows`), or records no `training_rows` or `gate_drift`, the allowance is 0.
Background:
[Retrain gate leakage](../research_notes/Retrain%20gate%20leakage/RESULTS.md). The crawler persists a drift-report fingerprint and debounces repeat dispatches.
Merged changes to the era, brawler and accessory catalog, class overrides or maps also request
a retrain, independently of the drift signal. See [patch automation](#patch-automation).

**Ranked map rotation needs no human step** for any map already in `data/reference/maps.json`
(~440 in the six ranked modes). The upstream `disabled` flag is ignored: it hid live Ranked maps
three times (Safe(r) Zone, Quick Travel, Flooded Mine). `/api/reference` shows the maps collected
Ranked games show being played (`data/ranked_maps.py`), and every ranked-mode catalog map is in
the model vocab, so the next retrain learns a newly live map's row. Until then it scores with the
mean learned-map row. A brand-new map id, absent from the snapshot, still needs a `maps.json`
refresh.

Do not put `--retrain-on-shift` back in the launchd crawler unless you explicitly want local
PyTorch training again; it can consume several GB of RAM. The flag still exists as a manual escape
hatch, but the always-on daemon should use the remote dispatch path.

**Code changes to artifact builders stay dark until the crawler restarts.** The long-lived
`com.bsdraft.crawler` process imports the build modules lazily and caches them, so after
editing anything an artifact build imports (`engine/stats.py`, `stats_store.py`, exporters),
its hourly publishes keep the OLD format until a `launchctl kickstart -k
gui/$UID/com.bsdraft.crawler` — and an old process's next cycle silently overwrites a
manually published new-format artifact. Restart the crawler as part of shipping any such
change (observed 2026-08-25 with the `map_games_recent` rotation-liveness table).

### Collector memory and safe local activation

The hourly `--target 5000` limits **new** matches, not the history used by artifact builders.
As of 2026-09-15 the Mac's collector had reached a 12.2 GiB physical footprint (12.7 GiB peak)
with about 2.7 million matches. Its previous launchd exit was `OS_REASON_JETSAM`. The primary
cause was materializing every decoded match plus timestamp/weight lists for stats; the
crawler's overlapping historical sets and rank export's dict/list copies added further growth.

The collector now bounds working memory in all three default paths:

- **Stats:** two streaming passes find the global/bracket anchors, then aggregate one row at a
  time. Memory scales with distinct brawler/map/pair cells, not history length. Live stats use the
  current balance era from `data/reference/balance_eras.json`; decay uses each bracket's own
  newest labeled match within that era, while rotation/free windows use the era's dataset anchor.
  Match order, 21-day half-life, bracket gates, and fallbacks stay the same; the artifact now also
  records the era provenance.
  Explicit one-use iterable inputs spill to an automatically removed temporary file; normal
  JSONL builds reread the source without copying it. `max_matches` keeps its existing capped
  recent-match behavior.
- **Crawler:** match keys, visits, and the frontier use a disposable SQLite index with an 8 MiB
  page cache and a 16,384-tag startup cache. Recovered tags queue by their newest battle seen,
  newest first; tags with no known battle and retries queue FIFO at the tail (see *Queue order*
  below). The original matches/visit logs remain authoritative.
  The index is rebuilt each cycle and removed when collection finishes, before artifact builds.
- **Rank export:** a temporary SQLite table selects each player's newest tier with unchanged
  equal-timestamp precedence, then streams both legacy JSON and NPZ artifacts in bounded chunks.
  Each output replaces its predecessor atomically. `build_rank_index()` remains available for
  callers that explicitly need the old in-memory mapping; the daemon/export script bypass it.

This trades memory growth for temporary disk usage and extra reads. Keep free disk space for
these indexes, SQLite sorting, gzip output, and macOS swap. Index builders check for a 256 MiB
reserve and abort safely if space runs low. Neither index is a historical backup. Do not delete
old matches as a memory workaround: the raw archive is still the source for drift and explicit
research/backtests, while live stats/model training default to the active balance era. The
`data-latest` release asset is overwritten.

### Balance-era boundary

`data/reference/balance_eras.json` is the reviewed source of truth for the active balance cutoff.
The collector's stats artifact, the API's capped fallback, personal stats, and `train.py` all use
that era by default. The API records the era on `/api/health` and rejects a mismatched stats
artifact. Use `export_stats.py --all-eras` or `train.py --all-eras` only for an explicit historical
research/backtest run; those outputs must not be published as live artifacts.

### Patch-adjusted model across an era bump

Between a bump and the first retrain on the new era that passes its gate, the API keeps the
**previous era's** model when `data/reference/patch_changes.json` has an entry for the new
era. The entry lists numeric main-attack damage, max health and reload changes. Each changed
brawler shifts its team's logit by a capped power-index offset
(`backend/bsdraft/data/patch_changes.py`). A model two or more eras old, a custom-window
model, or a new era with no entry is still refused, so the engine scores from empirical
stats alone. `/api/health` reports `model_era` and `model_patch_adjusted_for`. A retrain's
own era check (`collect/retrain_inputs.py`) stays strict.

### Patch automation

The daily `balance-watch` job in `keepwarm.yml` checks the latest official article. It reads
dated maintenance and balance sections independently of the notification fingerprint.
A named brawler and a quantitative balance change with an unambiguous effective day can
append a boundary at midnight UTC. No announcement, publication timestamp or undated
gadget text alone is enough. When it writes a boundary it also writes that day's numeric
damage/health/reload changes to `patch_changes.json`: catalog ids and numbers only. It writes
nothing if none were read and never overwrites an existing entry. Future dates remain pending. Unclear dates and layout warnings
go to review. A closed proposal or a `needs-review` label prevents unattended reopening or
merging. Scraper errors fail the check visibly.

The daily `catalog-watch` compares brawler and accessory IDs, release status, ownership,
names and descriptions. Additions and explicit releases can be proposed automatically.
Missing brawlers, unresolved classes, existing kit rewrites, removals and ownership moves
produce a deduplicated review issue with the independent changes, preserving the saved
catalog. Check the issue against official sources, then merge verified edits normally.
This prevents a partial upstream snapshot from erasing a reviewed kit. Gadget changes
request fresh training on merged data. The win model still observes the brawlers in a
match and cannot infer which gadget the player equipped.

Both jobs use generated PRs for eligible changes and dispatch CI explicitly on those
heads. Normal branch protection and required backend and frontend checks apply. The
balance job can only stage the era manifest and `patch_changes.json`. For a read-only preview from the repo root run

```bash
PYTHONPATH=backend python -m bsdraft.collect.patch_era --json
PYTHONPATH=backend python -m bsdraft.data.catalog --json
```

The home daemon with `--publish --dispatch-retrain-on-shift` reads the merged manifest
from main before building each stats asset. It leaves local files and raw history intact.
After installing this change restart the daemon once between cycles. If the manifest
lookup fails, keep the previous asset and retry next cycle. While a matching artifact
is pending, the API rebuilds from current-era matches on raw updates. It drops the archive
at an era change and refuses the old model unless the new era has a `patch_changes.json` entry
(see above). Verify `stats_era`, `stats_source`, `stats_archive`
and `model` at `/api/health`.

`retrain-model.yml` compares the published model with the active era and a digest of the
catalog inputs. Pushes to main request an immediate check. A six-hour schedule catches
token-authored merges that skip push workflows and retries pending changes. The small
baseline is checked before downloading matches or training dependencies. Manual drift
requests still force a run. Automatic fits wait for 5,000 eligible games (one normal
batch), both outcomes in each split and training observations for newly released IDs.
Exit 75 keeps the release and existing failure issues untouched. The previous model
only scores validation rows. A fresh checkpoint must pass the paired regression gate,
capability checks, current-era export verification and a final main reference comparison
before publication. A refused model stays unpublished. These jobs publish only the base
win model. The pinned counterpick experiment stays separate from this workflow.

To run the two watchers or the pending-input check explicitly, use the commands below.
These can create issues, update bot PRs or publish a passing model if changes are pending.

```bash
gh workflow run keepwarm.yml --ref main -f watchers_only=true
gh workflow run retrain-model.yml --ref main -f reference_check=true
```

Personal stats read only one player's lines, through an in-process tag index (`data/tagindex.py`).
The API builds it in a background thread at boot and refreshes it every refresh tick: it locates
the era's first line (`dataset.since_offset`, one pass over the pre-era prefix) and maps every tag
in the era tail's `player_tags` to its lines' byte offsets. For the 2026-11-11 era that is 1.7M keys
in one sorted array, 13.7 MB resident, ~12 MB extra peak, 5 s to build locally. A lookup reads only
that player's lines: 0.7 ms median locally. Before it, each build scanned the ~600 MB tail, which
took ~10 s on Render (its disk reads ~60 MB/s), and before #58 the whole 4.4 GB file.

Both the offset and the index assume `matches.jsonl` is append-only, which holds because
`collect/publish.py` uploads the raw file as-is. After a sync the index checks the file's head and
the bytes just before its indexed end, then indexes only the appended bytes. If the publisher ever
compacts or reorders the file, that check fails: lookups fall back to the tail scan until the next
refresh rebuilds the index. `/api/health` → `tag_index` shows whether it is ready and how big it is.

Before activating collector changes, compare the saved checkout for concurrent edits and apply
only the reviewed files/hunks. Verify the current launchd PID and wait until it is sleeping with
no match/visit writer or upload active, then `launchctl kickstart -k gui/$UID/com.bsdraft.crawler`.
KeepAlive should immediately start the replacement; verify its PID, phase logs, successful new
collection, and memory through the build stages. Logs are line-buffered so a stale stdout tail
cannot hide the current phase. Do not manually publish during this check.

For a reproducible stats scaling check, run each size in a fresh process (no data files written):

```bash
PYTHONPATH=backend python backend/scripts/benchmark_stats_memory.py --matches 10000
PYTHONPATH=backend python backend/scripts/benchmark_stats_memory.py --matches 100000
PYTHONPATH=backend python backend/scripts/benchmark_stats_memory.py --matches 1000000
```

The fixed-vocabulary synthetic runs on 2026-09-15 measured:

| Path | Smaller input → larger input | Peak RSS | Temporary database at larger size |
| --- | --- | --- | --- |
| Stats | 10k → 100k → 1M matches | 28.30 → 29.22 → 28.44 MiB | none |
| Crawler index (before startup tag cache) | 100k → 1M matches (200k → 2M frontier) | 63.03 → 62.47 MiB | 170.65 MiB |
| Both rank exports | 50k → 500k → 1M unique tags | 39.58 → 58.53 → 60.30 MiB | 65.15 MiB |

A read-only full-history stats build processed **2,708,582 labeled matches across seven
brackets at 84.27 MiB peak RSS in 489.7 seconds**, while the old daemon continued running.
No source data was copied or modified.

Database sizes exclude transient sorter files. Rank runs also update half the tags.
The focused collector/stats/rank/retrain regression run passed **149 tests**. Tests compare
exact legacy stats tables/artifacts and rank formats, exercise cooldown/retry
behavior and failed-index log preservation, and kill spilled SQLite processes with SIGTERM and
SIGKILL to verify scratch cleanup. RSS alone understates compressed memory on macOS; use
`sample` or `vmmap` physical footprint as well when checking the live daemon.

#### Live activation result — 2026-09-15

The saved checkout's unrelated changes were preserved. After verifying the original collector
was sleeping with no active data files or uploader, it was restarted at **16:22 EDT**; launchd
replaced PID 66489 with **46481** immediately. Its first normal cycle completed successfully:

- Rebuilt **2,716,036 unique match keys**, **2,023,093 scanned players**, and a roughly **4.84M**
  player frontier; the disposable crawler index used **431 MiB disk**. Startup took about
  13 minutes under the Mac's existing disk pressure. The 16k tag cache avoids repeated lookups
  with bounded memory, but rebuilding/sorting these indexes still has a noticeable I/O cost.
- Collected **800 new matches** (total **2,716,836**). The previous match file's start and old
  end were checked unchanged; the new records appended **737,085 bytes**. No history was pruned.
- Published matches, stats (**2,709,382 labeled matches / seven brackets**), both rank formats
  (**4,841,842 players**), and the drift report through the existing automatic pipeline.
  The produced stats and NPZ rank artifacts also passed the normal serving loaders.
- Returned to the normal **3,600-second sleep**, with no cycle failures. The complete cycle
  took about **44 minutes**, including the slow 253 MB upload and the existing drift check.
- macOS `sample` measured **163.7 MiB peak physical footprint**, **81.1 MiB at idle**, compared
  with the old process's **12.7 GiB peak**. The separate 10-second RSS sampler peaked at
  **172.8 MiB**; it is sampled telemetry, not a claim to capture every transient allocation.

Free disk space briefly fell from about 2.8 GiB to 600 MiB during this check, then recovered
enough to complete. Benchmark leftovers did not account for the drop. No npm cache or user
files were deleted. Low free disk remains a separate machine constraint; this first-cycle
result verifies the collector repair, not the absence of pressure from other applications.
The optional ownership-profile/training paths still have different memory costs and were not
part of the daemon's configured run (`--itemstats` and local retraining are off).

Implementation and regression coverage:

- Stats: [`engine/stats.py`](../backend/bsdraft/engine/stats.py),
  [`stats_store.py`](../backend/bsdraft/engine/stats_store.py),
  [`export_stats.py`](../backend/scripts/export_stats.py),
  [`benchmark_stats_memory.py`](../backend/scripts/benchmark_stats_memory.py), and
  [`test_stats_streaming.py`](../backend/tests/test_stats_streaming.py).
- Collection: [`collect/crawler.py`](../backend/bsdraft/collect/crawler.py),
  [`collect/state.py`](../backend/bsdraft/collect/state.py),
  [`scripts/collect.py`](../backend/scripts/collect.py), and
  [`test_crawler.py`](../backend/tests/test_crawler.py).
- Rank artifacts: [`engine/playerrank.py`](../backend/bsdraft/engine/playerrank.py),
  [`rank_store.py`](../backend/bsdraft/engine/rank_store.py),
  [`export_rank_index.py`](../backend/scripts/export_rank_index.py), and
  [`test_rank_export.py`](../backend/tests/test_rank_export.py).
- Operational documentation is here; the shipped change is recorded in
  [`CHANGELOG.md`](../CHANGELOG.md).

### IP-rotation watchdog (the recurring outage)

Comcast rotates the home IP every 1–2 weeks (2026-07-11, 08-10, 08-13, 08-24); each
rotation makes the IP-locked key 403 (`accessDenied.invalidIp`), which kills the crawler
*silently* and takes down the roster tunnel — and the cloud-side keepwarm Action has never
caught one in time. `com.bsdraft.watchdog` runs `backend/scripts/watchdog.py` every
10 minutes (stdlib-only, on system `python3` — deliberately independent of the venv). It
probes one cheap API endpoint with the `.env` token; on lockout it fires a macOS
notification (once per outage, with a reminder every `WATCHDOG_REMIND_HOURS`, default 6)
and writes `data/raw/watchdog_status.json` containing the new public IP and the exact fix:

1. Mint a key allowing that IP at developer.brawlstars.com, paste it into `.env`.
2. `launchctl kickstart -k gui/$UID/com.bsdraft.api` and `.../com.bsdraft.crawler` —
   both hold the old token in memory until restarted (the tunnel agent has no key).

The watchdog re-reads `.env` each cycle, so it confirms the fix with a one-shot
"recovered" notification. On first install, run `python3 backend/scripts/watchdog.py
--test-notify` once and approve the notification permission so real alerts get through.

### Ranked loan detector (season flips)

Each Ranked season lends everyone six maxed brawlers, two each of Epic, Mythic and Legendary.
The board reads them from `data/reference/ranked_boosted.json`. Supercell stopped reliably
publishing the list: Season 51's came from a YouTube post and Season 52's was never announced.
The release-notes scrape (`boosted-watch` in keepwarm) then finds nothing. The board showed no
loans from 12-16 to 12-17, because the dated entry had expired and nothing replaced it.

`com.bsdraft.boosteddetect` runs `backend/bsdraft/collect/boosted_detect.py` hourly from a
pinned runner worktree (`.claude/runners/boosted-detect`; setup steps are in the plist).

1. **Flip.** It reads the last 5 days of `matches.jsonl` backward from EOF, read-only, which
   takes a few seconds. It looks for the latest run of at least 12 hours with no Ranked games.
   Every flip since the crawl went continuous shows a 23-26 h break ending at 08Z: 06-18,
   08-20, 09-17, 10-15, 11-19 and 12-17. Crawler outages leave no such gap, because battle logs
   backfill it; the 45 h outage of 09-23 left none. `active_from` is the first busy hour after the
   break. Flips before `freebrawlers.POWER_INFERENCE_END_TS` are ignored, because the test
   below needs the P11 rule.
2. **Loans.** Every rank has required Power 11 since 2026-11-11. A Ranked pick of a brawler
   that the picker's live profile shows under P11, or not owned, can therefore only be a loan.
   Non-loans show exactly zero such picks. After 6 h of new-season play and 1,500 players, it
   fetches a random 500 pickers at 4 req/s. It then sweeps every remaining picker, lowest tier
   first, of any rarity still short of two loans, capped at 4,000 profiles.
3. **PR.** A clean 2/2/2 set that differs from `origin/main`'s file is written with
   `boosted.write_document` into a scratch worktree of `origin/main`. It is pushed to
   `bot/boosted-detect` and opened as a `boosted-change` + `needs-review` PR, never merged,
   and a banner announces it. No source gives the season's end, so `valid_until` is set to the
   flip day + 34 days. Seasons run 4 or 5 weeks, so that is the Wednesday a 5-week season's
   break starts. If the season runs only 4 weeks, the stale set serves until the next detector PR
   merges. Set `valid_until` to the announced end if one appears.

State is in `data/raw/boosted_detect_state.json`. Once a flip is handled (`pr_opened`,
`no_change` or `already_recorded`), later runs skip it. A short rarity retries every 3 h.
A third candidate in a rarity, or a rarity still short 72 h after the flip, sets `needs_human`
and posts a banner, so the detector never guesses. A crawl gap that only looks like a break
re-detects the current set, which is a no-op.

Reproduce or audit a season by hand, which writes no state and opens no PR:

```bash
PYTHONPATH=backend .venv/bin/python -m bsdraft.collect.boosted_detect --dry-run
PYTHONPATH=backend .venv/bin/python -m bsdraft.collect.boosted_detect --dry-run --flip 2026-12-17T08:00:00Z
```

### Crawl order, per-cycle target, and fresh-data volume

Fresh Ranked games per day ≈ `--target` × successful cycles × fresh share. Each cycle is
~20 min of fixed work (state import, publish, stats, rank index) + the crawl (~6 matches/s at
the 5 req/s key limit) + the 3600 s sleep, so ~15 cycles/day when the Mac is awake. At
`--target 800` intake was capped near 11k/day (the API sat idle ~95% of the hour); `5000`
(since 2026-09-26) gives ~65k/day. The API never returned a 429 at 5 req/s, even at 5000.

Queue order (`collect/crawler.py`): leaderboard seeds first, then players by their **newest
battle seen** (a queued player seen in a newer battle moves up), then tags with no known
battle, FIFO. The old salted-hash order was fine at 800, but a bigger target reached random
inactive players whose battle logs are days old: at 5000, only ~40% of each cycle was
<24h old. Each cycle logs `Fresh: N of M (x%) played in the last 24h`.

Two outages look alike from the site: a 403 (the watchdog alerts) and **the Mac asleep**
(lid closed on battery). Sleep stops the watchdog too, so only CI can see it; see
`pipeline-stale` below. 2026-09-23..26 had both: a ~45 h 403, then sleep. That was 5
successful cycles in 3.5 days instead of ~50, and every mode dropped under
`ranked_maps.py`'s 500-game leader threshold.

## Cloud API (Render, no key)

The Render API (`render.yaml`) pulls via `DATA_URL` / `MODEL_URL` / `STATS_URL` /
`ARCHIVE_STATS_URL` / `RANK_INDEX_URL` / `META_REPORT_URL` / `ITEMSTATS_URL` every
`REFRESH_SECONDS` and **hot-swaps rebuilt stats and a reloaded model with no restart** (see
`data/sync.py` and the `_refresh_loop` / `lifespan` in `api/main.py`).

The precomputed artifacts exist to fit Render's 512 MB free tier:

- **Stats artifact** — lets the cloud API skip a full dataset replay at boot;
  it is stamped with the active balance era, and `STATS_MAX_MATCHES` only bounds the current-era
  fallback rebuild if the artifact can't load. A legacy or mismatched artifact is rejected.
  Either way, the archive stats are then merged in (see "Archive stats merge" below).
- **Model artifact** — `winprob.npz` carries the same era stamp. The API disables the model signal
  when an old/legacy export is present, leaving current empirical stats active until a current-era
  retrain is exported.
- **Rank-index artifact** (`rank_index.npz` — the serve arrays themselves) — loaded as a
  compact NumPy `tag→tier` lookup for `/api/rank`: ~66 MB peak / ~0.3 s at 3.0M tags, vs the
  ~263 MB decode peak of the legacy `rank_index.json.gz` (which OOM-killed the box on
  2026-08-23; the crawler still dual-publishes it as the rollback, and the loader reads either
  by magic bytes). If the artifact can't load the API **serves an empty index** (ranks read as
  unknown until the next sync) — it never falls back to the ~200 MB in-memory build, which is
  the OOM the artifact exists to prevent.
- **Meta-report artifact** (`meta_report.json`, a few KB, written by the crawler's per-cycle
  drift check) — what `/api/meta` serves. Recomputing drift streams the full dataset twice,
  which takes minutes on the free tier's CPU sliver and times out the frontend's meta banner.

**Linux budget, measured 2026-12-16** in a 512 MB container replaying boot plus hourly hot-swap
ticks: ~255 MB resident at boot (macOS reports about half that, so measure on Linux), tick peaks
up to ~390 MB. The rank index (33 MB `.npz` at 4.7M tags) now costs ~+89 MB to load. Two
guards keep the box under the limit:
- `_trim_heap()` runs `malloc_trim` after every refresh tick. Without it glibc kept freed
  stats/model pages and resident memory ratcheted 254 → 305 MB over ten swaps. With it,
  resident stays at ~261 MB.
- `sync._sync_file` flushes and drops page cache every 32 MB. The hourly rewrite of the
  ~5.5 GB `matches.jsonl` is charged to the service's cgroup, and dirty pages can't be
  reclaimed on demand.

To re-measure, use a `python:3.11-slim` image with `requirements-serve.txt` and
`--memory=512m`, and read `/sys/fs/cgroup/memory.current` and `memory.stat` (`anon`,
`file_dirty`, `file_writeback`).

### Archive stats merge (`ARCHIVE_STATS_URL`)

`stats_archive.json.gz` holds draft stats from the 11.5M-game Ranked archive. It is built once at
home by `backend/scripts/export_archive_stats.py` and uploaded by hand to `data-latest`. It is a
separate asset because the crawler overwrites `stats.json.gz` every hour.

- **Coverage.** Solo-queue Ranked games from Nov 11 to Nov 26, 2026 (era `2026-11-11`),
  effectively Diamond III to Masters. It has four bracket tables: Diamond 208,555 games, Mythic
  7,782,638, Legendary 3,381,182 and Masters 110,255. There is no Pro table (3 games). Its
  11,482,633 games are over 99.8% of the merged total (against about 20k live games in early
  December), so the served win rates are mostly the archive's. Rotation liveness (the
  recent-map table) and the free set still come only from the crawler.
- **Merge.** The file syncs like `STATS_URL`, gunzipped to `data/processed/stats_archive.json`.
  `_build_stats` loads the live stats, then calls `stats_store.merge_stats`, which adds
  `archive_t × factor_t` into every additive table `t`, global and per bracket:
  - `factor_t = 0.5 ** ((max(live_t.ts_max, archive_t.ts_max) − archive_t.ts_max) / 21 d)` when
    `live_t.ts_max > 0`, else 1.0. Each table was weighted from its own newest game, so each
    table pair gets its own factor. A bracket that only the archive has uses the global factor.
  - Only the two artifacts' own stamps enter, never a file mtime or the clock. A restart on the
    same two files serves identical tables.
  - The recent-map table and the free set stay live-only.
  - Brackets are the union of both sources and back off to the merged global table.
  - The parsed archive is cached per file version (the sync's sha, plus size and mtime). That
    decides only when to parse the file again, never the weights. The hourly hot-swap merges
    again without parsing again. A change to either file rebuilds the merged pair.
- **Safety.** The API logs a warning and serves live-only when the archive is stale-era,
  wrong-half-life, unreadable or non-finite, or when an archive table that needs its `ts_max`
  has none. Validation runs before the live tables are touched.
  - `/api/health`: `stats_n` is live + archive (the MATCHES counter), `stats_sources` is
    `{live, archive}`, `archive_factor` is the global table's factor (`null` when nothing is
    merged), `live_ts_max` is the live clock behind that factor (`0` = the live artifact is
    unstamped, so the factor stays 1.0), and `stats_archive` is `merged`, `missing`,
    `rejected`, or `""` when unset.
  - To roll back, set `ARCHIVE_STATS_URL` to `""` in `render.yaml` (or clear it in the Render
    dashboard) and confirm `/api/health` shows `stats_archive: ""`. Deleting the entry does not
    unset it: Render keeps env vars that a Blueprint omits.
  - **Env changes land after the code.** A new or changed `render.yaml` env var reaches the
    service through a separate Blueprint sync and restart, a few minutes after the code deploy.
    On 2026-12-02 the new code served `stats_archive: ""` for about 4 minutes before the
    sync applied `ARCHIVE_STATS_URL` and it flipped to `merged`. Wait for that before
    concluding the variable was dropped.
- **Balance patches.** The merged stats no longer drift to a new patch on their own: the archive
  is most of every table. Bumping `data/reference/balance_eras.json` for a reviewed patch drops
  the archive automatically (stale era → live-only). Until then the board reflects the
  archive's balance, so bump it promptly.
- **Live `ts_max`.** It appears in `stats.json.gz` only after the crawler restarts on code that
  serializes it (see "Code changes to artifact builders stay dark" above). Until then every
  factor is 1.0 and the archive keeps its own clock. With stamps, the 2026-12-01 crawl (newest
  game 5.6 days after the archive's) gives 0.831 for the global table and 0.827 to 0.831 per
  bracket. So until the crawler restarts, the archive weighs `1 / 0.5^(Δ/21 d)` of what it
  should, where Δ is the gap between the newest live game and the archive's last: 1.2× on
  Dec 1, growing about 3.4% a day. Rates barely move, because the archive is over 99.8% of the
  games either way.
- **Memory.** Measured with tracemalloc on a dense synthetic archive (112 brawlers × 26 maps,
  global + 5 brackets):

  | What | MB |
  |---|---|
  | Archive parse | 20.9 (40.4 load peak) |
  | Merged pair | 22.7 |
  | Both, steady state | 41.4 |
  | Hot-swap peak | 62 |

  The loader shares one key object across tables. Without that, the archive alone was 59.7 MB.
- **Accepted imprecision (documented, not removed).**
  - 177 crawler rows also appear in the archive, so they count twice.
  - The archive keeps 569 near-duplicate set pairs (about 1.4k games).

## Predictive counters

The Blueprint sets `LATE_COUNTERPICKS=true` and
`LATE_COUNTERPICK_BRACKETS=Mythic,Legendary,Masters`. Both pick endpoints
forecast eligible solo turns by default when the request includes
`we_pick_first`. Older tabs send this order flag without `counterpick_risk`.
Current tabs explicitly send `counterpick_risk=false` on incomplete or
out-of-order boards. That opt-out takes precedence. Legacy compact lists
cannot expose hidden slot gaps, and the old meta rail omits `solo_queue`,
which defaults to true. If both order and forecast flags are absent the
server retains the baseline.
Local defaults leave the forecast off. A missing, invalid or duplicate
bracket list disables all ranks. Set `LATE_COUNTERPICKS=false` and sync
to roll back, or remove a rank from the explicit list to disable it.
Deleting a key from the Blueprint leaves its previous value on Render.

After the code deployment and environment sync, check
`/api/health` for `counterpicks.bundle` equal to `ready` and the intended
brackets. For an eligible ordered request, verify that omitting the forecast
flag matches explicit true on both endpoints and false retains the baseline.
Health checks the packed model and era. The scorer also requires live
rank data and a covered map. A new balance era or brawler catalog can
disable the forecast until a compatible bundle ships. The packaged
model is independent of hourly stats and the retrained neural network.
See [evaluation](model-evaluation.md#predictive-counters).

### Optional final-lineup estimate

The Blueprint sets `SIXTH_PICK_BLEND=true` for the ranks above.
Local runs default to false. To test locally, enable it alongside
both predictive counter settings. It applies on the second team's final turn and to the
locked game plan from either side. No future picks are simulated.
The server honors explicit false on `counterpick_risk`, including from
older boards that always sent false at pick six. Refresh those tabs to
use the new client. The health field `sixth_pick_blend` reports configuration.
Check `counterpicks.bundle` for availability. Unsupported inputs fall
back to the original scorer. Setting `SIXTH_PICK_BLEND=false` leaves the
early forecasts unchanged. See the [comparison](model-evaluation.md#sixth-pick-experiment).

## Keepwarm + drift alerts (GitHub Actions)

A scheduled Action (`.github/workflows/keepwarm.yml`) pings `/api/health` to keep Render's
free tier out of cold-sleep, and once a day checks `/api/meta` (the drift detector in
`engine/drift.py`) — filing a `meta-alert` GitHub issue when the meta shifts or a new
brawler appears. On every run, `pipeline-stale` reads `newest_ts` from the published
`meta_report.json`. If the newest collected battle is more than 6 h old, it files an issue,
and it closes that issue once fresh data returns. It used to run once a day with a 48 h
threshold, but GitHub drops many scheduled runs (09-23..25 got no daily run), so it missed a
2.7-day outage.

The heavy retrain Action (`.github/workflows/retrain-model.yml`) also handles reference updates. On
GitHub's public standard `ubuntu-latest` runner it has 4 vCPU, 16 GB RAM, and 14 GB SSD; the repo
checkout is tiny, and the workflow downloads only the compressed release dataset, decompresses it
to `data/raw/matches.jsonl`, and removes the compressed copy. It does not use Actions cache or
upload-artifact storage. If the model gate, export guard, or release upload fails, it leaves the
existing release model untouched and opens/updates a `model-stale` issue.

## Per-visitor roster via Cloudflare Tunnel

Consequence of the IP lock: the public backend can't fetch a roster itself, so
personalization is wired around it — the frontend pulls the player's roster from the home
machine over a **Cloudflare Tunnel** (`roster.brawldraft.com` → the `com.bsdraft.api` agent;
setup in [../deploy/roster-tunnel.md](../deploy/roster-tunnel.md) and
`deploy/cloudflared.yml`) and **forwards it in the `/api/recommend` body**
(`RecommendRequest.roster`), which drives the owned-filter + mastery/loadout scoring there.
`/api/rank` likewise resolves from the collected data when no key is present.

## Deploy triggers

Push to `main` auto-deploys both halves: Render rebuilds the API, Cloudflare Pages rebuilds
the static frontend export.
