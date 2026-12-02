# Deployment Topology — home crawler, GitHub Release artifacts, Render hot-swap, Cloudflare Tunnel

How the system is deployed and why: the Supercell API key is IP-locked to the home machine,
so collection runs at home and the public cloud API consumes published artifacts. Read this
before touching `deploy/`, `data/sync.py`, `render.yaml`, artifact export scripts, the
keepwarm workflow, or any `*_URL` / `REFRESH_SECONDS` env var — and when debugging the
live site.

## Home machine (has the key)

The crawler runs on a home machine via four launchd plists under `deploy/`: crawler
(`com.bsdraft.crawler`), API (`com.bsdraft.api`), tunnel (`com.bsdraft.tunnel`), and the
IP-lockout watchdog (`com.bsdraft.watchdog`, below). It publishes `matches.jsonl.gz` +
`winprob.npz` + precomputed stats, rank-index, meta-drift-report, and itemstats artifacts
to a GitHub Release.

The crawler agent runs with `--dispatch-retrain-on-shift`, so a detected meta shift dispatches
`.github/workflows/retrain-model.yml` instead of training on the laptop. That workflow downloads
the published `matches.jsonl.gz`, trains with the same production command the old local retrain
used (`train.py --class-synergy --candidates 3 --max-full-delta 0.0035`), exports
`winprob.npz`, and uploads only that model asset when the train/export gates pass. The crawler
persists a drift-report fingerprint and debounces repeat dispatches, so one week-long shifted
window does not launch a retrain every hour. The one manual path left is a **new brawler**: run
`backend/scripts/refresh_reference.py` + retrain + a commit (the reference JSONs are bundled
into the repo).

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

## Cloud API (Render, no key)

The Render API (`render.yaml`) pulls via `DATA_URL` / `MODEL_URL` / `STATS_URL` /
`ARCHIVE_STATS_URL` / `RANK_INDEX_URL` / `META_REPORT_URL` / `ITEMSTATS_URL` every
`REFRESH_SECONDS` and **hot-swaps rebuilt stats and a reloaded model with no restart** (see
`data/sync.py` and the `_refresh_loop` / `lifespan` in `api/main.py`).

The precomputed artifacts exist to fit Render's 512 MB free tier:

- **Stats artifact** — lets the cloud API skip a full dataset replay at boot;
  `STATS_MAX_MATCHES` only bounds the fallback rebuild if the artifact can't load. Either way,
  the archive stats are then merged in (see "Archive stats merge" below).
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

## Keepwarm + drift alerts (GitHub Actions)

A scheduled Action (`.github/workflows/keepwarm.yml`) pings `/api/health` to keep Render's
free tier out of cold-sleep, and once a day checks `/api/meta` (the drift detector in
`engine/drift.py`) — filing a `meta-alert` GitHub issue when the meta shifts or a new
brawler appears.

The heavy retrain Action (`.github/workflows/retrain-model.yml`) is manual/dispatch-only. On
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
