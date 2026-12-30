# Dev Commands — setup, run, train, test, frontend

Every command needed to develop this repo: Python venv setup, running the FastAPI backend,
the data-collection → training → export pipeline, tests, and the Next.js frontend.

## Backend setup (Python 3.11+)

Everything in the backend needs `PYTHONPATH=backend` — the `bsdraft` package lives under
`backend/`, and scripts are run from the repo root.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt          # full stack: torch, sklearn, pandas, fastapi
cp .env.example .env                              # add BRAWLSTARS_API_TOKEN + PLAYER_TAG
```

There are three requirements files — see [backend-architecture.md](backend-architecture.md)
for why. `requirements.txt` is the full dev stack; `requirements-serve.txt` is what the
deployed API installs (no torch/sklearn/pandas).

## Run the API

Serves the model from `data/processed/winprob.npz`; reads `data/raw/matches.jsonl` locally.

```bash
PYTHONPATH=backend uvicorn bsdraft.api.main:app --reload --port 8000
```

## Data → model pipeline

One-time / retrain path. `collect.py` needs the IP-locked Supercell key (home machine only —
see [deployment-topology.md](deployment-topology.md)).

```bash
PYTHONPATH=backend python backend/scripts/collect.py --target 30000   # snowball crawl → data/raw/
PYTHONPATH=backend python backend/scripts/train.py                    # current balance era → winprob.pt + docs/ charts
PYTHONPATH=backend python backend/scripts/export_model.py             # winprob.pt → winprob.npz (commit this)
PYTHONPATH=backend python backend/scripts/export_stats.py             # current-era stats artifact
PYTHONPATH=backend python backend/scripts/export_stats.py --all-eras   # explicit research/backtest only
PYTHONPATH=backend python backend/scripts/export_rank_index.py        # precomputed tag→tier rank index (rank_index.npz; the cloud LOADS it — ~66 MB peak vs ~200 MB+ building in RAM)
PYTHONPATH=backend python -m bsdraft.collect.profiles --limit 500 --recent-days 35  # collect a bounded ownership batch
PYTHONPATH=backend python backend/scripts/export_itemstats.py                     # build itemstats.json.gz locally
PYTHONPATH=backend python -m bsdraft.collect.buffy_panel --seed 15000            # add players to the daily Buffy panel (launchd com.bsdraft.buffypanel visits them)
PYTHONPATH=backend python -m bsdraft.collect.buffy_panel --extend-to 2027-02-18  # keep active panel players until a UTC date (add --seed N for new players with the same end)
PYTHONPATH=backend python backend/scripts/export_buffy.py --method panel --dry-run   # Buffy effect from the panel (see readiness.md)
PYTHONPATH=backend python backend/scripts/export_buffy.py --method release --profile-since 2026-12-06  # Buffy effect around releases, from a profile batch
```

Training and stats export use the active balance era in
[`data/reference/balance_eras.json`](../data/reference/balance_eras.json) by default. Use
`--all-eras` only for an explicit historical research/backtest run; it must not produce the live
stats or model artifact. The raw match archive is retained for drift detection and research, not
because pre-change map cells should influence current recommendations. A custom training cutoff
is available with `train.py --min-ts EPOCH`; do not publish a custom-era artifact as the live one
without reviewing its provenance.

Live crawler loop (home machine): keep collection and artifact publishing local, but dispatch
heavy model retrains to GitHub Actions on drift instead of training on the Mac:

```bash
PYTHONPATH=backend python backend/scripts/collect.py --loop 3600 --target 5000 --publish --dispatch-retrain-on-shift
```

Use `--retrain-on-shift` only when you deliberately want the crawler process itself to run
PyTorch training locally.

Other scripts under `backend/scripts/`:

- `smoke_test.py` — verify the API key works + inspect real response shapes.
- `ablate_components.py` / `ablate_context.py` — held-out ablations → `docs/ablation*.json`
  (methodology + results in [model-evaluation.md](model-evaluation.md)).
- `refresh_reference.py` — re-pull the Brawlify reference JSONs. Use `--accessories-only` to
  refresh existing gadget/star-power descriptions and names without adding brawlers or changing
  map vocabulary. A full refresh changes the map vocab (every ranked-mode map in `maps.json`),
  so retrain + export against the new snapshot; the served model stays correct meanwhile
  because exports pin map id → row.

### Ban rate snapshot

Rebuild the [solo ban table](backend-architecture.md#historical-ban-rates) offline from
complete named bans in the current balance era. Pass a timezone-aware exclusive cutoff.
The first snapshot used the December 17 Ranked reset and omitted the film evaluation
account via the optional repeatable `--exclude` tag argument. No tags enter the output.
The exporter groups rounds by map, six players, picks and bans, pools Pro with Masters,
and drops groups with fewer than 100 complete drafts. A set spanning the cutoff is excluded.

```bash
PYTHONPATH=backend python backend/scripts/export_ban_rates.py data/raw/matches.jsonl --before 2026-12-17T08:00:00Z --out /tmp/ban_rates.json
PYTHONPATH=backend python -m pytest backend/tests/test_ban_rates.py backend/tests/test_bans.py backend/tests/test_masters_shortlist.py
```

Review both the ban results and [Masters pick shortlist](backend-architecture.md#masters-pick-shortlist)
on a new time split before replacing
`data/reference/ban_rates.json` and updating the snapshot test. A normal stats publish
does not refresh these counts. A new balance era automatically falls back to threat-based
estimation until it has a matching snapshot.

### November catalog sources

The November 30 snapshot uses Supercell's `/v1/brawlers` for IDs and kit membership. Thunder Frogs appeared on the official global brawler leaderboard. Rey and Ruby had no leaderboard entries and are staged for Brawlidays with `released: false`. The November 11 maintenance sets the active balance boundary. The six new Buffy sets and reworked kit descriptions follow the [November release notes](https://supercell.com/brawlstars/en/blog/game-updates/release-notes-november-2026/).

BrawlAPI still omitted these three IDs and the November competition maps. The 18 map IDs and in-game names come from the [70.648 location table](https://github.com/tailsjs/brawl-stars-assets/blob/437af4bf141583719a77f4fc83d8763154191484/70.648/csv_logic/locations.csv) and [English localization](https://github.com/tailsjs/brawl-stars-assets/blob/437af4bf141583719a77f4fc83d8763154191484/70.648/localization/texts.csv). Brawler and map art uses Brawlify. New accessory images use [BSInfo's ID-indexed assets](https://github.com/lot-xq/BSInfo-CDN). Ranked match counts determine which catalog maps appear in the live rotation.

The watcher and the refresh command both preserve the bundled brawler snapshot when the upstream roster omits a known ID. The manual refresh also checks for missing ranked-mode map IDs. The watcher records release-status changes and flags bulk edits to existing kits for review. Use `--dry-run` to inspect a lagging source and verify additions against Supercell.

### Spatial world-model bootstrap

The first world-model build is dark/offline-only and has no production artifact. To capture a source
PNG's exact checksum, dimensions, and declared pixel-to-cell transform as an authoring skeleton:

```bash
PYTHONPATH=backend python backend/scripts/bootstrap_map_geometry.py /path/to/map.png \
  --map-id MAP_ID --name "MAP NAME" --mode "MODE" --revision SOURCE_REVISION \
  --source-uri SOURCE_URL --pixels-per-cell PIXELS
```

The command prints JSON and never writes or downloads anything. Every terrain cell is `?`
(fail-closed) until collision semantics, objectives, and spawns are verified. See
[`spatial-world-model.md`](spatial-world-model.md).

To refresh the Ranked map authoring queue with source-image hashes and image-to-grid dimensions
for the same rotation the API serves from crawl stats:

```bash
PYTHONPATH=backend python backend/scripts/probe_ranked_map_sources.py --write
```

This downloads PNG bytes temporarily, records only metadata in
`docs/world-model-source-probes.json`, and leaves semantic terrain `unverified`.

## Tests

Lightweight by design; each test file also runs standalone via `__main__`.

```bash
PYTHONPATH=backend python -m pytest backend/tests/
PYTHONPATH=backend python backend/tests/test_personal.py
PYTHONPATH=backend python -m pytest backend/tests/test_world_model.py -q
```

`pytest` / `ruff` / `mypy` are optional dev tools (not pinned in requirements).

## Frontend (Next.js)

```bash
npm --prefix frontend install
npm --prefix frontend run dev      # http://localhost:3000
npm --prefix frontend run build    # static export → frontend/out/ (output: "export")
```

**Frontend dev points at the deployed API by default.** `frontend/.env.local` sets
`NEXT_PUBLIC_API_BASE` to the live Render URL, so `npm run dev` hits production, not your
local uvicorn. To test local backend changes in-browser, override
`NEXT_PUBLIC_API_BASE=http://localhost:8000`. The var is inlined at build time for the
static export.

### Roster/personalization in local dev — needs the local-only API (home machine)

Anything gated on a loaded roster — the "I'm pick" seat checkboxes (Mythic+), the blind-pick
personal pick column (Diamond and below), owned-item filtering in the
loadout popover, mastery weighting, the `/purchases` advisor — is **dead on a plain
`npm run dev`** (`⚠ roster service is down — personalization is off`). On the home machine it
works with the two `.claude/launch.json` configs (verified 2026-08-19): start `backend-local`
(uvicorn on 127.0.0.1:8099 with `CORS_ORIGINS=*`; it reads the key from `.env`, builds stats in
~3 min) and `frontend-local-api` (`NEXT_PUBLIC_API_BASE=http://127.0.0.1:8099`; `ROSTER_BASE`
falls back to it, so roster, rank and purchases all resolve locally). Elsewhere, verify on the
deployed site.

Why: `getRoster`/`getRank` go to `NEXT_PUBLIC_ROSTER_BASE`, which falls back to
`NEXT_PUBLIC_API_BASE` (Render) when unset — and Render has no Supercell token, so it can only
ever answer `loaded:false`. Setting `NEXT_PUBLIC_ROSTER_BASE=https://roster.brawldraft.com`
does **not** fix it: `CORS_ORIGINS` in `com.bsdraft.api.plist` is deliberately locked to the
three prod origins, so the browser gets no `access-control-allow-origin` and the fetch throws.
Verify with:

```bash
curl -s -D - -o /dev/null -H "Origin: http://localhost:3000" "https://roster.brawldraft.com/api/roster?tag=YOURTAG" | grep -i access-control
```

If you later want this working locally, in preference order:

1. **Second local-only API** (keeps the public surface untouched — this is what the
   `backend-local` + `frontend-local-api` launch configs do, and it works). By hand:
   ```bash
   CORS_ORIGINS='*' PYTHONPATH=backend .venv/bin/uvicorn bsdraft.api.main:app --host 127.0.0.1 --port 8099
   ```
   then `NEXT_PUBLIC_API_BASE=http://127.0.0.1:8099` for the frontend (`ROSTER_BASE` falls back
   to it). Same machine, same key, so rosters load fully. Don't expose 8099 through the tunnel.
2. **Add `http://localhost:3000` to `CORS_ORIGINS`** in `com.bsdraft.api.plist`, then
   `launchctl bootout` + `bootstrap` (a plist edit — `kickstart -k` won't re-read it; see
   [../deploy/roster-tunnel.md](../deploy/roster-tunnel.md)). One line, no extra process, but it
   widens a *public* endpoint: any page served from `localhost:3000` on anyone's machine could
   then read rosters from the browser.
3. **Next.js dev rewrite** proxying `/roster-api/*` → the tunnel, making it same-origin. Avoids
   both, but puts a dev-only path in committed `next.config`.

Ads are shipped dark (env-gated) — read [adsense-go-live.md](adsense-go-live.md) before
touching `AdSlot.tsx`, `ads.txt`, or enabling AdSense.
