"""Build the archive-fed draft-stats artifact ``stats_archive.json.gz`` once, at home.

    PYTHONPATH=backend python backend/scripts/export_archive_stats.py \
        [--archive-dir data/raw/ranked-balance-2026-12-01] \
        [--out data/processed/stats_archive.json.gz] [--min-ts EPOCH] [--max-ts EPOCH]

The pinned Ranked set archive (~11.5M games, Nov 11-26 2026) ships as its own artifact, merged
with the live crawler stats inside the API (``stats_store.merge_stats``). It cannot ride in
``stats.json.gz`` because the crawler republishes that file every hour. The build expands the
sets with :mod:`bsdraft.data.archive` and fills the tables with
:func:`bsdraft.engine.stats_tables.build_tables` (numpy bincount; per-row dicts would need
~17 GB). The artifact is the stats_store v2 format plus the newest-game stamp the merge anchors
its decay on:

* every table's ``ts_max``, and top-level ``source``, ``unit``, ``ts_max`` and ``games``;
* era stamp = the window start (``--min-ts``, default the current balance era's start), with the
  era id only when the window lies inside that era. The API merges an archive only when both
  match its live era, so the default build is the publishable one;
* ``map_games_recent`` and ``free_brawler_ids`` empty: they describe the present ("queueable
  now", "free now"), which only the crawler observes. The archive ends Nov 26, so its own 3-day
  window would advertise a stale rotation as live.

``--max-ts`` (inclusive) is for evaluation builds that must not see games after a cutoff. The
data lives only in the home checkout (``data/raw`` is git-ignored), so from a git worktree pass
``--archive-dir`` explicitly.
"""
from __future__ import annotations

import argparse
import gzip
import inspect
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from bsdraft.config import settings
from bsdraft.constants import PROCESSED_DIR, RAW_DIR
from bsdraft.data import archive
from bsdraft.data.balance_eras import current_balance_era
from bsdraft.engine.stats_store import save_stats
from bsdraft.engine.stats_tables import build_tables
from bsdraft.engine.tiers import BRACKETS, bracket_of_tier

ARCHIVE_NAME = "ranked-balance-2026-12-01"
DEFAULT_ARCHIVE_DIR = RAW_DIR / ARCHIVE_NAME
DEFAULT_OUT = PROCESSED_DIR / "stats_archive.json.gz"


def _require_store_contract() -> None:
    """Fail before the minute-long build if ``save_stats`` cannot write provenance meta: an
    artifact without ``ts_max`` cannot be put on the live recency clock by the merge."""
    if "meta" not in inspect.signature(save_stats).parameters:
        raise SystemExit("stats_store.save_stats has no `meta` parameter yet; this exporter needs "
                         "the ts_max/meta artifact contract (see DESIGN.md section 2)")


def _verify(out: Path, global_ts_max: int, games: int, brackets: dict) -> None:
    """Read the artifact back and check the merge's anchor fields really landed in it."""
    payload = json.loads(gzip.decompress(out.read_bytes()) if out.suffix == ".gz" else out.read_bytes())
    problems = []
    if payload.get("ts_max") != global_ts_max or payload.get("games") != games:
        problems.append("top-level ts_max/games meta")
    if payload["global"].get("ts_max") != global_ts_max:
        problems.append("global ts_max")
    for name, table in brackets.items():
        if payload["brackets"].get(name, {}).get("ts_max") != table.ts_max:
            problems.append(f"{name} ts_max")
    if problems:
        raise SystemExit(f"{out} is missing {', '.join(problems)}: do not publish it")


def _bracket_counts(tier: np.ndarray) -> dict:
    """Games per rank bracket (including brackets too thin for a table), plus unknown tiers."""
    out = dict.fromkeys(BRACKETS, 0)
    values, counts = np.unique(tier, return_counts=True)
    for t, c in zip(values.tolist(), counts.tolist()):
        key = bracket_of_tier(int(t)) or "unknown"
        out[key] = out.get(key, 0) + c
    return {k: v for k, v in out.items() if v}


def export(archive_dir: Path = DEFAULT_ARCHIVE_DIR, out: Path = DEFAULT_OUT,
           min_ts: Optional[int] = None, max_ts: Optional[int] = None) -> Path:
    """Expand the archive, build the global + bracket tables, write and verify the artifact."""
    _require_store_contract()
    t0 = time.time()
    archive_dir, out = Path(archive_dir), Path(out)
    era = current_balance_era()
    if min_ts is None:
        min_ts = era.start_ts if era else 0
    era_id = era.id if era and min_ts >= era.start_ts else ""

    games = archive.load_games(archive_dir, min_ts=min_ts, max_ts=max_ts)
    t_load = time.time() - t0
    per_bracket = _bracket_counts(games.tier)
    g, brackets = build_tables(games.team_a, games.team_b, games.map_id, games.ts, games.a_won,
                               games.tier, halflife_days=settings.stats_halflife_days,
                               analysis_start_ts=min_ts, analysis_era_id=era_id)
    audit, archive_last = games.audit, games.archive_last_ts
    del games
    t_build = time.time() - t0 - t_load
    for table in (g, *brackets.values()):
        table.map_games_recent = defaultdict(float)   # rotation liveness is the crawler's alone
    meta = {"source": f"archive:{archive_dir.resolve().name}", "unit": "ranked_game",
            "ts_max": g.ts_max, "games": g.n}
    save_stats(g, brackets, out, meta=meta)
    _verify(out, g.ts_max, g.n, brackets)

    print(json.dumps({"audit": dict(audit), "archive_last_ts": archive_last,
                      "window": {"min_ts": min_ts, "max_ts": max_ts, "era_id": era_id}}, indent=1))
    print(f"games per bracket: {per_bracket}")
    print(f"bracket tables: {{{', '.join(f'{k}: {s.n}' for k, s in brackets.items())}}} "
          f"(half-life {settings.stats_halflife_days:g} d, ts_max {g.ts_max})")
    print(f"built {g.n} archive games -> {out} ({out.stat().st_size / 1e6:.2f} MB) in "
          f"{time.time() - t0:.1f}s (expand {t_load:.1f}s, tables {t_build:.1f}s)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the archive-fed draft stats artifact.")
    ap.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR,
                    help="archive folder holding ranked-sets/*.parquet and ranked-battles.jsonl.gz")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output artifact (.json or .json.gz)")
    ap.add_argument("--min-ts", type=int, default=None,
                    help="inclusive window start, epoch seconds (default: current balance era start)")
    ap.add_argument("--max-ts", type=int, default=None,
                    help="inclusive window end, epoch seconds, for evaluation builds (default: none)")
    args = ap.parse_args()
    export(args.archive_dir, args.out, args.min_ts, args.max_ts)


if __name__ == "__main__":
    main()
