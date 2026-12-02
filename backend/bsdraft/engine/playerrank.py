"""Resolve a player's current Ranked tier without depending on a live API call.

The deployed backend can't reach Supercell (the API key is IP-locked to the home crawler),
so we first look the tag up in the match data we already collect — every player row carries
their Ranked tier (see :mod:`bsdraft.engine.tiers`). That covers anyone we've crawled and
needs no key. When a valid key IS available (local/home), we fall back to a live profile
fetch for tags we haven't seen.
"""
from __future__ import annotations

import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

from bsdraft.data.dataset import iter_matches


def build_rank_index(matches: Optional[Iterable[dict]] = None) -> Dict[str, Tuple[int, int]]:
    """Map each crawled player tag -> (latest_ts, tier) from the collected matches."""
    idx: Dict[str, Tuple[int, int]] = {}
    for r in (matches if matches is not None else iter_matches()):
        ts = int(r.get("ts") or 0)
        for p in r.get("team_a", []) + r.get("team_b", []):
            tag, tier = p.get("tag"), p.get("trophies")
            if not tag or not isinstance(tier, int) or not (1 <= tier <= 22):
                continue
            cur = idx.get(tag)
            if cur is None or ts > cur[0]:
                idx[tag] = (ts, tier)
    return idx


def export_rank_indexes(paths: Iterable[Path], matches: Optional[Iterable[dict]] = None) -> int:
    """Build and export ranks without retaining one Python object per historical player.

    A disposable SQLite table reduces the stream to each tag's newest tier; its page cache is
    capped at 8 MiB and sorting spills to disk. The artifact writer also streams in bounded
    chunks. Scratch storage grows with unique tags (both the table and on-disk sort runs),
    while Python memory does not. SQLite opens its temporary files delete-on-close, so the OS
    reclaims them even if the process is killed. Source history is only read. Periodic
    free-space checks retain a 256 MiB reserve.

    Equal timestamps keep the first observation, exactly like :func:`build_rank_index`.
    ``first_seen`` preserves dict insertion order for the unusual case where distinct Unicode
    tags become the same ASCII bytes in the NPZ format's stable sort.
    """
    from bsdraft.engine.rank_store import save_rank_index_rows

    paths = tuple(Path(path) for path in paths)
    if not paths:
        return 0

    def check_disk():
        if shutil.disk_usage(tempfile.gettempdir()).free < 256 * 1024 * 1024:
            raise OSError("rank export needs at least 256 MiB of free disk space")

    check_disk()
    # Empty filename requests an unnamed disk database, not an in-memory database. SQLite
    # unlinks its delete-on-close file while open on POSIX, including after SIGKILL.
    db = sqlite3.connect("")
    try:
        # This is a rebuildable scratch database, never the canonical match history.
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("PRAGMA cache_size=-8192")
        db.execute("PRAGMA mmap_size=0")
        db.execute("PRAGMA temp_store=FILE")
        db.execute("""CREATE TABLE ranks (
            tag TEXT PRIMARY KEY, encoded BLOB NOT NULL, ts INTEGER NOT NULL,
            tier INTEGER NOT NULL, first_seen INTEGER NOT NULL
        ) WITHOUT ROWID""")
        upsert = """INSERT INTO ranks VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(tag) DO UPDATE SET ts=excluded.ts, tier=excluded.tier
            WHERE excluded.ts > ranks.ts"""
        batch = []
        order = 0
        source = matches if matches is not None else iter_matches()
        for row_number, row in enumerate(source, 1):
            if row_number % 100000 == 0:
                check_disk()
            ts = int(row.get("ts") or 0)
            for player in row.get("team_a", []) + row.get("team_b", []):
                tag, tier = player.get("tag"), player.get("trophies")
                if not tag or not isinstance(tier, int) or not 1 <= tier <= 22:
                    continue
                batch.append((tag, tag.encode("ascii", "ignore"), ts, tier, order))
                order += 1
                if len(batch) >= 4096:
                    db.executemany(upsert, batch)
                    db.commit()
                    batch.clear()
        if batch:
            db.executemany(upsert, batch)
            db.commit()
            batch.clear()
        count, width = db.execute(
            "SELECT COUNT(*), COALESCE(MAX(length(encoded)), 1) FROM ranks"
        ).fetchone()
        for path in paths:
            check_disk()
            # SQLite's UTF-8 BINARY collation matches Python str ordering. NPZ has always
            # sorted the ASCII-encoded bytes instead, retaining insertion order on ties.
            query = ("SELECT encoded, tier FROM ranks ORDER BY encoded, first_seen"
                     if path.suffix == ".npz" else
                     "SELECT tag, tier FROM ranks ORDER BY tag")
            save_rank_index_rows(lambda: db.execute(query), count, path,
                                 tag_width=max(1, width))
        return count
    finally:
        db.close()


def current_ranked_tier(player: dict) -> Optional[int]:
    """The player's *current*-season Ranked tier (1-22) from their profile, or None.

    Read this from the profile's ``rankedRank``, which is the player's tier *right now*.
    Do **not** infer it from the battle log: a ranked battle's ``trophies`` is the tier the
    player *entered that match* at, so the most recent game over-states anyone who then lost
    a promotion game — they show as the tier they'd just reached even though that loss dropped
    them back down. (``highestSeasonRankedRank`` is the season peak, which is exactly that
    over-statement, so it's the wrong field for "what am I now".)"""
    t = player.get("rankedRank")
    return t if isinstance(t, int) and 1 <= t <= 22 else None
