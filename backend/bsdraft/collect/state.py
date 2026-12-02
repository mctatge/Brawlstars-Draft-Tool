"""Bounded-memory, disposable indexes for the crawler's authoritative text logs.

An unnamed SQLite database lives on disk and is removed automatically when its connection
closes (including process exit). Nothing here is recovery state: a fresh crawler streams the
JSONL/TXT logs again. Disabling its journal is therefore safe and avoids a second disk copy.
"""
from __future__ import annotations

import shutil
import sqlite3
import sys
import tempfile
from collections.abc import Iterator, MutableMapping


class DiskState:
    CACHE_KIB = 8192
    DISK_RESERVE = 256 * 1024 * 1024

    def __init__(self) -> None:
        self.check_disk()
        self.db = sqlite3.connect("")
        try:
            self.db.executescript(f"""
                PRAGMA temp_store=FILE;
                PRAGMA cache_size=-{self.CACHE_KIB};
                PRAGMA mmap_size=0;
                PRAGMA journal_mode=OFF;
                PRAGMA synchronous=OFF;
                CREATE TABLE matches (key TEXT PRIMARY KEY) WITHOUT ROWID;
                CREATE TABLE visited (tag TEXT PRIMARY KEY, ts REAL NOT NULL) WITHOUT ROWID;
                CREATE TABLE frontier (position INTEGER PRIMARY KEY, tag TEXT NOT NULL UNIQUE,
                                       priority INTEGER NOT NULL);
            """)
        except BaseException:
            self.db.close()
            raise
        self.seen_matches = MatchKeys(self.db)
        self.visited = Visits(self.db)
        self.frontier = Frontier(self.db)

    @classmethod
    def check_disk(cls, extra_bytes: int = 0) -> None:
        """Leave headroom for the authoritative logs and other applications.

        The check is repeated while importing, so growth stops before it consumes all free
        space. A disk-full error between checks still only loses a disposable index.
        """
        required = cls.DISK_RESERVE + extra_bytes
        if shutil.disk_usage(tempfile.gettempdir()).free < required:
            raise OSError(f"Crawler state index needs at least {required / (1024 * 1024):.0f} MiB "
                          "free temporary disk space (including a 256 MiB reserve)")

    @property
    def disk_bytes(self) -> int:
        pages = self.db.execute("PRAGMA page_count").fetchone()[0]
        size = self.db.execute("PRAGMA page_size").fetchone()[0]
        return pages * size

    def finish_import(self) -> None:
        # Bulk-build the recency order once. Maintaining it for every historical tag
        # causes millions of random B-tree writes; SQLite's bounded disk sorter is faster.
        self.check_disk(extra_bytes=len(self.frontier) * 64)  # index plus sort runs
        self.db.execute("CREATE INDEX frontier_order ON frontier(priority, position)")

    def close(self) -> None:
        self.db.close()


class MatchKeys:
    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def __contains__(self, key: str) -> bool:
        return self.db.execute("SELECT 1 FROM matches WHERE key=?", (key,)).fetchone() is not None

    def add(self, key: str) -> None:
        self._size += self.db.execute("INSERT OR IGNORE INTO matches VALUES (?)", (key,)).rowcount


class Visits(MutableMapping):
    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db

    def __getitem__(self, tag: str) -> float:
        row = self.db.execute("SELECT ts FROM visited WHERE tag=?", (tag,)).fetchone()
        if row is None:
            raise KeyError(tag)
        return row[0]

    def __setitem__(self, tag: str, ts: float) -> None:
        self.db.execute("INSERT INTO visited VALUES (?, ?) "
                        "ON CONFLICT(tag) DO UPDATE SET ts=excluded.ts", (tag, ts))

    def keep_latest(self, tag: str, ts: float) -> None:
        self.db.execute("INSERT INTO visited VALUES (?, ?) ON CONFLICT(tag) DO UPDATE "
                        "SET ts=MAX(visited.ts, excluded.ts)", (tag, max(0.0, ts)))

    def __delitem__(self, tag: str) -> None:
        if not self.db.execute("DELETE FROM visited WHERE tag=?", (tag,)).rowcount:
            raise KeyError(tag)

    def __len__(self) -> int:
        return self.db.execute("SELECT count(*) FROM visited").fetchone()[0]

    def __iter__(self) -> Iterator[str]:
        return (row[0] for row in self.db.execute("SELECT tag FROM visited"))

    def items(self) -> Iterator[tuple[str, float]]:
        # Mapping.items() would issue a second query per tag. Stream both columns instead.
        return iter(self.db.execute("SELECT tag, ts FROM visited"))


class Frontier:
    """Lowest ``priority`` pops first; equal priorities pop in FIFO (insertion) order.

    The crawler keys priority on how recently a player was last seen in a battle, so a queued
    tag seen again in a newer battle is promoted, never demoted."""

    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def __contains__(self, tag: str) -> bool:
        return self.db.execute("SELECT 1 FROM frontier WHERE tag=?", (tag,)).fetchone() is not None

    def __iter__(self) -> Iterator[str]:
        return (row[0] for row in self.db.execute(
            "SELECT tag FROM frontier ORDER BY priority, position"))

    def append(self, tag: str) -> None:
        self._size += self.db.execute("INSERT OR IGNORE INTO frontier(tag, priority) VALUES (?, ?)",
                                     (tag, sys.maxsize)).rowcount

    def recover(self, tag: str, priority: int) -> None:
        """Bulk-import path: queue ``tag`` at its best priority so far, ignoring cooldowns.
        One upsert per call; :meth:`drop_cooling` applies the cooldowns once afterwards."""
        self.db.execute("INSERT INTO frontier(tag, priority) VALUES (?, ?) "
                        "ON CONFLICT(tag) DO UPDATE SET priority=MIN(priority, excluded.priority)",
                        (tag, priority))

    def drop_cooling(self, now: float, revisit_after: float) -> None:
        """Remove recovered tags still inside their re-scan cooldown and recount the queue."""
        self.db.execute("DELETE FROM frontier WHERE tag IN (SELECT tag FROM visited "
                        "WHERE NOT (? > 0 AND ? - ts >= ?))", (revisit_after, now, revisit_after))
        self._size = self.db.execute("SELECT count(*) FROM frontier").fetchone()[0]

    def enqueue(self, tag: str, now: float, revisit_after: float,
                priority: int = sys.maxsize) -> None:
        if priority < sys.maxsize and self.db.execute(
                "UPDATE frontier SET priority=? WHERE tag=? AND priority>?",
                (priority, tag, priority)).rowcount:
            return  # already queued; seen in a newer battle, so it moves up
        # Fuse the membership, cooldown, and insertion checks. Most tags are already queued,
        # so the first NOT EXISTS short-circuits without another visit-table lookup.
        self._size += self.db.execute("""
            INSERT OR IGNORE INTO frontier(tag, priority)
            SELECT ?, ?
            WHERE NOT EXISTS (SELECT 1 FROM frontier WHERE tag=?)
              AND NOT EXISTS (SELECT 1 FROM visited WHERE tag=?
                              AND NOT (? > 0 AND ? - ts >= ?))
        """, (tag, priority, tag, tag, revisit_after, now, revisit_after)).rowcount

    def popleft(self) -> str:
        row = self.db.execute("SELECT position, tag FROM frontier "
                              "ORDER BY priority, position LIMIT 1").fetchone()
        if row is None:
            raise IndexError("pop from an empty frontier")
        self.db.execute("DELETE FROM frontier WHERE position=?", (row[0],))
        self._size -= 1
        return row[1]

    def clear(self) -> None:
        self.db.execute("DELETE FROM frontier")
        self._size = 0
