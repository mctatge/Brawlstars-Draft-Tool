"""Snowball crawler: seed tags from rankings, expand via battle-log player tags, dedup.

The official API is player-centric, so we BFS the player graph: fetch a player's recent
battles, harvest the 5 other tags in each ranked match, enqueue them, repeat. Matches are
deduped by a stable key (battle time + sorted player tags), since the same match appears in
up to 6 players' logs. State is persisted for resumable runs: matches in matches.jsonl, and
per-player last-fetch timestamps in visited_tags.txt.

The frontier itself is not persisted — it's rebuilt on load from the players seen in stored
matches, so a resumed run continues the BFS across the whole known backlog instead of
restarting from the leaderboard seeds.

Order: leaderboard seeds first, then players by how recently they were last seen in a battle
(newest first). A player from a battle minutes old is likely mid-session, so their log holds
unseen fresh games; one last seen weeks ago is probably inactive and returns only stale
history. Players with no known battle (visited-only tags, retries) queue FIFO at the tail.

Match keys, scan timestamps, and the frontier are indexed in a disposable on-disk SQLite
database with a bounded page cache. History growth costs disk space, not millions of Python
objects. The original text files remain the authoritative, backward-compatible state.

Re-scanning: the API only exposes a player's last ~25 battles, so a single fetch is one
snapshot. We record *when* each player was last fetched and re-enqueue them once that is
older than ``revisit_after`` seconds, so an active player's later ranked games get picked up
over time. Set the window to 0 to disable re-scanning (visit each player at most once).
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from dataclasses import asdict
from typing import Iterable

import httpx
from tqdm import tqdm

from bsdraft.collect.client import AuthError, BrawlStarsClient, BrawlStarsError, normalize_tag
from bsdraft.collect.match import parse_match
from bsdraft.collect.state import DiskState
from bsdraft.constants import RAW_DIR

MATCHES_PATH = RAW_DIR / "matches.jsonl"
VISITED_PATH = RAW_DIR / "visited_tags.txt"

DEFAULT_REVISIT_AFTER = 12 * 3600  # re-scan a known player after this many seconds; 0 disables
IMPORT_TAG_CACHE_SIZE = 16_384     # bounded accelerator for adjacent battle-log repeats
FRESH_SECONDS = 24 * 3600          # a new match played within this window counts as fresh

# Frontier priorities: lowest pops first (see the module docstring for the order).
SEED_PRIORITY = -sys.maxsize
UNSEEN_PRIORITY = sys.maxsize


def _recency(ts) -> int:
    """Frontier priority for a player last seen in a battle at epoch ``ts`` (newer = sooner)."""
    try:
        return -int(ts) if ts else UNSEEN_PRIORITY
    except (TypeError, ValueError):
        return UNSEEN_PRIORITY


class Crawler:
    def __init__(self, client: BrawlStarsClient, revisit_after: float = DEFAULT_REVISIT_AFTER):
        self.client = client
        self.revisit_after = revisit_after
        self._now = time.time()
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        self._state = DiskState()
        self.visited = self._state.visited
        self.seen_matches = self._state.seen_matches
        self.frontier = self._state.frontier
        self.queued = self.frontier  # indexed membership shares the queue; no duplicate set
        self.last_run_fresh = 0      # new matches from the last run() played within FRESH_SECONDS
        try:
            self._load_state()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Release the bounded page cache and automatically remove its temporary disk file."""
        self._state.close()

    def _eligible(self, tag: str) -> bool:
        """A tag may be (re)enqueued if never scanned, or last scanned longer ago than the
        revisit window. With ``revisit_after <= 0`` a scanned tag is never revisited."""
        last = self.visited.get(tag)
        if last is None:
            return True
        if self.revisit_after <= 0:
            return False
        return (self._now - last) >= self.revisit_after

    def _enqueue(self, tag: str, priority: int = UNSEEN_PRIORITY) -> None:
        t = normalize_tag(tag)
        if t:
            self.frontier.enqueue(t, self._now, self.revisit_after, priority)

    def _load_state(self) -> None:
        print("Loading crawler state into a temporary disk index...", flush=True)
        # Scan visits first so discovered tags can go straight into the eligible frontier;
        # the old implementation kept a second multi-million-tag discovered set in memory.
        if VISITED_PATH.exists():
            with open(VISITED_PATH, "r", encoding="utf-8") as fh:
                for n, line in enumerate(fh, 1):
                    if n % 100_000 == 0:
                        self._state.check_disk()
                    if n % 500_000 == 0:
                        print(f"  indexed {n:,} visit rows", flush=True)
                    line = line.strip()
                    if not line:
                        continue
                    # Format is "TAG\tTS"; legacy rows are a bare "TAG" (no timestamp) — treat
                    # those as scanned long ago (ts 0) so they're eligible for an immediate
                    # re-scan. Keep the newest timestamp if a tag appears more than once.
                    parts = line.split("\t")
                    tag = parts[0].strip()
                    if not tag:
                        continue
                    ts = 0.0
                    if len(parts) > 1:
                        try:
                            ts = float(parts[1])
                        except ValueError:
                            ts = 0.0
                    self.visited.keep_latest(tag, ts)
        if MATCHES_PATH.exists():
            cached: dict[str, int] = {}  # tag -> best priority already recovered
            with open(MATCHES_PATH, "r", encoding="utf-8") as fh:
                for n, line in enumerate(fh, 1):
                    if n % 100_000 == 0:
                        self._state.check_disk()
                    if n % 250_000 == 0:
                        print(f"  indexed {n:,} match rows; "
                              f"{self._state.disk_bytes / (1024 * 1024):.0f} MiB temporary disk",
                              flush=True)
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    key = rec.get("match_key")
                    if key:
                        self.seen_matches.add(key)
                    priority = _recency(rec.get("ts"))
                    for tag in rec.get("player_tags", ()):
                        t = normalize_tag(tag)
                        # A battle log lists newest first, so adjacent repeats of a player are
                        # rarely newer; skip the disk upsert unless this sighting is.
                        if t and priority < cached.get(t, UNSEEN_PRIORITY + 1):
                            self.frontier.recover(t, priority)
                            cached[t] = priority
                            if len(cached) >= IMPORT_TAG_CACHE_SIZE:
                                cached.clear()
            cached.clear()
        self.frontier.drop_cooling(self._now, self.revisit_after)
        # Include scanned players absent from match history too; with no known battle they
        # queue at the FIFO tail behind every recovered player.
        for n, tag in enumerate(self.visited, 1):
            if n % 100_000 == 0:
                self._state.check_disk()
            self._enqueue(tag)
        self._state.finish_import()
        print(f"Crawler state ready: {self._state.disk_bytes / (1024 * 1024):.0f} MiB "
              f"temporary disk, {DiskState.CACHE_KIB / 1024:.0f} MiB page cache.", flush=True)

    async def seed(self, countries: Iterable[str], seed_tags: Iterable[str] = ()) -> int:
        self._now = time.time()
        for tag in seed_tags:
            self._enqueue(tag, SEED_PRIORITY)
        for country in countries:
            try:
                players = await self.client.get_top_players(country)
            except AuthError:
                raise  # key/IP is broken — every call will fail; don't shrug it off per-country
            except BrawlStarsError:
                continue
            for p in players:
                self._enqueue(p.get("tag", ""), SEED_PRIORITY)
        return len(self.frontier)

    def _mark_scanned(self, tag: str, vis) -> None:
        """Record a completed visit (remember the timestamp and append it to visited_tags.txt)
        so the tag isn't re-fetched until the revisit window elapses. Only called once we've
        actually reached the API for this tag — a success or a definite per-tag error — never
        on a transport failure, which is the network's fault, not the tag's."""
        self.visited[tag] = self._now
        vis.write(f"{tag}\t{self._now}\n")
        vis.flush()

    async def _await_reconnect(self, max_wait: float = 300.0) -> bool:
        """Block until the API is reachable again after a transport (DNS/connection) failure,
        backing off exponentially up to ``max_wait`` seconds. Returns True once a request gets
        through, False if it gave up — so the caller can end the cycle cleanly. This is what
        turns a network outage from a process-killing crash into a bounded pause."""
        waited, delay = 0.0, 5.0
        while waited < max_wait:
            await asyncio.sleep(delay)
            waited += delay
            try:
                await self.client.get_top_players(limit=1)
                return True
            except BrawlStarsError:
                return True  # got an HTTP response — connectivity is back (an endpoint error is fine)
            except httpx.TransportError:
                delay = min(delay * 2, 60.0)
        return False

    async def run(self, target_matches: int) -> int:
        new = fresh = 0
        self._now = time.time()
        out = open(MATCHES_PATH, "a", encoding="utf-8")
        vis = open(VISITED_PATH, "a", encoding="utf-8")
        pbar = tqdm(total=target_matches, desc="matches", unit="match")
        completed = False
        try:
            while self.frontier and new < target_matches:
                tag = self.frontier.popleft()
                try:
                    battles = await self.client.get_battlelog(tag)
                except httpx.TransportError:
                    # The network dropped (DNS/connection failure) — not this tag's fault.
                    # Don't mark it scanned (it deserves a real fetch), put it back on the
                    # frontier, and wait for connectivity to return. If it doesn't recover,
                    # end the cycle cleanly: the outer --loop sleeps and retries, so a blip
                    # never crashes the daemon or falsely marks a tag scanned for the whole
                    # revisit window. It goes to the tail, so a tag that times out every time
                    # can't wedge the head of the queue.
                    self._enqueue(tag)
                    if not await self._await_reconnect():
                        break
                    continue
                except AuthError:
                    # The key/IP is broken, not this player — every subsequent call fails the
                    # same way. Don't mark it scanned; re-enqueue and surface it so the run stops
                    # and collect.py can alert, instead of swallowing the 403 and stamping the
                    # whole queue "scanned" with zero data (a month of that once burned the queue).
                    self._enqueue(tag)
                    raise
                except BrawlStarsError:
                    # A real per-tag failure (private profile, 404) — mark scanned so we
                    # don't hammer it again until the revisit window elapses.
                    self._mark_scanned(tag, vis)
                    continue
                self._mark_scanned(tag, vis)
                for entry in battles:
                    match = parse_match(entry, queried_tag=tag)
                    if match is None:
                        continue
                    priority = _recency(match.ts)
                    for ptag in match.player_tags:
                        self._enqueue(ptag, priority)
                    if match.match_key in self.seen_matches:
                        continue
                    self.seen_matches.add(match.match_key)
                    out.write(json.dumps(asdict(match), ensure_ascii=False) + "\n")
                    out.flush()
                    new += 1
                    fresh += self._now - match.ts < FRESH_SECONDS
                    pbar.update(1)
                    if new >= target_matches:
                        break
            completed = True
        finally:
            self.last_run_fresh = fresh
            pbar.close()
            out.close()
            vis.close()
            # An index error (especially SQLITE_FULL with its journal disabled) may roll
            # back/invalidate the scratch database. Never rewrite authoritative visits from
            # that index after a failed run. Every completed visit is already flushed above.
            if completed:
                self._compact_visited()
        return new

    def _compact_visited(self) -> None:
        """Stream visited_tags.txt from the disk index: dedupe the append-only log (a
        re-scanned player is appended again each visit) and migrate legacy rows to the
        timestamped format. Written via temp file + atomic replace so a crash can't truncate
        it; the per-visit append above is the crash-safety net between compactions."""
        tmp = VISITED_PATH.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            for tag, ts in self.visited.items():
                fh.write(f"{tag}\t{ts}\n")
        tmp.replace(VISITED_PATH)
