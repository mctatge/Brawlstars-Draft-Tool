"""The crawler must survive a network outage mid-cycle instead of crashing the daemon.

Regression guard for the connectivity-stall bug: the API client re-raises ``httpx`` transport
errors after its retry budget, and ``Crawler.run`` used to catch only ``BrawlStarsError`` — so a
DNS/connection drop propagated out, killed the process (launchd then restarted it with a full
state reload), and, because tags were marked scanned *before* the fetch, poisoned the revisit
schedule for anything popped during the outage.
"""
import asyncio
import json
import sqlite3
from dataclasses import asdict

import httpx
import pytest

from bsdraft.collect import crawler as C
from bsdraft.collect import state as S
from bsdraft.collect.client import BrawlStarsError
from bsdraft.collect.match import Match


@pytest.fixture
def isolated_state(monkeypatch, tmp_path):
    """Point the crawler's state files at an empty tmp dir (never the real ~1 GB dataset) and
    make backoff instant so the reconnect wait doesn't actually sleep."""
    monkeypatch.setattr(C, "MATCHES_PATH", tmp_path / "matches.jsonl")
    monkeypatch.setattr(C, "VISITED_PATH", tmp_path / "visited.txt")

    async def _no_sleep(*_a, **_k):
        return None

    monkeypatch.setattr(C.asyncio, "sleep", _no_sleep)
    return tmp_path


class _DownClient:
    """Every request fails with a DNS-style transport error — the network is fully down."""

    async def get_battlelog(self, tag):
        raise httpx.ConnectError("nodename nor servname provided, or not known")

    async def get_top_players(self, country="global", limit=200):
        raise httpx.ConnectError("nodename nor servname provided, or not known")


class _FlakyClient:
    """First battlelog fetch drops (transport error); after that the network is back."""

    def __init__(self):
        self.battlelog_calls = 0

    async def get_battlelog(self, tag):
        self.battlelog_calls += 1
        if self.battlelog_calls == 1:
            raise httpx.ConnectError("nodename nor servname provided, or not known")
        return []  # recovered: a valid (empty) battle log — no matches, but a real response

    async def get_top_players(self, country="global", limit=200):
        return []  # reconnect probe succeeds -> connectivity restored


def test_transport_error_does_not_crash_or_poison(isolated_state):
    """A sustained outage ends the cycle cleanly: run() returns rather than raising, collects
    nothing, and does NOT mark the un-fetched tag scanned (so it stays eligible for retry)."""
    c = C.Crawler(_DownClient(), revisit_after=0)
    c.frontier.clear()
    c.queued.clear()
    c._enqueue("ABC")

    new = asyncio.run(c.run(target_matches=5))  # must not raise httpx.ConnectError

    assert new == 0
    assert "ABC" not in c.visited                      # not falsely marked scanned
    assert "ABC" in c.queued and "ABC" in c.frontier   # requeued for a real retry next cycle


def test_transport_error_recovers_and_resumes(isolated_state):
    """A brief blip is absorbed: after the reconnect probe succeeds the crawler retries the
    same tag, fetches it for real, and marks it scanned — all without crashing."""
    client = _FlakyClient()
    c = C.Crawler(client, revisit_after=0)
    c.frontier.clear()
    c.queued.clear()
    c._enqueue("ABC")

    new = asyncio.run(c.run(target_matches=5))

    assert new == 0                       # empty battle log -> no new matches, but no crash
    assert client.battlelog_calls >= 2    # it retried the tag after reconnecting
    assert "ABC" in c.visited             # and only marked it scanned once the fetch succeeded


def test_bad_tag_still_marked_scanned(isolated_state):
    """A per-tag BrawlStarsError (e.g. private profile / 404) is still marked scanned so we
    don't hammer it again — the transport-error handling must not regress that path."""

    class _NotFoundClient:
        async def get_battlelog(self, tag):
            raise BrawlStarsError(404, "not found")

        async def get_top_players(self, country="global", limit=200):
            return []

    c = C.Crawler(_NotFoundClient(), revisit_after=0)
    c.frontier.clear()
    c.queued.clear()
    c._enqueue("ABC")

    new = asyncio.run(c.run(target_matches=5))

    assert new == 0
    assert "ABC" in c.visited  # a real per-tag failure is recorded, as before


def test_disk_state_recovers_full_history_and_cooldowns(isolated_state, monkeypatch):
    """A bounded index still recovers old matches, unseen players, and every due re-scan."""
    monkeypatch.setattr(C.time, "time", lambda: 10_000.0)
    C.VISITED_PATH.write_text("OLD\nRECENT\t9900\nRECENT\t1\nDUE\t9000\n"
                              "BADTS\tbad\nONLYVISIT\t100\n", encoding="utf-8")
    rows = [
        {"match_key": "old-key", "player_tags": ["NEW", "OLD", "RECENT", "DUE"]},
        {"match_key": "old-key", "player_tags": ["NEW", "BADTS"]},
        {"match_key": "other-key", "player_tags": ["#NEW", "NEWER"]},
    ]
    original_matches = "\n".join(json.dumps(row) for row in rows) + "\nbroken-json\n"
    C.MATCHES_PATH.write_text(original_matches, encoding="utf-8")
    original_visits = C.VISITED_PATH.read_text(encoding="utf-8")
    c = C.Crawler(_FlakyClient(), revisit_after=1000)
    try:
        assert len(c.seen_matches) == 2
        assert "old-key" in c.seen_matches and "other-key" in c.seen_matches
        assert dict(c.visited) == {"OLD": 0, "RECENT": 9900, "DUE": 9000,
                                  "BADTS": 0, "ONLYVISIT": 100}
        assert set(c.frontier) == {"NEW", "OLD", "DUE", "BADTS", "NEWER", "ONLYVISIT"}
        assert len(c.frontier) == 6
        assert c.queued is c.frontier  # membership is the queue's index, not another set
        assert c._state.db.execute("PRAGMA cache_size").fetchone()[0] == -8192
        assert c._state.db.execute("PRAGMA temp_store").fetchone()[0] == 1
        assert C.MATCHES_PATH.read_text(encoding="utf-8") == original_matches
        assert C.VISITED_PATH.read_text(encoding="utf-8") == original_visits
    finally:
        c.close()

    once = C.Crawler(_FlakyClient(), revisit_after=0)
    try:
        assert set(once.frontier) == {"NEW", "NEWER"}
    finally:
        once.close()


def test_disk_frontier_preserves_fifo_retry_and_unique_membership(isolated_state):
    c = C.Crawler(_FlakyClient(), revisit_after=0)
    try:
        for tag in ("AAA", "BBB", "AAA", "CCC"):
            c._enqueue(tag)
        assert len(c.frontier) == 3
        assert c.frontier.popleft() == "AAA"
        assert "AAA" not in c.queued
        c._enqueue("AAA")  # retry goes to the tail
        assert list(c.frontier) == ["BBB", "CCC", "AAA"]
        assert [c.frontier.popleft() for _ in range(3)] == ["BBB", "CCC", "AAA"]
        assert not c.frontier
        with pytest.raises(IndexError):
            c.frontier.popleft()
        c._enqueue("DDD")
        assert list(c.frontier) == ["DDD"]
    finally:
        c.close()


def test_recovered_backlog_is_most_recently_seen_first(isolated_state):
    """History is file-ordered, but the queue follows each player's NEWEST sighting."""
    rows = [({"A", "B"}, 100), ({"C"}, 300), ({"A"}, 50), ({"B"}, 400), ({"NOTS"}, None)]
    C.MATCHES_PATH.write_text("".join(
        json.dumps({"match_key": str(i), "ts": ts, "player_tags": sorted(tags)}) + "\n"
        for i, (tags, ts) in enumerate(rows)), encoding="utf-8")
    C.VISITED_PATH.write_text("ONLYVISIT\t0\n", encoding="utf-8")
    c = C.Crawler(_FlakyClient(), revisit_after=1)
    try:
        # B's later 400 sighting beats its first-seen 100; A keeps its best (100), not 50.
        assert list(c.frontier) == ["B", "C", "A", "NOTS", "ONLYVISIT"]
        assert len(c.frontier) == 5
    finally:
        c.close()


def test_seeds_jump_the_queue_and_retries_go_to_the_tail(isolated_state):
    C.MATCHES_PATH.write_text(json.dumps({"match_key": "k", "ts": 500, "player_tags": ["OLD"]})
                              + "\n", encoding="utf-8")

    class Client:
        async def get_top_players(self, country=None, limit=200):
            return [{"tag": "#TOP"}, {"tag": "OLD"}]

    c = C.Crawler(Client(), revisit_after=1)
    try:
        asyncio.run(c.seed(["global"], seed_tags=["ME"]))
        # Seeds outrank every sighting; one already recovered from history is promoted in
        # place, and seeds tie FIFO by first insertion.
        assert list(c.frontier) == ["OLD", "ME", "TOP"]
        retry = c.frontier.popleft()
        c._enqueue(retry)
        assert list(c.frontier) == ["ME", "TOP", "OLD"]
    finally:
        c.close()


def test_fresh_battle_promotes_a_queued_player_and_counts_fresh(isolated_state, monkeypatch):
    monkeypatch.setattr(C.time, "time", lambda: 100_000.0)
    C.MATCHES_PATH.write_text("".join(
        json.dumps({"match_key": k, "ts": ts, "player_tags": tags}) + "\n"
        for k, ts, tags in [("a", 1_000, ["STALE"]), ("b", 5_000, ["MID"]),
                            ("c", 9_000, ["SCAN"])]), encoding="utf-8")
    fresh = Match("fresh", "", 99_000, "soloRanked", "gemGrab", 1, "map", [], [], True,
                  ["SCAN", "STALE"])
    old = Match("old", "", 2_000, "soloRanked", "gemGrab", 1, "map", [], [], True, ["SCAN"])

    class Client:
        async def get_battlelog(self, tag):
            return [fresh, old] if tag == "SCAN" else []

    monkeypatch.setattr(C, "parse_match", lambda entry, queried_tag: entry)
    c = C.Crawler(Client(), revisit_after=0)
    try:
        assert list(c.frontier) == ["SCAN", "MID", "STALE"]
        assert asyncio.run(c.run(target_matches=2)) == 2
        assert c.last_run_fresh == 1  # 99_000 is 1_000s old; 2_000 is ~27h old
        # STALE was just seen in a fresh battle, so it now outranks MID.
        assert list(c.frontier) == ["STALE", "MID"]
        c._enqueue("MID", C._recency(1))  # an older sighting never demotes
        assert list(c.frontier) == ["STALE", "MID"]
    finally:
        c.close()


def test_disk_index_round_trip_keeps_match_dedup_and_visit_log(isolated_state, monkeypatch):
    existing = Match("existing", "", 1, "soloRanked", "gemGrab", 1, "map", [], [], True,
                     ["AAA"])
    fresh = Match("new", "", 2, "soloRanked", "gemGrab", 1, "map", [], [], True,
                  ["AAA", "BBB"])
    original = json.dumps(asdict(existing)) + "\n"
    C.MATCHES_PATH.write_text(original, encoding="utf-8")

    class Client:
        async def get_battlelog(self, tag):
            return [existing, fresh, fresh]

    monkeypatch.setattr(C, "parse_match", lambda entry, queried_tag: entry)
    c = C.Crawler(Client(), revisit_after=0)
    try:
        assert asyncio.run(c.run(target_matches=1)) == 1
        assert len(c.seen_matches) == 2
        assert "AAA" in c.visited
        assert list(c.frontier) == ["BBB"]
    finally:
        c.close()
    assert C.MATCHES_PATH.read_text(encoding="utf-8").startswith(original)
    assert len(C.MATCHES_PATH.read_text(encoding="utf-8").splitlines()) == 2

    resumed = C.Crawler(Client(), revisit_after=0)
    try:
        assert len(resumed.seen_matches) == 2
        assert list(resumed.frontier) == ["BBB"]
        assert asyncio.run(resumed.run(target_matches=1)) == 0
        assert set(resumed.visited) == {"AAA", "BBB"}
        assert len(C.MATCHES_PATH.read_text(encoding="utf-8").splitlines()) == 2
    finally:
        resumed.close()


def test_index_failure_keeps_authoritative_visit_log(isolated_state, monkeypatch):
    """A failed disposable index must never replace the source log with a partial table."""
    original = "OLD\t1\nOLD\t2\n"
    C.VISITED_PATH.write_text(original, encoding="utf-8")

    class Client:
        async def get_battlelog(self, tag):
            return []

    c = C.Crawler(Client(), revisit_after=0)
    c._enqueue("NEW")
    mark = c._mark_scanned

    def fail_after_visit(tag, vis):
        mark(tag, vis)
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(c, "_mark_scanned", fail_after_visit)
    monkeypatch.setattr(c, "_compact_visited", lambda: pytest.fail("compacted a failed index"))
    try:
        with pytest.raises(sqlite3.OperationalError, match="disk is full"):
            asyncio.run(c.run(target_matches=1))
        saved = C.VISITED_PATH.read_text(encoding="utf-8")
        assert saved.startswith(original)
        assert saved[len(original):].startswith("NEW\t")
        assert len(saved.splitlines()) == 3
    finally:
        c.close()


def test_failed_initial_load_closes_temporary_index(isolated_state, monkeypatch):
    states = []
    real_state = C.DiskState

    def tracked_state():
        state = real_state()
        states.append(state)
        return state

    def fail_load(self):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(C, "DiskState", tracked_state)
    monkeypatch.setattr(C.Crawler, "_load_state", fail_load)
    with pytest.raises(sqlite3.OperationalError, match="disk full"):
        C.Crawler(None)
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        states[0].db.execute("SELECT 1")


def test_bounded_import_cache_keeps_cooldowns_and_dedup_across_clears(isolated_state, monkeypatch):
    monkeypatch.setattr(C, "IMPORT_TAG_CACHE_SIZE", 3)
    monkeypatch.setattr(C.time, "time", lambda: 10_000.0)
    C.VISITED_PATH.write_text("ELIGIBLE\t0\nRECENT\t9900\n", encoding="utf-8")
    rows = [["#ELIGIBLE", "ELIGIBLE", "RECENT"], ["THIRD"],
            ["ELIGIBLE", "#ELIGIBLE", "RECENT"]]
    C.MATCHES_PATH.write_text("".join(json.dumps({"match_key": str(i), "player_tags": tags})
                                     + "\n" for i, tags in enumerate(rows)), encoding="utf-8")
    imported = []
    recover = S.Frontier.recover

    def record_recover(self, tag, priority):
        imported.append(tag)
        recover(self, tag, priority)

    monkeypatch.setattr(S.Frontier, "recover", record_recover)
    c = C.Crawler(None, revisit_after=1000)
    try:
        # The cache skips normalized repeats and forgets them at its bound; the database
        # remains authoritative for membership and cooldown after a cache clear.
        assert imported == ["ELIGIBLE", "RECENT", "THIRD", "ELIGIBLE", "RECENT"]
        assert set(c.frontier) == {"ELIGIBLE", "THIRD"}
        assert len(c.frontier) == 2
        assert len(c.seen_matches) == 3
        assert c.visited["RECENT"] == 9900
    finally:
        c.close()
