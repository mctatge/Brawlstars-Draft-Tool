"""Persistence of the optional fields in Supercell's November 2026 ranked battle log."""
import asyncio

import pytest

from bsdraft.collect import crawler
from bsdraft.collect.match import parse_match
from bsdraft.data import dataset
from bsdraft.engine import stats as draft_stats
from bsdraft.engine.stats_store import stats_payload


def _entry(queue_type):
    players = [
        {"tag": f"#TEST{i}", "brawler": {"id": 16000000 + i, "name": f"B{i}",
                                         "power": 11, "trophies": 19}}
        for i in range(6)
    ]
    # The same brawler can be banned by both teams.
    for index in (0, 3):
        players[index]["bannedBrawler"] = {"id": 16000020, "name": "Frank"}
    players[0]["stats"] = {"kills": 0, "deaths": 3, "damageDealt": 4200, "damageTaken": 6100,
                           "healing": 0, "modeStat": {"type": "goals", "value": 0}}
    players[1].update({"bannedBrawler": None, "stats": None})
    players[2].update({"bannedBrawler": {"id": 0}, "stats": {"kills": None, "modeStat": {}}})
    players[3]["stats"] = {"kills": 2, "modeStat": {"type": "unknownFutureMetric", "value": 1.5}}
    players[4]["stats"] = {"damageTaken": 0, "modeStat": {"type": "goals", "value": None}}
    return {"battleTime": "20261129T150000.000Z",
            "event": {"id": 15000001, "map": "Test map", "mode": "brawlBall"},
            "battle": {"type": queue_type, "result": "victory", "teams": [players[:3], players[3:]]}}


@pytest.mark.parametrize("queue_type", ["soloRanked", "teamRanked"])
def test_player_evidence_survives_crawler_jsonl(tmp_path, monkeypatch, queue_type):
    entry = _entry(queue_type)

    class FixtureClient:
        async def get_battlelog(self, tag):
            return [entry]

    path = tmp_path / "matches.jsonl"
    monkeypatch.setattr(crawler, "RAW_DIR", tmp_path)
    monkeypatch.setattr(crawler, "MATCHES_PATH", path)
    monkeypatch.setattr(crawler, "VISITED_PATH", tmp_path / "visited.txt")
    collector = crawler.Crawler(FixtureClient())
    try:
        collector._enqueue("TEST0")
        assert asyncio.run(collector.run(target_matches=1)) == 1
    finally:
        close = getattr(collector, "close", None)  # the disk-indexed crawler owns a connection
        if close is not None:
            close()

    row, = dataset.recent_matches(1, path)
    a, b = row["team_a"], row["team_b"]
    assert row["queue_type"] == queue_type and row["a_won"] is True
    assert a[0]["banned_brawler_id"] == b[0]["banned_brawler_id"] == 16000020
    assert a[0]["banned_brawler_name"] == b[0]["banned_brawler_name"] == "Frank"
    assert a[0]["stats"] == {"kills": 0, "deaths": 3, "damage_dealt": 4200, "damage_taken": 6100,
                            "healing": 0, "mode_stat": {"type": "goals", "value": 0}}
    assert b[0]["stats"] == {"kills": 2, "mode_stat": {"type": "unknownFutureMetric", "value": 1.5}}
    assert b[1]["stats"] == {"damage_taken": 0}
    legacy_keys = {"tag", "brawler_id", "brawler_name", "power", "trophies"}
    assert all(player.keys() == legacy_keys for player in (a[1], a[2], b[2]))

    # A research read returns the full record. The capped serving build retains only
    # fields used by the aggregate and still computes the same bracket and win.
    compact, = dataset.recent_matches(1, path, project=draft_stats._stats_fields)
    assert compact["team_a"][0] == {"brawler_id": 16000000, "power": 11, "trophies": 19}
    monkeypatch.setattr(dataset, "RAW_DIR", tmp_path)
    expected = stats_payload(*draft_stats.build_bracketed(matches=[row], min_matches=1))
    for cap in (0, 1):
        global_stats, brackets = draft_stats.build_bracketed(max_matches=cap, min_matches=1)
        assert global_stats.b_wins[16000000] == brackets["Masters"].b_wins[16000000] == 1.0
        assert stats_payload(global_stats, brackets) == expected
    assert draft_stats.DraftStats().b_wins[16000000] == 1.0


def test_legacy_entry_keeps_identity_when_optional_fields_are_added():
    entry = _entry("soloRanked")
    enriched = parse_match(entry, "#TEST0")
    for team in entry["battle"]["teams"]:
        for player in team:
            player.pop("bannedBrawler", None)
            player.pop("stats", None)
    legacy = parse_match(entry, "#TEST0")
    assert legacy.match_key == enriched.match_key
    assert legacy.player_tags == enriched.player_tags
    assert all("stats" not in player for player in legacy.team_a + legacy.team_b)
    entry["battle"]["type"] = "friendly"
    assert parse_match(entry, "#TEST0") is None
