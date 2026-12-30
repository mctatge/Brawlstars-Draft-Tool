"""Offline panel snapshots. Network calls are faked even on the home runner."""
import asyncio
import gzip
import json
import stat
import zlib

import pytest

from bsdraft.collect import buffy_panel as panel
from bsdraft.collect.panel_inventory import InventoryWriter, ownership


def profile():
    return {"brawlers": [
        {"id": 10, "gadgets": [{"id": 1}], "starPowers": [], "power": 11,
         "gears": [{"id": 62000017}, {"id": 62000006}], "hyperCharges": [{"id": 9}],
         "buffies": {"gadget": True, "starPower": False, "hyperCharge": False}},
        {"id": 11, "power": 10, "gears": [], "hyperCharges": [],
         "buffies": {"gadget": False, "starPower": None}},
    ]}


def test_snapshot_preserves_unknown_and_all_gear_ids():
    actual = ownership(profile())
    assert actual["10"] == {"gd": [1], "sp": [], "gr": [62000006, 62000017], "power": 11,
                            "hc": True, "bf": {"gadget": True, "star_power": False, "hypercharge": False}}
    assert actual["11"] == {"gd": None, "sp": None, "gr": [], "power": 10, "hc": False,
                            "bf": {"gadget": False}}
    bad = {"id": 12, "gadgets": [{"id": 3}, {}], "gears": [{"id": 1}, {"id": 1}],
           "starPowers": [{"id": False}], "hyperCharges": [{}]}
    assert all(x is None for x in ownership({"brawlers": [bad]})["12"].values())
    assert ownership({"brawlers": [bad, bad]}) == {}


def battle():
    teams = [[{"tag": "#FOCAL" if b == 10 else f"#OTHER{b}",
               "brawler": {"id": b, "power": 11, "trophies": 17 if b == 10 else 16}}
              for b in side] for side in [[1, 2, 3], [4, 10, 5]]]
    return {"battleTime": "20261206T120000.000Z", "event": {"id": 15000368, "mode": "knockout"},
            "battle": {"type": "soloRanked", "result": "victory", "teams": teams}}


@pytest.fixture
def fake_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "PANEL_DIR", tmp_path)
    monkeypatch.setattr(panel, "VISITS_PATH", tmp_path / "visits.jsonl")
    monkeypatch.setattr(panel, "COHORT_PATH", tmp_path / "cohort.json")
    calls = []
    class Client:
        def __init__(self, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def get_player(self, tag):
            calls.append("player")
            return profile()

        async def get_battlelog(self, tag):
            calls.append("log")
            return [battle()]

    monkeypatch.setattr(panel, "BrawlStarsClient", Client)
    def visit():
        calls.clear()
        result = asyncio.run(panel._visit_all(["FOCAL"], {}, frozenset({10}), 4, False))
        assert calls == ["player", "log"]
        assert result["visited"] == 1
        return result
    return visit


def test_two_passes_legacy_format_and_private_id(tmp_path, fake_pass):
    for _ in range(2):
        assert fake_pass()["inventory"] == 1
    old = [json.loads(line) for line in panel.VISITS_PATH.read_text().splitlines()]
    assert old[0]["bf"] == {"10": [1, 0, 0]} and old[0]["hc"] == {"10": 1}
    assert len(old[0]["games"][0]) == 5
    path = tmp_path / "inventory.jsonl.gz"
    for item in [path, tmp_path / ".inventory-key"]:
        assert stat.S_IMODE(item.stat().st_mode) == 0o600
    content = gzip.decompress(path.read_bytes())
    assert b"FOCAL" not in content and b"OTHER" not in content
    a, b = [json.loads(line) for line in content.splitlines()]
    assert a["tag"] == b["tag"] and len(a["tag"]) == 32
    assert a["b"] == ownership(profile())
    assert a["games"][0] == old[0]["games"][0] + [
        15000368, "knockout", 17, [4, 10, 5], [1, 2, 3], 11, "soloRanked"]
    assert a["ts"] == old[0]["ts"]


def test_truncated_tail_and_bad_crc(tmp_path, fake_pass):
    fake_pass()
    path = tmp_path / "inventory.jsonl.gz"
    good = path.read_bytes()
    path.write_bytes(good + good[:-1])
    assert fake_pass()["inventory"] == 1
    assert len(gzip.decompress(path.read_bytes()).splitlines()) == 2
    bad = bytearray(good)
    bad[-8] ^= 1
    path.write_bytes(bad)
    with pytest.raises(zlib.error):
        InventoryWriter(path)
    assert path.read_bytes() == bad
    assert fake_pass()["inventory_error"] == 1


def test_write_failure_does_not_break_buffy_history(fake_pass, monkeypatch):
    def fail(*a):
        raise OSError("disk error")
    monkeypatch.setattr(InventoryWriter, "append", fail)
    assert fake_pass()["inventory_error"] == 1
    assert panel.load_cohort()["FOCAL"]["last"] == json.loads(panel.VISITS_PATH.read_text())["ts"]
