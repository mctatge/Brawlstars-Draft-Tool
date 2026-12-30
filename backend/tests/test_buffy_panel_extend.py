"""Extending the panel and seeding into it. Offline: the visit pass is stubbed."""
import json

import pytest

from bsdraft.collect import buffy_panel as panel

NOW = 1_798_640_000
END = NOW + 50 * 86400


@pytest.fixture
def cohort_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "PANEL_DIR", tmp_path)
    monkeypatch.setattr(panel, "COHORT_PATH", tmp_path / "cohort.json")
    monkeypatch.setattr(panel, "LOCK_PATH", tmp_path / ".lock")
    monkeypatch.setattr(panel.time, "time", lambda: NOW)
    monkeypatch.setattr(panel, "load_buffie_brawlers", lambda: frozenset({10}))
    visited = []

    async def visit(tags, cohort, buffy_ids, rate, seeding):
        visited.append((list(tags), seeding))
        return panel.Counter(visited=len(tags))

    monkeypatch.setattr(panel, "_visit_all", visit)
    panel.save_cohort({
        "ACTIVE": {"added": 1, "until": NOW + 86400, "b": [10], "last": NOW - 90000},
        "LONGER": {"added": 1, "until": END + 5, "b": [10], "last": NOW - 90000},
        "EXPIRED": {"added": 1, "until": NOW - 1, "b": [10], "last": NOW - 90000},
        "RETIRED": {"added": 1, "until": 0, "b": [10], "last": NOW - 90000},
    })
    return tmp_path, visited


def test_extend_moves_only_active_players_and_backs_up(cohort_dir):
    path, visited = cohort_dir
    before = json.loads((path / "cohort.json").read_text())
    assert panel.run(0, 7, 28, 4, extend_to=END)["extended"] == 1
    after = panel.load_cohort()
    assert after.pop("ACTIVE") == {**before.pop("ACTIVE"), "until": END}
    assert after == before                       # longer stays, expired and retired are untouched
    assert visited == []
    [backup] = path.glob("cohort.backup-*.json")
    assert json.loads(backup.read_text())["ACTIVE"]["until"] == NOW + 86400
    assert panel.run(0, 7, 28, 4, extend_to=END)["extended"] == 0


def test_seed_with_extend_gives_everyone_the_same_end(cohort_dir):
    path, visited = cohort_dir
    log = path / "log.jsonl"
    side = lambda *tags: [{"tag": t, "brawler_id": 10} for t in tags]
    row = lambda ts, *tags: json.dumps({"ts": ts, "a_won": True, "team_a": side(*tags), "team_b": []})
    log.write_text("\n".join([row(NOW - 100, "NEW1", "ACTIVE", "RETIRED"), row(NOW - 90, "NEW1", "NEW2"),
                              row(NOW - 30 * 86400, "OLD")]) + "\n")
    panel.run(5, 7, 28, 4, extend_to=END, matches=log)
    assert visited == [(["NEW1", "NEW2"], True)]
    cohort = panel.load_cohort()
    assert {t: cohort[t]["until"] for t in ("ACTIVE", "NEW1", "NEW2", "RETIRED")} == {
        "ACTIVE": END, "NEW1": END, "NEW2": END, "RETIRED": 0}
    assert cohort["NEW1"]["added"] == NOW


def test_plain_pass_neither_extends_nor_backs_up(cohort_dir):
    path, visited = cohort_dir
    before = (path / "cohort.json").read_text()
    panel.run(0, 7, 28, 4)
    assert visited == [(["ACTIVE", "LONGER"], False)]
    assert (path / "cohort.json").read_text() == before and not list(path.glob("cohort.backup-*"))
