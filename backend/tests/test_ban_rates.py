"""Historical team bans and picks among available drafts. No personal identifiers in the artifact."""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from bsdraft.data.balance_eras import load_balance_eras
from bsdraft.engine import ban_rates, bans
from bsdraft.engine.state import DraftState
from scripts.export_ban_rates import draft_counts


def match(ts=10):
    players = [
        dict(tag=f"T{i}", trophies=20, brawler_id=i + 1, banned_brawler_id=ban)
        for i, ban in enumerate((7, 8, 9, 7, 10, 11))
    ]
    return dict(ts=ts, queue_type="soloRanked", team_a=players[:3], team_b=players[3:], map_id=99)


def test_one_set_two_ban_slots_one_closed_draft(monkeypatch):
    monkeypatch.setattr("scripts.export_ban_rates.MIN_DRAFTS", 1)
    first, second = match(), match(11)
    second["team_a"], second["team_b"] = second["team_b"], second["team_a"]
    [(rank, mid, n, counts)] = draft_counts([first, second], 10, 12, set())
    assert (rank, mid, n) == ("Masters", 99, 1)
    assert counts[7] == [2, 1, 0]
    assert counts[1] == [0, 0, 1]
    assert not draft_counts([first, second], 10, 11, set())
    assert not draft_counts([second, first], 10, 11, set())
    assert not draft_counts([first], 10, 12, {"T1"})
    assert not draft_counts([match(9)], 10, 12, set())
    for invalid in (None, 1, 8):
        bad = match()
        bad["team_a"][0]["banned_brawler_id"] = invalid
        assert not draft_counts([bad], 10, 12, set())


def test_packaged_counts_and_coverage(monkeypatch):
    # A later balance manifest should deactivate these rates without breaking CI.
    old = next(e for e in load_balance_eras() if e.id == "2026-11-11")
    load = ban_rates._load.__wrapped__
    with patch.object(ban_rates, "current_balance_era", return_value=old):
        loaded = load()
    with patch.object(ban_rates, "current_balance_era", return_value=replace(old, id="next")):
        assert load() is None
    monkeypatch.setattr(ban_rates, "_load", lambda: loaded)
    era, before, tables = loaded
    assert len(tables) == 72
    assert sum(t.drafts for (rank, _), t in tables.items() if rank == "Masters") == 21783
    st = DraftState(15000050, "Heist", rank_bracket="Masters")
    stats = SimpleNamespace(
        bracket="Masters", analysis_era_id=era.id, analysis_start_ts=era.start_ts, ts_max=before
    )
    expected = tables["Masters", st.map_id]
    for friendly in ([], [123], [123, 456]):
        assert ban_rates.for_board(replace(st, bans=friendly), stats) is expected
    for changed in (
        dict(bans=[1, 2, 3]),
        dict(map_id=0),
        dict(blind=True),
        dict(solo_queue=False),
        dict(our_team=[1]),
        dict(rank_bracket="Diamond"),
    ):
        assert ban_rates.for_board(replace(st, **changed), stats) is None
    for changed in (
        dict(ts_max=before - 1),
        dict(bracket=None),
        dict(analysis_era_id="stale"),
        dict(analysis_start_ts=0),
    ):
        assert ban_rates.for_board(st, SimpleNamespace(**{**vars(stats), **changed})) is None


def test_corrupt_and_old_tables_fall_back(tmp_path, monkeypatch):
    packet = json.loads(ban_rates.PATH.read_bytes())
    target = tmp_path / "bad.json"
    monkeypatch.setattr(ban_rates, "PATH", target)
    load = ban_rates._load.__wrapped__
    assert load() is None
    target.write_text("invalid")
    assert load() is None
    target.write_text(json.dumps({**packet, "era": "prior"}))
    assert load() is None
    packet["rows"][0][3]["1"] = [1, 2, 3]
    target.write_text(json.dumps(packet))
    assert load() is None


def test_ban_use_and_survival_stay_local_to_the_ban_board():
    rates = ban_rates.BanRates(100, {1: (180, 90, 5), 2: (40, 30, 20)})
    state = DraftState(99, "Heist", rank_bracket="Masters", bans=[4, 5])
    stats = SimpleNamespace(
        brawler_rate=lambda *_: SimpleNamespace(winrate=0.5, confidence=0.9), use_rate=lambda *_: 0.1
    )
    model = SimpleNamespace(
        available=True, supports_partial=True, prob_batch=lambda teams, *_: [0.5] * len(teams)
    )
    roster = [SimpleNamespace(id=i, cls="Tank") for i in range(1, 6)]
    with (
        patch.object(bans.R, "ranked_brawlers", return_value=roster),
        patch.object(ban_rates, "for_board", return_value=rates),
        patch.object(bans, "_sides", return_value={x: (1.0, 1.0) for x in range(1, 4)}),
        patch.object(bans, "_survival", return_value={x: 0.6 for x in range(1, 4)}),
        patch.object(bans, "_denial", wraps=bans._denial) as denial,
    ):
        recs = {r.brawler_id: r for r in bans.recommend(state, stats, model)}
        assert set(recs) == {1, 2, 3}
        assert recs[1].use_rate == pytest.approx(7 / 30)
        assert recs[2].use_rate == pytest.approx(22 / 90)
        assert recs[1].use_when_open and recs[2].use_when_open
        assert recs[3].use_rate == 0.1 and not recs[3].use_when_open
        assert denial.call_count == 2
        for call in denial.call_args_list:
            assert call.args[2] == pytest.approx({1: bans.MIN_SURVIVAL, 2: 0.8, 3: 0.6})
        assert all(r.use_rate == 0.1 for r in bans.recommend(state, stats, None))
        assert stats.use_rate(1, 99) == 0.1
