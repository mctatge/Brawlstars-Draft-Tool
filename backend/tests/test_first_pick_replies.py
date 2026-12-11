"""First-pick previews use a real snake turn and compare named, available replies."""
from dataclasses import replace

import pytest

from bsdraft.api import main as api
from bsdraft.api.schemas import OwnedBrawler, RecommendRequest
from bsdraft.data import reference
from bsdraft.engine.engine import DraftEngine
from bsdraft.engine.state import DraftState
from bsdraft.engine.stats import DraftStats
from bsdraft.models.serve import WinProbModel


BELLES_ROCK = 15000368
GROM, MORTIS, EDGAR, GRAY, BROCK = [
    reference.brawler_by_name(name).id for name in ("Grom", "Mortis", "Edgar", "Gray", "Brock")
]
OPEN = DraftState(BELLES_ROCK, "Knockout", rank_bracket="Legendary")


@pytest.fixture
def engine():
    global_stats = DraftStats()
    legendary = DraftStats(bracket="Legendary", fallback=global_stats)
    legendary.map_games[BELLES_ROCK] = 1000
    for bid in (GROM, MORTIS, EDGAR, GRAY, BROCK):
        legendary.bm_games[BELLES_ROCK, bid] = 100
    return DraftEngine(global_stats, WinProbModel(), {"Legendary": legendary})


def test_preview_precedes_lock_and_uses_the_personalized_winner(engine, monkeypatch):
    # Restrict the player's roster to Grom. Enemies can still choose other brawlers.
    monkeypatch.setattr(api, "_engine", engine)
    monkeypatch.setattr(reference, "load_ranked_boosted", lambda: [])
    monkeypatch.setattr(api, "_personal_for", lambda tag: None)
    engine.bracket_stats["Legendary"].bm_games[BELLES_ROCK, GRAY] = 49
    calls = []

    def predict(ours, theirs, map_id, mode):
        assert ours == [[GROM]] and theirs[0] == []
        assert map_id == BELLES_ROCK and mode == "Knockout"
        assert {tuple(team) for team in theirs[1:]} == {(BROCK,), (MORTIS,)}
        calls.append(theirs)
        conditional = {MORTIS: 0.48, BROCK: 0.591}
        return [[0.60] + [conditional[team[0]] for team in theirs[1:]]]

    monkeypatch.setattr(engine.model, "prob_cross", predict)
    request = RecommendRequest(map_id=BELLES_ROCK, mode="Knockout", rank_bracket="Legendary",
                               bans=[EDGAR], personalize=True,
                               roster=[OwnedBrawler(id=GROM, mastery=0.5, power=11)])
    original = api.recommend(request)
    assert original.first_pick_reply_options is None and original.first_pick_replies == [] and calls == []
    result = api.recommend(request.model_copy(update={"preview_first_pick_replies": True}))
    assert result.picks == original.picks and [p.brawler_id for p in result.picks] == [GROM]
    assert len(calls) == 1
    assert set(result.first_pick_reply_options) >= {BROCK, GRAY, MORTIS}
    assert {GROM, EDGAR}.isdisjoint(result.first_pick_reply_options)
    [reply] = result.first_pick_replies
    assert (reply.brawler_id, reply.name, reply.win_prob) == (MORTIS, "Mortis", 0.48)
    assert reply.delta == pytest.approx(-0.12)


@pytest.mark.parametrize("overrides", [
    {"we_pick_first": False}, {"our_team": [BROCK]}, {"their_team": [MORTIS]},
    {"blind": True}, {"rank_bracket": "Masters"}, {"map_id": 99999999},
    {"mode": "unknown"},
])
def test_requires_opening_turn_and_map_rank_model_coverage(engine, overrides):
    assert engine.first_pick_preview(replace(OPEN, **overrides), GROM) == (None, [])


def test_thin_or_unknown_named_inputs_and_legacy_models_are_omitted(engine, monkeypatch):
    table = engine.bracket_stats["Legendary"]
    table.map_games[BELLES_ROCK] = 100
    table.bm_games[BELLES_ROCK, GROM] = 19
    assert engine.first_pick_preview(OPEN, GROM) == (None, [])
    table.bm_games[BELLES_ROCK, GROM] = 20
    table.bm_games[BELLES_ROCK, 99999999] = 100
    assert engine.first_pick_preview(OPEN, 99999999) == (None, [])
    # The export can predate an otherwise common opponent. Only a real pinned row
    # may identify that opponent, even when other brawlers have identical fallbacks.
    monkeypatch.delitem(engine.model._brawler_rows, MORTIS)
    open_board = replace(OPEN, bans=[EDGAR, GRAY, BROCK])
    options, replies = engine.first_pick_preview(open_board, GROM)
    assert options and MORTIS not in options and replies == []
    assert all(table.bm_games.get((BELLES_ROCK, bid), 0) == 0 for bid in options)
    exhausted = replace(open_board, bans=open_board.bans + options)
    assert engine.first_pick_preview(exhausted, GROM) == ([], [])
    engine.model.cfg = {"mask_row": None}
    assert engine.first_pick_preview(OPEN, GROM) == (None, [])
    engine.model = None
    assert engine.first_pick_preview(OPEN, GROM) == (None, [])


def test_named_drops_match_individual_board_predictions(engine):
    model = engine.model
    baseline = model.prob([GROM], [], OPEN.map_id, OPEN.mode)
    expected = sorted((model.prob([GROM], [bid], OPEN.map_id, OPEN.mode), bid)
                      for bid in (MORTIS, EDGAR, GRAY, BROCK))
    expected = [(p, bid) for p, bid in expected if baseline - p >= 0.02][:3]
    _, result = engine.first_pick_preview(OPEN, GROM)
    assert [r["brawler_id"] for r in result] == [bid for _, bid in expected]
    for r, (p, _) in zip(result, expected):
        assert r["win_prob"] == pytest.approx(p, abs=1e-6)
        assert r["delta"] == pytest.approx(p - baseline, abs=1e-6)
