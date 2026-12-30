"""Freeze the shared Knockout policy independently of the live statistics."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from bsdraft.api import main, schemas
from bsdraft.config import Settings
from bsdraft.data import reference
from bsdraft.engine import knockout, late_strength, scoring
from bsdraft.engine.engine import DraftEngine
from bsdraft.engine.state import DraftState
from bsdraft.engine.stats import DraftStats
from bsdraft.models.serve import WinProbModel

CANDIDATES = [16000001, 16000041, 16000047, 16000097, 16000026]
FIFTH = DraftState(15000440, "Knockout", [16000110, 16000064], [16000103, 16000038],
                   [16000004, 16000031, 16000043, 16000003, 16000065, 16000111],
                   rank_bracket="Masters", counterpick_risk=True)
SIXTH = replace(FIFTH, their_team=[*FIFTH.their_team, 16000037], we_pick_first=False,
                counterpick_risk=False, sixth_pick_blend=True)


def test_snapshot_and_forecast_match():
    kits, maps = knockout._load()
    assert knockout._FORECAST == late_strength._SHA256
    assert kits.keys() == {b.id for b in reference.pickable_brawlers()}
    assert set(maps) == {15000368, 15000440, 15000548, 15000703}
    assert sum(sum(m["picks"].values()) for m in maps.values()) == 2055 * 6
    assert all(0 <= x <= 1 for kit in kits.values() for x in kit)


@pytest.mark.parametrize("turn,expected", [
    (2, [-.0019808086, -.0019808086, -.0019808086, .0298929894, -.0019808086]),
    (3, [-.0020007907, .0079964379, -.0020007907, .0278826841, -.0020007907]),
    (4, [.0009835534, .0014121149, -.0022228115, .0171233722, -.0038018627]),
    (5, [.0047517072, .0011420849, .0000070928, .0143643494, -.0065706793]),
    (6, [.0047517072, .0011420849, .0000070928, .0143643494, -.0065706793]),
])
def test_rank_increments_match_offline_calculation(turn, expected):
    # Mandy creates the setup opportunity. Belle needs protection at three.
    # Angelo activates wide attacks. Late picks also value wall and spawn options.
    ours, theirs = {2: (0, 1), 3: (1, 1), 4: (1, 2), 5: (2, 2), 6: (2, 3)}[turn]
    board = DraftState(15000703, "Knockout", [16000046, 16000021][:ours],
                       [16000065, 16000079, 16000037][:theirs],
                       [16000030, 16000031, 16000032, 16000003, 16000003, 16000004],
                       we_pick_first=turn in (4, 5), rank_bracket="Masters",
                       counterpick_risk=turn < 6, sixth_pick_blend=turn == 6)
    probabilities = np.full(5, .5)
    probabilities.setflags(write=False)
    got = knockout.ranking_bonus(board, CANDIDATES, probabilities, turn)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)


def test_immobile_ally_for_fifth_pick_and_uncovered_entrants():
    # An immobile ally can trigger the area term even away from the back line.
    pool = CANDIDATES + [16000112]
    delta = knockout.ranking_bonus(FIFTH, pool, np.full(len(pool), .5), 5)
    np.testing.assert_allclose(delta, [.0082007921, -.0015443230, -.0022339151,
                                       .0127544517, -.0050688044, 0], atol=1e-10, rtol=0)
    for b, x in zip(pool, delta):
        assert knockout.ranking_bonus(FIFTH, [b], np.array([.5]), 5)[0] == pytest.approx(x)
    np.testing.assert_array_equal(
        knockout.ranking_bonus(FIFTH, pool[:3], np.array([0., 1., np.nan]), 5), [0., 0., 0.])


def test_ineligible_boards_keep_existing_scores(monkeypatch):
    for state in (replace(FIFTH, rank_bracket="Legendary"), replace(FIFTH, blind=True),
                  replace(FIFTH, mode="Bounty"), replace(FIFTH, map_id=999),
                  replace(FIFTH, solo_queue=False), replace(FIFTH, we_pick_first=False),
                  replace(FIFTH, counterpick_risk=False), replace(FIFTH, our_team=[16000112, 16000064])):
        assert knockout.ranking_bonus(state, CANDIDATES, np.full(5, .5), 5) is None
    assert knockout.ranking_bonus(FIFTH, CANDIDATES, np.full(5, .5), 1) is None
    monkeypatch.setattr(late_strength, "_SHA256", "replacement")
    assert knockout.ranking_bonus(FIFTH, CANDIDATES, np.full(5, .5), 5) is None


@pytest.mark.parametrize("state", [FIFTH, SIXTH])
def test_only_recommendation_scores_change(state, monkeypatch):
    root = DraftStats([])
    stats = DraftStats([], bracket="Masters", fallback=root)
    stats.map_games[state.map_id] = 2000
    for b in reference.pickable_brawlers():
        stats.bm_games[state.map_id, b.id] = 100
    engine = DraftEngine(root, WinProbModel(), {"Masters": stats})
    monkeypatch.setattr(main, "_engine", engine)
    monkeypatch.setattr(main, "settings", Settings(_env_file=None, late_counterpicks=True,
                        late_counterpick_brackets="Masters", sixth_pick_blend=True))
    with patch.object(knockout, "ranking_bonus", return_value=None):
        original = {r.brawler_id: r for r in engine.recommend_picks(state, top=200)}
    rows = engine.recommend_picks(state, top=200)
    assert original.keys() == {r.brawler_id for r in rows}
    assert any(r.score != original[r.brawler_id].score for r in rows)
    for r in rows:
        prior = original[r.brawler_id]
        assert replace(r, score=prior.score, base_score=prior.base_score) == prior
    cand = rows[0]
    assert scoring.score_candidate(state, cand.brawler_id, stats, engine.model) == cand
    roster = {cand.brawler_id: SimpleNamespace(score=.8, gaps=lambda: [])}
    owned, = engine.recommend_picks(state, roster=roster)
    assert owned.win_prob == cand.win_prob
    assert owned.base_score == pytest.approx(cand.base_score)
    req = dict(map_id=state.map_id, mode=state.mode, our_team=state.our_team,
               their_team=state.their_team, bans=state.bans, we_pick_first=state.we_pick_first,
               rank_bracket="Masters", top=12)
    full = main.recommend(schemas.RecommendRequest(**req)).picks
    rail = main.top_picks(schemas.TopPicksRequest(**req)).picks
    assert [(p.name, p.win_prob) for p in full] == [(r.name, r.win_prob) for r in rows[:12]]
    assert [(p.name, p.score) for p in rail] == [(r.name, round(r.score, 4)) for r in rows[:12]]
    with patch.object(knockout, "ranking_bonus", side_effect=AssertionError("unexpected bonus")):
        engine.recommend_picks(state, weights=scoring.DEFAULT_WEIGHTS)
        main.recommend(schemas.RecommendRequest(**req, counterpick_risk=False))
        with patch.object(late_strength, "_current_bundle", return_value=None):
            engine.recommend_picks(state)
