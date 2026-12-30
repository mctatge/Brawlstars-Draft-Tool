"""Pick six has fully known opponents. No reply simulation or class-prior change."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from bsdraft.api import main, schemas
from bsdraft.config import Settings
from bsdraft.engine import late_strength, scoring
from bsdraft.engine.engine import DraftEngine
from bsdraft.engine.state import DraftState
from bsdraft.engine.stats import DraftStats
from bsdraft.models.serve import WinProbModel

DRACO, KAZE = 16000080, 16000094
BOARD = DraftState(15000072, "Heist", [16000059, 16000003], [16000042, 16000015, 16000073],
                   [16000012, 16000012, 16000027, 16000079], we_pick_first=False,
                   rank_bracket="Legendary", sixth_pick_blend=True)
OFF = replace(BOARD, sixth_pick_blend=False)


@pytest.fixture
def engine(monkeypatch):
    root = DraftStats([])
    stats = DraftStats([], bracket="Legendary", fallback=root)
    stats.map_games[BOARD.map_id] = 1000
    engine = DraftEngine(root, WinProbModel(), {"Legendary": stats})
    monkeypatch.setattr(main, "_engine", engine)
    config = Settings(_env_file=None, late_counterpicks=True,
                      late_counterpick_brackets="Legendary", sixth_pick_blend=True)
    monkeypatch.setattr(main, "settings", config)
    return engine


def request(**changes):
    return dict(dict(map_id=BOARD.map_id, mode=BOARD.mode, our_team=BOARD.our_team,
                     their_team=BOARD.their_team, bans=BOARD.bans, we_pick_first=False,
                     solo_queue=True, rank_bracket="Legendary", top=200), **changes)


def test_sixth_direct_probabilities_and_score_parity(engine):
    stats = engine.bracket_stats["Legendary"]
    pool = [DRACO, KAZE]
    with patch.object(late_strength, "_forecast", side_effect=AssertionError("No reply left")):
        direct = late_strength.complete(BOARD, np.array(pool), stats)
        np.testing.assert_allclose(direct, [.526889, .588902], atol=1e-6, rtol=0)
        baseline = {r.brawler_id: r for r in engine.recommend_picks(OFF, top=200)}
        actual = {r.brawler_id: r for r in engine.recommend_picks(BOARD, top=200)}
        assert actual.keys() == baseline.keys()
        for bid, prob in zip(pool, direct):
            pick = actual[bid]
            assert pick.win_prob == pytest.approx((baseline[bid].win_prob + prob) / 2)
            assert pick == scoring.score_candidate(BOARD, bid, stats, engine.model)
            owned, = engine.recommend_picks(
                BOARD, roster={bid: SimpleNamespace(score=.8, gaps=lambda: [])})
            assert (owned.win_prob, owned.base_score) == (pick.win_prob, pick.base_score)
        for bid, pick in actual.items():
            old = baseline[bid]
            assert pick.base_score - old.base_score == pytest.approx((pick.win_prob - old.win_prob) / 2)
            assert pick.role_fit == old.role_fit
        assert engine.recommend_picks(BOARD, weights=scoring.DEFAULT_WEIGHTS) == engine.recommend_picks(OFF)
        assert scoring.score_candidate(BOARD, DRACO, stats, engine.model,
                                       weights=scoring.DEFAULT_WEIGHTS) == baseline[DRACO]


def test_api_and_post_lock_consistency(engine):
    req = request(counterpick_risk=True)
    picks = main.recommend(schemas.RecommendRequest(**req)).picks
    rail = main.top_picks(schemas.TopPicksRequest(**req)).picks
    assert [(p.brawler_id, round(p.score, 4)) for p in picks] == [(p.brawler_id, p.score) for p in rail]
    assert picks == main.recommend(schemas.RecommendRequest(**request())).picks
    assert not BOARD.picked_or_banned().intersection(p.brawler_id for p in picks)
    for bid in (KAZE, DRACO):
        locked = [*BOARD.our_team, bid]
        value = next(p.win_prob for p in picks if p.brawler_id == bid)
        done = main.recommend(schemas.RecommendRequest(**request(our_team=locked)))
        assert all(p.win_prob == pytest.approx(value) for p in done.picks)
        reverse = request(our_team=BOARD.their_team, their_team=locked, we_pick_first=True)
        mirrored = main.recommend(schemas.RecommendRequest(**reverse)).picks
        assert mirrored and all(p.win_prob == pytest.approx(1 - value, abs=.000051) for p in mirrored)
    for schema in (schemas.RecommendRequest, schemas.TopPicksRequest):
        assert main._draft_state(schema(**req)).sixth_pick_blend
        assert not main._draft_state(schema(**req)).counterpick_risk
        for change in [dict(we_pick_first=True), dict(blind=True), dict(solo_queue=False),
                       dict(counterpick_risk=False), dict(rank_bracket="Mythic"),
                       dict(their_team=BOARD.their_team[:2]), dict(our_team=[*BOARD.our_team, 1, 2])]:
            assert not main._draft_state(schema(**request(**change))).sixth_pick_blend
    assert not main._draft_state(schemas.RecommendRequest(**request(phase="ban"))).sixth_pick_blend
    assert main.health()["sixth_pick_blend"]
    main.settings.sixth_pick_blend = False
    assert not main.health()["sixth_pick_blend"]
    assert main.recommend(schemas.RecommendRequest(**req)).picks != picks
    assert main.recommend(schemas.RecommendRequest(**req)).picks == main.recommend(
        schemas.RecommendRequest(**request(counterpick_risk=False))).picks


def test_staged_sixth_pick_keeps_other_blends_and_uses_regular_model(engine):
    rey, ruby = 16000112, 16000113
    expected = engine.recommend_picks(BOARD, top=200)
    assert expected != engine.recommend_picks(OFF, top=200)
    banned = replace(BOARD, bans=[*BOARD.bans, rey, ruby])
    assert engine.recommend_picks(banned, top=200) == expected
    engine.stats.b_games[rey] = scoring.MIN_RECO_GAMES
    picks = engine.recommend_picks(BOARD, top=200)
    assert [p for p in picks if p.brawler_id != rey] == expected
    fresh = next(p for p in picks if p.brawler_id == rey)
    stats = engine.bracket_stats[BOARD.rank_bracket]
    assert fresh == scoring.score_candidate(OFF, rey, stats, engine.model)
    locked = replace(BOARD, our_team=[*BOARD.our_team, rey])
    done = engine.recommend_picks(locked, top=200)
    assert done and all(p.win_prob == pytest.approx(fresh.win_prob) for p in done)


def test_invalid_models_and_inputs_fall_back(engine):
    stats = engine.bracket_stats["Legendary"]
    assert scoring.final_team_probabilities(BOARD, [DRACO], stats, [None]) == [None]
    for change in (dict(our_team=[DRACO, DRACO]), dict(bans=[*BOARD.bans, DRACO]),
                   dict(bans=[-1]), dict(map_id=-1), dict(mode="Bounty"), dict(blind=True),
                   dict(rank_bracket="Masters"), dict(solo_queue=False)):
        assert late_strength.complete(replace(BOARD, **change), [DRACO], stats) is None
    with patch.object(late_strength, "_current_bundle", return_value=None):
        assert engine.recommend_picks(BOARD) == engine.recommend_picks(OFF)
    stats.analysis_era_id = "stale"
    assert engine.recommend_picks(BOARD) == engine.recommend_picks(OFF)
    stats.analysis_era_id = ""
    stats.map_games.clear()
    assert engine.recommend_picks(BOARD) == engine.recommend_picks(OFF)
