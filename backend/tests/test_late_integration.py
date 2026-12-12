"""Public, personalized and single-candidate entry points must agree on the same draft."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from bsdraft.api import main, schemas
from bsdraft.config import Settings, settings
from bsdraft.constants import PROCESSED_DIR
from bsdraft.data import reference
from bsdraft.engine import scoring
from bsdraft.engine.engine import DraftEngine
from bsdraft.engine.state import DraftState
from bsdraft.engine.stats import DraftStats
from bsdraft.models.serve import WinProbModel

RANKS = ("Mythic", "Legendary", "Masters")
FP = 15000440
GENE, GROM, SPIKE, GUS, SPROUT, EDGAR, MICO = (
    16000021, 16000048, 16000005, 16000061, 16000037, 16000043, 16000075)
STATE = DraftState(FP, "Knockout", [GENE], [SPIKE, GUS], [16000001],
                   rank_bracket="Legendary", counterpick_risk=True)


@pytest.fixture(scope="module")
def engine():
    global_stats = DraftStats([])
    tables = {rank: DraftStats([], bracket=rank, fallback=global_stats) for rank in RANKS}
    for stats in tables.values():
        stats.map_games[FP] = 3000
        for b in reference.pickable_brawlers():
            stats.bm_games[FP, b.id] = 150
            stats.bm_wins[FP, b.id] = 75
    model = WinProbModel(PROCESSED_DIR / "winprob.npz")
    assert model.available and model.supports_partial
    return DraftEngine(global_stats, model, tables)


@pytest.mark.parametrize("state", [STATE, replace(STATE, our_team=[GENE, GROM])])
def test_public_and_personalized_paths(engine, state):
    baseline = engine.recommend_picks(replace(state, counterpick_risk=False), top=200)
    with patch.object(scoring, "role_fit", side_effect=AssertionError("class prior consulted")):
        picks = engine.recommend_picks(state, top=200)
        assert picks != baseline
        assert all(p.role_fit == .5 and p.exposure is None and p.response is None for p in picks)
        assert not state.picked_or_banned().intersection(p.brawler_id for p in picks)
        p = next(p for p in picks if p.brawler_id == SPROUT)
        assert p == scoring.score_candidate(state, SPROUT, engine.bracket_stats["Legendary"], engine.model)
        roster = {SPROUT: SimpleNamespace(score=.75, gaps=lambda: [])}
        only, = engine.recommend_picks(state, roster=roster)
        assert only.base_score == p.base_score
        assert only.win_prob == p.win_prob
        for other in (replace(state, bans=state.bans + [EDGAR]),
                      replace(state, bans=state.bans + [MICO])):
            changed = engine.recommend_picks(other, roster=roster)[0]
            assert changed.win_prob != p.win_prob
    assert engine.recommend_picks(state, top=200, weights=scoring.DEFAULT_WEIGHTS) == baseline


@pytest.mark.parametrize("change", [
    dict(our_team=[], their_team=[]),  # 1
    dict(our_team=[], their_team=[SPIKE], we_pick_first=False),  # 2
    dict(our_team=[GENE], their_team=[SPIKE], we_pick_first=False),  # 3
    dict(our_team=[GENE, GROM], their_team=[SPIKE, GUS, EDGAR], we_pick_first=False),  # 6
    dict(blind=True), dict(we_pick_first=False), dict(our_team=[GENE, SPIKE]),
    dict(solo_queue=False), dict(rank_bracket=None), dict(rank_bracket="Diamond"),
    dict(bans=[GENE]), dict(mode="unknown"), dict(map_id=-1),
])
def test_no_change_elsewhere(engine, change):
    state = replace(STATE, **change)
    assert engine.recommend_picks(state, top=200) == engine.recommend_picks(
        replace(state, counterpick_risk=False), top=200)


def test_missing_model_or_bundle_keeps_baseline(engine):
    for test in (engine, DraftEngine(engine.stats, None, engine.bracket_stats)):
        baseline = test.recommend_picks(replace(STATE, counterpick_risk=False))
        with patch("bsdraft.engine.late_strength._load", return_value=None):
            assert test.recommend_picks(STATE) == baseline


@pytest.mark.parametrize("our", [[GENE], [GENE, GROM]])
def test_both_endpoints_require_explicit_activation(engine, monkeypatch, our):
    monkeypatch.setattr(main, "_engine", engine)
    monkeypatch.setattr(settings, "late_counterpicks", False)
    monkeypatch.setattr(settings, "late_counterpick_brackets", "Legendary")
    body = dict(map_id=FP, mode=STATE.mode, our_team=our, their_team=STATE.their_team,
                bans=STATE.bans, rank_bracket="Legendary", top=15)

    def api(**kw):
        req = {**body, **kw}
        picks = main.recommend(schemas.RecommendRequest(**req)).picks
        meta = main.top_picks(schemas.TopPicksRequest(**req)).picks
        scores = [(p.brawler_id, round(p.score, 4)) for p in picks]
        assert scores == [(p.brawler_id, p.score) for p in meta]
        return scores

    default = api()
    assert api(counterpick_risk=True) == default
    monkeypatch.setattr(settings, "late_counterpicks", True)
    assert api() == api(counterpick_risk=True, solo_queue=False) == default
    assert api(counterpick_risk=True) != default
    with patch("bsdraft.engine.late_strength.project", side_effect=AssertionError("ban forecast")):
        assert main.recommend(schemas.RecommendRequest(
            **body, counterpick_risk=True, phase="ban")).phase == "ban"


@pytest.mark.parametrize("rank", RANKS)
@pytest.mark.parametrize("our", [[GENE], [GENE, GROM]])
def test_rollout_isolates_ranks_and_preserves_all_scores(engine, monkeypatch, our, rank):
    monkeypatch.setattr(main, "_engine", engine)
    monkeypatch.setenv("LATE_COUNTERPICKS", "true")
    state = replace(STATE, rank_bracket=rank, our_team=our)
    body = dict(map_id=FP, mode=state.mode, our_team=our, their_team=state.their_team,
                bans=state.bans, rank_bracket=rank, counterpick_risk=True, top=200)
    # Compare the complete, ordered responses with the unchanged engine paths. All
    # ranks have supported tables so a fallback cannot conceal a leaking gate.
    baseline = engine.recommend_picks(replace(state, counterpick_risk=False), top=200)
    forecast = engine.recommend_picks(state, top=200)
    assert forecast != baseline
    for rollout, enabled in [
        ("Mythic", {"Mythic"}), ("Legendary", {"Legendary"}), ("Masters", {"Masters"}),
        ("Mythic, Legendary", {"Mythic", "Legendary"}), ("", set()), ("Legendary,Pro", set()),
    ]:
        monkeypatch.setenv("LATE_COUNTERPICK_BRACKETS", rollout)
        monkeypatch.setattr(main, "settings", Settings(_env_file=None))
        expected = forecast if rank in enabled else baseline
        picks = main.recommend(schemas.RecommendRequest(**body)).picks
        meta = main.top_picks(schemas.TopPicksRequest(**body)).picks
        assert picks == [schemas.PickRec(**vars(p)) for p in expected]
        assert [(p.brawler_id, p.score) for p in meta] == [
            (p.brawler_id, round(p.score, 4)) for p in expected]


@pytest.mark.parametrize("value", [
    None, "", "  ", "*", "legendary", "Legendary,Pro", "Legendary,Mythic II",
    "Legendary,,Masters", "Legendary,", ",Legendary", "Legendary, Legendary",
])
def test_missing_or_malformed_allowlist_disables_every_bracket(monkeypatch, value):
    monkeypatch.setenv("LATE_COUNTERPICKS", "true")
    if value is None:
        monkeypatch.delenv("LATE_COUNTERPICK_BRACKETS", raising=False)
    else:
        monkeypatch.setenv("LATE_COUNTERPICK_BRACKETS", value)
    config = Settings(_env_file=None)
    monkeypatch.setattr(main, "settings", config)
    assert config.late_counterpicks
    for rank in (*RANKS, None, "", "Pro"):
        req = schemas.RecommendRequest(map_id=FP, mode=STATE.mode, rank_bracket=rank,
                                       counterpick_risk=True)
        assert not main._late_counterpick_enabled(req)
