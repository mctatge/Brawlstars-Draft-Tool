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
REY, RUBY = 16000112, 16000113
FP = 15000440
GENE, GROM, SPIKE, GUS, SPROUT, EDGAR, MICO = (
    16000021, 16000048, 16000005, 16000061, 16000037, 16000043, 16000075)
STATE = DraftState(FP, "Knockout", [GENE], [SPIKE, GUS], [16000001],
                   rank_bracket="Legendary", counterpick_risk=True)
OPEN_SEATS = [
    replace(STATE, our_team=[], their_team=[]),
    replace(STATE, our_team=[], their_team=[GENE], we_pick_first=False),
    replace(STATE, our_team=[SPIKE], their_team=[GENE], we_pick_first=False),
    STATE,
    replace(STATE, our_team=[GENE, GROM]),
]
SEAT_IDS = [f"pick-{i}" for i in range(1, 6)]


def request_body(state):
    return dict(map_id=state.map_id, mode=state.mode, our_team=state.our_team,
                their_team=state.their_team, we_pick_first=state.we_pick_first,
                bans=state.bans, rank_bracket=state.rank_bracket, top=200)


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


@pytest.mark.parametrize("state", OPEN_SEATS, ids=SEAT_IDS)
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
    dict(our_team=[], their_team=[], we_pick_first=False),  # their opener
    dict(our_team=[GENE], their_team=[]),  # their second pick
    dict(our_team=[], their_team=[SPIKE, GUS]),  # skipped opener
    dict(our_team=[GENE, GROM], their_team=[SPIKE, GUS, EDGAR], we_pick_first=False),  # 6
    dict(blind=True), dict(we_pick_first=False), dict(our_team=[GENE, SPIKE]),
    dict(solo_queue=False), dict(rank_bracket=None), dict(rank_bracket="Diamond"),
    dict(bans=[GENE]), dict(bans=[16000001] * 7), dict(bans=[-1]),
    dict(mode="unknown"), dict(map_id=-1),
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


@pytest.mark.parametrize("state", [OPEN_SEATS[0], STATE], ids=["opening", "fourth"])
def test_staged_bans_and_new_candidates_preserve_fitted_forecasts(engine, state, monkeypatch):
    expected = engine.recommend_picks(state, top=200)
    assert expected != engine.recommend_picks(replace(state, counterpick_risk=False), top=200)
    banned = replace(state, bans=[*state.bans, REY, RUBY, REY])
    assert engine.recommend_picks(banned, top=200) == expected

    for bid in (REY, RUBY):
        monkeypatch.setitem(engine.stats.b_games, bid, scoring.MIN_RECO_GAMES)
        monkeypatch.setitem(engine.stats.b_wins, bid, scoring.MIN_RECO_GAMES / 2)
    assert {REY, RUBY} <= set(scoring.enemy_pool_for(state, engine.stats))
    assert engine.recommend_picks(banned, top=200) == expected
    picks = engine.recommend_picks(state, top=200)
    assert [p for p in picks if p.brawler_id not in (REY, RUBY)] == expected
    stats = engine.bracket_stats[state.rank_bracket]
    for bid in (REY, RUBY):
        fresh = next(p for p in picks if p.brawler_id == bid)
        assert fresh.win_prob == scoring.model_marginal(state, bid, engine.model, stats)
        assert fresh.role_fit == .5
        assert (fresh.opening_map_games is not None) == (not state.our_team)
        assert fresh == scoring.score_candidate(state, bid, stats, engine.model)


def test_staged_lock_cannot_be_simulated(engine, monkeypatch):
    monkeypatch.setitem(engine.stats.b_games, REY, scoring.MIN_RECO_GAMES)
    state = replace(STATE, our_team=[REY])
    assert engine.recommend_picks(state) == engine.recommend_picks(replace(state, counterpick_risk=False))


@pytest.mark.parametrize("state", OPEN_SEATS, ids=SEAT_IDS)
def test_ordered_solo_requests_default_to_forecast_with_opt_out(engine, monkeypatch, state):
    monkeypatch.setattr(main, "_engine", engine)
    monkeypatch.setattr(settings, "late_counterpicks", False)
    monkeypatch.setattr(settings, "late_counterpick_brackets", "Legendary")
    body = request_body(state)

    def api(**kw):
        req = {**body, **kw}
        picks = main.recommend(schemas.RecommendRequest(**req)).picks
        meta = main.top_picks(schemas.TopPicksRequest(**req)).picks
        scores = [(p.brawler_id, round(p.score, 4)) for p in picks]
        assert scores == [(p.brawler_id, p.score) for p in meta]
        return scores

    baseline = api()
    assert api(counterpick_risk=True) == baseline
    monkeypatch.setattr(settings, "late_counterpicks", True)
    forecast = api(counterpick_risk=True)
    assert forecast != baseline
    # Older tabs send pick order to both lists but solo_queue only to /recommend.
    assert api(solo_queue=True) == api() == forecast
    assert api(counterpick_risk=False) == baseline  # e.g. a gap hidden by compacting the slots
    assert api(solo_queue=False) == api(counterpick_risk=True, solo_queue=False) == baseline
    with patch("bsdraft.engine.late_strength.project", side_effect=AssertionError("ban forecast")):
        for flags in ({}, {"counterpick_risk": True}):
            assert main.recommend(schemas.RecommendRequest(
                **body, **flags, phase="ban")).phase == "ban"


def test_default_forecast_requires_known_pick_order(monkeypatch):
    monkeypatch.setattr(settings, "late_counterpicks", True)
    monkeypatch.setattr(settings, "late_counterpick_brackets", ",".join(RANKS))
    body = request_body(OPEN_SEATS[0])
    del body["we_pick_first"]
    for schema in (schemas.RecommendRequest, schemas.TopPicksRequest):
        # Defaulting to the opening side here would forecast even on the enemy's turn.
        assert not main._draft_state(schema(**body)).counterpick_risk
        assert main._draft_state(schema(**body, we_pick_first=True)).counterpick_risk


@pytest.mark.parametrize("rank", RANKS)
@pytest.mark.parametrize("seat", OPEN_SEATS, ids=SEAT_IDS)
def test_rollout_isolates_ranks_and_preserves_all_scores(engine, monkeypatch, seat, rank):
    monkeypatch.setattr(main, "_engine", engine)
    monkeypatch.setenv("LATE_COUNTERPICKS", "true")
    # Repeated bans across the two teams are legal. Each removes a candidate once.
    state = replace(seat, rank_bracket=rank, bans=[16000001, 16000002, EDGAR, MICO, 16000003, EDGAR])
    body = {**request_body(state), "counterpick_risk": True}
    # Compare the complete, ordered responses with the unchanged engine paths. All
    # ranks have supported tables so a fallback cannot conceal a leaking gate.
    baseline = engine.recommend_picks(replace(state, counterpick_risk=False), top=200)
    forecast = engine.recommend_picks(state, top=200)
    assert forecast != baseline
    assert not state.picked_or_banned().intersection(p.brawler_id for p in forecast)
    for rollout, enabled in [
        ("Mythic", {"Mythic"}), ("Legendary", {"Legendary"}), ("Masters", {"Masters"}),
        ("Mythic, Legendary", {"Mythic", "Legendary"}), (",".join(RANKS), set(RANKS)),
        ("", set()), ("Legendary,Pro", set()),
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
        assert not main._draft_state(req).counterpick_risk


@pytest.mark.parametrize("change", [
    dict(solo_queue=False, rank_bracket="Masters"),
    dict(blind=True), dict(rank_bracket="Diamond"), dict(rank_bracket="Pro"),
    dict(we_pick_first=False), dict(our_team=[], their_team=[SPIKE, GUS]),
    dict(our_team=[GENE, GROM], their_team=[SPIKE, GUS, EDGAR], we_pick_first=False),
])
def test_both_endpoints_skip_ineligible_drafts(engine, monkeypatch, change):
    # Isolate the reply forecast. Direct lineup estimates have their own rollout.
    monkeypatch.setattr(settings, "sixth_pick_blend", False)
    monkeypatch.setattr(main, "_engine", engine)
    monkeypatch.setattr(settings, "late_counterpicks", True)
    monkeypatch.setattr(settings, "late_counterpick_brackets", ",".join(RANKS))
    body = {**request_body(STATE), **change}
    with patch("bsdraft.engine.late_strength.project", side_effect=AssertionError("ineligible draft")):
        for endpoint, schema in ((main.recommend, schemas.RecommendRequest),
                                 (main.top_picks, schemas.TopPicksRequest)):
            baseline = endpoint(schema(**body, counterpick_risk=False))
            for flags in ({}, {"counterpick_risk": True}):
                req = schema(**body, **flags)
                assert not main._draft_state(req).counterpick_risk
                assert endpoint(req) == baseline


def test_health_reports_configured_ranks_and_bundle(engine, monkeypatch):
    monkeypatch.setattr(main, "_engine", engine)
    monkeypatch.delenv("LATE_COUNTERPICKS", raising=False)
    monkeypatch.setenv("LATE_COUNTERPICK_BRACKETS", ",".join(RANKS))
    monkeypatch.setattr(main, "settings", Settings(_env_file=None))
    with patch("bsdraft.engine.late_strength.bundle_ready", side_effect=AssertionError("disabled")):
        assert main.health()["counterpicks"] == {"brackets": [], "bundle": "disabled"}
    monkeypatch.setenv("LATE_COUNTERPICKS", "true")
    monkeypatch.setattr(main, "settings", Settings(_env_file=None))
    assert main.health()["counterpicks"] == {"brackets": list(RANKS), "bundle": "ready"}
    with patch("bsdraft.engine.late_strength._load", return_value=None):
        assert main.health()["counterpicks"] == {"brackets": list(RANKS), "bundle": "unavailable"}
