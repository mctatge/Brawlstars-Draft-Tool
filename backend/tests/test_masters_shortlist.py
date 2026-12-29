"""The Masters shortlist changes presentation only, after a normal legal draft evaluation."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from bsdraft.api import main, schemas
from bsdraft.config import Settings
from bsdraft.data import reference
from bsdraft.engine import ban_rates, scoring
from bsdraft.engine.engine import DraftEngine, _masters_pool
from bsdraft.engine.state import DraftState
from bsdraft.engine.stats import DraftStats
from bsdraft.models.serve import WinProbModel

FIFTH = DraftState(
    15000072, "Heist", [16000059, 16000003], [16000042, 16000015],
    [16000012, 16000012, 16000027, 16000079, 16000008, 16000007],
    rank_bracket="Masters", counterpick_risk=True,
)
SIXTH = replace(FIFTH, we_pick_first=False, their_team=[*FIFTH.their_team, 16000073],
                counterpick_risk=False, sixth_pick_blend=True)


@pytest.fixture
def engine(monkeypatch):
    root = DraftStats([])
    stats = DraftStats([], bracket="Masters", fallback=root)
    stats.map_games[FIFTH.map_id] = 2000
    obj = DraftEngine(root, WinProbModel(), {"Masters": stats})
    monkeypatch.setattr(main, "_engine", obj)
    monkeypatch.setattr(main, "settings", Settings(
        _env_file=None, late_counterpicks=True, late_counterpick_brackets="Masters",
        sixth_pick_blend=True))
    return obj


@pytest.mark.parametrize("state", [FIFTH, SIXTH])
def test_promote_only_twelve_after_scoring(engine, state):
    with patch.object(ban_rates, "for_draft", return_value=None):
        original = engine.recommend_picks(state, top=200)
    # The strongest picks have the lowest usage. A banned brawler would otherwise rank first.
    counts = {p.brawler_id: (0, 0, i) for i, p in enumerate(original)}
    counts[state.bans[0]] = (0, 0, 1000)
    with patch.object(ban_rates, "for_draft", return_value=ban_rates.BanRates(1000, counts)):
        expected = original[-36:-24] + original[:-36] + original[-24:]
        assert engine.recommend_picks(state, top=200) == expected
        assert engine.recommend_picks(state, top=8) == expected[:8]
        body = dict(map_id=state.map_id, mode=state.mode, rank_bracket="Masters",
                    we_pick_first=state.we_pick_first, our_team=state.our_team,
                    their_team=state.their_team, bans=state.bans)
        picks = main.recommend(schemas.RecommendRequest(**body, top=12)).picks
        rail = main.top_picks(schemas.TopPicksRequest(**body, top=10)).picks
        assert [p.brawler_id for p in picks] == [p.brawler_id for p in expected[:12]]
        assert [p.brawler_id for p in rail] == [p.brawler_id for p in expected[:10]]
        # Select 36 among fieldable brawlers, even if the full board's favorites are absent.
        own = SimpleNamespace(score=.75, gaps=lambda: [])
        roster = {p.brawler_id: own for p in original[:40]}
        owned = engine.recommend_picks(state, top=200, roster=roster)
        with patch.object(ban_rates, "for_draft", return_value=None):
            base = engine.recommend_picks(state, top=200, roster=roster)
        chosen = {p.brawler_id for p in original[4:40]}
        first = [p for p in base if p.brawler_id in chosen][:12]
        assert owned == first + [p for p in base if p not in first]


def test_historical_frequency_ties_and_newcomers(engine, monkeypatch):
    ids = sorted((b for b in reference.pickable_brawlers()), key=lambda b: b.name)
    eligible = [b.id for b in ids[:38]]
    counts = {bid: (0, 0, 20) for bid in eligible}
    counts[eligible[-3]] = (90, 90, 4)  # 4 of 10 beats 20 of 100
    counts[eligible[-2]] = (100, 100, 0)
    del counts[eligible[-1]]
    stats = engine.bracket_stats["Masters"]
    for bid in eligible[-2:]:
        stats.bm_games[FIFTH.map_id, bid] = 1000
    monkeypatch.setattr(ban_rates, "for_draft", lambda *_: ban_rates.BanRates(100, counts))
    assert _masters_pool(FIFTH, stats, eligible[::-1]) == set(eligible[:33] + eligible[-3:])
    assert _masters_pool(FIFTH, stats, eligible[:36]) is None


def test_no_promotion_for_gaps_custom_weights_or_unsupported_boards(engine):
    with patch.object(ban_rates, "for_draft", side_effect=AssertionError("unexpected shortlist")):
        for state in (replace(FIFTH, counterpick_risk=False), replace(FIFTH, blind=True),
                      replace(FIFTH, we_pick_first=False), replace(FIFTH, rank_bracket="Legendary")):
            rows = engine.recommend_picks(state, top=200)
            assert rows == sorted(rows, key=lambda r: r.score, reverse=True)
        engine.recommend_picks(FIFTH, weights=scoring.DEFAULT_WEIGHTS)
    stats = engine.bracket_stats["Masters"]
    candidates = engine.candidates(FIFTH)
    assert _masters_pool(FIFTH, stats, candidates) is None  # mismatched or missing snapshot
    assert _masters_pool(replace(FIFTH, solo_queue=False), stats, candidates) is None
