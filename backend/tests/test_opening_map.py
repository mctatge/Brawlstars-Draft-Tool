"""First pick needs evidence for a positive map record, even with a reply forecast."""
from dataclasses import replace
from math import exp
from unittest.mock import patch

import pytest

from bsdraft.api import main, schemas
from bsdraft.config import settings
from bsdraft.constants import PROCESSED_DIR
from bsdraft.engine import late_strength, scoring
from bsdraft.engine.engine import DraftEngine
from bsdraft.engine.state import DraftState
from bsdraft.engine.stats import DraftStats, PRIOR
from bsdraft.models.serve import WinProbModel

ASH, BROCK = 16000051, 16000003
DRY = 15000083
BOARD = DraftState(DRY, "Bounty", bans=[16000103, 16000043, 16000031, 16000065],
                   rank_bracket="Legendary", counterpick_risk=True)


@pytest.fixture
def engine():
    global_stats = DraftStats([])
    ranked = DraftStats([], bracket="Legendary", fallback=global_stats)
    ranked.map_games[DRY] = 75000
    # Recreate the smoothed rates and support on the Dec 13 board. The
    # fallback is neutral so these wins include the inverse smoothing step.
    for bid, n, rate in [(ASH, 197.27036, .57549863), (BROCK, 39834.9304, .52601013)]:
        ranked.bm_games[DRY, bid] = n
        ranked.bm_wins[DRY, bid] = rate * (n + PRIOR) - .5 * PRIOR
    return DraftEngine(global_stats, WinProbModel(PROCESSED_DIR / "winprob.npz"),
                       {"Legendary": ranked})


def test_dry_season_keeps_the_rate_and_forecast_visible(engine, monkeypatch):
    monkeypatch.setattr(main, "_engine", engine)
    monkeypatch.setattr(settings, "late_counterpicks", True)
    monkeypatch.setattr(settings, "late_counterpick_brackets", "Legendary")
    body = dict(map_id=DRY, mode=BOARD.mode, bans=BOARD.bans, we_pick_first=True,
                rank_bracket="Legendary", top=150)
    recs = main.recommend(schemas.RecommendRequest(**body)).picks
    meta = main.top_picks(schemas.TopPicksRequest(**body)).picks
    assert [(p.brawler_id, round(p.score, 4), round(p.map_winrate, 4)) for p in recs] == [
        (p.brawler_id, p.score, p.map_winrate) for p in meta]
    by_id = {p.brawler_id: p for p in recs}
    ash, brock = by_id[ASH], by_id[BROCK]
    assert ash.map_winrate == pytest.approx(.57549863)
    assert ash.opening_map_games == pytest.approx(197.27036)
    assert ash.breakdown["map"] == pytest.approx(.5 + .07549863 * 197.27036 / 597.27036)
    assert brock.breakdown["map"] == pytest.approx(.5 + .02601013 * 39834.9304 / 40234.9304)
    # Neither kit earns opening mobility credit. Both forecasts get the
    # Legendary first-seat centering adjustment on the log-odds scale.
    for pick, raw in [(ash, .53518242), (brock, .52887484)]:
        expected = raw / (raw + (1 - raw) * exp(.75 * .003124433522162885))
        assert pick.win_prob == pytest.approx(expected)
    # The discount removes Ash's map lead over Brock. With the rank offsets halved Ash's forecast
    # is the higher of the two, so the forecast, not the thin map record, decides their order.
    assert ash.map_winrate > brock.map_winrate and ash.breakdown["map"] < brock.breakdown["map"]
    assert ash.score == pytest.approx((.4 * (.5 + .07549863 * 197.27036 / 597.27036)
                                      + .25 * ash.win_prob + .05) / .75)
    assert ash == schemas.PickRec(**vars(scoring.score_candidate(
        BOARD, ASH, engine.bracket_stats["Legendary"], engine.model)))


@pytest.mark.parametrize("n,rate,credit", [
    (0., .58, .50), (400., .58, .54), (1200., .58, .56),
    (400., .50, .50), (20., .42, .42),
])
def test_credit_only_reduces_the_upside(engine, n, rate, credit):
    stats = engine.bracket_stats["Legendary"]
    # Give the same rate to all ranks so zero local games still has a prior.
    for table, games in ((engine.stats, 5000.), (stats, n)):
        table.bm_games[DRY, ASH] = games
        table.bm_wins[DRY, ASH] = games*rate + (PRIOR*(rate-.5) if table is engine.stats else 0)
    stats.bm_games[DRY, 16000005] = 100  # retain support beyond Brock
    p = scoring.score_candidate(BOARD, ASH, stats, engine.model)
    assert p.opening_map_games == n
    assert p.map_winrate == pytest.approx(rate)
    assert p.breakdown["map"] == pytest.approx(credit)
    assert p.score == pytest.approx((.4*credit + .25*p.win_prob + .05)/.75)


def test_fallback_and_overrides_retain_the_original_inputs(engine):
    off = replace(BOARD, counterpick_risk=False)
    baseline = engine.recommend_picks(off, top=150)
    assert all(p.opening_map_games is None for p in baseline)
    with patch.object(late_strength, "project", return_value=None):
        assert engine.recommend_picks(BOARD, top=150) == baseline
    assert engine.recommend_picks(BOARD, top=150, weights=scoring.DEFAULT_WEIGHTS) == baseline
    for extra in (dict(blind=True), dict(solo_queue=False), dict(we_pick_first=False)):
        state = replace(BOARD, **extra)
        assert engine.recommend_picks(state) == engine.recommend_picks(replace(state, counterpick_risk=False))


def test_response_to_first_pick_uses_normal_weights(engine):
    second = replace(BOARD, their_team=[16000005], we_pick_first=False)
    p = scoring.score_candidate(second, ASH, engine.bracket_stats["Legendary"], engine.model)
    assert p.opening_map_games is None
    assert p.breakdown["map"] == round(p.map_winrate, 3)
    assert p.score == pytest.approx((.25*p.map_winrate + .40*p.win_prob + .05)/.75)
