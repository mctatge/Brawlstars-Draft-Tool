"""Recent selection frequency affects Mythic and Legendary ranking only."""
import json
from dataclasses import replace

import numpy as np
import pytest

from bsdraft.data.balance_eras import current_balance_era
from bsdraft.engine import ban_rates, late_strength, pick_confidence, scoring
from bsdraft.engine.state import DraftState
from bsdraft.engine.stats import DraftStats, build_bracketed, PRIOR
from bsdraft.engine.stats_store import load_payload, stats_payload
from bsdraft.models.serve import WinProbModel

MID = 15000072
FIRST = DraftState(MID, "Heist", rank_bracket="Legendary", counterpick_risk=True)
LAST = replace(FIRST, our_team=[16000059, 16000003], their_team=[16000042, 16000015, 16000073],
               we_pick_first=False, counterpick_risk=False, sixth_pick_blend=True)
BID = 16000080
NOW = 1_798_000_000


def game(ts, group, tier=17):
    pp = [dict(tag=f"player-{group}-{i}", trophies=tier, brawler_id=16000000+i,
               banned_brawler_id=16000000+ban)
          for i, ban in enumerate([7, 8, 9, 7, 10, 11])]
    return dict(ts=ts, map_id=MID, queue_type="soloRanked", team_a=pp[:3], team_b=pp[3:], a_won=True)


def test_rolling_open_drafts_roundtrip():
    rows = [game(NOW, 1), game(NOW-80, 1), dict(game(NOW-100, 2, 16), a_won=None),
            game(NOW-pick_confidence.WINDOW, 3), game(NOW, 4, 20), game(NOW, 7, 14),
            dict(game(NOW, 5), queue_type="teamRanked"), game(NOW, 6)]
    rows[1]["team_a"], rows[1]["team_b"] = rows[1]["team_b"], rows[1]["team_a"]
    rows[-1]["team_a"][0].pop("banned_brawler_id")
    root, ranks = build_bracketed(matches=rows, min_matches=1)
    body = json.dumps(stats_payload(root, ranks))
    assert "player-" not in body
    _, loaded = load_payload(json.loads(body))
    assert loaded["Mythic"].recent_open_picks[MID][16000000] == (1, 1)
    cells = loaded["Legendary"].recent_open_picks[MID]
    assert cells[16000000] == (2, 2)
    assert cells[16000007] == (0, 0)
    assert cells[BID] == (2, 0)
    assert not root.recent_open_picks and not loaded["Masters"].recent_open_picks
    legacy = json.loads(body)
    legacy["brackets"]["Legendary"].pop("recent_open_picks")
    assert not load_payload(legacy)[1]["Legendary"].recent_open_picks


@pytest.fixture
def stats(monkeypatch):
    era = current_balance_era()
    s = DraftStats([], bracket="Legendary", analysis_era_id=era.id, analysis_start_ts=era.start_ts)
    s.ts_max = NOW
    s.map_games[MID] = 1000
    s.recent_open_picks[MID] = {BID: (50, 0), 16000094: (50, 0)}
    prior = ban_rates.BanRates(120, {BID: (20, 20, 10)})
    monkeypatch.setattr(ban_rates, "_load", lambda: (era, NOW-100, {(rank, MID): prior for rank in ("Legendary", "Mythic")}))
    return s


def test_scope_and_missing_history(stats):
    assert pick_confidence.discounts(FIRST, stats) == {BID: .5}
    for state in (replace(FIRST, blind=True), replace(FIRST, solo_queue=False),
                  replace(FIRST, rank_bracket="Masters"), replace(FIRST, rank_bracket="Mythic"),
                  replace(FIRST, map_id=1)):
        assert not pick_confidence.discounts(state, stats)
    stats.ts_max -= 101
    assert not pick_confidence.discounts(FIRST, stats)


@pytest.mark.parametrize("state", [FIRST, LAST])
@pytest.mark.parametrize("rate", [.44, .60])
@pytest.mark.parametrize("rank, weight", [("Mythic", .75), ("Legendary", 1.)])
def test_ranking_only_preserves_forecast_and_evidence(state, rate, stats, monkeypatch, rank, weight):
    opening = state is FIRST
    state = replace(state, rank_bracket=rank)
    stats.bracket = rank
    assert pick_confidence.discounts(state, stats) == {BID: .5 * weight}
    stats.bm_games[MID, 16000094] = 100
    stats.bm_games[MID, BID] = 400
    stats.bm_wins[MID, BID] = rate*(400+PRIOR)-PRIOR*.5
    model = WinProbModel()
    monkeypatch.setattr(late_strength, "candidate_strengths", lambda *args: np.array([.20]))
    saved = stats.recent_open_picks
    stats.recent_open_picks = {}
    before = scoring.score_candidate(state, BID, stats, model)
    stats.recent_open_picks = saved
    after = scoring.score_candidate(state, BID, stats, model)
    assert before.win_prob == after.win_prob
    assert before.map_winrate == after.map_winrate == pytest.approx(rate)
    assert before.breakdown == after.breakdown
    p = before.win_prob
    map_loss = max(rate-.5, 0)*.5*weight*(.5 if opening else 1.)
    equivalent = 1 / (1 + np.exp(-np.log(p/(1-p)) + weight*(.1 if opening else .05)))
    expected = ((.40*map_loss + .25*(p-equivalent))/.75 if opening
                else (.25*map_loss + .40*(p-equivalent))/.8)
    assert after.base_score == pytest.approx(before.base_score - expected)
    c = scoring.compute_components(state, [BID], stats, model, signals=())
    assert c.model[0] == before.win_prob
    assert scoring.blend(c, scoring.weights_for(state))[0] == pytest.approx(after.base_score)
    assert scoring.pick_scores(state, c, scoring.weights_for(state))[0].base_score == after.base_score


def test_no_discount_on_unsupported_boards_or_bad_history(stats):
    model = WinProbModel()
    for state in (replace(FIRST, counterpick_risk=False), replace(FIRST, blind=True),
                  replace(LAST, solo_queue=False), replace(LAST, mode="Bounty"),
                  replace(LAST, our_team=LAST.our_team+[16000050])):
        assert scoring.compute_components(state, [BID], stats, model, signals=()).ranking_bonus is None
    stats.recent_open_picks[MID][BID] = (3, 4)
    assert not pick_confidence.discounts(FIRST, stats)


def test_nonpositive_strength_keeps_its_full_value(stats, monkeypatch):
    model = WinProbModel()
    monkeypatch.setattr(late_strength, "candidate_strengths", lambda *args: np.array([-.20]))
    c = scoring.compute_components(LAST, [BID], stats, model, signals=())
    assert c.ranking_bonus is not None and c.ranking_bonus[0] == 0.


@pytest.mark.parametrize("rank", ["Mythic", "Legendary"])
def test_real_fit_keeps_candidate_probabilities_across_six_turns(stats, rank):
    from bsdraft.constants import PICK_ORDER
    from bsdraft.engine.engine import DraftEngine

    model = WinProbModel()
    picks = [16000042, 16000059, 16000003, 16000015, 16000073]
    for bid in late_strength._current_bundle().ids:
        stats.b_games[bid] = stats.bm_games[MID, bid] = 400
        stats.bm_wins[MID, bid] = 230 if bid == BID else 200
    stats.bracket = rank
    engine = DraftEngine(stats, model, {rank: stats})
    for j, side in enumerate(PICK_ORDER):
        state = replace(FIRST, rank_bracket=rank,
                        our_team=[b for i, b in enumerate(picks[:j]) if PICK_ORDER[i] == side],
                        their_team=[b for i, b in enumerate(picks[:j]) if PICK_ORDER[i] != side],
                        we_pick_first=side == 0, counterpick_risk=j < 5, sixth_pick_blend=j == 5)
        ranks = engine.recommend_picks(state, top=120)
        saved = stats.recent_open_picks
        stats.recent_open_picks = {}
        base = {p.brawler_id: p for p in engine.recommend_picks(state, top=120)}
        stats.recent_open_picks = saved
        assert {p.brawler_id: p.win_prob for p in ranks} == {b: p.win_prob for b, p in base.items()}
        assert any(p.brawler_id == BID and p.score < base[BID].score for p in ranks)
        assert all(p == base[p.brawler_id] for p in ranks if p.brawler_id != BID)
