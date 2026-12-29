"""Pin the fitted correction independently of the public reply simulator."""
from dataclasses import replace

import numpy as np
import pytest

from bsdraft.data import reference
from bsdraft.engine import early_pressure as pressure, late_strength, scoring
from bsdraft.engine.state import DraftState

SHELLY, COLT, MORTIS, SURGE, CLANCY = 16000000, 16000001, 16000011, 16000038, 16000083
POOL = [COLT, SHELLY, MORTIS]
BASE = np.array([0.23, 0.5, 0.79])
START = DraftState(15000005, "Bounty", rank_bracket="Masters", counterpick_risk=True)


def test_all_forecast_kits_covered():
    assert late_strength._SHA256 == pressure._FORECAST
    assert pressure._KITS.keys() == {b.id for b in reference.pickable_brawlers()}
    assert pressure._ATTACK_MOVE | pressure._RAMPS <= pressure._KITS.keys()


@pytest.mark.parametrize("rank, scale, means", [
    ("Mythic", 1.5, [0.003371681, 0.007553700, 0.007467991, 0.007616566, 0.007528286]),
    ("Legendary", 0.75, [0.003124434, 0.007119321, 0.007224651, 0.007222392, 0.007221013]),
    ("Masters", 0.5, [0.003101296, 0.007170141, 0.007357380, 0.007320900, 0.007298121]),
])
def test_log_odds_by_rank_and_position(rank, scale, means):
    # Colt walks at base speed, Shelly is faster, Mortis moves with his attack.
    mobility = np.array([0, (2.6667 - 2.5) / 0.35, 1])
    # Surge builds upgrades with short range. Gus has full range credit.
    for i, (ours, theirs) in enumerate([
        ([], []), ([], [SURGE]), ([16000002], [SURGE]),
        ([16000002], [SURGE, 16000061]), ([16000002, 16000003], [SURGE, 16000061]),
    ]):
        state = replace(START, rank_bracket=rank, our_team=ours, their_team=theirs,
                        we_pick_first=i not in (1, 2))
        matchup = [0, -0.028084399, (0.038212590 - 0.028084399) / 2][len(theirs)]
        expected = scale * (mobility * (0.021510843 + matchup) - means[i])
        p = pressure.adjust(state, POOL, BASE.copy(), late_strength._SHA256)
        np.testing.assert_allclose(np.log(p / (1 - p)) - np.log(BASE / (1 - BASE)),
                                   expected, atol=2e-9, rtol=0)


def test_no_opening_objective_and_no_recalibration_of_replacements():
    state = replace(START, map_id=15000440, mode="Knockout")
    p = pressure.adjust(state, POOL, np.full(3, .5), late_strength._SHA256)
    assert p[0] == p[1] == p[2] < .5
    for other in (replace(START, rank_bracket="Pro"),
                  replace(START, our_team=[16000002, 16000003],
                          their_team=[SURGE, CLANCY, 16000061], we_pick_first=False)):
        assert pressure.adjust(other, POOL, BASE, late_strength._SHA256) is BASE
    assert pressure.adjust(START, POOL, BASE, "replacement") is BASE


def test_integration_adjusts_once_before_roster_filter(monkeypatch):
    monkeypatch.setattr(scoring, "_model_usable", lambda model: True)
    monkeypatch.setattr(scoring, "enemy_pool_for", lambda *_: POOL)
    monkeypatch.setattr(late_strength, "project", lambda *_: BASE.copy())
    expected = pressure.adjust(START, POOL, BASE, late_strength._SHA256)
    subset = [MORTIS, COLT]
    got = scoring._counterpick_forecast(START, subset, None, None)
    np.testing.assert_array_equal(got, expected[[2, 0]])
    monkeypatch.setattr(late_strength, "project", lambda *_: None)
    assert scoring._counterpick_forecast(START, subset, None, None) is None
