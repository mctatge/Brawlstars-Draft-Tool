"""Check the early sampler independently against all continuations in a small pool."""
from dataclasses import replace
from itertools import combinations
from math import exp, prod
from unittest.mock import patch

import numpy as np
import pytest

from bsdraft.constants import PICK_ORDER
from bsdraft.data import reference
from bsdraft.engine import late_strength as late
from bsdraft.engine.state import DraftState
from bsdraft.engine.stats import DraftStats

MANDY, VINCE, AMBER, SQUEAK, GROM, EDGAR, MORTIS, PIPER = (
    16000065, 16000110, 16000040, 16000047, 16000048, 16000043, 16000011, 16000015)
BANS = [16000056, 16000070, 16000031, 16000111, 16000079, 16000003]
MAP = 15000548


def board(pos):
    picks = [MANDY, VINCE, AMBER, SQUEAK, GROM][:pos]
    side = PICK_ORDER[pos]
    teams = [[b for i, b in enumerate(picks) if PICK_ORDER[i] == s] for s in (side, 1-side)]
    return DraftState(MAP, "Knockout", *teams, BANS.copy(), we_pick_first=not side,
                      rank_bracket="Legendary", counterpick_risk=True)


def observed(pool):
    stats = DraftStats([])
    stats.map_games[MAP] = 1000
    for b in pool:
        stats.bm_games[MAP, b] = 100
    return stats


def exact(state, pool):
    """Slow reference. Recompute all probabilities from scratch after each lock."""
    bundle = late._load(late._PATH, late._SHA256)
    model = late._model(bundle, bundle.maps[(MAP, state.mode)], 1)
    idx = bundle.ids
    order = [int(s != PICK_ORDER[len(state.our_team) + len(state.their_team)]) for s in PICK_ORDER]

    def value(team):
        return sum(model.strength[i] for i in team) + sum(
            model.teammate[i, j] for i, j in combinations(team, 2))

    def score(left, right):
        net = value(left) - value(right) + sum(model.opponent[i, j] for i in left for j in right)
        return 1. / (1. + exp(-net))

    def branch(ours, theirs, free):
        taken = len(ours) + len(theirs)
        if taken == 6:
            return score(ours, theirs)
        actor = order[taken]
        allies, enemies = (theirs, ours) if actor else (ours, theirs)
        terms, weights = [], []
        for b in free:
            result = branch(ours + ([] if actor else [b]), theirs + ([b] if actor else []),
                            free - {b})
            weight = (model.base[b] * prod(model.ally[i, b] for i in allies)
                      * prod(model.enemy[i, b] for i in enemies))
            if taken == 5:
                weight *= exp(model.beta * (1-result if actor else result))
            terms.append(weight * result)
            weights.append(weight)
        return sum(terms) / sum(weights)

    legal = {idx[b] for b in pool}
    a = [idx[b] for b in state.our_team]
    b = [idx[b] for b in state.their_team]
    return [branch(a+[idx[c]], b, legal-{idx[c]}) for c in pool]


@pytest.mark.parametrize("pos", [0, 1, 2])
def test_opening_matches_small_tree_and_is_stable(pos):
    state = board(pos)
    pool = [AMBER, SQUEAK, GROM, EDGAR, MORTIS, PIPER, VINCE][:7-pos]
    # Vince can already be locked on our team in the third seat.
    assert not set(pool).intersection(state.picked_or_banned())
    stats = observed(pool)
    actual = late.project(state, pool, stats)
    np.testing.assert_allclose(actual, exact(state, pool), rtol=0, atol=.015)
    late._forecast.cache_clear()
    reordered = replace(state, bans=BANS[::-1], roster={GROM: {}})
    np.testing.assert_array_equal(late.project(reordered, pool[::-1], stats), actual[::-1])
    assert late.project(state, pool[:5-pos], stats) is None
    assert late.project(state, pool + [BANS[0]], stats) is None


@pytest.mark.parametrize("pos", [0, 1, 2])
def test_no_path_reuses_a_lock_and_last_actor_keeps_legal_choices(pos):
    state = board(pos)
    pool = [b.id for b in reference.pickable_brawlers() if b.id not in state.picked_or_banned()]
    finish = late._finish

    def checked(model, ids, opening, closing, weights):
        locks = np.column_stack([opening, closing])
        assert np.all(np.diff(np.sort(locks, axis=1), axis=1) > 0)
        assert np.all(np.sum(weights > 0, axis=1) == len(ids) - (5-pos))
        for column in locks.T:
            assert not np.any((ids == column[:, None]) & (weights > 0))
        return finish(model, ids, opening, closing, weights)

    late._forecast.cache_clear()
    with patch.object(late, "_finish", side_effect=checked) as check:
        values = late.project(state, pool, observed(pool))
        assert check.called
        assert np.all((values > 0) & (values < 1))


def test_out_in_the_open_fifth_pick_with_and_without_edgar_reply():
    state = board(4)
    pool = [b.id for b in reference.pickable_brawlers() if b.id not in state.picked_or_banned()]
    stats = observed(pool)
    values = dict(zip(pool, late.project(state, pool, stats)))
    assert values[EDGAR] == pytest.approx(.63600, abs=.0001)
    assert values[GROM] == pytest.approx(.51783, abs=.0001)
    # Condition on all other replies. Keep the same pool, excluding only Edgar.
    reduced = [b for b in pool if b != EDGAR]
    without = dict(zip(reduced, late.project(state, reduced, stats)))
    assert without[GROM] == pytest.approx(.54314, abs=.0001)
