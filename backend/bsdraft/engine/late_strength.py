"""Exact fourth- and fifth-pick forecasts from named brawlers and rank.

The first team picks twice before the second team's last reply. At four,
integrate over the ally and then the enemy. At five, only the enemy remains.
All choices use the public legal pool. Account eligibility belongs downstream.
See late_pack.py for the frozen inputs and export procedure.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
from threading import Lock
from typing import Sequence
from zipfile import BadZipFile

import numpy as np

from bsdraft.data import reference
from bsdraft.data.balance_eras import current_balance_era
from bsdraft.engine.state import DraftState
from bsdraft.engine.stats import PRIOR, DraftStats

_PATH = Path(__file__).with_suffix(".npz")
_SHA256 = "67d4aa7ba8f2526c02b6a524c1404d3e914a8167af9fab3e6a52c8719ba0bed8"
_BRACKETS = ("Mythic", "Legendary", "Masters")
_LOCK = Lock()
_BLOCK = 384  # Keep a block of possible teams by replies below 350 KiB.


@dataclass(frozen=True, eq=False)
class _Bundle:
    ids: dict[int, int]
    maps: dict[tuple[int, str], int]
    tables: dict[str, np.ndarray]


@lru_cache(maxsize=1)
def _load(path: Path, digest: str) -> _Bundle | None:
    """Verify the packaged bytes before decoding, then check the live catalog."""
    try:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                return None
            f.seek(0)
            with np.load(f, allow_pickle=False) as data:
                t = dict(data)
        ids = {b: i for i, b in enumerate(t["ids"].tolist())}
        if (len(ids) != len(t["ids"]) or ids.keys() != {b.id for b in reference.pickable_brawlers()}
                or tuple(t["brackets"]) != _BRACKETS):
            return None
        modes = {m.id: m.mode for m in reference.load_ranked_maps()}
        maps = {(mid, mode): i for i, (mid, mode) in enumerate(
            zip(t["maps"].tolist(), t["modes"].tolist(), strict=True)) if modes.get(mid) == mode}
        n, m = len(ids), len(t["maps"])
        pairs = n*(n-1)//2
        expected = {
            "strength": (m, 3, n), "opponent": (m, pairs), "teammate": (pairs,),
            "base": (m, 3, n), "usage": (m, 3, n), "counts": (m, 3, 2, pairs),
            "slopes": (2,), "effects": (m, 2, pairs), "beta": (),
        }
        if any(t[k].shape != shape or not np.isfinite(t[k]).all() for k, shape in expected.items()):
            return None
        if (t["era"].shape or t["era_start"].shape or t["era_start"].dtype.kind not in "iu"
                or (t["base"] <= 0).any() or (t["usage"] <= 0).any() or not 0 <= t["beta"] <= 20):
            return None
        for a in t.values():
            a.setflags(write=False)
        return _Bundle(ids, maps, t)
    except (OSError, EOFError, BadZipFile, ValueError, KeyError, TypeError, IndexError):
        return None


@dataclass(frozen=True, eq=False)
class _Model:
    strength: np.ndarray
    opponent: np.ndarray
    teammate: np.ndarray
    base: np.ndarray
    ally: np.ndarray
    enemy: np.ndarray
    beta: float

    def team(self, picks):
        return (self.strength[picks].sum(1)
                + self.teammate[picks, np.roll(picks, 1, axis=1)].sum(1))


@lru_cache(maxsize=4)
def _model(bundle: _Bundle, m: int, k: int) -> _Model:
    """Unpack one map and bracket. Opposing pair effects reverse with sides."""
    t = bundle.tables
    n = len(bundle.ids)
    row, col = np.triu_indices(n, 1)
    teammate = np.zeros((n, n))
    teammate[row, col] = teammate[col, row] = t["teammate"]
    opponent = np.zeros((n, n))
    opponent[row, col] = t["opponent"][m]
    opponent[col, row] = -opponent[row, col]
    usage = t["usage"][m, k]
    factors = []
    for side, sign in enumerate((1, -1)):
        counts = np.zeros((n, n))
        counts[row, col] = counts[col, row] = t["counts"][m, k, side]
        # The fitted choice rule smooths each pair row toward map/rank usage.
        posterior = (counts + 100*usage) / (counts.sum(1, keepdims=True) + 100)
        log_weight = t["slopes"][side] * np.log(np.clip(posterior / usage, .25, 4))
        log_weight[row, col] += t["effects"][m, side]
        log_weight[col, row] += sign * t["effects"][m, side]
        factor = np.exp(log_weight)
        np.fill_diagonal(factor, 0.)  # a simulated lock cannot be picked twice
        factors.append(factor)
    for a in (opponent, teammate, *factors):
        a.setflags(write=False)
    return _Model(t["strength"][m, k], opponent, teammate, t["base"][m, k],
                  *factors, float(t["beta"]))


@lru_cache(maxsize=16)
def _forecast(model: _Model, ours: tuple, theirs: tuple, pool: tuple) -> np.ndarray:
    """Canonical public inputs let the roster and meta calls share the same work."""
    ids = np.asarray(pool)
    own = model.base[ids]
    opp = own.copy()
    for locks, side, other in ((ours, own, opp), (theirs, opp, own)):
        for b in locks:
            side *= model.ally[b, ids]
            other *= model.enemy[b, ids]

    # An unordered pair of allies has the same final matchup whichever locked first.
    fourth = len(ours) == 1
    n = len(pool)
    if fourth:
        i, j = np.triu_indices(n, 1)
        teams = np.column_stack([np.full(len(i), ours[0]), ids[i], ids[j]])
    else:
        teams = np.column_stack([np.full(n, b) for b in ours] + [ids])
    replies = np.column_stack([np.full(n, b) for b in theirs] + [ids])
    # Split the nine directed matchups into six against the two known enemies
    # and three against the possible last pick. Every finished team has 3 IDs.
    direct = model.opponent
    left = model.team(teams) + direct[:, theirs].sum(1)[teams].sum(1)
    right = model.team(replies)
    varying = direct[:, ids]
    enemy = model.enemy[np.ix_(ids, ids)]
    values = np.empty(len(teams))
    for start in range(0, len(teams), _BLOCK):
        sl = slice(start, start + _BLOCK)
        logits = left[sl, None] - right
        for pick in teams[sl].T:
            logits += varying[pick]
        win = 1. / (1. + np.exp(-logits))
        weights = opp * enemy[i[sl]] * enemy[j[sl]] if fourth else opp * enemy[sl]
        # More dangerous replies get more mass. Normalize separately for each
        # completed friendly team, before averaging possible teammate choices.
        weights *= np.exp(-model.beta * win)
        weights /= weights.sum(1, keepdims=True)
        values[sl] = np.einsum("ij,ij->i", win, weights)
    if fourth:
        mate = own * model.ally[np.ix_(ids, ids)]
        mate /= mate.sum(1, keepdims=True)
        values = (np.bincount(i, weights=mate[i, j]*values, minlength=n)
                  + np.bincount(j, weights=mate[j, i]*values, minlength=n))
    values.setflags(write=False)
    return values


def project(state: DraftState, pool: Sequence[int], stats: DraftStats) -> np.ndarray | None:
    """Return tilted win forecasts in public pool order, or None to retain baseline."""
    # On the 1-2-2-1 snake only the opening team can act at four and five.
    if (not state.counterpick_risk or not state.solo_queue or state.blind or not state.we_pick_first
            or state.rank_bracket not in _BRACKETS or len(state.their_team) != 2
            or len(state.our_team) not in (1, 2) or len(pool) < 4 - len(state.our_team)
            or len(state.bans) > 6 or stats is None):
        return None
    locks = (*state.our_team, *state.their_team, *pool)
    # Both teams can ban the same brawler.
    if len(set(locks)) != len(locks) or set(locks).intersection(state.bans):
        return None
    mid = state.map_id
    observed = stats.map_games.get(mid, 0)
    if observed < PRIOR and stats.fallback is not None:
        observed = stats.fallback.map_games.get(mid, 0)
    if not np.isfinite(observed) or observed < PRIOR:
        return None
    usage = np.array([stats.bm_games.get((mid, b), 0.) for b in pool], dtype=float)
    if (not np.isfinite(usage).all() or (usage < 0).any()
            or usage.sum() - usage.max() < PRIOR):
        return None
    try:
        era = current_balance_era()
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return None
    # Bound both memory and concurrent cold loads on the small serving instance.
    with _LOCK:
        bundle = _load(_PATH, _SHA256)
        if (bundle is None or not era or era.id != str(bundle.tables["era"])
                or era.start_ts != int(bundle.tables["era_start"])
                or getattr(stats, "analysis_era_id", "") not in ("", era.id)
                or getattr(stats, "analysis_start_ts", 0) not in (0, era.start_ts)):
            return None
        m = bundle.maps.get((mid, state.mode))
        index = bundle.ids
        if m is None or not all(b in index for b in (*locks, *state.bans)):
            return None
        model = _model(bundle, m, _BRACKETS.index(state.rank_bracket))
        ours = tuple(sorted(index[b] for b in state.our_team))
        theirs = tuple(sorted(index[b] for b in state.their_team))
        order = np.argsort(pool)
        ids = tuple(index[pool[i]] for i in order)
        values = _forecast(model, ours, theirs, ids)
        if not np.isfinite(values).all():
            return None
        result = np.empty_like(values)
        result[order] = values
        return result
