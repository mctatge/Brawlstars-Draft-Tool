"""Rank-aware forecasts of legal continuations and final solo lineups.

Sample intermediate choices at picks one through three. Always integrate
the final reply exactly, and at four also sum all possible fifth picks.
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

from bsdraft.constants import PICK_ORDER
from bsdraft.data import reference
from bsdraft.data.balance_eras import current_balance_era
from bsdraft.engine.scoring import draft_position
from bsdraft.engine.state import DraftState
from bsdraft.engine.stats import PRIOR, DraftStats

_PATH = Path(__file__).with_suffix(".npz")
_SHA256 = "939c28e8935d3c3564033bfedd423ea0faf196da73173f82eecfa81a0c85d7f7"
_BRACKETS = ("Mythic", "Legendary", "Masters")
_LOCK = Lock()
_DRAWS = 256
_BATCH = 4  # Bound the early sampler to 1,024 draft paths at once.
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


def _prefixes(candidates, turns, draws, own, opp, ally, enemy):
    """Draw the locks after each candidate through pick five, in pool indices.

    The choice tables have zero diagonals. Each lock updates BOTH teams, so
    the next choice cannot repeat a brawler even when a side picks twice.
    Side zero here means the team currently requesting a recommendation.
    """
    count = draws.shape[1]
    first = np.repeat(candidates, count)
    paths = [first]
    weights = [own * ally[first], opp * enemy[first]]
    for turn, u in zip(turns, draws, strict=True):
        cdf = weights[turn].cumsum(axis=1)
        total = cdf[:, -1:]
        # Roundoff must not select a zero-mass tail or walk past the last ID.
        target = np.minimum(total * np.tile(u, len(candidates))[:, None],
                            np.nextafter(total, 0.))
        pick = np.count_nonzero(cdf <= target, axis=1)
        paths.append(pick)
        weights[turn] *= ally[pick]
        weights[1 - turn] *= enemy[pick]
    return np.column_stack(paths), weights[1 - turns[-1]]  # Pick six is on the opposite side from five.


def _finish(model, ids, opening, closing, weights):
    """Average over every legal sixth pick from the opening team's perspective.

    A row has three opening locks and two closing locks. Factor out all terms
    independent of the final choice. The fitted tilt always rewards the team
    picking LAST, even when that team is ours (requests for picks 2 and 3).
    """
    x, y = closing.T
    fixed = (model.team(opening) - model.strength[x] - model.strength[y]
             - model.teammate[x, y])
    for pick in opening.T:
        fixed += model.opponent[pick, x] + model.opponent[pick, y]
    logits = fixed[:, None] - model.strength[ids]
    for pick in opening.T:
        logits += model.opponent[pick[:, None], ids]
    for pick in closing.T:
        logits -= model.teammate[pick[:, None], ids]
    win = 1. / (1. + np.exp(-logits))
    weights *= np.exp(-model.beta * win)
    return np.einsum("ij,ij->i", win, weights) / weights.sum(1)


def _early(model, ours, theirs, ids, own, opp, ally, enemy):
    """Picks 1–3. Sample intermediate locks, integrating the last reply exactly."""
    pos = len(ours) + len(theirs)
    seat = PICK_ORDER[pos]
    turns = [int(s != seat) for s in PICK_ORDER[pos + 1:-1]]
    # Stratify each future turn, with independent permutations across turns.
    # Common draws across all candidates and requests reduce ranking noise.
    rng = np.random.default_rng(43807)
    draws = np.stack([(rng.permutation(_DRAWS) + rng.random(_DRAWS)) / _DRAWS
                      for _ in turns])
    opening = np.asarray(PICK_ORDER[:-1]) == 0
    values = np.empty(len(ids))
    # Through pick three the only possible prefix is opener then responder.
    known = ours + theirs if seat == 0 else theirs + ours
    for start in range(0, len(ids), _BATCH):
        candidates = np.arange(start, min(start + _BATCH, len(ids)))
        paths, weights = _prefixes(candidates, turns, draws, own, opp, ally, enemy)
        teams = np.empty((len(paths), 5), dtype=np.intp)
        teams[:, :pos] = known
        teams[:, pos:] = ids[paths]
        win = _finish(model, ids, teams[:, opening], teams[:, ~opening], weights)
        values[candidates] = win.reshape(len(candidates), _DRAWS).mean(axis=1)
    return values if seat == 0 else 1. - values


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

    if len(ours) + len(theirs) < 3:
        values = _early(model, ours, theirs, ids, own, opp,
                        model.ally[np.ix_(ids, ids)], model.enemy[np.ix_(ids, ids)])
        values.setflags(write=False)
        return values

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


def _current_bundle():
    """Called under _LOCK. Reject stale artifacts after a balance change."""
    try:
        era = current_balance_era()
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return None
    bundle = _load(_PATH, _SHA256)
    if (bundle is None or not era or era.id != str(bundle.tables["era"])
            or era.start_ts != int(bundle.tables["era_start"])):
        return None
    return bundle


def bundle_ready() -> bool:
    with _LOCK:
        return _current_bundle() is not None


def _supported(state, pool, stats):
    """Validate distinct legal choices and enough map observations."""
    locks = (*state.our_team, *state.their_team, *pool)
    # Both teams can ban the same brawler.
    if len(set(locks)) != len(locks) or set(locks).intersection(state.bans):
        return False
    mid = state.map_id
    observed = stats.map_games.get(mid, 0)
    if observed < PRIOR and stats.fallback is not None:
        observed = stats.fallback.map_games.get(mid, 0)
    return np.isfinite(observed) and observed >= PRIOR


def _context(state, pool, stats):
    """Validate the frozen fit and map under the loader lock."""
    locks = (*state.our_team, *state.their_team, *pool)
    bundle = _current_bundle()
    if (bundle is None
            or getattr(stats, "analysis_era_id", "") not in ("", str(bundle.tables["era"]))
            or getattr(stats, "analysis_start_ts", 0) not in (0, int(bundle.tables["era_start"]))):
        return None
    m = bundle.maps.get((state.map_id, state.mode))
    index = bundle.ids
    # A staged ban removes no rows from this frozen fit. Its ID is legal
    # only as a ban: every lock and simulated reply still needs a fitted row.
    if (m is None or not all(b in index for b in locks)
            or any(b not in index and b not in reference.ranked_pending_ids() for b in state.bans)):
        return None
    model = _model(bundle, m, _BRACKETS.index(state.rank_bracket))
    return model, index


def candidate_strengths(state, candidates, stats):
    """Standalone effects from the same fit, without changing any matchup or forecast."""
    pending = reference.ranked_pending_ids()
    covered = [bid for bid in candidates if bid not in pending]
    if not covered or len(state.bans) > 6 or not _supported(state, covered, stats):
        return None
    with _LOCK:
        context = _context(state, covered, stats)
    if context is None:
        return None
    model, index = context
    return np.array([model.strength[index[b]] if b not in pending else 0. for b in candidates])


def project(state: DraftState, pool: Sequence[int], stats: DraftStats) -> np.ndarray | None:
    """Return tilted win forecasts in public pool order, or None to retain baseline."""
    pos = draft_position(state)
    if (not state.counterpick_risk or not state.solo_queue or state.rank_bracket not in _BRACKETS
            or pos is None or pos >= len(PICK_ORDER) - 1 or len(pool) < len(PICK_ORDER) - pos
            or len(state.bans) > 6 or stats is None):
        return None
    if not _supported(state, pool, stats):
        return None
    mid = state.map_id
    usage = np.array([stats.bm_games.get((mid, b), 0.) for b in pool], dtype=float)
    if (not np.isfinite(usage).all() or (usage < 0).any()
            or usage.sum() - usage.max() < PRIOR):
        return None
    # Bound both memory and concurrent cold loads on the small serving instance.
    with _LOCK:
        context = _context(state, pool, stats)
        if context is None:
            return None
        model, index = context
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


def complete(state: DraftState, candidates: Sequence[int], stats: DraftStats) -> np.ndarray | None:
    """Score the last slot directly, with no opponent reply or pick-frequency tilt.

    A completed game plan passes the locked third ally as the only candidate.
    The roster affects which scores we return, never their values.
    """
    if (not state.solo_queue or state.blind or state.rank_bracket not in _BRACKETS
            or len(state.our_team) != 2 or len(state.their_team) != 3
            or len(candidates) == 0 or len(state.bans) > 6 or stats is None
            or getattr(stats, "bracket", None) != state.rank_bracket):
        return None
    if not _supported(state, candidates, stats):
        return None
    with _LOCK:
        context = _context(state, candidates, stats)
    if context is None:
        return None
    model, index = context
    allies = sorted(index[b] for b in state.our_team)
    enemies = np.array(sorted(index[b] for b in state.their_team))
    teams = np.empty((len(candidates), 3), dtype=np.intp)
    teams[:, :2] = allies
    teams[:, 2] = [index[b] for b in candidates]
    # Use the same order for a locked trio regardless of which slot was hidden.
    teams.sort(axis=1)
    logits = model.team(teams) - model.team(enemies[None, :])
    logits += model.opponent[teams[:, :, None], enemies].sum(axis=(1, 2))
    probabilities = 1. / (1. + np.exp(-logits))
    return probabilities if np.isfinite(probabilities).all() else None
