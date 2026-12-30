"""Score candidate picks by fusing empirical stats, the learned model, role-fit, synergy,
and counters — each kept as a transparent, win-rate-like component for explainability.

The fused score is a re-normalized weighted average over the *active* signals (synergy
only counts once you have allies, counters once the enemy has revealed picks), so early
and late picks are scored on what's actually known. Supported Masters Knockout turns can
also receive a tactical ranking bonus after the blend. The model component stays unchanged.

Stage-aware weights (design of record: ``research_notes/Archive-fed signals/DESIGN.md``, v2):

* :func:`draft_position` places the pick we are about to make in the 1-2-2-1 snake, and
  :func:`weight_group` buckets the board — ``open`` (enemy picks still to come), ``last`` (no
  enemy pick after ours) or ``default`` (blind pick, the enemy's turn, an off-snake manual board,
  our side full). ``default`` keeps :data:`DEFAULT_WEIGHTS`, except that a blind board reads
  the map-heavier :data:`BLIND_WEIGHTS`.
* Two outcome-derived signals exist only in the ``open`` group. ``exposure`` (stats) is how hard
  the enemy's likely remaining picks find it to counter the candidate; ``response`` (model) is our
  win chance after their soft-best reply, relative to the model's marginal. Both are win-rate
  shaped (above 0.5 = good for us) and enter the same renormalized blend.
* :func:`compute_components` returns every signal for every candidate as aligned arrays (NaN =
  inactive) and :func:`blend` fuses them. :meth:`DraftEngine.recommend_picks` and the offline
  evaluation both score through that one path, and :func:`score_candidate` (one candidate at a
  time) is pinned to it by the tests.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from bsdraft.constants import PICK_ORDER, TEAM_SIZE
from bsdraft.data import reference as R
from bsdraft.engine import knockout
from bsdraft.engine.readiness import (
    HISTORY_CAP,
    HISTORY_FULL_GAMES,
    ITEM_EDGE_CAP,
    Reason as RReason,
    clamp_score,
    item_edge,
    readiness,
)
from bsdraft.engine.state import DraftState
from bsdraft.engine.stats import PRIOR

# How much each mode rewards each class (heuristic, tunable). Absent classes default to 0.5.
MODE_CLASS_PREF: Dict[str, Dict[str, float]] = {
    "Heist":      {"Damage Dealer": 0.90, "Marksman": 0.70, "Assassin": 0.60, "Tank": 0.50},
    "Bounty":     {"Marksman": 0.90, "Controller": 0.80, "Artillery": 0.60},
    "Brawl Ball": {"Tank": 0.90, "Assassin": 0.80, "Support": 0.60, "Damage Dealer": 0.60},
    "Knockout":   {"Marksman": 0.90, "Controller": 0.80, "Artillery": 0.60, "Support": 0.50},
    "Gem Grab":   {"Controller": 0.80, "Support": 0.70, "Tank": 0.60, "Damage Dealer": 0.60},
    "Hot Zone":   {"Controller": 0.90, "Support": 0.70, "Artillery": 0.70, "Damage Dealer": 0.60},
}
DEFAULT_PREF = 0.5

# Fusion weights. Rebalanced 2026-08-10 per the held-out ablation rerun on 995k matches
# (scripts/ablate_components.py + scripts/sweep_blend.py + docs/model-evaluation.md): the
# retrained net now out-discriminates the empirical blend (AUC .625 vs .608; the stacker
# gives it ~78% of the weight, a full reversal of the 40k-match era), so model .20 -> .40,
# funded by map .32 -> .25, synergy .15 -> .05 (its conditional coefficient is ~0 in every
# mode — redundant with the net), counter .23 -> .20. The .40/.25/.05/.20 blend was the
# best fixed candidate (beat the old weights in 200/200 bootstrap resamples, within .0005
# AUC of the linear refit ceiling). Per-map/mode weighting was re-tested and is still no
# better than these global weights, so they stay fixed.
#
# These five are the whole blend. Personalization used to ride in here too — `mastery` at .10 and
# `personal` at .08 — and that was a units bug, not a tuning problem. Every term above is a
# win-rate-shaped quantity living near .53, while `mastery` was a 0..1 *investment index* that
# reads ~1.0 for a maxed brawler; injecting it at weight .10 asserted that owning a star power was
# worth a 60-point win-rate swing. It also made the two blind-pick columns incomparable, since the
# personalized one renormalized over a different denominator (.85 vs .75 on a first pick), so the
# same brawler printed a higher number on the roster side purely because the player had built it.
#
# Personalization now applies *after* the blend, as signed adjustments in win-rate points — see
# :mod:`bsdraft.engine.readiness` and `score_candidate` below. That keeps the ablation-tuned
# weights answering exactly the question they were tuned on, and makes every personal correction
# separately visible, capped, and labelled with its provenance instead of being smeared into one
# renormalized average.
#
# `counter` is 0 since 2026-12-06. It read a head-to-head table pooled over every mode, on top of a
# model that already prices matchups (its attacker/defender vectors), so it counted each matchup
# twice and imported it from the wrong modes. Pre-registered test on 130k games after the model's
# training cutoff (docs/model-evaluation.md, Result 5): the pooled counter made the blend worse than
# no counter at all, AUC −0.0007 [−0.0009, −0.0005]; a per-mode table only matched "none". The
# board that prompted it: Bridge Too Far vs Lola ranked Bibi #1 on a CTR of 63 (Bibi vs Lola pooled,
# 2/3 non-Heist) though she is 19–23 against Lola on that map. Zero weight drops it from the blend
# entirely (numerator and denominator), so the other four weigh as tested. The value is still
# computed and returned (`PickScore.counter`), so the board keeps showing it as information.
DEFAULT_WEIGHTS = {"map": 0.25, "model": 0.40, "counter": 0.0, "synergy": 0.05, "role": 0.10}

# Only for the first lock with a supported reply forecast. See "Opening map
# evidence" in docs/model-evaluation.md. Other seats keep the original blend.
FIRST_PICK_WEIGHTS = {**DEFAULT_WEIGHTS, "map": 0.40, "model": 0.25}
FIRST_PICK_HALF_CREDIT = 400.0

# Blind-pick boards (Diamond and below, or an explicit ``blind`` request). The net takes no rank
# input and was fit mostly on drafted games, so in the blind brackets the bracket's own map table
# carries more of the signal than it does higher up. Weights were fit per rank band on Dec 7-16
# and scored on Dec 16-22 games, after the model's training cutoff: the same map + model budget
# (.65) split 60/40 toward the map beat the default split in both blind bands, whether the model
# saw the full 3v3 or each brawler alone. Mythic and above showed no gain and keep the default.
# See "Blind-pick map weight" in docs/model-evaluation.md.
BLIND_WEIGHTS = {**DEFAULT_WEIGHTS, "map": 0.39, "model": 0.26}

# The signals the blend reads, in the order it sums them — the order `score_candidate` has always
# built its parts in, so the vectorized `blend` reproduces its base score bit for bit.
BLEND_ORDER = ("map", "role", "synergy", "counter", "model", "exposure", "response")
# The two signals that exist only while enemy picks are still to come (the `open` group).
STAGE_SIGNALS = ("exposure", "response")
_WEIGHT_KEYS = tuple(DEFAULT_WEIGHTS) + STAGE_SIGNALS   # canonical key order of a weight dict

GROUP_OPEN, GROUP_LAST, GROUP_DEFAULT = "open", "last", "default"

# Stage weights for boards with a snake position. Until an outcome fit supplies them they are
# DEFAULT_WEIGHTS with the two stage signals at zero, which scores every board exactly as before:
# a zero-weight signal is dropped from the blend (numerator AND denominator), and the recommender
# does not even compute it. The fitted values land as data in `stage_weights.json` beside this
# module (see `load_stage_weights`), not as an edit here.
STAGE_WEIGHTS_PATH = Path(__file__).with_name("stage_weights.json")

# Exposure reads the counter table pair by pair; below this many (recency-weighted) games in the
# median pickable pair the cells are mostly prior, and the signal stays off for that table.
EXPOSURE_MIN_MEDIAN_GAMES = 200.0

# Minimum evidence before a brawler may be *recommended*. A candidate whose global effective
# (recency-weighted) game count is below this can only be scored from priors — a baseline-shrunk
# map winrate, a class-level role prior, and an untrained / mean model embedding — so ranking it
# is a guess dressed up as a number, not a recommendation (the board that motivated this showed a
# 0-game brawler on top at "CONFIDENCE 0%"; both an unreleased catalog leak AND a brand-new
# released brawler the crawler hasn't logged yet hit this). The floor is the stats smoothing
# ``PRIOR``: below it, the neutral prior still outweighs the brawler's own record. MIN_TABLE_MATCHES
# guards a cold start — below it the whole table is too thin for "unseen" to mean anything, so
# established brawlers stay visible while the table rebuilds. The same rule decides which
# brawlers the enemy is modelled as able to pick (`enemy_pool_for`), so it lives here, beside the
# signals that read it; `engine.py` re-exports both constants.
MIN_RECO_GAMES = float(PRIOR)
MIN_TABLE_MATCHES = 5000


@dataclass
class PickScore:
    brawler_id: int
    name: str
    cls: str
    score: float
    map_winrate: float
    synergy: Optional[float]
    counter: Optional[float]
    role_fit: float
    win_prob: Optional[float]
    confidence: float
    # Stage-aware safety signals, win-rate-shaped like the rest. None outside the `open` group
    # (blind, enemy turn, off-snake, last pick, our side full), when their weight is zero (the
    # recommender skips them), when the enemy pool is empty, for `exposure` on a too-thin counter
    # table, and for `response` without a partial-draft model.
    exposure: Optional[float] = None
    response: Optional[float] = None
    # The objective blend, before any personalization. Identical for the same board in both
    # blind-pick columns, which is what makes their percentages comparable at all.
    base_score: float = 0.0
    # Signed adjustments applied to `base_score` to reach `score`, in win-rate points.
    readiness: float = 0.0             # >= 0, SUBTRACTED (power / loadout distance from the meta copy)
    readiness_reasons: List["RReason"] = field(default_factory=list)
    item_edge: float = 0.0             # signed; inert until the item table exists
    history_edge: float = 0.0          # signed; the player's own record, net of their overall skill
    # Display-only from here down. `mastery` is no longer a scored signal — it stays on the wire so
    # the roster UI can keep showing an investment badge, but nothing multiplies it any more.
    mastery: Optional[float] = None
    personal_winrate: Optional[float] = None  # this player's own win rate w/ the brawler
    personal_games: Optional[float] = None     # their effective sample (recency-weighted)
    owned: bool = True
    gaps: List[str] = field(default_factory=list)
    # Objective parts only — every value here is a win-rate-shaped [0,1] quantity. The signed
    # adjustments deliberately stay OUT of it: mixing units in one dict is the bug this phase fixes.
    breakdown: Dict[str, float] = field(default_factory=dict)
    opening_map_games: Optional[float] = None  # recency-weighted support for the opening adjustment


# --- stage weights ---------------------------------------------------------------------------

def _validate_weights(raw, label: str, group: str) -> Dict[str, float]:
    """One group's weights from ``stage_weights.json``, completed with zeros, or ValueError."""
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{label}: expected a non-empty object of signal weights")
    unknown = sorted(set(raw) - set(_WEIGHT_KEYS))
    if unknown:
        raise ValueError(f"{label}: unknown signals {unknown}; known: {list(_WEIGHT_KEYS)}")
    vals: Dict[str, float] = {}
    for key, v in raw.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise ValueError(f"{label}: weight {key!r} must be a finite non-negative number, got {v!r}")
        vals[key] = float(v)
    total = math.fsum(vals.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"{label}: weights sum to {total!r}, not 1")
    if vals.get("map", 0.0) + vals.get("role", 0.0) <= 0.0:
        # Map and role are the only signals active on every board; without either, a board where
        # the rest are inactive (no model, nothing revealed) would have nothing to divide by.
        raise ValueError(f"{label}: map or role must carry weight")
    if group == GROUP_LAST and any(vals.get(k, 0.0) for k in STAGE_SIGNALS):
        # No enemy pick follows the last one, so these can never be active there: a nonzero
        # weight would be renormalized away and the served blend would differ from the file.
        raise ValueError(f"{label}: exposure/response are never active in the last group")
    return {k: vals.get(k, 0.0) for k in _WEIGHT_KEYS}


def load_stage_weights(path=STAGE_WEIGHTS_PATH) -> Dict[str, Dict[str, float]]:
    """``{"open": {...}, "last": {...}}`` from a stage-weights JSON, or ``{}`` when it is absent.

    Format: an object whose ``"open"`` and/or ``"last"`` keys each map signal names (a subset of
    ``map, model, counter, synergy, role, exposure, response``; missing = 0) to finite,
    non-negative weights summing to 1 within 1e-9, with map + role > 0. Keys starting with ``_``
    are provenance (fit id, sha, date) and are ignored. Anything else raises ``ValueError``: the
    file ships in git beside this module, so a bad one fails the test suite instead of silently
    serving a blend nobody validated."""
    path = Path(path)
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name}: not valid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name}: expected an object with 'open' and/or 'last' weights")
    out: Dict[str, Dict[str, float]] = {}
    for key, value in raw.items():
        if isinstance(key, str) and key.startswith("_"):
            continue
        if key not in (GROUP_OPEN, GROUP_LAST):
            raise ValueError(f"{path.name}: unknown weight group {key!r}; expected 'open' or 'last'")
        out[key] = _validate_weights(value, f"{path.name}[{key}]", key)
    return out


_STAGE_WEIGHTS = load_stage_weights()
WEIGHTS_OPEN: Dict[str, float] = _STAGE_WEIGHTS.get(GROUP_OPEN) or {
    **DEFAULT_WEIGHTS, "exposure": 0.0, "response": 0.0}
WEIGHTS_LAST: Dict[str, float] = _STAGE_WEIGHTS.get(GROUP_LAST) or {
    **DEFAULT_WEIGHTS, "exposure": 0.0, "response": 0.0}


# --- draft position --------------------------------------------------------------------------

def draft_position(state: DraftState) -> Optional[int]:
    """Index into ``PICK_ORDER`` of the pick we are about to make, or None.

    ``pos = len(our) + len(their)``, returned only when the board is a real snake turn of ours:
    not blind, our side not full, the counts match a 1-2-2-1 prefix for our seat, and
    ``PICK_ORDER[pos]`` is our seat. None means blind pick, the enemy's turn, an off-snake manual
    entry, or our side full — boards that keep :data:`DEFAULT_WEIGHTS`."""
    if getattr(state, "blind", False):
        return None
    ours, theirs = len(state.our_team), len(state.their_team)
    if ours >= TEAM_SIZE:
        return None
    pos = ours + theirs
    if pos >= len(PICK_ORDER):
        return None
    seat = 0 if state.we_pick_first else 1
    if PICK_ORDER[:pos].count(seat) != ours or PICK_ORDER[pos] != seat:
        return None
    return pos


def enemy_picks_after(pos: int, we_pick_first: bool) -> int:
    """r: how many enemy picks the snake still holds after position ``pos``."""
    seat = 0 if we_pick_first else 1
    return sum(1 for s in PICK_ORDER[pos + 1:] if s != seat)


def weight_group(state: DraftState) -> str:
    """``'open'`` (a snake turn with enemy picks still to come), ``'last'`` (a snake turn with
    none after it) or ``'default'`` (no snake position: see :func:`draft_position`)."""
    pos = draft_position(state)
    if pos is None:
        return GROUP_DEFAULT
    return GROUP_OPEN if enemy_picks_after(pos, state.we_pick_first) > 0 else GROUP_LAST


def weights_for(state: DraftState) -> Dict[str, float]:
    """The blend weights for this board's group. Read at call time, so a test (or the fitted
    ``stage_weights.json``) that replaces ``WEIGHTS_OPEN`` / ``WEIGHTS_LAST`` takes effect."""
    if getattr(state, "blind", False):
        return BLIND_WEIGHTS
    group = weight_group(state)
    if group == GROUP_OPEN:
        return WEIGHTS_OPEN
    if group == GROUP_LAST:
        return WEIGHTS_LAST
    return DEFAULT_WEIGHTS


# --- who can still be picked -----------------------------------------------------------------

def data_backed(cands: Sequence[int], global_stats) -> List[int]:
    """Drop brawlers the collected data has essentially never seen (see ``MIN_RECO_GAMES``).
    Gates on the GLOBAL table — "have we observed this brawler at all" is a global question,
    independent of which rank-bracket table scores it or which map is up. A cold start or an
    all-thin roster can still show established brawlers. A newly observed Ranked pick must
    reach the floor even when it is the only brawler the player owns."""
    pending = R.ranked_pending_ids()
    if not pending.isdisjoint(cands):
        eligible = R.ranked_debuts(global_stats, min_games=MIN_RECO_GAMES)
        cands = [c for c in cands if c not in pending or c in eligible]
    if getattr(global_stats, "n", 0) < MIN_TABLE_MATCHES:
        return list(cands)
    kept = [c for c in cands if global_stats.brawler_rate(c, None).games >= MIN_RECO_GAMES]
    return kept or list(cands)


def enemy_pool_for(state: DraftState, global_stats) -> List[int]:
    """E: every brawler the enemy could still take — pickable, not picked, not banned, and
    data-backed by the same rule our own candidates pass. Never roster-filtered: what WE own
    says nothing about what THEY can field."""
    used = state.picked_or_banned()
    return data_backed([b.id for b in R.ranked_brawlers(global_stats) if b.id not in used], global_stats)


def _global_table(stats):
    """The table the data-backed rule reads: a bracket table's fallback is the global one."""
    fb = getattr(stats, "fallback", None)
    return fb if fb is not None else stats


# --- per-candidate helpers -------------------------------------------------------------------

@lru_cache(maxsize=1)
def _class_map() -> Dict[int, str]:
    return {b.id: b.cls for b in R.load_brawlers()}


@lru_cache(maxsize=1)
def _name_map() -> Dict[int, str]:
    return {b.id: b.name for b in R.load_brawlers()}


def _class_of(brawler_id: int) -> str:
    return _class_map().get(brawler_id, "Unclassified")


def _mean_wr(values: List[float]) -> float:
    """Bit-for-bit ``statistics.mean`` for the tiny ally/enemy winrate lists averaged per
    candidate. ``statistics.mean`` sums via exact ``Fraction``s — correct, but it was ~half of a
    mid-draft recommend call. For n<=2 the plain float form is provably identical on these inputs:
    a lone value is its own mean, and ``(a+b)/2`` is exact because halving a normal double never
    rounds and winrates live in (0, 1) so ``a+b`` can't overflow. n>=3 keeps ``statistics.mean``,
    where a sequential ``sum(...)/n`` would double-round and diverge."""
    n = len(values)
    if n == 1:
        return values[0]
    if n == 2:
        return (values[0] + values[1]) / 2.0
    return mean(values)


def _complete_team(base: List[int], pool: List[int], size: int, exclude: set) -> List[int]:
    team = list(base)
    for bid in pool:
        if len(team) >= size:
            break
        if bid in team or bid in exclude:
            continue
        team.append(bid)
    if len(team) < size:  # fall back to any unused brawler
        for b in R.load_brawlers():
            if len(team) >= size:
                break
            if b.id in team or b.id in exclude:
                continue
            team.append(b.id)
    return team[:size]


def role_fit(state: DraftState, cls: str) -> float:
    pref = MODE_CLASS_PREF.get(state.mode, {}).get(cls, DEFAULT_PREF)
    redundancy = [_class_of(b) for b in state.our_team].count(cls)
    return max(0.0, min(1.0, pref - 0.15 * redundancy))


def _objective(state: DraftState, candidate: int, stats, cls: str, *, neutral_role=False):
    """``(map_rate, synergy, counter, role_fit, role_eff)`` — the stats-and-prior signals for one
    candidate. The one implementation behind both `score_candidate` and `compute_components`."""
    map_rate = stats.brawler_rate(candidate, state.map_id)
    synergy = (
        _mean_wr([stats.synergy(candidate, a).winrate for a in state.our_team])
        if state.our_team else None
    )
    counter = (
        _mean_wr([stats.counter(candidate, e).winrate for e in state.their_team])
        if state.their_team else None
    )
    rfit = 0.5 if neutral_role else role_fit(state, cls)
    # Confidence-scale the role term toward neutral 0.5 by *this candidate's own* per-(brawler,
    # map) map-data confidence. `role_fit` is a hand-set mode+class PRIOR (unvalidated by the
    # ablation), so it should yield to real per-map outcomes where we have them and only speak up
    # where the map cell is thin:
    #   role_eff = 0.5 + (1 - conf) * (role_fit - 0.5),  conf = map_rate.confidence  (games/(games+PRIOR))
    # On a well-sampled map cell (conf -> 1) role_eff -> 0.5 for *every* candidate: a constant that
    # drops straight out of the ranking (renormalization keeps its weight, but a flat term can't
    # re-order picks). On a zero/thin-data map (conf -> 0) role_eff -> the full archetype fit, so a
    # freshly-rotated map still leans on the prior. This fixes role punching ~2.5x above its 0.10
    # weight on the maps players actually see — its wide 0.5-0.9 spread vs map_wr's compressed
    # ~0.47-0.59 band made a 0.10-weight heuristic co-equal (~29% of ranking spread) with the
    # 0.25-weight *empirical* map signal, flat-topping mode-archetype brawlers (e.g. a Controller
    # ranking ~#4 on every Gem Grab map regardless of its true per-map win-rate). Confidence is
    # keyed per (brawler, map) — the same cell as map_wr — because role is a stand-in for *this
    # brawler's* unobserved map performance, so it should retreat exactly as that brawler's own map
    # sample fills in. Applies uniformly to blind first picks and mid-draft (map cell only; board
    # state doesn't change map_rate), so both recommend paths get the treatment.
    role_eff = 0.5 + (1.0 - map_rate.confidence) * (rfit - 0.5)
    return map_rate, synergy, counter, rfit, role_eff


def final_team_probabilities(state, candidates, stats, neural):
    """Change the model component only. Keep the original last-pick role prior."""
    return _final_blend(state, candidates, stats, neural)[0]


def _final_blend(state, candidates, stats, neural):
    """Return the forecasts and whether the frozen lineup estimate was available."""
    if (not state.sixth_pick_blend or len(neural) == 0
            or WEIGHTS_LAST != {**DEFAULT_WEIGHTS, "exposure": 0.0, "response": 0.0}):
        return neural, False
    from bsdraft.engine import late_strength

    if len(state.our_team) == len(state.their_team) == TEAM_SIZE:
        # A finished board has no open slot. Both sides see the same 3v3,
        # including any extra recommendation rows returned after lock.
        prefix = replace(state, our_team=state.our_team[:-1])
        direct = late_strength.complete(prefix, state.our_team[-1:], stats)
        if direct is None:
            return neural, False
        estimates = [direct[0]] * len(neural)
    elif weight_group(state) == GROUP_LAST:
        # New Ranked brawlers have no fitted matchup rows. Keep the direct
        # blend for covered candidates, even on a roster that includes both.
        pending = R.ranked_pending_ids()
        covered = [b for b in candidates if b not in pending]
        direct = late_strength.complete(state, covered, stats)
        if direct is None:
            return neural, False
        fitted = dict(zip(covered, direct, strict=True))
        estimates = [fitted.get(b) for b in candidates]
    else:
        return neural, False
    return [float((p + q) / 2) if p is not None and q is not None else p
            for p, q in zip(neural, estimates, strict=True)], True


def model_marginals(state: DraftState, candidates: List[int], model, stats) -> List[Optional[float]]:
    """Vectorized :func:`model_marginal` over a candidate list — one batched model call instead
    of ~100 per-candidate ones. Every candidate shares the same enemy team and differs only by
    the ally added to our side, so a partial-draft model scores them all in a single pass.

    Bit-for-bit identical to ``[model_marginal(state, c, model, stats) for c in candidates]``:
    the batched path goes through :meth:`WinProbModel.prob_marginals`, which reproduces each
    board's per-candidate accumulation exactly. Falls back to the per-candidate loop for legacy
    (non-partial) models — whose marginal completes each candidate's team differently — and for
    any model lacking ``prob_marginals`` (e.g. a test double)."""
    return _marginals_with_status(state, candidates, model, stats)[0]


def _marginals_with_status(state, candidates, model, stats):
    if model is None or not getattr(model, "available", False):
        return [None] * len(candidates), False
    if getattr(model, "supports_partial", False) and hasattr(model, "prob_marginals"):
        their = state.their_team[:TEAM_SIZE]
        teams_a = [(state.our_team + [c])[:TEAM_SIZE] for c in candidates]
        teams_b = [their] * len(candidates)
        neural = model.prob_marginals(teams_a, teams_b, state.map_id, state.mode)
        return _final_blend(state, candidates, stats, neural)
    return [model_marginal(state, c, model, stats) for c in candidates], False


def model_marginal(state: DraftState, candidate: int, model, stats) -> Optional[float]:
    """Win-prob of the draft so far with `candidate` added to our side.

    Partial-draft models (``supports_partial``) score the unfinished board directly — they
    were trained on masked comps, so unknown slots marginalize over how real drafts
    continued. Legacy artifacts can only judge full 3v3s, so both teams are completed with
    the map's top empirical picks; the same completion across candidates ranks fairly."""
    if model is None or not getattr(model, "available", False):
        return None
    if getattr(model, "supports_partial", False):
        # Cap both sides at team size: the frontend requests recommendations even when our
        # side is already full (e.g. the enemy's last pick is pending, or the draft is done),
        # where the candidate can't actually join — every candidate then scores the same
        # finished board, exactly as the legacy completion's [:size] truncation behaved.
        our = (state.our_team + [candidate])[:TEAM_SIZE]
        neural = model.prob(our, state.their_team[:TEAM_SIZE], state.map_id, state.mode)
        return final_team_probabilities(state, [candidate], stats, [neural])[0]
    exclude = state.picked_or_banned()
    pool = [bid for bid, _ in stats.top_brawlers(state.map_id, n=40, min_games=3)]
    our = _complete_team(state.our_team + [candidate], pool, 3, exclude | {candidate})
    their = _complete_team(state.their_team, pool, 3, exclude | set(our))
    return model.prob(our, their, state.map_id, state.mode)


def _model_usable(model) -> bool:
    """A model that can read an unfinished board: what `response` needs."""
    return (model is not None and bool(getattr(model, "available", False))
            and bool(getattr(model, "supports_partial", False)))


# --- per-table caches for the stage signals --------------------------------------------------
# Kept on the DraftStats object itself, so they live exactly as long as the table and a hot-swap
# (new objects) starts fresh. Tables are treated as immutable once they are served; the key below
# still catches the one sanctioned in-place change, `stats_store.merge_stats`, which moves `n`.

_CACHE_ATTR = "_draft_signal_cache"
# Per-table bound on cached (map, mode) draftability tables. map_id and mode come from the client,
# so an unbounded dict would grow with junk keys until the next hot-swap (~35 KB per entry).
# Ranked runs far fewer maps than this; the oldest entry is evicted first.
DRAFTABILITY_CACHE_MAX = 64


def _table_key(stats) -> tuple:
    key = (getattr(stats, "n", None), getattr(stats, "ts_max", None))
    fb = getattr(stats, "fallback", None)
    return key if fb is None else key + (getattr(fb, "n", None), getattr(fb, "ts_max", None))


def _signal_cache(stats) -> Optional[dict]:
    key = _table_key(stats)
    cache = getattr(stats, _CACHE_ATTR, None)
    if isinstance(cache, dict) and cache.get("key") == key:
        return cache
    cache = {"key": key}
    try:
        setattr(stats, _CACHE_ATTR, cache)
    except (AttributeError, TypeError):   # an object that cannot carry attributes: no cache
        return None
    return cache


@dataclass(eq=False)
class _LiftTable:
    index: Dict[int, int]     # brawler id -> row/column
    lift: np.ndarray          # L[e, c], attacker e (rows) against defender c (columns)
    conf: np.ndarray          # the counter cell's confidence, games / (games + PRIOR)
    median_games: float       # median cnt_games over ordered pairs of distinct pickable brawlers
    by_defender: np.ndarray   # L.T, contiguous: row c holds every e's lift against c

    def against(self, cands: Sequence[int], pool: Sequence[int]) -> np.ndarray:
        """``M[i, j] = L[pool[j], cands[i]]``: one row per candidate, one column per enemy."""
        ci = np.fromiter((self.index[c] for c in cands), dtype=np.intp, count=len(cands))
        ei = np.fromiter((self.index[e] for e in pool), dtype=np.intp, count=len(pool))
        return self.by_defender.take(ci, axis=0).take(ei, axis=1)


def _dense_counter(stats, index: Dict[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """``(winrate, games)`` of every counter cell over ``index`` — the numbers
    ``stats.counter(a, d)`` returns (same smoothing, same backoff to the fallback table), read
    from the dict tables without inserting the missing keys a defaultdict lookup would."""
    n = len(index)
    games, wins = np.zeros((n, n)), np.zeros((n, n))
    for table, out in ((stats.cnt_games, games), (stats.cnt_wins, wins)):
        for (a, d), v in table.items():
            i, j = index.get(a), index.get(d)
            if i is not None and j is not None:
                out[i, j] = v
    fb = getattr(stats, "fallback", None)
    prior_rate = _dense_counter(fb, index)[0] if fb is not None else 0.5
    return (wins + PRIOR * prior_rate) / (games + PRIOR), games


def _dense_brawler(stats, ids: Sequence[int]) -> np.ndarray:
    """``stats.brawler_rate(b, None).winrate`` for every id, vectorized the same way."""
    games = np.array([stats.b_games.get(b, 0.0) for b in ids], dtype=float)
    wins = np.array([stats.b_wins.get(b, 0.0) for b in ids], dtype=float)
    fb = getattr(stats, "fallback", None)
    prior_rate = _dense_brawler(fb, ids) if fb is not None else 0.5
    return (wins + PRIOR * prior_rate) / (games + PRIOR)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return np.log(p) - np.log1p(-p)


def _build_lift(stats, ids: Sequence[int]) -> _LiftTable:
    """Dense lift over ``ids``: ``L[e, c] = conf_ec · (logit cnt(e, c) − (logit b(e) − logit b(c)))``.
    The parenthesis is how much better e does against c than their two overall win rates predict,
    in log-odds; ``conf_ec`` shrinks a thin cell's claim toward zero."""
    index = {b: i for i, b in enumerate(ids)}
    rate, games = _dense_counter(stats, index)
    conf = games / (games + PRIOR)
    base = _logit(_dense_brawler(stats, ids))
    lift = conf * (_logit(rate) - (base[:, None] - base[None, :]))
    ranked = R.ranked_brawlers(_global_table(stats), min_games=MIN_RECO_GAMES)
    pick = [index[b.id] for b in ranked if b.id in index]
    sub = games[np.ix_(pick, pick)]
    off = ~np.eye(len(pick), dtype=bool)
    median = float(np.median(sub[off])) if off.any() else 0.0
    return _LiftTable(index=index, lift=lift, conf=conf, median_games=median,
                      by_defender=np.ascontiguousarray(lift.T))


def _lift_table(stats, need: Iterable[int]) -> Optional[_LiftTable]:
    """The table's dense lift, built on first use and cached on the table (``need`` = ids the
    caller will index; an id the cached table lacks triggers a rebuild that includes it)."""
    if not all(hasattr(stats, a) for a in ("cnt_games", "cnt_wins", "b_games", "b_wins")):
        return None
    need = set(need)
    cache = _signal_cache(stats)
    table = cache.get("lift") if cache is not None else None
    if table is None or not need.issubset(table.index):
        ids = sorted(set(R.brawler_index()) | need | (set(table.index) if table is not None else set()))
        table = _build_lift(stats, ids)
        if cache is not None:
            cache["lift"] = table
    return table


def _pool_draftability(state: DraftState, pool: Sequence[int], stats, model) -> List[float]:
    """bans.py's draftability for each id in ``pool`` on this map. Computed once per (table,
    model, map, mode) for the whole pickable catalog in one fixed batch and cached on the table,
    so a brawler's value never depends on which other brawlers this request asked about."""
    from bsdraft.engine import bans as B   # bans imports this module at load: import at call time
    cache = _signal_cache(stats)
    if cache is None:
        return B.draftability(state, list(pool), stats, model)
    held = cache.get("draftability")
    if held is None or held[0] is not model:    # holding the model keeps its id from being reused
        held = (model, {})
        cache["draftability"] = held
    key = (state.map_id, state.mode)
    table = held[1].get(key)
    if table is None:
        ids = [b.id for b in R.ranked_brawlers(_global_table(stats), min_games=MIN_RECO_GAMES)]
        table = dict(zip(ids, B.draftability(state, ids, stats, model)))
        while len(held[1]) >= DRAFTABILITY_CACHE_MAX:
            # Requests run in a threadpool and share this dict: tolerate a racing pop/insert.
            try:
                held[1].pop(next(iter(held[1])), None)
            except (RuntimeError, StopIteration):
                break
        held[1][key] = table
    for e in pool:
        if e not in table:   # off-catalog id (offline callers only): scored alone, deterministically
            table[e] = B.draftability(state, [e], stats, model)[0]
    return [table[e] for e in pool]


def _pick_likelihood(state: DraftState, pool: Sequence[int], stats, model) -> np.ndarray:
    """π over the pool: the softmax of bans.py's draftability at its pick-slot temperature."""
    from bsdraft.engine import bans as B
    return np.asarray(B.softmax(_pool_draftability(state, pool, stats, model), B.DRAFT_TEMP_SD),
                      dtype=float)


def _soft_mean(values: np.ndarray, valid: np.ndarray, pi: np.ndarray, sharpness: float) -> np.ndarray:
    """Per row c: ``Σ_e w_e v[c, e] / Σ_e w_e`` over the row's valid e, where
    ``w_e ∝ π_e · exp(sharpness · (v[c, e] − ref_c) / τ_c)`` and ``τ_c = TEAM_TEMP_SD · sd`` of the
    row's valid values (bans.py's convention). Positive sharpness leans toward the row's largest
    values (ref = max), negative toward its smallest (ref = min); ``ref`` only keeps ``exp`` in
    range — it cancels in the ratio. NaN for a row with no valid entry."""
    from bsdraft.engine import bans as B
    tau = B.temperatures(values, valid, B.TEAM_TEMP_SD)
    if sharpness >= 0:
        ref = np.max(values, axis=1, where=valid, initial=-np.inf)
    else:
        ref = np.min(values, axis=1, where=valid, initial=np.inf)
    # In place on one (C, E) buffer: this runs twice per open-board recommend.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        w = values - ref[:, None]
        w *= (sharpness / tau)[:, None]
        np.exp(w, out=w)                     # <= 1 on valid cells
        w *= pi
        np.putmask(w, ~valid, 0.0)           # also clears any overflow on a masked cell
        total = w.sum(axis=1)
        w *= values                          # values are finite, so masked cells stay 0
        out = w.sum(axis=1) / total
    return np.where(total > 0, out, np.nan)


def _exposure(stats, cands: List[int], pool: List[int], pi: np.ndarray,
              valid: np.ndarray) -> np.ndarray:
    """``σ(−Threat(c))`` per candidate, ``Threat(c) = Σ_e w_e L[e, c]`` over e in the pool, e ≠ c,
    with ``w_e ∝ π_e · exp(L[e, c] / τ_c)`` and ``τ_c = TEAM_TEMP_SD · sd_e L[·, c]``: the lift the
    enemy can still bring against c, softly concentrated on its best counters and weighted by how
    likely they are to pick them. NaN everywhere when the counter table is too thin."""
    table = _lift_table(stats, cands + pool)
    if table is None or table.median_games < EXPOSURE_MIN_MEDIAN_GAMES:
        return np.full(len(cands), np.nan)
    threat = _soft_mean(table.against(cands, pool), valid, pi, 1.0)
    with np.errstate(invalid="ignore"):
        return 1.0 / (1.0 + np.exp(threat))


def _cross(model, teams_a: List[List[int]], teams_b: List[List[int]], map_id: int, mode: str) -> np.ndarray:
    """Every (a, b) pair's win prob as an (A, B) array: ``prob_cross`` when the model has it,
    else ``prob_batch`` over all pairs (identical numbers, just slower — test doubles)."""
    fn = getattr(model, "prob_cross", None)
    if callable(fn):
        return np.asarray(fn(teams_a, teams_b, map_id, mode), dtype=float)
    flat = model.prob_batch([a for a in teams_a for _ in teams_b],
                            [b for _ in teams_a for b in teams_b], map_id, mode)
    return np.asarray(flat, dtype=float).reshape(len(teams_a), len(teams_b))


def _response(state: DraftState, cands: List[int], pool: List[int], pi: np.ndarray,
              valid: np.ndarray, model, r: int, marginal: np.ndarray) -> np.ndarray:
    """``0.5 + (R(c) − m(c))`` per candidate. ``R(c) = Σ_e w_ce P[c, e]``, ``P[c, e] = P(our+c vs
    their+e)`` with e = c masked, ``w_ce ∝ π_e · exp(−r_eff · (P[c, e] − min_e P[c, e]) / τ_c)``,
    ``τ_c = TEAM_TEMP_SD · sd_e P[c, ·]`` and ``r_eff = min(r, 2)``: our win chance once the
    enemy answers, softly assuming they find the reply that hurts most (harder with more picks
    left), as a residual on the model marginal ``m(c)`` it would otherwise double-count."""
    teams_a = [(state.our_team + [c])[:TEAM_SIZE] for c in cands]
    teams_b = [(state.their_team + [e])[:TEAM_SIZE] for e in pool]
    p = _cross(model, teams_a, teams_b, state.map_id, state.mode)       # (|C|, |E|)
    after = _soft_mean(p, valid, pi, -float(min(r, 2)))
    return 0.5 + (after - marginal)


# --- the component API -----------------------------------------------------------------------

@dataclass(eq=False)
class Components:
    """Every blend signal for a list of candidates on one board, as arrays aligned with
    ``candidates``. A NaN entry means the signal is inactive for that candidate here (synergy
    with no allies, counter with no revealed enemy, model without an artifact, the stage signals
    outside the ``open`` group / on a thin table / with an empty pool)."""
    group: str                         # 'open' | 'last' | 'default'
    position: Optional[int]            # draft_position(state)
    enemy_picks_left: Optional[int]    # r = enemy_picks_after(position), None off-position
    candidates: List[int]
    map: np.ndarray                    # smoothed per-map win rate
    confidence: np.ndarray             # that map cell's confidence
    role_fit: np.ndarray               # raw mode/class prior (display)
    role: np.ndarray                   # confidence-scaled role term (what the blend reads)
    synergy: np.ndarray
    counter: np.ndarray
    model: np.ndarray                  # model marginal m(c)
    exposure: np.ndarray
    response: np.ndarray
    enemy_pool: Optional[List[int]] = None   # the pool E the stage signals read, when they ran
    opening_map_games: Optional[np.ndarray] = None  # only set for a supported first-pick forecast
    ranking_bonus: Optional[np.ndarray] = None  # pick utility only, never part of model

    def active(self, name: str) -> np.ndarray:
        return ~np.isnan(getattr(self, name))


def _counterpick_forecast(state, cands, stats, model):
    # Only the standard blend can use this forecast. Always simulate the full public
    # pool, even if the player owns only a single legal candidate.
    if (not state.counterpick_risk or not state.solo_queue or not cands
            or weight_group(state) != GROUP_OPEN or not _model_usable(model)
            or weights_for(state) != {**DEFAULT_WEIGHTS, "exposure": 0.0, "response": 0.0}):
        return None
    from bsdraft.engine import early_pressure, late_strength

    pool = enemy_pool_for(state, _global_table(stats))
    if not set(cands).issubset(pool):
        return None
    # The frozen choice model cannot simulate replies by newly activated
    # brawlers. Keep its public pool stable and score these candidates with
    # the regular model until a new fit includes them. The board keeps its
    # neutral role and opening map discount even on a fresh-only roster.
    # A lock without a fitted row still invalidates the entire forecast.
    pending = R.ranked_pending_ids()
    covered = [b for b in pool if b not in pending]
    projected = late_strength.project(state, covered, stats)
    if projected is None:
        return None
    projected = early_pressure.adjust(state, covered, projected, late_strength._SHA256)
    by_id = dict(zip(covered, projected, strict=True))
    fresh = [b for b in cands if b in pending]
    if fresh:
        by_id.update(zip(fresh, model_marginals(state, fresh, model, stats), strict=True))
    return np.array([by_id[b] for b in cands], dtype=float)


def compute_components(state: DraftState, candidates: Sequence[int], stats, model, *,
                       enemy_pool: Optional[Sequence[int]] = None,
                       signals: Optional[Iterable[str]] = None) -> Components:
    """Score every signal for every candidate on this board.

    ``enemy_pool`` is E for the stage signals; None computes the default — pickable minus picked
    minus banned, data-backed against the global table (``stats.fallback`` for a bracket table),
    never roster-filtered (:func:`enemy_pool_for`). A pool passed in still loses anything picked
    or banned. ``signals`` names which stage signals to compute (default: both); the recommender
    passes only those with nonzero weight so a zero-weight signal costs nothing.

    The map / synergy / counter / role / model values are computed exactly as
    :func:`score_candidate` computes them, so :func:`blend` over these arrays reproduces its base
    score bit for bit."""
    cands = [int(c) for c in candidates]
    n = len(cands)
    pos = draft_position(state)
    group = weight_group(state)
    r = enemy_picks_after(pos, state.we_pick_first) if pos is not None else None
    want = set(STAGE_SIGNALS if signals is None else signals)
    unknown = want - set(STAGE_SIGNALS)
    if unknown:
        raise ValueError(f"unknown stage signals {sorted(unknown)}")

    nan = float("nan")
    projected = _counterpick_forecast(state, cands, stats, model)
    opening_games = [] if projected is not None and pos == 0 else None
    map_wr, conf, rfit, role, syn, cnt = [], [], [], [], [], []
    for c in cands:
        map_rate, s, k, rf, re = _objective(state, c, stats, _class_of(c),
                                              neutral_role=projected is not None)
        map_wr.append(map_rate.winrate)
        if opening_games is not None:
            opening_games.append(map_rate.games)
        conf.append(map_rate.confidence)
        rfit.append(rf)
        role.append(re)
        syn.append(nan if s is None else s)
        cnt.append(nan if k is None else k)
    marginal = projected
    blended = False
    if marginal is None:
        values, blended = _marginals_with_status(state, cands, model, stats)
        marginal = np.array([nan if p is None else p for p in values], dtype=float)

    exposure, response, pool = np.full(n, nan), np.full(n, nan), None
    if projected is None and group == GROUP_OPEN and want and n:
        used = state.picked_or_banned()
        if enemy_pool is None:
            pool = enemy_pool_for(state, _global_table(stats))
        else:
            pool = [e for e in dict.fromkeys(int(x) for x in enemy_pool) if e not in used]
        if pool:
            pi = _pick_likelihood(state, pool, stats, model)
            valid = np.asarray(cands)[:, None] != np.asarray(pool)[None, :]   # e != c
            if "exposure" in want:
                exposure = _exposure(stats, cands, pool, pi, valid)
            if "response" in want and _model_usable(model):
                response = _response(state, cands, pool, pi, valid, model, r, marginal)

    as_array = lambda xs: np.array(xs, dtype=float)   # noqa: E731
    result = Components(
        group=group, position=pos, enemy_picks_left=r, candidates=cands,
        map=as_array(map_wr), confidence=as_array(conf), role_fit=as_array(rfit),
        role=as_array(role), synergy=as_array(syn), counter=as_array(cnt), model=marginal,
        exposure=exposure, response=response, enemy_pool=pool,
        opening_map_games=as_array(opening_games) if opening_games is not None else None,
    )
    # Only successful forecasts can enable these ranking adjustments. Leave
    # the model component intact, including the final pick's neural blend.
    if pos is not None and (projected is not None or blended):
        if state.rank_bracket == "Legendary":
            from bsdraft.engine.pick_confidence import ranking_cost

            w, effective_map, _ = _blend_inputs(result, weights_for(state))
            cost = ranking_cost(state, stats, result, w, effective_map)
            if cost is not None:
                result.ranking_bonus = -cost
        else:
            result.ranking_bonus = knockout.ranking_bonus(state, cands, marginal, pos + 1)
    return result


def _blend_inputs(components: Components, weights: Mapping[str, float]):
    """Keep the empirical rate available separately from the credit it earns.

    Battle logs pool all positions. A high rate from a few favorable drafts
    is weak evidence for opening blind. Discount only the upside so a small
    sample never gives a struggling pick a higher map score.
    """
    rate, games = components.map, components.opening_map_games
    if games is None or weights != WEIGHTS_OPEN:
        return weights, rate, None
    discount = np.maximum(rate - .5, 0) * FIRST_PICK_HALF_CREDIT / (games + FIRST_PICK_HALF_CREDIT)
    return FIRST_PICK_WEIGHTS, rate - discount, games


def blend(components: Components, weights: Mapping[str, float]) -> np.ndarray:
    """Base score per candidate: the weighted average of its active signals, renormalized over
    exactly those. A signal with zero weight is skipped outright — it adds nothing to the
    numerator or the denominator — so zero-weight signals cannot move a score. Sums in
    :data:`BLEND_ORDER`, the order :func:`score_candidate` uses. The standard blend then
    applies eligible ranking adjustments before account adjustments."""
    n = len(components.candidates)
    standard = weights == {**DEFAULT_WEIGHTS, "exposure": 0., "response": 0.}
    weights, map_input, _ = _blend_inputs(components, weights)
    num, den = np.zeros(n), np.zeros(n)
    for name in BLEND_ORDER:
        w = float(weights.get(name, 0.0))
        if w == 0.0:
            continue
        v = map_input if name == "map" else getattr(components, name)
        active = ~np.isnan(v)
        num = num + np.where(active, v * w, 0.0)
        den = den + np.where(active, w, 0.0)
    if n and not (den != 0.0).all():
        raise ValueError("no active signal carries weight for some candidate")
    score = num / den if n else num
    if components.ranking_bonus is not None and standard:
        score += components.ranking_bonus
    return score


def _none_if_nan(x: float) -> Optional[float]:
    return None if x != x else x


def _personalize(state: DraftState, candidate: int, base: float, roster, personal) -> tuple:
    """The account adjustments for one candidate and the score they produce:
    ``(score, deficit, reasons, item_adj, history_adj, mastery, personal_wr, personal_games,
    owned, gaps)``. Shared by `score_candidate` and `pick_scores`, so both paths produce
    field-for-field identical rows."""
    mastery_val: Optional[float] = None
    owned = True
    gaps: List[str] = []
    fielded = None
    if roster is not None:
        m = roster.get(candidate)
        owned = m is not None
        if m is not None:
            mastery_val = m.score
            gaps = m.gaps()
            # Duck-typed: the roster dict holds three different mastery-likes depending on host
            # and source (_ReqMastery, engine.mastery.Mastery, _BoostedMastery), plus test stubs.
            # A missing .fielded() means "no readiness view" — never a maximal penalty.
            fn = getattr(m, "fielded", None)
            fielded = fn() if callable(fn) else None

    # Keep the fitted personal rate for display. Limit how far a short record
    # can move the ranking in either direction, including via build penalties.
    personal_wr: Optional[float] = None
    personal_games: Optional[float] = None
    personal_conf = 0.0
    history_adj = 0.0
    if personal is not None:
        pr = personal.brawler_rate(candidate, state.map_id)
        if pr.games > 0:
            personal_wr = pr.winrate
            personal_games = pr.games
            share = min(1.0, pr.games / HISTORY_FULL_GAMES)
            personal_conf = pr.confidence * share
            # Compare against the same map baseline used for shrinkage. A
            # player's overall win rate is constant across candidate picks.
            own = pr.winrate - personal.baseline_rate(candidate, state.map_id)
            limit = HISTORY_CAP * share
            history_adj = max(-limit, min(limit, own))

    # --- personalization, applied after the blend ------------------------------------------
    # Each correction is a signed win-rate-point delta on `base`, individually capped and (for
    # readiness) individually explained. Nothing here renormalizes the blend, so the same board
    # yields the same `base` whether or not a roster is loaded — which is what lets the meta and
    # roster columns print comparable percentages.
    # The roster says which Buffies the player owns, never whether this brawler has any to own.
    # The cumulative reference policy supplies that second half. Missing/old ownership stays
    # neutral inside readiness; all-false is actionable only for a confirmed eligible candidate.
    deficit, reasons = readiness(
        fielded, personal_conf, buffies_available=R.has_buffies(candidate),
    )

    edge = item_edge()
    item_adj = 0.0 if edge is None else max(-ITEM_EDGE_CAP, min(ITEM_EDGE_CAP, edge))

    score = clamp_score(base - deficit + item_adj + history_adj)
    return (score, deficit, reasons, item_adj, history_adj, mastery_val, personal_wr,
            personal_games, owned, gaps)


def _assemble(candidate: int, cls: str, adjusted: tuple, *, map_winrate: float,
              confidence: float, synergy: Optional[float], counter: Optional[float], rfit: float,
              win_prob: Optional[float], exposure: Optional[float], response: Optional[float],
              base: float, breakdown: Dict[str, float],
              opening_map_games: Optional[float] = None) -> PickScore:
    (score, deficit, reasons, item_adj, history_adj, mastery_val, personal_wr, personal_games,
     owned, gaps) = adjusted
    return PickScore(
        brawler_id=candidate,
        name=_name_map().get(candidate, str(candidate)),
        cls=cls,
        score=score,
        map_winrate=map_winrate,
        synergy=synergy,
        counter=counter,
        role_fit=rfit,
        win_prob=win_prob,
        confidence=confidence,
        exposure=exposure,
        response=response,
        base_score=base,
        readiness=deficit,
        readiness_reasons=reasons,
        item_edge=item_adj,
        history_edge=history_adj,
        mastery=mastery_val,
        personal_winrate=personal_wr,
        personal_games=personal_games,
        owned=owned,
        gaps=gaps,
        breakdown=breakdown,
        opening_map_games=opening_map_games,
    )


def pick_scores(state: DraftState, components: Components, weights: Mapping[str, float],
                roster=None, personal=None, top: Optional[int] = None,
                shortlist: Optional[set[int]] = None) -> List[PickScore]:
    """PickScores from :func:`blend` plus the same personalization :func:`score_candidate`
    applies. With ``top=None``, return one row per candidate in candidate order. Otherwise
    sort stably by score, promote up to twelve shortlisted rows, then slice to ``top``.
    Only the rows that survive the cut are built."""
    base = blend(components, weights).tolist()
    cands = components.candidates
    adjusted = [_personalize(state, c, base[i], roster, personal) for i, c in enumerate(cands)]
    order = range(len(cands))
    if top is not None:
        order = sorted(order, key=lambda i: adjusted[i][0], reverse=True)
        if shortlist:
            # Promote only the visible 12. Longer responses retain score order below
            # those rows, and the 10-row meta rail sees the same prefix as the board.
            front = [i for i in order if cands[i] in shortlist][:12]
            shown = set(front)
            order = front + [i for i in order if i not in shown]
        order = order[:top]
    cols = {name: getattr(components, name).tolist() for name in BLEND_ORDER}
    map_rates = cols["map"]
    weights, map_input, opening_games = _blend_inputs(components, weights)
    if opening_games is not None:
        cols["map"] = map_input.tolist()
    conf, rfit = components.confidence.tolist(), components.role_fit.tolist()
    blended = [k for k in BLEND_ORDER if float(weights.get(k, 0.0)) != 0.0]
    out: List[PickScore] = []
    for i in order:
        c = cands[i]
        # Python floats (exactly the values the arrays hold), None for an inactive signal.
        val = {k: _none_if_nan(cols[k][i]) for k in BLEND_ORDER}
        breakdown = {k: round(val[k], 3) for k in blended if val[k] is not None}
        if opening_games is not None:
            # This value is the MAP bar's only source. Round once in the UI.
            breakdown["map"] = val["map"]
        out.append(_assemble(
            c, _class_of(c), adjusted[i], map_winrate=map_rates[i], confidence=conf[i],
            opening_map_games=float(opening_games[i]) if opening_games is not None else None,
            synergy=val["synergy"], counter=val["counter"], rfit=rfit[i], win_prob=val["model"],
            exposure=val["exposure"], response=val["response"], base=base[i],
            breakdown=breakdown,
        ))
    return out


_UNSET = object()  # sentinel: "no precomputed win_prob supplied" (distinct from a real None)


def score_candidate(state: DraftState, candidate: int, stats, model=None, weights=None,
                    roster=None, personal=None, *, win_prob=_UNSET,
                    exposure: Optional[float] = None,
                    response: Optional[float] = None) -> PickScore:
    """Score one candidate. ``weights`` defaults to this board's group weights
    (:func:`weights_for`). The stage signals are not computed here — they need the whole enemy
    pool — but precomputed ``exposure`` / ``response`` values enter the blend like any other."""
    if state.sixth_pick_blend and weights is not None:
        state = replace(state, sixth_pick_blend=False)
    if ((state.counterpick_risk or state.sixth_pick_blend) and weights is None and win_prob is _UNSET
            and exposure is None and response is None):
        comps = compute_components(state, [candidate], stats, model, signals=())
        return pick_scores(state, comps, weights_for(state), roster=roster, personal=personal, top=1)[0]
    weights = weights or weights_for(state)
    cls = _class_of(candidate)
    map_rate, synergy, counter, rfit, role_eff = _objective(state, candidate, stats, cls)
    # `win_prob` may be precomputed by the batched recommender (model_marginals); otherwise
    # fall back to the per-candidate marginal. A precomputed None (model off) is respected.
    win_prob = model_marginal(state, candidate, model, stats) if win_prob is _UNSET else win_prob

    # --- the objective blend -------------------------------------------------------------
    # `parts["role"]` carries the confidence-scaled `role_eff` (what actually moves the score and
    # shows in `breakdown`); the raw `role_fit` field keeps the un-scaled archetype value. An
    # inactive signal (None) or a zero-weight one is left out of both sums.
    values = {"map": map_rate.winrate, "role": role_eff, "synergy": synergy, "counter": counter,
              "model": win_prob, "exposure": exposure, "response": response}
    parts: Dict[str, tuple] = {}
    for name in BLEND_ORDER:
        w = float(weights.get(name, 0.0))
        if values[name] is not None and w != 0.0:
            parts[name] = (values[name], w)

    wsum = sum(w for _, w in parts.values())
    base = sum(v * w for v, w in parts.values()) / wsum

    return _assemble(
        candidate, cls, _personalize(state, candidate, base, roster, personal),
        map_winrate=map_rate.winrate, confidence=map_rate.confidence, synergy=synergy,
        counter=counter, rfit=rfit, win_prob=win_prob, exposure=exposure, response=response,
        base=base, breakdown={k: round(v, 3) for k, (v, _) in parts.items()},
    )
