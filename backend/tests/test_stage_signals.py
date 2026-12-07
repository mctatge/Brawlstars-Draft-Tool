"""Stage-aware pick signals (Archive-fed signals design, v2 amendments).

Pins, in order:

  * draft position — which boards are a snake turn of ours, how many enemy picks follow, and the
    weight group each lands in (enemy turn, (2,2) on the second seat, blind, our side full and
    off-snake boards all keep DEFAULT_WEIGHTS);
  * the stage weights — defaults that change nothing, and the validated stage_weights.json loader;
  * the component API — `blend` equals `score_candidate`'s base to 1e-12 on random boards and
    weights (zero weights included), renormalization over the active signals, and
    `recommend_picks` identical to the pre-stage recommender while the stage weights are zero;
  * exposure / response — their v2 formulas against a direct scalar transcription, and every
    edge where they must be None: wrong group, thin table, no model, empty pool; plus the pool
    never being roster-filtered and e == c being masked.

Real brawler ids and the published model (tracked in git) on a synthetic, deterministic stats
table thick enough for the counter-table gate.

    PYTHONPATH=backend python -m pytest backend/tests/test_stage_signals.py
"""
from __future__ import annotations

import dataclasses
import json
import math
import random

import numpy as np
import pytest

from bsdraft.constants import PROCESSED_DIR
from bsdraft.data import reference as R
from bsdraft.engine import bans as B
from bsdraft.engine import engine as engine_mod
from bsdraft.engine import scoring
from bsdraft.engine.engine import DraftEngine
from bsdraft.engine.readiness import (HISTORY_CAP, ITEM_EDGE_CAP, Fielded, clamp_score,
                                      item_edge, readiness)
from bsdraft.engine.scoring import (
    DEFAULT_WEIGHTS,
    GROUP_DEFAULT,
    GROUP_LAST,
    GROUP_OPEN,
    PickScore,
    Components,
    _class_of,
    _mean_wr,
    _name_map,
    blend,
    compute_components,
    draft_position,
    enemy_picks_after,
    load_stage_weights,
    model_marginal,
    pick_scores,
    role_fit,
    score_candidate,
    weight_group,
)
from bsdraft.engine.state import DraftState
from bsdraft.engine.stats import DraftStats
from bsdraft.models.serve import WinProbModel

ZERO_STAGE = {**DEFAULT_WEIGHTS, "exposure": 0.0, "response": 0.0}
STAGE_W = {"map": 0.20, "model": 0.30, "counter": 0.15, "synergy": 0.05, "role": 0.10,
           "exposure": 0.10, "response": 0.10}
IDS = [b.id for b in R.pickable_brawlers()]


# --- fixtures -----------------------------------------------------------------------------------

def _thick_stats(seed: int = 0, cnt_games: float = 600.0, n: int = 60_000, maps=(),
                 bracket=None, fallback=None) -> DraftStats:
    """A deterministic stats table over every pickable brawler with every counter pair observed
    about ``cnt_games`` times (the exposure gate reads the median of those)."""
    rng = np.random.default_rng(seed)
    s = DraftStats(matches=[], bracket=bracket, fallback=fallback)
    s.n, s.ts_max = n, 1_800_000_000
    for b in IDS:
        g = float(rng.uniform(2_000, 6_000))
        s.b_games[b], s.b_wins[b] = g, g * float(rng.uniform(0.45, 0.55))
        for m in maps:
            gm = float(rng.uniform(100, 400))
            s.bm_games[(m, b)], s.bm_wins[(m, b)] = gm, gm * float(rng.uniform(0.42, 0.58))
    for m in maps:
        s.map_games[m] = 5_000.0
    for i, a in enumerate(IDS):
        for b in IDS[i + 1:]:
            g, p = float(rng.uniform(0.5, 1.5)) * cnt_games, float(rng.uniform(0.40, 0.60))
            s.cnt_games[(a, b)] = s.cnt_games[(b, a)] = g
            s.cnt_wins[(a, b)], s.cnt_wins[(b, a)] = g * p, g * (1.0 - p)
            sg = float(rng.uniform(50, 300))
            s.syn_games[frozenset((a, b))] = sg
            s.syn_wins[frozenset((a, b))] = sg * float(rng.uniform(0.42, 0.58))
    return s


@pytest.fixture(scope="module")
def model():
    if not (PROCESSED_DIR / "winprob.npz").exists():
        pytest.skip("the published winprob.npz is not in this checkout")
    m = WinProbModel(PROCESSED_DIR / "winprob.npz")
    assert m.available and m.supports_partial
    return m


@pytest.fixture(scope="module")
def board_map(model):
    return next(m for m in R.load_ranked_maps() if m.id in model._map_rows)


@pytest.fixture(scope="module")
def stats(board_map):
    return _thick_stats(maps=(board_map.id,))


@pytest.fixture(scope="module")
def engine(stats, model):
    return DraftEngine(stats=stats, model=model)


@pytest.fixture
def zero_stage(monkeypatch):
    """Stage weights pinned at "nothing fitted yet", whatever stage_weights.json holds."""
    monkeypatch.setattr(scoring, "WEIGHTS_OPEN", dict(ZERO_STAGE))
    monkeypatch.setattr(scoring, "WEIGHTS_LAST", dict(ZERO_STAGE))


def _state(mp, ours=0, theirs=0, *, wpf=True, blind=False, bans=0, offset=0, bracket=None):
    pool = IDS[offset:] + IDS[:offset]
    return DraftState(map_id=mp.id, mode=mp.mode, our_team=pool[:ours],
                      their_team=pool[ours:ours + theirs],
                      bans=pool[ours + theirs:ours + theirs + bans],
                      we_pick_first=wpf, blind=blind, rank_bracket=bracket)


class _Mastery:
    def __init__(self, bid):
        self.score = (bid % 7) / 7.0
        self._gaps = ["no_star_power"] if bid % 3 == 0 else []
        self._power = 9 + bid % 3

    def gaps(self):
        return list(self._gaps)

    def fielded(self):
        return Fielded.from_gaps(self._power, self._gaps, self._power % 3, None)


class _Rate:
    def __init__(self, games, winrate):
        self.games, self.winrate, self.confidence = games, winrate, games / (games + 20.0)


class _Personal:
    def brawler_rate(self, bid, map_id=None):
        return _Rate(float(bid % 11), 0.40 + (bid % 5) / 20.0)

    def baseline_rate(self, bid, map_id=None):
        return 0.5


# --- draft position -----------------------------------------------------------------------------

# Our snake turns: (known ours, known theirs) -> position, per seat (1-2-2-1).
OUR_TURNS = {True: {(0, 0): 0, (1, 2): 3, (2, 2): 4}, False: {(0, 1): 1, (1, 1): 2, (2, 3): 5}}


@pytest.mark.parametrize("wpf", [True, False])
def test_draft_position_is_only_our_snake_turns(wpf, board_map):
    for ours in range(4):
        for theirs in range(4):
            got = draft_position(_state(board_map, ours, theirs, wpf=wpf))
            assert got == OUR_TURNS[wpf].get((ours, theirs)), (wpf, ours, theirs, got)
            # Blind pick has no snake position at all, whatever the counts.
            assert draft_position(_state(board_map, ours, theirs, wpf=wpf, blind=True)) is None


def test_the_named_none_cases(board_map):
    assert draft_position(_state(board_map, 1, 0, wpf=True)) is None    # enemy turn
    assert draft_position(_state(board_map, 0, 0, wpf=False)) is None   # enemy turn (they open)
    assert draft_position(_state(board_map, 2, 2, wpf=False)) is None   # (2,2), second seat
    assert draft_position(_state(board_map, 2, 1, wpf=True)) is None    # off-snake manual entry
    assert draft_position(_state(board_map, 0, 2, wpf=True)) is None    # off-snake manual entry
    assert draft_position(_state(board_map, 3, 2, wpf=False)) is None   # our side full
    assert draft_position(_state(board_map, 3, 0, wpf=True)) is None    # our side full
    long = DraftState(map_id=board_map.id, mode=board_map.mode, our_team=IDS[:2], their_team=IDS[2:7])
    assert draft_position(long) is None                                 # past the snake


def test_enemy_picks_after_each_of_our_positions():
    # First seat picks 1, 4, 5 (positions 0, 3, 4); the second seat picks 2, 3, 6.
    assert [enemy_picks_after(p, True) for p in (0, 3, 4)] == [3, 1, 1]
    assert [enemy_picks_after(p, False) for p in (1, 2, 5)] == [2, 2, 0]


def test_weight_groups(board_map):
    for wpf, turns in OUR_TURNS.items():
        for (ours, theirs), pos in turns.items():
            want = GROUP_LAST if pos == 5 else GROUP_OPEN
            assert weight_group(_state(board_map, ours, theirs, wpf=wpf)) == want
    assert weight_group(_state(board_map, 1, 0, wpf=True)) == GROUP_DEFAULT
    assert weight_group(_state(board_map, 0, 0, wpf=True, blind=True)) == GROUP_DEFAULT
    assert scoring.weights_for(_state(board_map, 1, 0)) is DEFAULT_WEIGHTS


# --- stage weights ------------------------------------------------------------------------------

def test_stage_weights_default_to_the_unchanged_blend():
    assert set(DEFAULT_WEIGHTS) == {"map", "model", "counter", "synergy", "role"}
    shipped = load_stage_weights()
    for group, current in ((GROUP_OPEN, scoring.WEIGHTS_OPEN), (GROUP_LAST, scoring.WEIGHTS_LAST)):
        assert current == shipped.get(group, ZERO_STAGE)
        assert set(current) == set(scoring.BLEND_ORDER)


def test_shipped_stage_weights_file_is_valid():
    """If the fit has dropped its weights in, they must load (the loader raises otherwise)."""
    loaded = load_stage_weights(scoring.STAGE_WEIGHTS_PATH)
    for group in loaded.values():
        assert math.isclose(sum(group.values()), 1.0, abs_tol=1e-9)


def test_open_seats_weigh_the_enemy_reply_and_not_the_counter():
    """Shipped 2026-12-06: an open seat scores how the enemy can still answer each pick. The
    counter stays out of every blend (Result 5) and the last pick keeps DEFAULT_WEIGHTS."""
    assert scoring.WEIGHTS_OPEN["exposure"] > 0 and scoring.WEIGHTS_OPEN["response"] > 0
    assert scoring.WEIGHTS_OPEN["counter"] == 0.0
    assert scoring.WEIGHTS_LAST == ZERO_STAGE


def _write(tmp_path, obj):
    path = tmp_path / "stage_weights.json"
    path.write_text(obj if isinstance(obj, str) else json.dumps(obj))
    return path


def test_stage_weights_loader_accepts_valid_files(tmp_path):
    assert load_stage_weights(tmp_path / "absent.json") == {}
    fitted = {"map": 0.2, "model": 0.3, "counter": 0.2, "synergy": 0.05, "role": 0.1,
              "exposure": 0.1, "response": 0.05}
    got = load_stage_weights(_write(tmp_path, {
        "open": fitted, "last": {"map": 0.5, "model": 0.4, "role": 0.1},
        "_fit": {"sha": "abc", "C": 0.1}}))
    assert got["open"] == {k: fitted[k] for k in scoring.BLEND_ORDER}
    assert got["last"]["counter"] == 0.0 and got["last"]["exposure"] == 0.0   # missing = 0
    assert set(got) == {"open", "last"}


@pytest.mark.parametrize("bad", [
    {"open": {"map": 0.5, "model": 0.4, "role": 0.1, "world": 0.0}},     # unknown signal
    {"open": {"map": 0.6, "model": 0.5, "role": -0.1}},                   # negative
    {"open": {"map": 0.5, "model": 0.4, "role": 0.2}},                    # sums to 1.1
    {"open": {"map": 0.5, "model": 0.5, "role": float("nan")}},           # not finite
    {"open": {"map": 0.5, "model": 0.5, "role": True}},                   # bool is not a weight
    {"open": {"map": 0.5, "model": "0.5"}},                               # not a number
    {"open": {}},                                                         # empty group
    {"open": {"model": 0.5, "exposure": 0.5}},                            # nothing always-active
    {"last": {"map": 0.5, "model": 0.4, "exposure": 0.1}},                # never active in last
    {"opening": {"map": 1.0}},                                            # unknown group
    ["map", 1.0],                                                         # not an object
    "{not json",
])
def test_stage_weights_loader_rejects_invalid_files(tmp_path, bad):
    with pytest.raises(ValueError):
        load_stage_weights(_write(tmp_path, bad))


# --- blend parity and renormalization -------------------------------------------------------------

def _random_weights(rng: random.Random) -> dict:
    w = {k: (0.0 if rng.random() < 0.3 else rng.uniform(0.01, 0.6)) for k in scoring.BLEND_ORDER}
    w["map"] = rng.uniform(0.05, 0.5)     # keep an always-active signal weighted
    return w


def _boards(mp):
    """Snake turns of both seats plus default-group boards, with and without bans."""
    out = []
    for wpf, turns in OUR_TURNS.items():
        for (ours, theirs) in turns:
            out.append(_state(mp, ours, theirs, wpf=wpf, bans=6, offset=7 * len(out)))
    out += [_state(mp, 1, 0, wpf=True, bans=3), _state(mp, 2, 2, wpf=False),
            _state(mp, 0, 0, blind=True, bans=6), _state(mp, 3, 2, wpf=False),
            _state(mp, 2, 1, wpf=True, offset=40)]
    return out


def test_blend_equals_score_candidate_base(stats, model, board_map):
    """1e-12 on random weights (zeros included) over every board shape, with the stage signals
    live; and pick_scores rows equal score_candidate rows field for field."""
    rng = random.Random(5)
    checked = 0
    for state in _boards(board_map):
        cands = [c for c in IDS if c not in state.picked_or_banned()][:60]
        comps = compute_components(state, cands, stats, model)
        for _ in range(4):
            w = _random_weights(rng)
            base = blend(comps, w)
            rows = pick_scores(state, comps, w)
            for i, c in enumerate(cands):
                kw = {k: (None if np.isnan(getattr(comps, k)[i]) else float(getattr(comps, k)[i]))
                      for k in ("exposure", "response")}
                wp = None if np.isnan(comps.model[i]) else float(comps.model[i])
                ref = score_candidate(state, c, stats, model, w, win_prob=wp, **kw)
                assert abs(ref.base_score - base[i]) <= 1e-12
                assert dataclasses.asdict(ref) == dataclasses.asdict(rows[i])
                checked += 1
    assert checked > 1000


def test_zero_weight_signals_cannot_move_the_score(stats, model, board_map):
    state = _state(board_map, 0, 0)
    cands = IDS[:50]
    comps = compute_components(state, cands, stats, model)
    assert comps.active("exposure").all() and comps.active("response").all()
    five = blend(comps, DEFAULT_WEIGHTS)
    assert np.array_equal(five, blend(comps, ZERO_STAGE))
    # An inactive (NaN) signal at zero weight is equally inert.
    comps.response[:] = np.nan
    assert np.array_equal(five, blend(comps, ZERO_STAGE))


def test_renormalization_over_the_active_signals():
    nan = float("nan")
    comps = Components(
        group=GROUP_OPEN, position=0, enemy_picks_left=3, candidates=[1, 2, 3],
        map=np.array([0.60, 0.50, 0.40]), confidence=np.array([0.9, 0.9, 0.9]),
        role_fit=np.array([0.5, 0.5, 0.5]), role=np.array([0.50, 0.55, 0.45]),
        synergy=np.array([nan, 0.70, nan]), counter=np.array([0.52, nan, nan]),
        model=np.array([0.56, 0.48, nan]), exposure=np.array([0.55, nan, 0.45]),
        response=np.array([nan, nan, 0.52]))
    base = blend(comps, STAGE_W)
    for i in range(3):
        active = {k: getattr(comps, k)[i] for k in scoring.BLEND_ORDER
                  if not np.isnan(getattr(comps, k)[i])}
        share = {k: STAGE_W[k] / math.fsum(STAGE_W[k] for k in active) for k in active}
        assert math.isclose(math.fsum(share.values()), 1.0, abs_tol=1e-12)
        assert base[i] == pytest.approx(math.fsum(share[k] * v for k, v in active.items()), abs=1e-14)
    # A constant signal value is returned unchanged whichever subset is active.
    for k in scoring.BLEND_ORDER:
        col = getattr(comps, k)
        col[~np.isnan(col)] = 0.537
    assert np.allclose(blend(comps, STAGE_W), 0.537, rtol=0, atol=1e-15)


# --- the recommender is unchanged while the stage weights are zero --------------------------------

def _legacy_pick(state, candidate, stats, model, roster, personal) -> PickScore:
    """A transcription of score_candidate as it stood before the stage signals (DEFAULT_WEIGHTS,
    per-candidate model.prob) — kept independent of the refactored code on purpose."""
    weights = DEFAULT_WEIGHTS
    cls = _class_of(candidate)
    map_rate = stats.brawler_rate(candidate, state.map_id)
    synergy = (_mean_wr([stats.synergy(candidate, a).winrate for a in state.our_team])
               if state.our_team else None)
    counter = (_mean_wr([stats.counter(candidate, e).winrate for e in state.their_team])
               if state.their_team else None)
    rfit = role_fit(state, cls)
    role_eff = 0.5 + (1.0 - map_rate.confidence) * (rfit - 0.5)
    win_prob = model_marginal(state, candidate, model, stats)
    mastery_val, owned, gaps, fielded = None, True, [], None
    if roster is not None:
        m = roster.get(candidate)
        owned = m is not None
        if m is not None:
            mastery_val, gaps = m.score, m.gaps()
            fn = getattr(m, "fielded", None)
            fielded = fn() if callable(fn) else None
    personal_wr = personal_games = None
    personal_conf, pr = 0.0, None
    if personal is not None:
        pr = personal.brawler_rate(candidate, state.map_id)
        if pr.games > 0:
            personal_wr, personal_games, personal_conf = pr.winrate, pr.games, pr.confidence
    parts = {"map": (map_rate.winrate, weights["map"]), "role": (role_eff, weights["role"])}
    if synergy is not None:
        parts["synergy"] = (synergy, weights["synergy"])
    if counter is not None:
        parts["counter"] = (counter, weights["counter"])
    if win_prob is not None:
        parts["model"] = (win_prob, weights["model"])
    # A zero-weight signal (counter since 2026-12-06) is not part of the blend, so it is not in the
    # breakdown either; the value itself still rides on the PickScore (`counter=` below).
    parts = {k: vw for k, vw in parts.items() if vw[1] != 0.0}
    wsum = sum(w for _, w in parts.values())
    base = sum(v * w for v, w in parts.values()) / wsum
    deficit, reasons = readiness(fielded, personal_conf, buffies_available=R.has_buffies(candidate))
    edge = item_edge()
    item_adj = 0.0 if edge is None else max(-ITEM_EDGE_CAP, min(ITEM_EDGE_CAP, edge))
    history_adj = 0.0
    if personal is not None and pr is not None and pr.games > 0:
        own = pr.winrate - personal.baseline_rate(candidate, state.map_id)
        history_adj = max(-HISTORY_CAP, min(HISTORY_CAP, own))
    return PickScore(
        brawler_id=candidate, name=_name_map().get(candidate, str(candidate)), cls=cls,
        score=clamp_score(base - deficit + item_adj + history_adj), map_winrate=map_rate.winrate,
        synergy=synergy, counter=counter, role_fit=rfit, win_prob=win_prob,
        confidence=map_rate.confidence, base_score=base, readiness=deficit,
        readiness_reasons=reasons, item_edge=item_adj, history_edge=history_adj,
        mastery=mastery_val, personal_winrate=personal_wr, personal_games=personal_games,
        owned=owned, gaps=gaps, breakdown={k: round(v, 3) for k, (v, _) in parts.items()})


def _legacy_recommend(engine, state, top, roster=None, personal=None):
    stats = engine._stats_for(state)
    cands = engine._data_backed(engine.candidates(state, roster))
    scored = [_legacy_pick(state, c, stats, engine.model, roster, personal) for c in cands]
    scored.sort(key=lambda s: s.score, reverse=True)
    return scored[:top]


@pytest.mark.parametrize("wpf", [True, False])
def test_recommend_picks_unchanged_while_stage_weights_are_zero(zero_stage, stats, model,
                                                                 board_map, wpf):
    bracket = _thick_stats(seed=9, cnt_games=80.0, n=9_000, maps=(board_map.id,),
                           bracket="Legendary", fallback=stats)
    eng = DraftEngine(stats=stats, model=model, bracket_stats={"Legendary": bracket})
    roster = {b: _Mastery(b) for b in IDS[10:70]}
    personal = _Personal()
    n = 0
    for ours in range(4):
        for theirs in range(4):
            for extra in ({}, {"bans": 6, "bracket": "Legendary"}, {"blind": True}):
                state = _state(board_map, ours, theirs, wpf=wpf, offset=3 * (ours + theirs), **extra)
                for r, p in ((None, None), (roster, personal)):
                    got = [dataclasses.asdict(x) for x in eng.recommend_picks(state, top=200, roster=r, personal=p)]
                    want = [dataclasses.asdict(x) for x in _legacy_recommend(eng, state, 200, r, p)]
                    assert got == want, (ours, theirs, extra, r is not None)
                    assert all(x["exposure"] is None and x["response"] is None for x in got)
                    n += len(got)
    assert n > 5_000


# --- exposure / response: formulas ---------------------------------------------------------------

def _logit(p):
    return math.log(p) - math.log1p(-p)


def _ref_pi(state, pool, stats, model):
    return B.softmax(B.draftability(state, pool, stats, model), B.DRAFT_TEMP_SD)


def _ref_exposure(state, cands, pool, stats, model):
    """The v2 formula, scalar, straight off the stats accessors."""
    pi = dict(zip(pool, _ref_pi(state, pool, stats, model)))
    b = lambda x: stats.brawler_rate(x, None).winrate   # noqa: E731
    out = []
    for c in cands:
        es = [e for e in pool if e != c]
        lift = [stats.counter(e, c).confidence
                * (_logit(stats.counter(e, c).winrate) - (_logit(b(e)) - _logit(b(c)))) for e in es]
        tau = B.temperature(lift, B.TEAM_TEMP_SD)
        top = max(lift)
        w = [pi[e] * math.exp((v - top) / tau) for e, v in zip(es, lift)]
        threat = math.fsum(wi * v for wi, v in zip(w, lift)) / math.fsum(w)
        out.append(1.0 / (1.0 + math.exp(threat)))
    return np.array(out)


def _ref_response(state, cands, pool, stats, model, r):
    pi = dict(zip(pool, _ref_pi(state, pool, stats, model)))
    out = []
    for c in cands:
        es = [e for e in pool if e != c]
        p = model.prob_batch([state.our_team + [c]] * len(es), [state.their_team + [e] for e in es],
                             state.map_id, state.mode)
        tau = B.temperature(p, B.TEAM_TEMP_SD)
        low = min(p)
        w = [pi[e] * math.exp(-min(r, 2) * (v - low) / tau) for e, v in zip(es, p)]
        after = math.fsum(wi * v for wi, v in zip(w, p)) / math.fsum(w)
        out.append(0.5 + (after - model.prob(state.our_team + [c], state.their_team,
                                             state.map_id, state.mode)))
    return np.array(out)


@pytest.mark.parametrize("ours,theirs,wpf", [(0, 0, True), (1, 1, False), (2, 2, True)])
def test_stage_signals_match_the_v2_formulas(stats, model, board_map, ours, theirs, wpf):
    state = _state(board_map, ours, theirs, wpf=wpf, bans=6, offset=11)
    pool = scoring.enemy_pool_for(state, stats)
    cands = pool[:25]
    comps = compute_components(state, cands, stats, model)
    assert comps.group == GROUP_OPEN and comps.enemy_pool == pool
    r = comps.enemy_picks_left
    assert r == enemy_picks_after(draft_position(state), wpf)
    assert np.allclose(comps.exposure, _ref_exposure(state, cands, pool, stats, model), rtol=0, atol=1e-8)
    # prob_cross (float64) vs the per-pair float32 prob_batch: within the 1e-6 contract.
    assert np.allclose(comps.response, _ref_response(state, cands, pool, stats, model, r), rtol=0, atol=1e-6)


def test_dense_lift_matches_the_stats_accessors_on_a_bracket_table(stats, board_map):
    """The dense table smooths a bracket cell toward its global fallback exactly as
    stats.counter / stats.brawler_rate do."""
    bracket = _thick_stats(seed=4, cnt_games=30.0, n=3_000, maps=(board_map.id,),
                           bracket="Mythic", fallback=stats)
    table = scoring._lift_table(bracket, IDS[:12])
    for e in IDS[:12]:
        for c in IDS[:12]:
            cell = bracket.counter(e, c)
            want = cell.confidence * (_logit(cell.winrate) - (_logit(bracket.brawler_rate(e, None).winrate)
                                                              - _logit(bracket.brawler_rate(c, None).winrate)))
            assert table.lift[table.index[e], table.index[c]] == pytest.approx(want, abs=1e-12)
    assert table.median_games < scoring.EXPOSURE_MIN_MEDIAN_GAMES


# --- exposure / response: when they are None ------------------------------------------------------

def _stage(engine, state, **kw):
    picks = engine.recommend_picks(state, top=200, weights=STAGE_W, **kw)
    return picks, [p.exposure for p in picks], [p.response for p in picks]


def test_open_board_sets_both(engine, board_map):
    for state in (_state(board_map, 0, 0, wpf=True), _state(board_map, 1, 1, wpf=False, bans=6),
                  _state(board_map, 2, 2, wpf=True)):
        picks, ex, rs = _stage(engine, state)
        assert picks and all(v is not None and 0.0 < v < 1.0 for v in ex + rs)
        assert all({"exposure", "response"} <= set(p.breakdown) for p in picks)


@pytest.mark.parametrize("ours,theirs,kw", [
    (1, 0, {"wpf": True}),                 # enemy turn
    (0, 0, {"wpf": False}),                # enemy turn: they open
    (2, 2, {"wpf": False}),                # (2,2) on the second seat is the enemy's
    (0, 0, {"wpf": True, "blind": True}),  # blind pick
    (3, 1, {"wpf": True}),                 # our side full
    (2, 0, {"wpf": True}),                 # off-snake manual entry
    (2, 3, {"wpf": False}),                # last pick: no enemy pick left to answer it
])
def test_no_stage_signals_off_the_open_group(engine, board_map, ours, theirs, kw):
    picks, ex, rs = _stage(engine, _state(board_map, ours, theirs, **kw))
    assert picks and all(v is None for v in ex + rs)
    assert not any({"exposure", "response"} & set(p.breakdown) for p in picks)


def test_stage_signals_are_centred_without_changing_the_ranking(engine, board_map):
    """Re-centring is one shift per board: the median candidate reads 0.5 on SAFE and ANS, and
    the order is exactly the order the raw (un-centred) signals give."""
    state = _state(board_map, 0, 0)
    picks = engine.recommend_picks(state, top=1000, weights=STAGE_W)
    assert np.median([p.exposure for p in picks]) == pytest.approx(0.5, abs=1e-12)
    assert np.median([p.response for p in picks]) == pytest.approx(0.5, abs=1e-12)
    pool = scoring.enemy_pool_for(state, engine.stats)
    raw = compute_components(state, pool, engine.stats, engine.model, enemy_pool=pool)
    raw_base = blend(raw, STAGE_W)
    raw_order = [pool[i] for i in sorted(range(len(pool)), key=lambda i: raw_base[i], reverse=True)]
    assert [p.brawler_id for p in picks] == raw_order


def test_zero_stage_weight_skips_the_computation(engine, board_map, monkeypatch):
    calls = []
    real = scoring._pick_likelihood
    monkeypatch.setattr(scoring, "_pick_likelihood", lambda *a: calls.append(1) or real(*a))
    picks = engine.recommend_picks(_state(board_map, 0, 0), top=5, weights=ZERO_STAGE)
    assert not calls and all(p.exposure is None and p.response is None for p in picks)
    only_exposure = {**ZERO_STAGE, "exposure": 0.1}
    picks = engine.recommend_picks(_state(board_map, 0, 0), top=5, weights=only_exposure)
    assert calls and all(p.exposure is not None and p.response is None for p in picks)


def test_roster_never_filters_the_enemy_pool(engine, board_map, monkeypatch):
    pools = []
    real = engine_mod.compute_components

    def spy(*a, **kw):
        pools.append(kw.get("enemy_pool"))
        return real(*a, **kw)

    monkeypatch.setattr(engine_mod, "compute_components", spy)
    state = _state(board_map, 1, 1, wpf=False, bans=6)
    everyone, _, _ = _stage(engine, state)
    roster = {b: _Mastery(b) for b in IDS[20:45]}
    owned, _, _ = _stage(engine, state, roster=roster)
    assert pools[0] == pools[1] == scoring.enemy_pool_for(state, engine.stats)
    assert len(owned) < len(everyone)
    by_id = {p.brawler_id: p for p in everyone}
    for p in owned:
        assert p.exposure == by_id[p.brawler_id].exposure
        assert p.response == pytest.approx(by_id[p.brawler_id].response, abs=1e-12)
        assert p.base_score == pytest.approx(by_id[p.brawler_id].base_score, abs=1e-12)


def test_no_model_leaves_exposure_and_drops_response(stats, board_map, tmp_path):
    state = _state(board_map, 0, 0)
    for model in (None, WinProbModel(tmp_path / "missing.npz")):
        picks, ex, rs = _stage(DraftEngine(stats=stats, model=model), state)
        assert all(v is not None for v in ex) and all(v is None for v in rs)
        assert all(p.win_prob is None for p in picks)


def test_legacy_model_drops_response(stats, board_map):
    class _Legacy:
        available, supports_partial = True, False

        def prob(self, a, b, map_id, mode):
            return 0.5

    comps = compute_components(_state(board_map, 0, 0), IDS[:10], stats, _Legacy())
    assert comps.active("exposure").all() and not comps.active("response").any()


def test_thin_counter_table_drops_exposure(model, board_map):
    thin = _thick_stats(seed=2, cnt_games=50.0, maps=(board_map.id,))
    picks, ex, rs = _stage(DraftEngine(stats=thin, model=model), _state(board_map, 0, 0))
    assert all(v is None for v in ex) and all(v is not None for v in rs)


def test_empty_pool_drops_both(stats, model, board_map):
    state = _state(board_map, 0, 0)
    comps = compute_components(state, IDS[:5], stats, model, enemy_pool=[])
    assert not comps.active("exposure").any() and not comps.active("response").any()
    # A pool of only the candidate itself leaves nothing to answer it with (e == c is masked).
    solo = compute_components(state, [IDS[0]], stats, model, enemy_pool=[IDS[0]])
    assert not solo.active("exposure").any() and not solo.active("response").any()
    # Picked and banned brawlers never stay in a pool a caller passes in.
    state = _state(board_map, 0, 1, wpf=False, bans=2)
    comps = compute_components(state, IDS[5:9], stats, model, enemy_pool=IDS[:12] + IDS[:3])
    assert comps.enemy_pool == IDS[3:12]


def test_response_masks_the_candidate_itself(stats, board_map):
    """A reply can't be the brawler we just took. The stub makes that cell catastrophic; if it
    leaked into the soft minimum, the response would fall below 0.5."""
    class _Model:
        available, supports_partial = True, True

        def prob_marginals(self, a, b, map_id, mode):
            return [0.5] * len(a)

        def prob_batch(self, a, b, map_id, mode):
            return [0.5] * len(a)

        def prob_cross(self, a, b, map_id, mode):
            out = np.full((len(a), len(b)), 0.5)
            for i, ta in enumerate(a):
                for j, tb in enumerate(b):
                    if ta[-1] == tb[-1]:
                        out[i, j] = 0.0
            return out

    cands = IDS[:8]
    comps = compute_components(_state(board_map, 0, 0), cands, stats, _Model(), enemy_pool=IDS[:20])
    assert np.array_equal(comps.response, np.full(len(cands), 0.5))


def test_exposure_rises_when_a_hard_counter_is_banned(model, board_map):
    stats = _thick_stats(seed=6, maps=(board_map.id,))
    victim, hunter = IDS[0], IDS[1]
    g = stats.cnt_games[(hunter, victim)]
    stats.cnt_wins[(hunter, victim)], stats.cnt_wins[(victim, hunter)] = 0.9 * g, 0.1 * g
    open_board = DraftState(map_id=board_map.id, mode=board_map.mode)
    banned = DraftState(map_id=board_map.id, mode=board_map.mode, bans=[hunter])
    with_hunter = compute_components(open_board, [victim], stats, model)
    without = compute_components(banned, [victim], stats, model)
    assert hunter in with_hunter.enemy_pool and hunter not in without.enemy_pool
    assert without.exposure[0] > with_hunter.exposure[0]


def test_draftability_cache_is_bounded_under_arbitrary_map_ids(model, board_map, monkeypatch):
    """map_id and mode come from the client: junk keys must not grow the cache without limit."""
    stats = _thick_stats(seed=9, maps=(board_map.id,))
    monkeypatch.setattr(scoring, "DRAFTABILITY_CACHE_MAX", 4)
    for m in range(10):
        state = DraftState(map_id=90_000_000 + m, mode=board_map.mode)
        scoring._pool_draftability(state, IDS[:5], stats, model)
    held = scoring._signal_cache(stats)["draftability"][1]
    assert len(held) == 4
    assert (90_000_009, board_map.mode) in held and (90_000_000, board_map.mode) not in held


def test_draftability_cache_survives_concurrent_requests(model, board_map, monkeypatch):
    """/api/recommend runs in a threadpool: racing evictions must never fail a request."""
    import threading
    stats = _thick_stats(seed=10, maps=(board_map.id,))
    monkeypatch.setattr(scoring, "DRAFTABILITY_CACHE_MAX", 2)
    errors = []

    def hammer(offset):
        try:
            for m in range(12):
                state = DraftState(map_id=91_000_000 + offset * 100 + m, mode=board_map.mode)
                scoring._pool_draftability(state, IDS[:3], stats, model)
        except Exception as e:   # noqa: BLE001 — the assertion below reports it
            errors.append(e)

    threads = [threading.Thread(target=hammer, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(scoring._signal_cache(stats)["draftability"][1]) <= 2 + len(threads)


def test_stage_caches_follow_the_table(model, board_map):
    """The dense lift is built once per table and rebuilt when an in-place merge moves `n`."""
    stats = _thick_stats(seed=8, maps=(board_map.id,))
    first = scoring._lift_table(stats, IDS[:3])
    assert scoring._lift_table(stats, IDS[:5]) is first
    stats.n += 1
    assert scoring._lift_table(stats, IDS[:5]) is not first


# --- API wiring -----------------------------------------------------------------------------------

def test_blind_pick_brackets():
    from bsdraft.engine.tiers import BLIND_PICK_BRACKETS, NO_BAN_BRACKETS
    assert BLIND_PICK_BRACKETS == NO_BAN_BRACKETS | {"Diamond"}
    assert BLIND_PICK_BRACKETS == {"Bronze", "Silver", "Gold", "Diamond"}


def _recording_client(monkeypatch):
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from bsdraft.api import main as M

    states = []

    def record(state, **kwargs):
        states.append(state)
        return []

    monkeypatch.setattr(M, "_engine", SimpleNamespace(
        composition=lambda state: {}, composition_report=lambda state: {"warnings": []},
        game_plan=lambda state: {}, recommend_bans=record, recommend_picks=record))
    return TestClient(M.app), states


@pytest.mark.parametrize("path", ["/api/recommend", "/api/top_picks"])
def test_blind_is_the_flag_else_inferred_from_the_bracket(monkeypatch, path):
    from bsdraft.engine.tiers import BLIND_PICK_BRACKETS
    client, states = _recording_client(monkeypatch)
    for bracket in ("Bronze", "Gold", "Diamond", "Mythic", "Masters", None):
        for flag in (None, True, False):
            body = {"map_id": 1, "mode": "Brawl Ball", "rank_bracket": bracket}
            if flag is not None:
                body["blind"] = flag
            assert client.post(path, json=body).status_code == 200
            want = flag if flag is not None else bracket in BLIND_PICK_BRACKETS
            assert states[-1].blind is want, (path, bracket, flag)


def test_top_picks_takes_the_pick_order_flag(monkeypatch):
    client, states = _recording_client(monkeypatch)
    for body, want in (({}, True), ({"we_pick_first": False}, False), ({"we_pick_first": True}, True)):
        client.post("/api/top_picks", json={"map_id": 1, "mode": "Brawl Ball", **body})
        assert states[-1].we_pick_first is want


def _post_pair(client, body):
    rec = client.post("/api/recommend", json={**body, "top": 200})
    rail = client.post("/api/top_picks", json={**body, "top": 200})
    assert rec.status_code == 200 and rail.status_code == 200
    return rec.json()["picks"], rail.json()["picks"]


def test_recommend_and_top_picks_print_the_same_base_score(monkeypatch, engine, board_map):
    """The rail and the list score the same seat: same group, same weights, same base."""
    from fastapi.testclient import TestClient

    from bsdraft.api import main as M

    monkeypatch.setattr(M, "_engine", engine)
    monkeypatch.setattr(scoring, "WEIGHTS_OPEN", dict(STAGE_W))
    client = TestClient(M.app)
    board = {"map_id": board_map.id, "mode": board_map.mode}
    cases = [  # (body, group the board must land in)
        ({"our_team": [], "their_team": IDS[:1], "we_pick_first": False, "rank_bracket": "Mythic",
          "bans": IDS[10:16]}, GROUP_OPEN),
        ({"our_team": IDS[:1], "their_team": IDS[1:3], "we_pick_first": True,
          "rank_bracket": "Legendary"}, GROUP_OPEN),
        ({"our_team": IDS[:2], "their_team": [], "rank_bracket": "Diamond"}, GROUP_DEFAULT),
        ({"our_team": IDS[:2], "their_team": IDS[2:5], "we_pick_first": False,
          "rank_bracket": "Masters"}, GROUP_LAST),
    ]
    for body, group in cases:
        rec, rail = _post_pair(client, {**board, **body})
        assert rec and len(rec) == len(rail)
        rail_score = {p["brawler_id"]: p["score"] for p in rail}
        for p in rec:
            assert rail_score[p["brawler_id"]] == round(p["base_score"], 4)
            stage_on = group == GROUP_OPEN
            assert (p["exposure"] is not None) is stage_on and (p["response"] is not None) is stage_on
    # Control: without the pick-order flag the rail would score the first board as the enemy's
    # turn (default weights) and print a different number than the list.
    body = {**board, **cases[0][0]}
    rec, _ = _post_pair(client, body)
    stale = client.post("/api/top_picks", json={**{k: v for k, v in body.items()
                                                    if k != "we_pick_first"}, "top": 200}).json()["picks"]
    stale_score = {p["brawler_id"]: p["score"] for p in stale}
    assert any(stale_score[p["brawler_id"]] != round(p["base_score"], 4) for p in rec)


def test_pick_likelihood_is_the_ban_engines_draftability(stats, model, board_map):
    """π reuses bans.py's draftability and pick-slot temperature; the ban path is unchanged."""
    state = _state(board_map, 0, 0, bans=6)
    pool = scoring.enemy_pool_for(state, stats)[:30]
    rows = []
    for b in pool:
        rate = stats.brawler_rate(b, state.map_id)
        use = stats.use_rate(b, state.map_id)
        rows.append(B.BanScore(b, str(b), _class_of(b), B._threat(rate.winrate, use),
                               rate.winrate, use, rate.confidence))
    assert B.draftability(state, pool, stats, model) == list(B._draftability(state, rows, model).values())
    pi = scoring._pick_likelihood(state, pool, stats, model)
    assert pi.sum() == pytest.approx(1.0, abs=1e-12)
    # π reads the draftability cached for the whole catalog (one fixed batch); the reference
    # scores only this pool. BLAS may round a different batch size differently in the last bits
    # (~1e-11 on CI's OpenBLAS), and the softmax's small temperature amplifies that to ~1e-9, so
    # compare relatively. A real formula change moves π by far more than 1e-6.
    assert np.allclose(pi, B.softmax(B.draftability(state, pool, stats, model), B.DRAFT_TEMP_SD),
                       rtol=1e-6, atol=1e-12)
    # Without a usable model the solo read is a constant, so π is the softmax of threat alone.
    threat = [r.threat for r in rows]
    assert np.allclose(B.pick_likelihood(state, pool, stats, None),
                       B.softmax(threat, B.DRAFT_TEMP_SD), rtol=0, atol=1e-12)


def test_top_k_cut_matches_sorting_every_row(zero_stage, engine, board_map):
    """recommend_picks only assembles the rows it returns; the cut must equal sorting all of
    them (stable, so exact ties keep candidate order) and slicing — negative `top` included."""
    for state in (_state(board_map, 0, 0), _state(board_map, 1, 1, wpf=False, bans=6)):
        for top in (1, 8, 0, -3):
            got = [dataclasses.asdict(p) for p in engine.recommend_picks(state, top=top)]
            want = [dataclasses.asdict(p) for p in _legacy_recommend(engine, state, top)]
            assert got == want, top
    # Every candidate tied: the order must be candidate order, as a stable sort leaves it.
    flat = DraftStats(matches=[])
    tied = DraftEngine(stats=flat, model=None)
    state = DraftState(map_id=board_map.id, mode="Unranked Mode")
    got = [p.brawler_id for p in tied.recommend_picks(state, top=10)]
    assert got == [p.brawler_id for p in _legacy_recommend(tied, state, 10)] == IDS[:10]


def test_without_a_model_the_blend_renormalizes_over_what_is_left(stats, board_map):
    """Model unavailable: `model` and `response` drop out, and the remaining weights still
    renormalize to exactly 1 — the base is the weighted mean of map, role, counter, synergy and
    exposure alone."""
    state = _state(board_map, 1, 1, wpf=False, bans=6)
    cands = scoring.enemy_pool_for(state, stats)[:40]
    comps = compute_components(state, cands, stats, None)
    assert not comps.active("model").any() and not comps.active("response").any()
    assert comps.active("exposure").all()
    base = blend(comps, STAGE_W)
    live = ("map", "role", "synergy", "counter", "exposure")
    share = {k: STAGE_W[k] / math.fsum(STAGE_W[j] for j in live) for k in live}
    assert math.isclose(math.fsum(share.values()), 1.0, abs_tol=1e-12)
    for i in range(len(cands)):
        want = math.fsum(share[k] * float(getattr(comps, k)[i]) for k in live)
        assert base[i] == pytest.approx(want, abs=1e-14)


def test_stage_signals_cost_stays_near_the_default_path(engine, board_map):
    """Latency guard, relative so it holds on any machine: computing exposure + response must
    stay within a small multiple of the default recommend on the same board (measured ~1.5x).
    A regression to per-pair prob_batch or per-cell stats lookups costs 10x or more."""
    import time

    state = _state(board_map, 0, 0)
    default = lambda: engine.recommend_picks(state, top=8, weights=ZERO_STAGE)   # noqa: E731
    stage = lambda: engine.recommend_picks(state, top=8, weights=STAGE_W)        # noqa: E731
    for fn in (default, stage, default, stage):     # warm the per-table caches
        fn()
    times = {default: [], stage: []}
    for _ in range(15):
        for fn in (default, stage):
            t0 = time.perf_counter()
            fn()
            times[fn].append(time.perf_counter() - t0)
    median = lambda xs: sorted(xs)[len(xs) // 2]   # noqa: E731
    assert median(times[stage]) < 4.0 * median(times[default])
