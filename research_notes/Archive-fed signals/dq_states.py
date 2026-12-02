"""Per-board evaluation: exact 72-order marginalization, serving-API components, arm percentiles.

Orders. A snake board is drafted in one of 72 orders: which team picks first (2) times both
within-team pick orders (6 x 6). Each order visits six pick states (the picking side, what it
already holds, what the enemy has revealed) in the 1-2-2-1 snake. ``D = E_orders[sum_A pct -
sum_B pct]`` is a fixed linear combination of per-(state, pick) percentiles, so every distinct
state is scored once and weighted by how many of the 72 orders reach it. A blind board (bracket
in ``BLIND_PICK_BRACKETS``) has no snake: each side sees only its own earlier picks (a
within-team prefix), never the enemy's, and is scored in the default weight group.

States are cached by their DraftState content (ours, theirs, seat), so the two first-pick
states of the empty board collapse into one.

Components come only from the serving code: ``scoring.data_backed`` picks the production
candidates (gated on the arm's GLOBAL table), the actual pick is appended when the gate dropped
it, and ``scoring.compute_components`` / ``scoring.blend`` score them on the table production
would read (the board's bracket table when it exists). The enemy pool is the production
candidate list, exactly what ``DraftEngine.recommend_picks`` passes without a roster.

Arms (DESIGN.md v2): a live (DEFAULT_WEIGHTS, crawler-only stats), b DEFAULT_WEIGHTS on merged
stats, c fitted stage weights + exposure/response on merged stats, d model marginal only,
e map use-rate (popularity control, merged stats), f fitted weights without exposure/response.
"""
from __future__ import annotations

import itertools
import time
from collections import Counter, defaultdict
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from bsdraft.constants import MODE_CAMEL_TO_DISPLAY, PICK_ORDER
from bsdraft.data import reference as R
from bsdraft.engine import scoring as S
from bsdraft.engine.state import DraftState

ARMS = ("a", "b", "c", "d", "e", "f")
GROUPS = (S.GROUP_OPEN, S.GROUP_LAST)
FIT_COMPONENTS = {
    S.GROUP_OPEN: ("map", "model", "counter", "synergy", "exposure", "response"),
    S.GROUP_LAST: ("map", "model", "counter", "synergy"),
}
NO_STAGE_COMPONENTS = {g: tuple(k for k in ks if k not in S.STAGE_SIGNALS)
                       for g, ks in FIT_COMPONENTS.items()}
STORE_FIELDS = S.BLEND_ORDER          # what `blend` reads, in its summation order
GROUP_CODE = {S.GROUP_OPEN: 0, S.GROUP_LAST: 1, S.GROUP_DEFAULT: 2}
CODE_GROUP = {v: k for k, v in GROUP_CODE.items()}
# Seat (0 = first picker) at each snake state, keyed by (len ours, len theirs).
SEAT_BY_COUNTS = {(0, 0): 0, (0, 1): 1, (1, 1): 1, (1, 2): 0, (2, 2): 0, (2, 3): 1}


def _orders() -> Tuple[List[tuple], List[tuple]]:
    """``(snake, blind)`` record lists ``(side, ours_slots, theirs_slots, pick_slot, count)`` over
    the 72 orders; slots 0-2 are team A, 3-5 team B; side 0 = A. Counts sum to 72 * 6."""
    snake, blind = Counter(), Counter()
    for first in (0, 1):
        for pa in itertools.permutations((0, 1, 2)):
            for pb in itertools.permutations((3, 4, 5)):
                seq = {0: pa, 1: pb}
                side_of_seat = {0: first, 1: 1 - first}
                taken = {0: [], 1: []}
                for seat in PICK_ORDER:
                    side = side_of_seat[seat]
                    pick = seq[side][len(taken[side])]
                    ours, theirs = tuple(sorted(taken[side])), tuple(sorted(taken[1 - side]))
                    assert SEAT_BY_COUNTS[(len(ours), len(theirs))] == seat
                    snake[(side, ours, theirs, pick)] += 1
                    taken[side].append(pick)
                for side in (0, 1):
                    for i in range(3):
                        blind[(side, tuple(sorted(seq[side][:i])), (), seq[side][i])] += 1
    out = []
    for rec in (snake, blind):
        rows = sorted((k + (v,)) for k, v in rec.items())
        assert sum(r[-1] for r in rows) == 72 * 6
        out.append(rows)
    return out[0], out[1]


SNAKE_RECORDS, BLIND_RECORDS = _orders()


def percentile_rank(scores: np.ndarray, pick_i: int, valid: np.ndarray) -> Tuple[float, float]:
    """``(pct, rank)`` of the pick among the valid candidates. ``pct`` is the share of the other
    valid candidates it out-scores, ties counting half; ``rank`` is its expected rank, 1 = best,
    with ties broken at random (1 + strictly better + half the ties)."""
    s = scores[pick_i]
    m = valid.copy()
    m[pick_i] = False
    v = scores[m]
    if not v.size:
        return 0.5, 1.0
    less, tied = np.count_nonzero(v < s), np.count_nonzero(v == s)
    return (less + 0.5 * tied) / v.size, 1.0 + (v.size - less - tied) + 0.5 * tied


def percentile(scores: np.ndarray, pick_i: int, valid: np.ndarray) -> float:
    """Share of the other valid candidates the pick out-scores; ties count half."""
    return percentile_rank(scores, pick_i, valid)[0]


def weights_for_group(groups: Optional[Mapping[str, Mapping[str, float]]], group: str):
    """Production's ``weights_for``: a fitted group's weights, else DEFAULT_WEIGHTS (an absent
    group in stage_weights.json leaves WEIGHTS_OPEN/LAST at DEFAULT + zero stage weights, which
    blend identically)."""
    if groups and group in groups:
        return groups[group]
    return S.DEFAULT_WEIGHTS


class Context:
    """What a worker holds: the model and the two stats arms of one window."""

    def __init__(self, model, arms):
        self.model = model
        self.live = arms.live
        self.merged = arms.merged
        self.pickable = [b.id for b in R.pickable_brawlers()]


def _candidates(ctx: Context, st: DraftState, pair, picks: Sequence[int]):
    g, br = pair
    used = st.picked_or_banned()
    prod = S.data_backed([b for b in ctx.pickable if b not in used], g)
    pset = set(prod)
    extra = [p for p in picks if p not in pset]
    return prod, extra, br.get(st.rank_bracket, g)


def _devs(values: np.ndarray, n_prod: int, pick_pos: Dict[int, int]):
    """Within-state deviation of each pick from the mean over production candidates + that pick
    (active entries only; 0 when inactive), and the state's SS / df over production candidates."""
    act = ~np.isnan(values)
    vp = values[:n_prod][act[:n_prod]]
    if vp.size < 2:
        return {p: 0.0 for p in pick_pos}, 0.0, 0
    mean_p, sum_p, n_p = vp.mean(), vp.sum(), vp.size
    ss = float(((vp - mean_p) ** 2).sum())
    out = {}
    for p, i in pick_pos.items():
        if not act[i]:
            out[p] = 0.0
        elif i < n_prod:
            out[p] = float(values[i] - mean_p)
        else:   # a forced-in pick: the mean over production candidates plus it
            out[p] = float(values[i] - (sum_p + values[i]) / (n_p + 1))
    return out, ss, int(n_p - 1)


def evaluate_board(board, ctx: Context, weights_c=None, weights_f=None, store: bool = False,
                   want_records: bool = True) -> dict:
    """Score one board for every arm. ``weights_c`` / ``weights_f`` are ``{"open": {...},
    "last": {...}}`` groups (None in the fit pass, where arm c/f percentiles come from replay of
    the stored merged components). Returns D per arm, the raw fit features, pooled-sd sufficient
    statistics, per-record rows and (``store``) the replay arrays."""
    t0 = time.perf_counter()
    ids = tuple(board.team_a) + tuple(board.team_b)
    mode = MODE_CAMEL_TO_DISPLAY[board.mode]
    recs = BLIND_RECORDS if board.blind else SNAKE_RECORDS
    bans = list(board.bans)

    # unique DraftStates and the picks each must score
    state_of: Dict[tuple, int] = {}
    states: List[dict] = []
    rec_state: List[int] = []
    for side, ours, theirs, pick, count in recs:
        our_ids = tuple(sorted(ids[i] for i in ours))
        their_ids = tuple(sorted(ids[i] for i in theirs))
        wpf = True if board.blind else SEAT_BY_COUNTS[(len(ours), len(theirs))] == 0
        key = (our_ids, their_ids, wpf)
        k = state_of.get(key)
        if k is None:
            k = state_of[key] = len(states)
            states.append({"key": key, "picks": []})
        if ids[pick] not in states[k]["picks"]:
            states[k]["picks"].append(ids[pick])
        rec_state.append(k)

    pct = {arm: {} for arm in ARMS}                     # (state, pick) -> percentile
    rank = {arm: {} for arm in ARMS}                    # (state, pick) -> expected rank
    nval: Dict[str, Dict[tuple, int]] = {"live": {}, "merged": {}}
    dev: Dict[str, Dict[str, Dict[tuple, float]]] = {g: {k: {} for k in FIT_COMPONENTS[g]}
                                                     for g in GROUPS}
    ss = {g: {k: 0.0 for k in FIT_COMPONENTS[g]} for g in GROUPS}
    df = {g: {k: 0 for k in FIT_COMPONENTS[g]} for g in GROUPS}
    replay_vals, replay_meta, replay_cands = [], [], []
    st_group: List[str] = []
    forced = Counter()
    active = Counter()
    for k, s in enumerate(states):
        our_ids, their_ids, wpf = s["key"]
        st = DraftState(map_id=board.map_id, mode=mode, our_team=list(our_ids),
                        their_team=list(their_ids), bans=list(bans), we_pick_first=wpf,
                        rank_bracket=board.bracket, blind=board.blind)
        picks = s["picks"]
        group = S.weight_group(st)
        st_group.append(group)

        # live arm: DEFAULT_WEIGHTS only, so no stage signals
        prod_l, extra_l, table_l = _candidates(ctx, st, ctx.live, picks)
        comps_l = S.compute_components(st, prod_l + extra_l, table_l, ctx.model, signals=())
        score_a = S.blend(comps_l, S.DEFAULT_WEIGHTS)
        # merged arms: stage signals on open boards (arm c), else none
        prod_m, extra_m, table_m = _candidates(ctx, st, ctx.merged, picks)
        stage = S.STAGE_SIGNALS if group == S.GROUP_OPEN else ()
        cands_m = prod_m + extra_m
        comps_m = S.compute_components(st, cands_m, table_m, ctx.model,
                                       enemy_pool=prod_m if stage else None, signals=stage)
        scores = {
            "b": S.blend(comps_m, S.DEFAULT_WEIGHTS),
            "d": comps_m.model,
            "e": np.array([table_m.use_rate(c, st.map_id) for c in cands_m], dtype=float),
        }
        if weights_c is not None:
            scores["c"] = S.blend(comps_m, weights_for_group(weights_c, group))
        if weights_f is not None:
            scores["f"] = S.blend(comps_m, weights_for_group(weights_f, group))
        forced["live"] += len(extra_l)
        forced["merged"] += len(extra_m)

        pos_l = {c: i for i, c in enumerate(prod_l + extra_l)}
        pos_m = {c: i for i, c in enumerate(cands_m)}
        for p in picks:
            valid_l = np.ones(len(pos_l), dtype=bool)
            valid_l[len(prod_l):] = [c == p for c in extra_l]
            valid_m = np.ones(len(cands_m), dtype=bool)
            valid_m[len(prod_m):] = [c == p for c in extra_m]
            pct["a"][(k, p)], rank["a"][(k, p)] = percentile_rank(score_a, pos_l[p], valid_l)
            for arm, sc in scores.items():
                pct[arm][(k, p)], rank[arm][(k, p)] = percentile_rank(sc, pos_m[p], valid_m)
            nval["live"][(k, p)] = int(valid_l.sum())
            nval["merged"][(k, p)] = int(valid_m.sum())

        if group == S.GROUP_OPEN:
            active["open_states"] += 1
            for sig in S.STAGE_SIGNALS:
                active[sig] += int((~np.isnan(getattr(comps_m, sig))).any())
        if group in GROUPS:
            pick_pos = {p: pos_m[p] for p in picks}
            for comp in FIT_COMPONENTS[group]:
                d, s_ss, s_df = _devs(getattr(comps_m, comp), len(prod_m), pick_pos)
                for p, v in d.items():
                    dev[group][comp][(k, p)] = v
                ss[group][comp] += s_ss
                df[group][comp] += s_df
            if store:
                replay_vals.append(np.stack([getattr(comps_m, f) for f in STORE_FIELDS]))
                replay_cands.append(np.asarray(cands_m, dtype=np.int64))
                replay_meta.append((k, GROUP_CODE[group], len(prod_m)))

    # board aggregates over the 72 orders
    D = {arm: 0.0 for arm in pct if pct[arm]}
    feat = {g: {comp: 0.0 for comp in FIT_COMPONENTS[g]} for g in GROUPS}
    rows = []
    for (side, ours, theirs, pick, count), k in zip(recs, rec_state):
        sign = 1.0 if side == 0 else -1.0
        p_id = ids[pick]
        coef = sign * count / 72.0
        for arm in D:
            D[arm] += coef * pct[arm][(k, p_id)]
        g = st_group[k]
        if g in GROUPS:
            for comp in FIT_COMPONENTS[g]:
                feat[g][comp] += coef * dev[g][comp][(k, p_id)]
        if want_records:
            rows.append((k, side, len(ours), len(theirs), GROUP_CODE[g], p_id, count,
                         *[pct[arm].get((k, p_id), np.nan) for arm in ARMS],
                         *[dev[gg][comp].get((k, p_id), np.nan) if gg == g else np.nan
                           for gg in GROUPS for comp in FIT_COMPONENTS[gg]],
                         *[rank[arm].get((k, p_id), np.nan) for arm in ARMS],
                         nval["live"][(k, p_id)], nval["merged"][(k, p_id)]))
    groups_seen = Counter(st_group)
    if board.blind:
        assert set(groups_seen) == {S.GROUP_DEFAULT}, groups_seen
    else:
        assert set(groups_seen) <= set(GROUPS), groups_seen
    out = {"board_id": board.board_id, "D": {k: float(v) for k, v in D.items()}, "feat": feat,
           "ss": ss, "df": df, "n_states": len(states), "state_groups": dict(groups_seen),
           "forced": dict(forced), "stage_active": dict(active),
           "seconds": time.perf_counter() - t0,
           "records": np.asarray(rows, dtype=float).reshape(len(rows), len(RECORD_COLUMNS))}
    if store and replay_meta:
        out["replay"] = {
            "vals": np.concatenate(replay_vals, axis=1),                 # (7, total cands)
            "cands": np.concatenate(replay_cands),
            "meta": np.asarray(replay_meta, dtype=np.int64),             # state, group, n_prod
            "lens": np.asarray([len(c) for c in replay_cands], dtype=np.int64),
            "recs": np.asarray([(rk, ids[pick], (1 if side == 0 else -1) * count)
                                for (side, _o, _t, pick, count), rk in zip(recs, rec_state)
                                if st_group[rk] in GROUPS], dtype=np.int64),
        }
    return out


RECORD_COLUMNS = (["state", "side", "n_ours", "n_theirs", "group", "pick", "count"]
                  + [f"pct_{a}" for a in ARMS]
                  + [f"dev_{g}_{c}" for g in GROUPS for c in FIT_COMPONENTS[g]]
                  + [f"rank_{a}" for a in ARMS] + ["nval_live", "nval_merged"])


def replay_D(replay: dict, groups_list: Sequence[Mapping[str, Mapping[str, float]]],
             return_pct: bool = False):
    """D over a board's open/last states for each weight-groups dict, from stored merged
    components, through ``scoring.blend`` itself. Returns one value per weights entry: the
    open/last part of D (default-group states, if any, add arm b's contribution separately).
    With ``return_pct`` also the per-record percentiles and expected ranks, each of shape
    (records, weights)."""
    vals, cands, meta, lens, recs = (replay[k] for k in ("vals", "cands", "meta", "lens", "recs"))
    offs = np.concatenate([[0], np.cumsum(lens)])
    by_state = {int(m[0]): j for j, m in enumerate(meta)}
    out = np.zeros(len(groups_list))
    pcts = np.empty((len(recs), len(groups_list)))
    ranks = np.empty((len(recs), len(groups_list)))
    comps_cache = {}
    for r_i, (st_k, pick, coef) in enumerate(recs):
        j = by_state[int(st_k)]
        if j not in comps_cache:
            lo, hi = offs[j], offs[j + 1]
            arrays = {f: vals[i, lo:hi] for i, f in enumerate(STORE_FIELDS)}
            n = hi - lo
            comps = S.Components(group=CODE_GROUP[int(meta[j, 1])], position=None,
                                 enemy_picks_left=None, candidates=cands[lo:hi].tolist(),
                                 confidence=np.zeros(n), role_fit=np.zeros(n), **arrays)
            comps_cache[j] = (comps, cands[lo:hi], int(meta[j, 2]),
                              [S.blend(comps, weights_for_group(w, comps.group))
                               for w in groups_list])
        comps, cl, n_prod, scores = comps_cache[j]
        pos = int(np.flatnonzero(cl == pick)[0])
        valid = np.ones(len(cl), dtype=bool)
        valid[n_prod:] = cl[n_prod:] == pick
        for w_i, sc in enumerate(scores):
            p, rk = percentile_rank(sc, pos, valid)
            pcts[r_i, w_i] = p
            ranks[r_i, w_i] = rk
            out[w_i] += coef / 72.0 * p
    return (out, pcts, ranks) if return_pct else out
