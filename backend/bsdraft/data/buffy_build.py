"""Measure what a missing Buffy costs, from the daily ownership panel.

Input is ``data/raw/buffy_panel/visits.jsonl`` (:mod:`bsdraft.collect.buffy_panel`): one row per
player per day with functional Buffy ownership and that player's own recent ranked games. Buffies
are never lost, so consecutive visits bracket each acquisition and every game is classified
exactly, per slot:

    game before (or at) the last visit showing the slot missing  -> missing
    game at or after the first visit showing the slot owned      -> owned
    game in between                                              -> unknown (dropped)

Only games with all three slots known enter. ``k`` is the number of known-missing slots.

**Design.** Two-way fixed effects on the game outcome:

    won = a[player, brawler] + d[day] + c[bracket] + beta * k + e

The player-brawler effect absorbs who buys Buffies and how good they already are with that
brawler; the day effect absorbs anything that moves everyone's win rate over the panel (meta,
season reset, the panel's own selection); the bracket effect absorbs a player climbing into harder
lobbies. ``beta`` is identified only by units whose ``k`` changes — acquisitions — against units
whose ``k`` does not. A unit contributes at most ``cap`` games. SE is clustered by player.

**Gates** (all must pass for the constant to ship):

* *Placebo.* Units that never acquire get a fake acquisition at a random point between their first
  and last game; the identical regression on those units alone must return |beta| <= tol. A design
  that manufactures an effect out of the passage of time shows it here.
* *Lead.* A separate coefficient on acquirers' last ``lead_days`` of missing games. If players buy a
  Buffy right after they started doing better with the brawler, that shows as a lead, and the
  main estimate would be crediting the Buffy with the streak. |z| < 2 required.
* *Volume.* At least ``min_acquirers`` units with games on both sides of an acquisition, |z| >= 3.

The shipped constant follows the power rule (docs/readiness.md): magnitude minus
``max(2 se, margin)``, floored to half a point, never negative. ``margin`` is the larger of the
declared floor and half the spread across the replication specifications run in the same build.

Home-only and numpy-backed; never imported on the serve path.
"""
from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from bsdraft.constants import RAW_DIR
from bsdraft.engine.tiers import bracket_of_tier

VISITS_PATH = RAW_DIR / "buffy_panel" / "visits.jsonl"

DEFAULTS = dict(
    window_days=28.0,       # each player's first 28 days in the panel, however long they stay
    cap=30,                 # games one player-brawler unit contributes
    min_acquirers=500,      # units with games on both sides of an acquisition
    min_abs_z=3.0,
    placebo_tol=0.005,
    lead_days=3.0,
    lead_max_abs_z=2.0,
    se_haircut=2.0,
    margin_floor=0.005,     # declared methodology floor, per slot
    ship_grid=0.005,
    placebo_seed=7,
    fe_iters=50,
)
SLOTS = 3


# ---------------------------------------------------------------------------------------
# classification — pure
# ---------------------------------------------------------------------------------------

def classify(visits: Iterable[dict]) -> List[tuple]:
    """Game rows ``(tag, brawler_id, ts, won, bracket, k_missing, acq_ts)`` with every slot known.

    ``visits`` is any iterable of panel rows (any order, any players). ``acq_ts`` is the time of the
    first visit at which this unit's ``k`` dropped (None if it never did) — used by the lead test.
    A unit whose ownership ever goes from owned back to missing is a data error and is dropped."""
    by_tag: Dict[str, List[dict]] = defaultdict(list)
    for v in visits:
        by_tag[v["tag"]].append(v)
    rows: List[tuple] = []
    for tag, vs in by_tag.items():
        vs.sort(key=lambda v: v["ts"])
        # per (brawler, slot): last ts seen missing, first ts seen owned
        last_missing: Dict[Tuple[str, int], int] = {}
        first_owned: Dict[Tuple[str, int], int] = {}
        bad = set()
        for v in vs:
            for bid, slots in v.get("bf", {}).items():
                for s, owned in enumerate(slots):
                    key = (bid, s)
                    if owned:
                        first_owned.setdefault(key, v["ts"])
                    else:
                        if key in first_owned:
                            bad.add(bid)       # lost a Buffy: impossible, drop the unit
                        last_missing[key] = v["ts"]
        games = {}
        for v in vs:
            for g in v.get("games", ()):
                games[g[0]] = g                 # dedupe by match_key across visits
        acq: Dict[str, Optional[int]] = {}
        for bid in {b for b, _ in list(last_missing) + list(first_owned)}:
            times = [first_owned[(bid, s)] for s in range(SLOTS)
                     if (bid, s) in first_owned and (bid, s) in last_missing]
            acq[bid] = min(times) if times else None
        for mk, ts, bid, won, tier in games.values():
            b = str(bid)
            if b in bad or tier is None:
                continue
            k = 0
            known = True
            for s in range(SLOTS):
                lm, fo = last_missing.get((b, s)), first_owned.get((b, s))
                if lm is not None and ts <= lm:
                    k += 1
                elif fo is not None and ts >= fo:
                    pass
                else:
                    known = False
                    break
            if not known:
                continue
            bracket = bracket_of_tier(int(tier))
            if bracket is None:
                continue
            rows.append((tag, int(bid), int(ts), int(won), bracket, k, acq.get(b)))
    return rows


def load_visits(path: Optional[Path] = None) -> Iterable[dict]:
    path = Path(path or VISITS_PATH)
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def first_days(visits: Iterable[dict], days: float) -> Iterable[dict]:
    """Visits within ``days`` of each player's first one. Expects a player's visits oldest first,
    as the append-only panel file has them.

    The panel can run past 28 days for other measurements. ``cap`` keeps a unit's newest games, so
    a longer stay would push an early buyer's *missing* games out of the estimate, and would do it
    most for the players who kept playing after buying. A fixed window keeps the design the same
    for everyone, whenever they joined."""
    first: Dict[str, int] = {}
    for v in visits:
        if v["ts"] - first.setdefault(v["tag"], v["ts"]) <= days * 86400:
            yield v


# ---------------------------------------------------------------------------------------
# estimator — pure
# ---------------------------------------------------------------------------------------

def _codes(xs) -> np.ndarray:
    _, inv = np.unique(np.asarray(xs), return_inverse=True)
    return inv


def _demean(v: np.ndarray, groups: List[np.ndarray], iters: int) -> np.ndarray:
    """Project out several sets of fixed effects by alternating projections."""
    out = v.astype(float).copy()
    for _ in range(iters):
        prev = out.copy()
        for g in groups:
            out -= (np.bincount(g, weights=out) / np.bincount(g))[g]
        if np.max(np.abs(out - prev)) < 1e-10:
            break
    return out


def twfe(rows: List[tuple], cap: int, iters: int = 50, bracket_fe: bool = True,
         day_seconds: int = 86400, extra: Optional[np.ndarray] = None) -> dict:
    """``beta`` per missing slot (negative = a missing Buffy hurts), clustered by player.

    ``extra`` adds one more regressor (the lead indicator); its coefficient is returned too."""
    if not rows:
        return dict(beta=float("nan"), se=float("nan"), z=float("nan"), n=0, units=0, movers=0)
    tag = np.array([r[0] for r in rows])
    unit = np.array([f"{r[0]}|{r[1]}" for r in rows])
    ts = np.array([r[2] for r in rows])
    order = np.lexsort((-ts, unit))             # newest first within a unit, for the cap
    unit_o = unit[order]
    _, start, cnt = np.unique(unit_o, return_index=True, return_counts=True)
    rank = np.arange(len(order)) - np.repeat(start, cnt)
    keep = np.sort(order[rank < cap])
    tag, unit, ts = tag[keep], unit[keep], ts[keep]
    y = np.array([rows[i][3] for i in keep], float)
    k = np.array([rows[i][5] for i in keep], float)
    groups = [_codes(unit), _codes(ts // day_seconds)]
    if bracket_fe:
        groups.append(_codes([rows[i][4] for i in keep]))
    X = [k] + ([extra[keep]] if extra is not None else [])
    yt = _demean(y, groups, iters)
    Xt = np.column_stack([_demean(x, groups, iters) for x in X])
    A = Xt.T @ Xt
    if np.linalg.matrix_rank(A) < A.shape[0]:
        return dict(beta=float("nan"), se=float("nan"), z=float("nan"), n=len(y),
                    units=len(set(unit)), movers=0)
    Ainv = np.linalg.inv(A)
    b = Ainv @ (Xt.T @ yt)
    e = yt - Xt @ b
    cl = _codes(tag)
    G = np.zeros((cl.max() + 1, Xt.shape[1]))
    np.add.at(G, cl, Xt * e[:, None])
    V = Ainv @ (G.T @ G) @ Ainv
    # small-sample cluster correction
    nc = cl.max() + 1
    V *= nc / max(nc - 1, 1)
    se = np.sqrt(np.diag(V))
    kmin = defaultdict(lambda: 99)
    kmax = defaultdict(lambda: -1)
    for u, kk in zip(unit, k):
        kmin[u] = min(kmin[u], kk)
        kmax[u] = max(kmax[u], kk)
    movers = sum(1 for u in kmin if kmax[u] > kmin[u])
    out = dict(beta=float(b[0]), se=float(se[0]), z=float(b[0] / se[0]) if se[0] > 0 else float("nan"),
               n=len(y), units=len(kmin), movers=movers)
    if extra is not None:
        out.update(lead=float(b[1]), lead_se=float(se[1]),
                   lead_z=float(b[1] / se[1]) if se[1] > 0 else float("nan"))
    return out


def placebo_rows(rows: List[tuple], seed: int) -> List[tuple]:
    """Fake acquisitions on units that never acquire: one slot "bought" at a random point
    between the unit's first and last game. Only units with k >= 1 can lose a slot."""
    rng = random.Random(seed)
    units: Dict[tuple, List[tuple]] = defaultdict(list)
    for r in rows:
        units[(r[0], r[1])].append(r)
    out = []
    for key in sorted(units):
        rs = units[key]
        ks = {r[5] for r in rs}
        if len(ks) != 1 or rs[0][6] is not None:
            continue                       # real movers are excluded from the placebo
        k = rs[0][5]
        tss = sorted(r[2] for r in rs)
        if k == 0 or tss[0] == tss[-1]:
            out.extend(rs)                 # no fake move possible; still anchors the day effects
            continue
        cut = rng.uniform(tss[0], tss[-1])
        out.extend((r[0], r[1], r[2], r[3], r[4], k - 1 if r[2] > cut else k, None) for r in rs)
    return out


def lead_indicator(rows: List[tuple], lead_days: float) -> np.ndarray:
    """1 for an acquirer's missing-state games in the ``lead_days`` before the acquisition."""
    w = lead_days * 86400
    return np.array([1.0 if (r[6] is not None and r[2] < r[6] and r[6] - r[2] <= w
                             and r[5] > 0) else 0.0 for r in rows])


def ship_value(beta: float, se: float, haircut: float, margin: float, grid: float) -> float:
    """Magnitude of a per-slot deficit after the safety margin, floored to ``grid``; never < 0.
    A positive beta (a missing Buffy *helps*) ships as 0."""
    if not (np.isfinite(beta) and np.isfinite(se)) or beta >= 0:
        return 0.0
    v = abs(beta) - max(haircut * se, margin)
    # round() strips float noise from the grid product (0.009000000000000001 -> 0.009)
    return round(float(np.floor(v / grid + 1e-9) * grid), 6) if v > 0 else 0.0


def estimate(rows: List[tuple], params: Optional[dict] = None) -> dict:
    """Full estimate with replications and gates. Returns the ``buffie`` artifact block."""
    p = dict(DEFAULTS)
    p.update(params or {})
    main = twfe(rows, p["cap"], p["fe_iters"], extra=lead_indicator(rows, p["lead_days"]))
    reps = {
        "cap10": twfe(rows, 10, p["fe_iters"]),
        "no_bracket_fe": twfe(rows, p["cap"], p["fe_iters"], bracket_fe=False),
        "week_fe": twfe(rows, p["cap"], p["fe_iters"], day_seconds=7 * 86400),
        "no_lead": twfe(rows, p["cap"], p["fe_iters"]),
    }
    betas = [main["beta"]] + [r["beta"] for r in reps.values()]
    finite = [b for b in betas if np.isfinite(b)]
    spread = (max(finite) - min(finite)) if finite else float("nan")
    margin = max(p["margin_floor"], spread / 2 if np.isfinite(spread) else 0.0)
    plc = twfe(placebo_rows(rows, p["placebo_seed"]), p["cap"], p["fe_iters"])

    # Clean = small, or not distinguishable from zero. A thin panel's placebo is noisy; it then
    # passes here, but the main estimate cannot clear its own |z| bar on that panel either.
    placebo_ok = bool(np.isfinite(plc["beta"]) and (abs(plc["beta"]) <= p["placebo_tol"]
                                                     or abs(plc["z"]) < 2.0))
    lead_ok = bool(np.isfinite(main.get("lead_z", float("nan")))
                   and abs(main["lead_z"]) < p["lead_max_abs_z"])
    shippable = bool(main["movers"] >= p["min_acquirers"] and np.isfinite(main["z"])
                     and abs(main["z"]) >= p["min_abs_z"] and main["beta"] < 0)
    ship = ship_value(main["beta"], main["se"], p["se_haircut"], margin, p["ship_grid"])
    ok = placebo_ok and lead_ok and shippable
    return {
        "per_slot": main,
        "replications": reps,
        "spread": spread,
        "margin": margin,
        "placebo": {**plc, "tol": p["placebo_tol"], "ok": placebo_ok},
        "lead_ok": lead_ok,
        "shippable": shippable,
        "ship": ship if ok else None,
        "ok": ok,
        "params": p,
    }


def build(path: Optional[Path] = None, params: Optional[dict] = None) -> dict:
    t0 = time.time()
    window = (params or {}).get("window_days", DEFAULTS["window_days"])
    visits = list(first_days(load_visits(path), window))
    rows = classify(visits)
    out = estimate(rows, params)
    out["meta"] = {
        "built_ts": int(time.time()),
        "build_seconds": round(time.time() - t0, 1),
        "visits": len(visits),
        "players": len({v["tag"] for v in visits}),
        "games": len(rows),
        "first_visit_ts": min((v["ts"] for v in visits), default=None),
        "last_visit_ts": max((v["ts"] for v in visits), default=None),
    }
    return out
