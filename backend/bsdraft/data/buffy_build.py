"""Measure what a missing Buffy costs, from the daily ownership panel.

Input is ``data/raw/buffy_panel/visits.jsonl`` (:mod:`bsdraft.collect.buffy_panel`): one row per
player per day with functional Buffy ownership and that player's own recent ranked games. Buffies
are never lost, so consecutive visits bracket each acquisition and every game is classified
exactly, per slot:

    game before (or at) the last visit showing the slot missing  -> missing
    game at or after the first visit showing the slot owned      -> owned
    game in between                                              -> unknown (dropped)

Only games with all three slots known enter. ``k`` is the number of known-missing slots.

**Design.** Random effects with event-time controls, fitted by generalized least squares:

    won = d[day] + c[bracket] + b[brawler] + g[cohort] + beta * k + path[event time] + lead
          + player + unit + set + e            (player, unit = player-brawler, set: random)

*Why not player-brawler fixed effects.* That was the first design, and its placebo failed. Players
drop a brawler after losing with it, so a unit's last games are losses. A fixed effect compares
early games with a unit mean that already contains the losing exit, and win rates seem to fall
although nobody got worse. Stopping that depends only on results we observe leaves a random-effects
likelihood valid, and it leaves fixed effects biased. ``unit_fe`` still reports the old design.

* *Cohort* intercepts absorb who buys: buyer / control / other, by week of purchase and by ``k`` at
  the start and end of the window. Ownership is read daily whether or not the player plays, so a
  cohort never depends on how long someone kept playing.
* *Event-time controls* absorb what being picked at a purchase date does. Buyers are, by
  construction, still playing the brawler when they buy. Each buyer gets up to ``controls``
  never-buyers with a pretend purchase on the same window day, matched on days since the last game
  and games so far. The path around the event is shared, and ``beta`` is what is left for real ones.
* Controls are not matched on results. If wins trigger purchases, the estimate therefore understates
  the Buffy. ``match_results`` matches the last three results too and is the bound on the other side.

**Gates** (all must pass for the constant to ship):

* *Pretend buyers.* Never-buyers in the buyers' role against other never-buyers as controls.
* *Siblings.* A buyer's other units, whose ``k`` never changes, with a pretend purchase on the date
  of the real one. It catches buyers who play more or better in general after spending.
* *Pre-trend.* Buyers' missing games ``lead_days`` to ``pretrend_days`` before the purchase against the
  controls' same days, |z| < 2. The last ``lead_days`` have their own coefficient, so a streak
  there cannot reach ``beta``. It is reported and not gated: a buyer is still playing on the
  purchase day, which alone makes the last sets look good (the synthetic panels show it with
  no effect and no bias). A run-up that starts earlier would reach ``beta``, and fails here.
* *Volume.* At least ``min_acquirers`` units with games on both sides of an acquisition, |z| >= 3.

A placebo passes when it is within ``placebo_tol`` or not distinguishable from zero, and only if its
SE is at most ``placebo_max_se``: a placebo too noisy to fail proves nothing.

The shipped constant is the magnitude minus ``max(2 se, margin)``, floored to the grid, never
negative. ``margin`` is the largest of the declared floor, half the spread across the replications,
and the largest placebo.

Home-only and numpy-backed; never imported on the serve path.
"""
from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from bsdraft.constants import RAW_DIR
from bsdraft.engine.tiers import bracket_of_tier

VISITS_PATH = RAW_DIR / "buffy_panel" / "visits.jsonl"

DEFAULTS = dict(
    window_days=28.0,       # each player's first 28 days in the panel, however long they stay
    cap=30,                 # games one unit contributes to the old fixed-effects design
    controls=2,             # never-buyers with a pretend purchase, per buyer
    first_games=30,         # the ``first_games`` replication: a cap that ignores the future
    draws=3,                # control draws averaged for the main estimate and each placebo
    min_acquirers=500,      # units with games on both sides of an acquisition
    min_abs_z=3.0,
    placebo_tol=0.005,
    placebo_max_abs_z=2.0,
    placebo_max_se=0.007,
    lead_days=3.0,
    pretrend_days=7.0,
    pretrend_max_abs_z=2.0,
    se_haircut=2.0,
    margin_floor=0.005,     # declared methodology floor, per slot
    ship_grid=0.005,
    placebo_seed=7,
    fe_iters=50,
)
SLOTS = 3
DAY = 86400
SET_GAP = 300               # seconds; a longer pause starts a new best-of-three
EVENT_DAYS = (0, 3, 7, 14)  # event-time bins after a purchase


class Game(NamedTuple):
    tag: str
    bid: int
    ts: int
    won: int
    bracket: str
    k: int                  # known-missing slots at this game
    acq: Optional[int]      # first visit at which this unit's k dropped, None if it never did
    set_no: int             # best-of-three number within the player
    k_end: int              # slots still missing at the last visit
    start: int              # the player's first visit
    end: int                # and last


# ---------------------------------------------------------------------------------------
# classification — pure
# ---------------------------------------------------------------------------------------

def _set_numbers(games: List[list]) -> Dict[str, int]:
    """match_key -> best-of-three number. ``games`` are one player's, oldest first. A set is the same
    brawler without a long pause, up to two wins or two losses."""
    out: Dict[str, int] = {}
    no, bid, ts, score = -1, None, 0, [0, 0]
    for g in games:
        if g[2] != bid or g[1] - ts > SET_GAP or 2 in score:
            no, score = no + 1, [0, 0]
        score[int(g[3])] += 1
        bid, ts = g[2], g[1]
        out[g[0]] = no
    return out


def classify(visits: Iterable[dict]) -> List[Game]:
    """:class:`Game` rows with every slot known.

    ``visits`` is any iterable of panel rows (any order, any players). A unit whose ownership ever goes from owned back to missing is a data error and is dropped."""
    by_tag: Dict[str, List[dict]] = defaultdict(list)
    for v in visits:
        by_tag[v["tag"]].append(v)
    rows: List[Game] = []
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
        ordered = sorted(games.values(), key=lambda g: g[1])
        set_no = _set_numbers(ordered)
        for mk, ts, bid, won, tier in ordered:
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
            k_end = sum((b, s) not in first_owned for s in range(SLOTS))
            rows.append(Game(tag, int(bid), int(ts), int(won), bracket, k, acq.get(b),
                             set_no[mk], k_end, vs[0]["ts"], vs[-1]["ts"]))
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
# the first design: player-brawler fixed effects. Kept as a diagnostic; see the module docstring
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


# ---------------------------------------------------------------------------------------
# random effects by GLS — pure
# ---------------------------------------------------------------------------------------

Levels = List[Tuple[np.ndarray, np.ndarray]]      # per level: group starts, group of each row


def _level(ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Group starts and per-row group index, for ids already sorted into runs."""
    first = np.r_[True, ids[1:] != ids[:-1]]
    return np.flatnonzero(first), np.cumsum(first) - 1


def _whiten(M: np.ndarray, levels: Levels, ratios: Sequence[float]) -> Tuple[np.ndarray, float]:
    """Decorrelate rows under nested random effects (innermost level first).

    ``ratios`` are each level's variance over the residual variance. Returns the transformed columns
    and the log determinant of the relative covariance."""
    M = M.astype(float)
    d = np.ones(len(M))                           # the image of the all-ones vector so far
    logdet = 0.0
    for (start, g), q in zip(levels, ratios):
        dd = np.add.reduceat(d * d, start)
        shrink = 1 - 1 / np.sqrt(1 + q * dd)
        proj = np.add.reduceat(d[:, None] * M, start) / dd[:, None]
        M = M - d[:, None] * (shrink[:, None] * proj)[g]
        d = d * (1 - shrink[g])
        logdet += float(np.log1p(q * dd).sum())
    return M, logdet


def variance_ratios(resid: np.ndarray, levels: Levels) -> List[float]:
    """Maximum-likelihood variance ratios of the nested effects, by coordinate search in logs."""
    def nll(x):
        r, logdet = _whiten(resid[:, None], levels, np.exp(x))
        return 0.5 * (len(resid) * np.log(float((r ** 2).mean())) + logdet)

    x = np.log([0.3] + [0.01] * (len(levels) - 1))
    best, step = nll(x), 1.0
    while step > 0.1:
        improved = False
        for i in range(len(x)):
            for sign in (1, -1):
                y = x.copy()
                y[i] = max(y[i] + sign * step, np.log(1e-5))
                v = nll(y)
                if v < best - 1e-6:
                    x, best, improved = y, v, True
                    break
        if not improved:
            step /= 2
    return [float(v) for v in np.exp(x)]


def gls(y: np.ndarray, X: np.ndarray, factors: List[np.ndarray], levels: Levels,
        ratios: Sequence[float], chunk: int = 30000) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coefficients and SEs of the columns of ``X`` with a dummy set per factor, plus residuals.

    The outermost level is the player; SEs are clustered by it. Rows must be sorted by level."""
    n, q = X.shape
    codes, width = [], q
    for f in factors:
        c = _codes(f)
        codes.append(c + width)
        width += int(c.max()) + 1
    C = np.column_stack(codes)
    outer = levels[-1][0]
    A, c = np.zeros((width, width)), np.zeros(width)
    lo = 0
    while lo < n:
        j = np.searchsorted(outer, lo + chunk)
        hi = int(outer[j]) if j < len(outer) else n
        M = np.zeros((hi - lo, width + 1))
        M[:, :q] = X[lo:hi]
        for col in range(C.shape[1]):
            M[np.arange(hi - lo), C[lo:hi, col]] = 1
        M[:, -1] = y[lo:hi]
        part = []
        for start, g in levels:
            a, b = np.searchsorted(start, [lo, hi])
            part.append((start[a:b] - lo, g[lo:hi] - g[lo]))
        M, _ = _whiten(M, part, ratios)
        A += M[:, :-1].T @ M[:, :-1]
        c += M[:, :-1].T @ M[:, -1]
        lo = hi
    Ainv = np.linalg.pinv(A, hermitian=True)
    coef = Ainv @ c

    def fitted(v):
        return X @ v[:q] + v[C].sum(1)

    resid = y - fitted(coef)
    H, _ = _whiten(np.column_stack([resid] + [fitted(Ainv[:, i]) for i in range(q)]), levels, ratios)
    se = [np.sqrt((np.bincount(levels[-1][1], weights=H[:, 0] * H[:, 1 + i]) ** 2).sum())
          for i in range(q)]
    return coef[:q], np.array(se), resid


# ---------------------------------------------------------------------------------------
# event-time controls — pure
# ---------------------------------------------------------------------------------------

class Panel:
    """Rows as arrays sorted by player, unit and time, with one entry per unit alongside."""

    def __init__(self, rows: List[Game]):
        players, units = {}, {}
        p = np.array([players.setdefault(r.tag, len(players)) for r in rows])
        u = np.array([units.setdefault((r.tag, r.bid), len(units)) for r in rows])
        ts = np.array([r.ts for r in rows], np.int64)
        o = np.lexsort((ts, u, p))
        rs = [rows[i] for i in o]
        self.ts, self.player = ts[o], p[o]
        self.won = np.array([r.won for r in rs], float)
        self.k = np.array([r.k for r in rs], float)
        self.bracket = _codes([r.bracket for r in rs])
        self.bid = np.array([r.bid for r in rs])
        self.set = np.array([r.set_no for r in rs])
        self.start, self.unit = _level(u[o])
        s = self.start
        self.u_player = self.player[s]
        self.u_k0 = np.maximum.reduceat(self.k, s)
        self.u_k_end = np.array([rs[i].k_end for i in s])
        self.u_acq = np.array([rs[i].acq or np.inf for i in s], float)
        self.u_first = np.array([rs[i].start for i in s], float)
        self.u_last = np.array([rs[i].end for i in s], float)

    def history(self, at: np.ndarray, results: bool) -> Tuple[np.ndarray, np.ndarray]:
        """Games each unit had played by ``at`` (per unit), and its matching cell: days since the
        last one, how many, and with ``results`` the wins among the last three."""
        big = 10 ** 11
        units = np.arange(len(self.start))
        pos = np.searchsorted(self.unit * big + self.ts, units * big + at.astype(np.int64),
                              side="right")
        n = pos - self.start
        since = np.where(n > 0, at - self.ts[np.maximum(pos - 1, 0)], 0) / DAY
        cell = np.digitize(since, [1, 3, 7]) * 4 + np.digitize(n, [4, 11, 31])
        if results:
            cw = np.r_[0.0, np.cumsum(self.won)]
            m = np.minimum(n, 3)
            cell = (cell * 4 + m) * 4 + (cw[pos] - cw[pos - np.maximum(m, 0)]).astype(int)
        return n, cell


def matched_dates(a: Panel, event: np.ndarray, pool: np.ndarray, per: int,
                  rng: np.random.Generator, results: bool = False) -> np.ndarray:
    """Pretend purchase dates (inf = none) for units in ``pool``, copying the units with a finite
    ``event``: same window day, same matching cell a day before it. Each pool unit is used once.

    Days are filled in order. In any other order, a unit still being free on a day would depend on
    how long it kept playing afterwards, and the controls would over-represent quitters."""
    out = np.full(len(event), np.inf)
    free = pool & np.isinf(event)
    has = np.isfinite(event)
    day = np.where(has, np.round((np.where(has, event, 0) - a.u_first) / DAY), -1).astype(int)
    n_e, cell_e = a.history(np.where(has, event, a.u_first) - DAY, results)
    for d in np.unique(day[has & (n_e > 0)]):
        want = has & (n_e > 0) & (day == d)
        at = a.u_first + d * DAY
        n, cell = a.history(at - DAY, results)
        cand = rng.permutation(np.flatnonzero(free & (n > 0) & (at <= a.u_last)))
        cand = cand[np.argsort(cell[cand], kind="stable")]
        for c, m in zip(*np.unique(cell_e[want], return_counts=True)):
            lo, hi = np.searchsorted(cell[cand], [c, c + 1])
            pick = cand[lo:min(hi, lo + m * per)]
            out[pick] = at[pick]
            free[pick] = False
    return out


def event_fit(a: Panel, buyer: np.ndarray, control: np.ndarray, use: np.ndarray, pretend: bool,
              p: dict, ratios: Optional[Sequence[float]] = None, bracket_fe: bool = True,
              brawler_week: bool = False, lead: bool = True, pretrend: bool = False,
              first_games: int = 0) -> dict:
    """``beta`` per missing slot for units with a finite ``buyer`` date against ``control`` dates.

    ``use`` marks the units in the sample; the ones with no date hold the day and lobby effects.
    With ``pretend`` the buyers' dates are placebos: one slot "bought" on the date. ``pretrend`` adds
    the buyers' coefficient for the days before the lead window."""
    n_pre, _ = a.history(np.where(np.isfinite(buyer), buyer, a.u_first) - DAY, False)
    use = use & (np.isinf(buyer) | (n_pre > 0))
    event = np.minimum(buyer, control)[a.unit]
    is_buyer = np.isfinite(buyer)[a.unit]
    dated = np.isfinite(event)
    keep = use[a.unit] & ~(dated & (a.ts > event - DAY) & (a.ts < event))
    if first_games:
        keep &= np.arange(len(a.ts)) - a.start[a.unit] < first_games
    ts, unit = a.ts[keep], a.unit[keep]
    event, is_buyer, dated = event[keep], is_buyer[keep], dated[keep]
    since = np.where(dated, ts - np.where(dated, event, 0), -np.inf) / DAY
    k = a.k[keep] - ((is_buyer & (since >= 0)) if pretend else 0)
    in_lead = (since < 0) & (since >= -p["lead_days"])
    edges = list(EVENT_DAYS) + [np.inf]
    path = [in_lead] + [(since >= lo) & (since < hi) for lo, hi in zip(edges, edges[1:])]
    named = {"beta": k}
    if lead:
        named["lead"] = in_lead & is_buyer
    if pretrend:
        early = (since < -p["lead_days"]) & (since >= -p["pretrend_days"])
        path.append(early)
        named["pretrend"] = early & is_buyer
    X = np.column_stack(list(named.values()) + path).astype(float)
    week = np.where(dated, np.clip((np.where(dated, event, 0) - a.u_first[unit]) // (7 * DAY), 0, 3),
                    0).astype(int)
    k_end = np.where(is_buyer & ~pretend, a.u_k_end[unit], a.u_k0[unit])
    cohort = ((dated.astype(int) + is_buyer) * 4 + week) * 16 + a.u_k0[unit] * 4 + k_end
    day = ts // DAY
    day = np.maximum(day, int(np.percentile(day, 0.2)))      # the thin old tail is one day
    factors = [day, cohort, a.bid[keep] * 100 + (day // 7 % 100 if brawler_week else 0)]
    if bracket_fe:
        factors.append(a.bracket[keep])
    # sort sets together inside a unit (they already are, in time) for the innermost level
    levels = [_level(unit.astype(np.int64) * 10 ** 6 + a.set[keep]), _level(unit),
              _level(a.player[keep])]
    y = a.won[keep]
    if ratios is None:
        _, _, resid = gls(y, X, factors, levels, [1e-6] * 3)
        ratios = variance_ratios(resid, levels)
    b, se, _ = gls(y, X, factors, levels, ratios)
    lo = np.full(len(a.start), np.inf)
    hi = np.full(len(a.start), -np.inf)
    np.minimum.at(lo, unit, k)
    np.maximum.at(hi, unit, k)
    out = dict(n=int(keep.sum()), units=len(np.unique(unit)), movers=int((hi > lo).sum()),
               controls=int(np.isfinite(control[use]).sum()), ratios=list(ratios))
    for i, name in enumerate(named):
        pre = "" if name == "beta" else name + "_"
        out.update({name: float(b[i]), pre + "se": float(se[i]),
                    pre + "z": float(b[i] / se[i]) if se[i] > 0 else float("nan")})
    return out


def ship_value(beta: float, se: float, haircut: float, margin: float, grid: float) -> float:
    """Magnitude of a per-slot deficit after the safety margin, floored to ``grid``; never < 0.
    A positive beta (a missing Buffy *helps*) ships as 0."""
    if not (np.isfinite(beta) and np.isfinite(se)) or beta >= 0:
        return 0.0
    v = abs(beta) - max(haircut * se, margin)
    # round() strips float noise from the grid product (0.009000000000000001 -> 0.009)
    return round(float(np.floor(v / grid + 1e-9) * grid), 6) if v > 0 else 0.0


def _mean_fit(fits: List[dict]) -> dict:
    """Average over control draws. The SE is the draws' mean SE plus their own spread: the draws
    share the buyers, so averaging does not shrink it."""
    out = dict(fits[0])
    for name, se in (("beta", "se"), ("lead", "lead_se")):
        b = np.array([f[name] for f in fits])
        out[name] = float(b.mean())
        out[se] = float(np.sqrt(np.mean([f[se] ** 2 for f in fits]) + b.var()))
    out["z"], out["lead_z"] = out["beta"] / out["se"], out["lead"] / out["lead_se"]
    out["draws"] = [round(f["beta"], 6) for f in fits]
    return out


def placebos(a: Panel, p: dict, rng: np.random.Generator,
             ratios: Optional[Sequence[float]] = None) -> Dict[str, dict]:
    """Pretend purchases that must read zero, on units whose ownership never changes."""
    never = np.isinf(a.u_acq)
    first_buy = np.full(a.player.max() + 1, np.inf)
    np.minimum.at(first_buy, a.u_player, a.u_acq)
    spender = np.isfinite(first_buy[a.u_player])
    pool = never & ~spender & (a.u_k0 > 0)
    none = np.full(len(never), np.inf)
    real = np.where(never, np.inf, a.u_acq)
    sibling = np.where(never & spender & (a.u_k0 > 0), first_buy[a.u_player], none)

    def fit(buyer, controls_from):
        control = matched_dates(a, buyer, controls_from, p["controls"], rng)
        return event_fit(a, buyer, control, never, True, p, ratios)

    fits: Dict[str, List[dict]] = {"pretend buyers": [], "siblings": []}
    for _ in range(p["draws"]):               # one draw of controls moves a placebo by its own SE
        half = rng.random(len(never)) < 0.5
        role = matched_dates(a, real, pool & half, 1, rng)
        fits["pretend buyers"].append(fit(role, pool & ~half))
        fits["siblings"].append(fit(sibling, pool))
    out = {name: _mean_fit(f) for name, f in fits.items()}
    for r in out.values():
        r["ok"] = bool(r["se"] <= p["placebo_max_se"] and (
            abs(r["beta"]) <= p["placebo_tol"] or abs(r["z"]) < p["placebo_max_abs_z"]))
    return out


def estimate(rows: List[Game], params: Optional[dict] = None) -> dict:
    """Full estimate with replications and gates. Returns the ``buffie`` artifact block."""
    p = dict(DEFAULTS)
    p.update(params or {})
    a = Panel(rows)
    rng = np.random.default_rng(p["placebo_seed"])
    never = np.isinf(a.u_acq)
    first_buy = np.full(a.player.max() + 1, np.inf)
    np.minimum.at(first_buy, a.u_player, a.u_acq)
    pool = never & np.isinf(first_buy[a.u_player]) & (a.u_k0 > 0)
    everyone = np.ones(len(never), bool)

    def dates(results=False):
        return matched_dates(a, a.u_acq, pool, p["controls"], rng, results)

    first = dates()
    fits = [event_fit(a, a.u_acq, first, everyone, False, p)]
    ratios = fits[0]["ratios"]
    fits += [event_fit(a, a.u_acq, dates(), everyone, False, p, ratios)
             for _ in range(p["draws"] - 1)]
    main = _mean_fit(fits)

    def rep(control=first, **kw):
        return event_fit(a, a.u_acq, control, everyone, False, p, ratios, **kw)

    reps = {
        "match_results": rep(dates(results=True)),
        "no_bracket": rep(bracket_fe=False),
        "brawler_week": rep(brawler_week=True),
        "first_games": rep(first_games=p["first_games"]),
        "no_lead": rep(lead=False),
    }
    finite = [r["beta"] for r in [main, *reps.values()] if np.isfinite(r["beta"])]
    spread = (max(finite) - min(finite)) if finite else float("nan")
    plc = placebos(a, p, rng, ratios)
    margin = max([p["margin_floor"], spread / 2 if np.isfinite(spread) else 0.0]
                 + [abs(r["beta"]) for r in plc.values() if np.isfinite(r["beta"])])

    placebo_ok = all(r["ok"] for r in plc.values())
    early = rep(pretrend=True)
    main.update({key: early[key] for key in ("pretrend", "pretrend_se", "pretrend_z")})
    lead_ok = bool(np.isfinite(main["pretrend_z"])
                   and abs(main["pretrend_z"]) < p["pretrend_max_abs_z"])
    shippable = bool(main["movers"] >= p["min_acquirers"] and np.isfinite(main["z"])
                     and abs(main["z"]) >= p["min_abs_z"] and main["beta"] < 0)
    ok = placebo_ok and lead_ok and shippable
    return {
        "per_slot": main,
        "replications": reps,
        # the first design, for the record: biased by loss-driven stopping, never a gate or a margin
        "unit_fe": {"main": twfe(rows, p["cap"], p["fe_iters"]),
                    "placebo": twfe(placebo_rows(rows, p["placebo_seed"]), p["cap"], p["fe_iters"])},
        "spread": spread,
        "margin": margin,
        "placebos": plc,
        "placebo_ok": placebo_ok,
        "lead_ok": lead_ok,
        "shippable": shippable,
        "ship": ship_value(main["beta"], main["se"], p["se_haircut"], margin, p["ship_grid"])
        if ok else None,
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
