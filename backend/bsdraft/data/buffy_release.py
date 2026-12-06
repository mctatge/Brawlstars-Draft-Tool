"""The Buffy effect from the match log, around each Buffy release (difference-in-differences).

Battle logs never say which Buffies a player owned, and ownership is only observable live. What
the match log *does* have is a before and after: a batch of brawlers got their Buffies on a known
day. Profile today the players who played one of those brawlers both before and after, and

    delta[player, brawler] = mean residual after release - mean residual before

is that player's change on that brawler. The player-brawler level — who buys Buffies, how good they
already were with the brawler — cancels inside ``delta``. The rework that shipped with the Buffies
changed the brawler for everyone, owners or not, so it cancels between groups. The slope of
``delta`` on the number of slots owned today is the effect of one Buffy slot.

Residuals are ``won - p(brawler, bracket, period)``, the population rate in that period, smoothed
(``pop_prior`` pseudo-games, backing off to the brawler's period rate). Each unit contributes its
newest ``cap`` games per side; weight ``n_pre * n_post / (n_pre + n_post)``; SE clustered by player.
Post-release games after the player's profile are dropped: ownership must be observed after the
game for "missing now" to mean "missing then".

**Why the estimate is a floor, not a point.** A slot missing today was missing at every earlier
game, so non-owners are classified exactly. A slot owned today may have been bought after some of
the post-release games, so "owners" includes games played without the Buffy. That dilutes the
owner arm toward zero: the slope is an intent-to-treat effect, a lower bound on what a Buffy does
for a copy that has it. :mod:`bsdraft.data.buffy_build` (the daily panel) removes the dilution.

**Gates.** Two placebos must be clean (|z| < ``placebo_max_abs_z``), per batch:

* *pre-trend*: the same contrast between two windows that are both before the release;
* *other brawlers*: the same players' non-Buffy brawlers across the release, against their
  ownership on the batch brawler — owners must not simply have been improving players.

And the pooled slope must clear the volume and |z| bars. The shipped constant follows the power
rule (docs/readiness.md): slope minus ``max(2 se, margin)``, floored to ``ship_grid``.

Home-only and numpy-backed; never imported on the serve path.
"""
from __future__ import annotations

import datetime as _dt
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from bsdraft.constants import RAW_DIR
from bsdraft.data.buffy_build import ship_value
from bsdraft.engine.tiers import match_bracket

PROFILES_PATH = RAW_DIR / "profiles.jsonl"
SLOTS = ("gadget", "star_power", "hypercharge")


def _t(day: str) -> int:
    return int(_dt.datetime.fromisoformat(day).replace(tzinfo=_dt.timezone.utc).timestamp())


# Releases with crawl coverage on both sides. The release day is read off the data (the batch's
# pick share jumps from 3% to 8% on 2026-09-01); windows skip the release day itself and the
# 2026-10-26..11-22 crawl gap. The November batch's post window is short — it is the replication,
# not the main estimate.
SPECS: List[dict] = [
    dict(id="2026-09-01",
         ids=[16000013, 16000010, 16000040, 16000061, 16000073, 16000086],
         pre=("2026-06-15", "2026-09-01"), post=("2026-09-02", "2026-10-27"),
         placebo=(("2026-06-15", "2026-07-20"), ("2026-07-20", "2026-09-01"))),
    dict(id="2026-11-11",
         ids=[16000031, 16000041, 16000035, 16000065, 16000063, 16000082],
         pre=("2026-09-01", "2026-10-27"), post=("2026-11-23", "2026-12-07"),
         placebo=(("2026-09-01", "2026-09-29"), ("2026-09-29", "2026-10-27"))),
]

DEFAULTS = dict(
    cap=30,
    pop_prior=50.0,
    min_units=2000,
    min_abs_z=3.0,
    placebo_max_abs_z=2.0,
    other_min_games=3,          # non-Buffy games per side for the other-brawler placebo
    se_haircut=2.0,
    margin_floor=0.005,
    # Per-slot constants render to 0.1 pp and sit near 1 pp; the power constants' 0.5 pp grid
    # would discard up to half of such a value (it costs the 4-9 pp power constants 6-12%).
    ship_grid=0.001,
)


# ---------------------------------------------------------------------------------------
# ownership
# ---------------------------------------------------------------------------------------

def load_ownership(min_ts: int, path: Optional[Path] = None) -> Dict[str, Tuple[int, dict]]:
    """tag -> (profile ts, {brawler_id: k_owned}) from the newest profile at or after ``min_ts``.

    Only complete three-slot Buffy objects count; ``None`` / partial objects are unknown."""
    out: Dict[str, Tuple[int, dict]] = {}
    path = Path(path or PROFILES_PATH)
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = int(r.get("ts", 0))
            if ts < min_ts or (r["tag"] in out and out[r["tag"]][0] >= ts):
                continue
            owned = {}
            for bid, v in (r.get("b") or {}).items():
                bf = v.get("bf") if isinstance(v, dict) else None
                if isinstance(bf, dict) and all(s in bf for s in SLOTS):
                    owned[int(bid)] = sum(bool(bf[s]) for s in SLOTS)
            out[r["tag"]] = (ts, owned)
    return out


# ---------------------------------------------------------------------------------------
# the pass — one streaming read of the match log
# ---------------------------------------------------------------------------------------

def _periods(specs: List[dict]) -> Dict[str, Tuple[int, int, frozenset]]:
    out = {}
    for s in specs:
        ids = frozenset(s["ids"])
        out[f"{s['id']}|pre"] = (_t(s["pre"][0]), _t(s["pre"][1]), ids)
        out[f"{s['id']}|post"] = (_t(s["post"][0]), _t(s["post"][1]), ids)
        out[f"{s['id']}|plc_a"] = (_t(s["placebo"][0][0]), _t(s["placebo"][0][1]), ids)
        out[f"{s['id']}|plc_b"] = (_t(s["placebo"][1][0]), _t(s["placebo"][1][1]), ids)
    return out


def collect(matches: Iterable[dict], specs: List[dict], ownership: Dict[str, tuple],
            buffy_ids: Iterable[int]) -> dict:
    """Population counts per period and the profiled players' own appearances."""
    periods = _periods(specs)
    lo = min(a for a, _, _ in periods.values())
    hi = max(b for _, b, _ in periods.values())
    buffy_ids = frozenset(buffy_ids)
    pop = defaultdict(lambda: [0.0, 0])                 # (period, bid, bracket) -> [wins, n]
    unit = defaultdict(list)                            # (period, tag, bid) -> [(ts, won, bracket)]
    other = defaultdict(lambda: [0.0, 0])               # (period, tag, bid, bracket) -> [wins, n]
    n = 0
    newest = 0
    for m in matches:
        ts = int(m.get("ts") or 0)
        if ts < lo or ts >= hi:
            continue
        a, b = m.get("team_a") or [], m.get("team_b") or []
        aw = m.get("a_won")
        if len(a) != 3 or len(b) != 3 or aw is None:
            continue
        bracket = match_bracket(m)
        if bracket is None:
            continue
        keys = [k for k, (p0, p1, _) in periods.items() if p0 <= ts < p1]
        if not keys:
            continue
        n += 1
        newest = max(newest, ts)
        for side, won in ((a, bool(aw)), (b, not bool(aw))):
            for p in side:
                bid, tag = p.get("brawler_id"), p.get("tag")
                if bid is None:
                    continue
                for k in keys:
                    c = pop[(k, bid, bracket)]
                    c[0] += won
                    c[1] += 1
                if tag not in ownership:
                    continue
                for k in keys:
                    if bid in periods[k][2]:
                        unit[(k, tag, bid)].append((ts, int(won), bracket))
                    elif bid not in buffy_ids:
                        c = other[(k, tag, bid, bracket)]
                        c[0] += won
                        c[1] += 1
    return dict(pop=pop, unit=unit, other=other, matches=n, newest_ts=newest)


# ---------------------------------------------------------------------------------------
# estimator — pure
# ---------------------------------------------------------------------------------------

def _rates(pop: dict, prior: float) -> Dict[tuple, float]:
    """(period, bid, bracket) -> smoothed population rate, backing off to (period, bid)."""
    by_b = defaultdict(lambda: [0.0, 0])
    for (k, bid, _), (w, n) in pop.items():
        by_b[(k, bid)][0] += w
        by_b[(k, bid)][1] += n
    base = {kb: (w + prior * 0.5) / (n + prior) for kb, (w, n) in by_b.items()}
    return {(k, bid, br): (w + prior * base[(k, bid)]) / (n + prior)
            for (k, bid, br), (w, n) in pop.items()}


def _unit_means(data: dict, rate: dict, period: str, cap: int,
                before: Optional[Dict[str, int]] = None) -> Dict[tuple, Tuple[float, int]]:
    """(tag, bid) -> (mean residual over the newest ``cap`` games, n)."""
    out = {}
    for (k, tag, bid), games in data["unit"].items():
        if k != period:
            continue
        if before is not None:
            games = [g for g in games if g[0] <= before[tag]]
        games = sorted(games, reverse=True)[:cap]
        if games:
            r = [won - rate[(k, bid, br)] for _, won, br in games]
            out[(tag, bid)] = (sum(r) / len(r), len(r))
    return out


def _other_means(data: dict, rate: dict, period: str) -> Dict[str, Tuple[float, int]]:
    acc = defaultdict(lambda: [0.0, 0])
    for (k, tag, bid, br), (w, n) in data["other"].items():
        if k == period:
            acc[tag][0] += w - n * rate[(k, bid, br)]
            acc[tag][1] += n
    return {t: (s / n, n) for t, (s, n) in acc.items() if n}


def wls_cluster(y: np.ndarray, X: np.ndarray, w: np.ndarray, cl: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted least squares, sandwich SE clustered on ``cl``."""
    Xw = X * w[:, None]
    A = np.linalg.pinv(X.T @ Xw)
    beta = A @ (Xw.T @ y)
    e = y - X @ beta
    _, ci = np.unique(np.asarray(cl), return_inverse=True)
    G = np.zeros((ci.max() + 1, X.shape[1]))
    np.add.at(G, ci, Xw * e[:, None])
    nc = ci.max() + 1
    V = A @ (G.T @ G) @ A * (nc / max(nc - 1, 1))
    return beta, np.sqrt(np.diag(V))


def _fit(rows: List[tuple]) -> dict:
    """rows: (spec, tag, delta, weight, k_owned). Common slope, per-spec intercepts."""
    if len(rows) < 3:
        return dict(beta=float("nan"), se=float("nan"), z=float("nan"), units=len(rows))
    specs = sorted({r[0] for r in rows})
    y = np.array([r[2] for r in rows])
    w = np.array([r[3] for r in rows])
    k = np.array([r[4] for r in rows], float)
    X = np.column_stack([k] + [np.array([r[0] == s for r in rows], float) for s in specs])
    if np.ptp(k) == 0:
        return dict(beta=float("nan"), se=float("nan"), z=float("nan"), units=len(rows))
    b, se = wls_cluster(y, X, w, [r[1] for r in rows])
    by_k = {}
    for kk in range(4):
        m = k == kk
        if m.any():
            by_k[str(kk)] = dict(mean_delta=float(np.average(y[m], weights=w[m])), weight=float(w[m].sum()))
    return dict(beta=float(b[0]), se=float(se[0]),
                z=float(b[0] / se[0]) if se[0] > 0 else float("nan"),
                units=len(rows), players=len({r[1] for r in rows}), by_k_owned=by_k)


def _contrast(data, rate, spec, ownership, a: str, b: str, cap: int, drop_after_profile: bool):
    before = {t: o[0] for t, o in ownership.items()} if drop_after_profile else None
    A = _unit_means(data, rate, f"{spec['id']}|{a}", cap)
    B = _unit_means(data, rate, f"{spec['id']}|{b}", cap, before)
    rows = []
    for key in A.keys() & B.keys():
        tag, bid = key
        k = ownership[tag][1].get(bid)
        if k is None:
            continue
        (m0, n0), (m1, n1) = A[key], B[key]
        rows.append((spec["id"], tag, m1 - m0, n0 * n1 / (n0 + n1), k))
    return rows


def _other_contrast(data, rate, spec, ownership, A_units, min_games: int):
    """Owners' change on their *non-Buffy* brawlers across the release, by batch ownership."""
    A = _other_means(data, rate, f"{spec['id']}|pre")
    B = _other_means(data, rate, f"{spec['id']}|post")
    rows = []
    seen = set()
    for _, tag, _, _, k in A_units:
        if tag in seen or tag not in A or tag not in B:
            continue
        seen.add(tag)
        (m0, n0), (m1, n1) = A[tag], B[tag]
        if n0 < min_games or n1 < min_games:
            continue
        rows.append((spec["id"], tag, m1 - m0, n0 * n1 / (n0 + n1), k))
    return rows


def estimate(data: dict, ownership: Dict[str, tuple], specs: List[dict] = SPECS,
             params: Optional[dict] = None) -> dict:
    p = dict(DEFAULTS)
    p.update(params or {})
    rate = _rates(data["pop"], p["pop_prior"])
    per_spec, placebos, main_rows = {}, {}, []
    rep_rows = defaultdict(list)
    for s in specs:
        rows = _contrast(data, rate, s, ownership, "pre", "post", p["cap"], True)
        main_rows += rows
        per_spec[s["id"]] = _fit(rows)
        rep_rows["cap10"] += _contrast(data, rate, s, ownership, "pre", "post", 10, True)
        placebos[f"{s['id']}|pre_trend"] = _fit(
            _contrast(data, rate, s, ownership, "plc_a", "plc_b", p["cap"], False))
        placebos[f"{s['id']}|other_brawlers"] = _fit(
            _other_contrast(data, rate, s, ownership, rows, p["other_min_games"]))
    rate_nb = _rates({(k, bid, "all"): v for (k, bid, _), v in _merge_brackets(data["pop"]).items()},
                     p["pop_prior"])
    nb_data = dict(data, unit={key: [(t, w, "all") for t, w, _ in g] for key, g in data["unit"].items()})
    for s in specs:
        rep_rows["no_bracket"] += _contrast(nb_data, rate_nb, s, ownership, "pre", "post", p["cap"], True)
    main = _fit(main_rows)
    reps = {name: _fit(rows) for name, rows in rep_rows.items()}
    reps.update({f"only_{sid}": r for sid, r in per_spec.items()})

    betas = [main["beta"]] + [reps["cap10"]["beta"], reps["no_bracket"]["beta"]]
    finite = [b for b in betas if np.isfinite(b)]
    spread = (max(finite) - min(finite)) if finite else float("nan")
    margin = max(p["margin_floor"], spread / 2 if np.isfinite(spread) else 0.0)

    def _clean(r):
        return bool(r.get("units", 0) >= 3 and np.isfinite(r["z"]) and abs(r["z"]) < p["placebo_max_abs_z"])
    placebo_ok = all(_clean(r) for r in placebos.values() if r.get("units", 0) >= 30)
    shippable = bool(main["units"] >= p["min_units"] and np.isfinite(main["z"])
                     and main["z"] >= p["min_abs_z"])
    # beta is per *owned* slot; the deficit per *missing* slot is its magnitude. ship_value takes
    # the deficit-signed convention (negative = hurts), hence the sign flip.
    ship = ship_value(-main["beta"], main["se"], p["se_haircut"], margin, p["ship_grid"])
    ok = placebo_ok and shippable
    return {
        "method": "release_did",
        "per_slot": main,
        "per_release": per_spec,
        "replications": reps,
        "placebos": placebos,
        "placebo_ok": placebo_ok,
        "spread": spread,
        "margin": margin,
        "shippable": shippable,
        "ship": ship if ok else None,
        "ok": ok,
        "lower_bound": True,          # intent-to-treat: diluted toward zero (module docstring)
        "params": p,
        "specs": specs,
    }


def _merge_brackets(pop: dict) -> dict:
    out = defaultdict(lambda: [0.0, 0])
    for (k, bid, _), (w, n) in pop.items():
        out[(k, bid, "all")][0] += w
        out[(k, bid, "all")][1] += n
    return out


def build(profile_min_ts: int, matches: Optional[Path] = None, profiles: Optional[Path] = None,
          params: Optional[dict] = None) -> dict:
    from bsdraft.data.dataset import iter_matches
    from bsdraft.data.reference import load_buffie_brawlers

    t0 = time.time()
    ownership = load_ownership(profile_min_ts, profiles)
    data = collect(iter_matches(matches), SPECS, ownership, load_buffie_brawlers())
    out = estimate(data, ownership, SPECS, params)
    out["meta"] = {
        "built_ts": int(time.time()),
        "build_seconds": round(time.time() - t0, 1),
        "profiles": len(ownership),
        "profile_min_ts": profile_min_ts,
        "profile_max_ts": max((o[0] for o in ownership.values()), default=None),
        "matches": data["matches"],
        "newest_match_ts": data["newest_ts"],
    }
    return out
