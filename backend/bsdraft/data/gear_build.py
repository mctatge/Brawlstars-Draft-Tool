"""Measure what an empty gear slot costs an owned Power 11 copy, from the daily ownership panel.

Battle logs never record gears, so the cost of fielding a copy without them can only be read by
joining a player's games to their live ownership. The daily Buffy panel already does that join:
each visit to ``data/raw/buffy_panel/inventory.jsonl.gz`` carries the player's per-brawler
ownership *with power level* and their own recent ranked games (see ``collect/buffy_panel.py``).

Classification is one-sided, as for Buffies — items are never lost:

* **treated** — a visit at or after the game shows the brawler with **no gears**, so it had none
  in the game;
* **control** — a visit at or before the game shows it with **at least two gears** (both Ranked
  slots fillable), so it had them in the game.

Both arms require an **owned Power 11 copy**: the game itself is Power 11 *and* a visit at or
before the game shows the player's own copy at Power 11. That excludes free Ranked loans, which
field at Power 11 while the player's own copy is lower and unbuilt. In an earlier profile-only
read, loans diluted the no-star-power and no-loadout contrasts by about half; they are the reason
this estimator reads the panel and not ``profiles.jsonl`` (which records no power).

The estimator is the power design unchanged (docs/readiness.md): strata = player × Ranked bracket,
outcomes residualized against the panel's own Power 11 (brawler, bracket) table, a per-arm cap,
Mantel-Haenszel weights, a robust SE, and a placebo split of the control arm that must come back
null. The contrast is *zero gears vs both slots filled*; the shipped constant is per slot.

Home-only and numpy-backed (via :func:`readiness_build.mh_combine`) — never on the serve path.
"""
from __future__ import annotations

import gzip
import json
import random
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

from bsdraft.constants import RAW_DIR
from bsdraft.data.readiness_build import _ship_value, mh_combine
from bsdraft.engine.tiers import bracket_of_tier

INVENTORY_PATH = RAW_DIR / "buffy_panel" / "inventory.jsonl.gz"

DEFAULTS = dict(
    pop_prior=50.0,            # pseudo-games smoothing the (brawler, bracket) baseline
    cap_per_arm=30,            # max games one player contributes to one (stratum, arm)
    min_strata=200,            # refuse below this many paired strata
    min_abs_z=3.0,             # ...or below this |z|
    placebo_tol=0.005,         # |placebo RD| above this fails the gate
    placebo_seed=7,
    se_haircut=2.0,            # the power estimator's shipping rule, unchanged
    methodology_margin=0.015,
    ship_grid=0.005,           # applied to the two-slot total, then halved per slot
    slots=2,                   # Ranked gear slots at Power 11
)

MAX_POWER = 11
NONE, ONE, FULL = "none", "one", "full"


def load_inventory(path: Optional[Path] = None) -> Iterator[dict]:
    """Panel inventory rows. The file is a series of gzip members, one JSON line each; a torn
    final member (the writer was interrupted) ends the read rather than raising."""
    path = Path(path or INVENTORY_PATH)
    if not path.exists():
        return
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        try:
            for line in fh:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
        except (EOFError, OSError, zlib.error):
            return


def classify(rows: Iterable[dict]) -> List[Tuple[str, int, int, int, str, str]]:
    """Game rows ``(tag, brawler_id, ts, won, bracket, arm)`` with ``arm`` in none/one/full.

    Only owned-Power-11 copies whose gear count at game time is *proven* by a visit on the right
    side of the game enter. Each ranked game appears once per player however many visits saw it.
    """
    visits: Dict[str, List[Tuple[int, dict]]] = defaultdict(list)
    games: Dict[Tuple[str, str], tuple] = {}
    for r in rows:
        tag, ts = r.get("tag"), r.get("ts")
        if not tag or not isinstance(ts, int):
            continue
        visits[tag].append((ts, r.get("b") or {}))
        for g in r.get("games") or ():
            # [match_key, ts, brawler_id, won, tier, map, mode, rank, team, opps, power, queue]
            if len(g) >= 12 and g[11] == "soloRanked" and g[10] == MAX_POWER:
                games[(tag, g[0])] = (g[1], g[2], g[3], g[4])

    out = []
    for (tag, _), (ts, bid, won, tier) in games.items():
        if not isinstance(ts, int) or not isinstance(tier, int) or bid is None:
            continue
        bracket = bracket_of_tier(tier)
        if bracket is None:
            continue
        key = str(bid)
        p11_before = False
        none_after = False
        best_before = -1
        for s, b in visits[tag]:
            e = b.get(key)
            if not isinstance(e, dict):
                continue
            gr = e.get("gr")
            n = len(gr) if isinstance(gr, list) else None   # None = partial/unknown list
            if s <= ts:
                if e.get("power") == MAX_POWER:
                    p11_before = True
                if n is not None:
                    best_before = max(best_before, n)
            if s >= ts and n == 0:
                none_after = True
        if not p11_before:
            continue
        if none_after:
            arm = NONE
        elif best_before >= 2:
            arm = FULL
        elif best_before == 1:
            arm = ONE          # diagnostic only: a second gear may have been bought after the visit
        else:
            continue
        out.append((tag, int(bid), int(ts), int(won), bracket, arm))
    return out


def _population(rows: List[tuple], prior: float) -> Dict[Tuple[int, str], float]:
    allb: Dict[int, List[float]] = defaultdict(lambda: [0.0, 0.0])
    cell: Dict[Tuple[int, str], List[float]] = defaultdict(lambda: [0.0, 0.0])
    for _, bid, _, won, bracket, _ in rows:
        allb[bid][0] += won
        allb[bid][1] += 1
        cell[(bid, bracket)][0] += won
        cell[(bid, bracket)][1] += 1
    brate = {b: (w + prior * 0.5) / (n + prior) for b, (w, n) in allb.items()}
    return {k: (w + prior * brate[k[0]]) / (n + prior) for k, (w, n) in cell.items()}


def estimate(rows: List[tuple], params: Optional[dict] = None) -> dict:
    """The gated ``gear`` block for readiness.json. Pure given ``rows``."""
    p = dict(DEFAULTS)
    p.update(params or {})
    pop = _population(rows, p["pop_prior"])
    cap = p["cap_per_arm"]
    arms: Dict[str, Dict[tuple, List[float]]] = {NONE: {}, ONE: {}, FULL: {}}
    plc_a: Dict[tuple, List[float]] = {}
    plc_b: Dict[tuple, List[float]] = {}
    rng = random.Random(p["placebo_seed"])

    def add(pool, k, y):
        e = pool.get(k)
        if e is None:
            pool[k] = [y, 1.0]
        elif e[1] < cap:
            e[0] += y
            e[1] += 1.0

    # Deterministic order so the cap keeps a reproducible, not merely the first-seen, subset.
    for tag, bid, ts, won, bracket, arm in sorted(rows, key=lambda r: (r[0], r[2], r[1])):
        y = won - pop[(bid, bracket)]
        k = (tag, bracket)
        add(arms[arm], k, y)
        if arm == FULL:
            add(plc_a if rng.random() < 0.5 else plc_b, k, y)

    main = mh_combine(arms[NONE], arms[FULL])
    one = mh_combine(arms[ONE], arms[FULL])
    placebo = mh_combine(plc_a, plc_b)
    placebo_ok = bool(placebo["n_strata"] and abs(placebo["rd"]) <= p["placebo_tol"])
    shippable = bool(main["n_strata"] >= p["min_strata"] and abs(main["z"]) >= p["min_abs_z"]
                     and main["rd"] < 0)
    total = _ship_value(main["rd"], main["se"], p["se_haircut"], p["ship_grid"],
                        p["methodology_margin"]) if shippable else 0.0
    per_slot = round(total / p["slots"], 4)
    counts = defaultdict(int)
    for r in rows:
        counts[r[5]] += 1
    return {
        "method": "panel_one_sided",
        "contrast": "owned P11: zero gears vs both slots filled",
        "no_gears": main,
        "one_gear": one,            # diagnostic: per-slot linearity check, never shipped
        "placebo": {**placebo, "tol": p["placebo_tol"], "ok": placebo_ok},
        "games": dict(counts),
        "shippable": shippable,
        "ship_total": total,
        "ship": per_slot,           # per empty slot, in win-rate points — what the scorer reads
        "ok": bool(placebo_ok and shippable),
        "params": p,
    }


def build(path: Optional[Path] = None, params: Optional[dict] = None) -> dict:
    t0 = time.time()
    rows = list(load_inventory(path))
    classified = classify(rows)
    block = estimate(classified, params)
    block["meta"] = {
        "built_ts": int(time.time()),
        "build_seconds": round(time.time() - t0, 1),
        "visits": len(rows),
        "players": len({r.get("tag") for r in rows}),
        "visit_min_ts": min((r["ts"] for r in rows if isinstance(r.get("ts"), int)), default=0),
        "visit_max_ts": max((r["ts"] for r in rows if isinstance(r.get("ts"), int)), default=0),
    }
    return block
