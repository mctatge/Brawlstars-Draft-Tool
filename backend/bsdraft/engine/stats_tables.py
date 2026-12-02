"""``DraftStats`` tables from flat per-game arrays: the archive-fed stats build.

``DraftStats._build`` walks Python dicts one match at a time. That suits the crawler's battles,
but the Ranked set archive expands to ~11.5M games and per-row dicts for it would need ~17 GB.
:func:`build_tables` fills the same tables from numpy arrays instead. Brawler and map ids become
dense indices; every table is a ``np.bincount`` over a dense cell code (a brawler, a (map,
brawler) or a (brawler, brawler) pair) weighted by each game's recency weight; and only the cells
some game touched are turned back into the ``defaultdict`` tables that the engine and
:mod:`bsdraft.engine.stats_store` read. Rows are processed in fixed-size chunks, so the
temporaries stay a few MB whatever the dataset size.

Parity with ``DraftStats(rows)`` / ``build_bracketed(matches=rows)`` (pinned to 1e-9 by
``tests/test_stats_tables.py``):

* Weights are ``0.5 ** ((ts_max - ts) / half_life)``, anchored at each table's OWN newest game,
  and uniform when ``halflife_days <= 0`` or the table has no positive timestamp.
* ``map_games_recent`` counts raw games within ``RECENT_WINDOW_DAYS`` of the anchor: the table's
  own newest game, or the whole dataset's for a bracket table (``recent_anchor_ts``).
* A team that fields one brawler twice counts it twice in ``b_*``, ``bm_*`` and ``cnt_*`` and
  adds the singleton ``frozenset({x})`` synergy key, exactly as the dict loops do.
* Only touched cells become keys, so the tables (and the artifact) carry no zero cells.
* Bracket = ``tiers.bracket_of_tier(tier)``. A bracket gets a table only with at least
  ``min_bracket_matches`` games, and that table shrinks toward the global one.

Not built: the free-brawler power histogram, so ``pw_recent`` and ``free_brawler_ids`` stay
empty. The detector only ever ran on data before ``freebrawlers.POWER_INFERENCE_END_TS``, and
current eligibility comes from the dated Ranked reference.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from bsdraft.engine.stats import (
    _DAY,
    DEFAULT_HALFLIFE_DAYS,
    MIN_BRACKET_MATCHES,
    RECENT_WINDOW_DAYS,
    DraftStats,
)
from bsdraft.engine.tiers import BRACKETS, bracket_of_tier

CHUNK_ROWS = 1 << 20       # rows per accumulation step: bounds every temporary to ~8 MB
MAX_PAIR_CELLS = 1 << 26   # dense pair tables hold V^2 floats; refuse vocabularies past ~8k ids


class _Vocab:
    """Sorted distinct ids, coded densely as 0..V-1."""

    def __init__(self, arrays: Sequence[np.ndarray], chunk_rows: int):
        parts = [np.unique(a[s:s + chunk_rows]) for a in arrays for s in range(0, len(a), chunk_rows)]
        self.ids = np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.ids.size)

    def codes(self, values: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.ids, values)


class _Cells:
    """Weighted sums per dense cell, plus which cells any game touched.

    The dict build creates a key the first time a game touches it, so "touched" defines the key
    set. With strictly positive weights a touched cell has a positive sum and no separate count
    is needed. A weight can underflow to exactly 0 only after ~1,000 half-lives, and then the
    count is tracked so that the zero-weight key still appears."""

    def __init__(self, size: int, count: bool):
        self.size = size
        self.sums = np.zeros(size)
        self.counts = np.zeros(size, dtype=np.int64) if count else None

    def add(self, codes: np.ndarray, weights: np.ndarray) -> None:
        self.sums += np.bincount(codes, weights=weights, minlength=self.size)
        if self.counts is not None:
            self.counts += np.bincount(codes, minlength=self.size)

    def table(self, keys_of: Callable[[np.ndarray], List]) -> defaultdict:
        touched = np.flatnonzero(self.counts if self.counts is not None else self.sums)
        if not touched.size:
            return defaultdict(float)
        return defaultdict(float, zip(keys_of(touched), self.sums[touched].tolist()))


class _Table:
    """One ``DraftStats`` table, accumulated chunk by chunk, then written into ``stats``."""

    def __init__(self, stats: DraftStats, ts_min: int, n_brawlers: int, n_maps: int, team_size: int):
        self.stats = stats
        self.n = 0
        self.nb, self.nm, self.k = n_brawlers, n_maps, team_size
        ts_max = stats.ts_max
        self.half = stats.halflife_days * _DAY if stats.halflife_days > 0 and ts_max > 0 else 0.0
        self.anchor = stats.recent_anchor_ts or ts_max
        self.recent_min = self.anchor - RECENT_WINDOW_DAYS * _DAY
        count = bool(self.half) and float(np.power(0.5, (ts_max - ts_min) / self.half)) == 0.0
        pairs = n_brawlers * n_brawlers
        self.map_games = _Cells(n_maps, count)
        self.map_recent = np.zeros(n_maps, dtype=np.int64)
        self.b_games, self.b_wins = _Cells(n_brawlers, count), _Cells(n_brawlers, count)
        self.bm_games = _Cells(n_maps * n_brawlers, count)
        self.bm_wins = _Cells(n_maps * n_brawlers, count)
        self.syn_games, self.syn_wins = _Cells(pairs, count), _Cells(pairs, count)
        self.cnt_games, self.cnt_wins = _Cells(pairs, count), _Cells(pairs, count)

    def add(self, ia: np.ndarray, ib: np.ndarray, mi: np.ndarray, ts: np.ndarray, won: np.ndarray) -> None:
        """Accumulate games given as dense codes: ``ia``/``ib`` (rows, k), ``mi``/``ts``/``won`` (rows,)."""
        if not ts.size:
            return
        self.n += int(ts.size)
        w = np.power(0.5, (self.stats.ts_max - ts) / self.half) if self.half else np.ones(ts.size)
        nb = self.nb
        self.map_games.add(mi, w)
        if self.anchor > 0:   # a table without timestamps cannot claim rotation liveness
            self.map_recent += np.bincount(mi[ts >= self.recent_min], minlength=self.nm)
        win = np.where(won[:, None], ia, ib)          # the winning side's slots
        map_offset = mi * nb
        for team in (ia, ib):
            for c in range(self.k):
                self.b_games.add(team[:, c], w)
                self.bm_games.add(map_offset + team[:, c], w)
        for c in range(self.k):
            self.b_wins.add(win[:, c], w)
            self.bm_wins.add(map_offset + win[:, c], w)
        for c1, c2 in combinations(range(self.k), 2):
            for team, cells in ((ia, self.syn_games), (ib, self.syn_games), (win, self.syn_wins)):
                x, y = team[:, c1], team[:, c2]
                cells.add(np.minimum(x, y) * nb + np.maximum(x, y), w)   # unordered pair
        for c1 in range(self.k):
            for c2 in range(self.k):
                xy = ia[:, c1] * nb + ib[:, c2]                         # (attacker, defender)
                yx = ib[:, c2] * nb + ia[:, c1]
                self.cnt_games.add(xy, w)
                self.cnt_games.add(yx, w)
                self.cnt_wins.add(np.where(won, xy, yx), w)              # the winner attacks

    def finish(self, brawler_ids: np.ndarray, map_ids: np.ndarray) -> DraftStats:
        """Write the accumulated cells into ``self.stats`` as official-id keyed tables."""
        s, nb = self.stats, self.nb

        def ids(vocab: np.ndarray) -> Callable[[np.ndarray], List]:
            return lambda cells: vocab[cells].tolist()

        def pairs(first: np.ndarray) -> Callable[[np.ndarray], List]:
            return lambda cells: list(zip(first[cells // nb].tolist(), brawler_ids[cells % nb].tolist()))

        s.n = self.n
        s.map_games = self.map_games.table(ids(map_ids))
        recent = np.flatnonzero(self.map_recent)
        s.map_games_recent = defaultdict(float, zip(map_ids[recent].tolist(),
                                                    self.map_recent[recent].astype(float).tolist()))
        s.b_games, s.b_wins = self.b_games.table(ids(brawler_ids)), self.b_wins.table(ids(brawler_ids))
        s.bm_games, s.bm_wins = self.bm_games.table(pairs(map_ids)), self.bm_wins.table(pairs(map_ids))
        as_sets = lambda cells: [frozenset(p) for p in pairs(brawler_ids)(cells)]   # noqa: E731
        s.syn_games, s.syn_wins = self.syn_games.table(as_sets), self.syn_wins.table(as_sets)
        s.cnt_games = self.cnt_games.table(pairs(brawler_ids))
        s.cnt_wins = self.cnt_wins.table(pairs(brawler_ids))
        return s


def _bracket_positions(tier: np.ndarray) -> np.ndarray:
    """Per-game index into ``tiers.BRACKETS`` (-1 = no bracket), via ``bracket_of_tier``."""
    pos = np.full(tier.shape[0], -1, dtype=np.int8)
    for t in np.unique(tier).tolist():
        name = bracket_of_tier(int(t))
        if name is not None:
            pos[tier == t] = BRACKETS.index(name)
    return pos


def build_tables(
    team_a,
    team_b,
    map_id,
    ts,
    a_won,
    tier=None,
    halflife_days: float = DEFAULT_HALFLIFE_DAYS,
    min_bracket_matches: int = MIN_BRACKET_MATCHES,
    analysis_start_ts: int = 0,
    analysis_era_id: str = "",
    *,
    chunk_rows: int = CHUNK_ROWS,
) -> Tuple[DraftStats, Dict[str, DraftStats]]:
    """``(global_stats, {bracket: stats})`` from per-game arrays, as ``build_bracketed`` would
    build them from the equivalent match dicts (see module doc for the parity contract).

    ``team_a``/``team_b``: (N, k) official brawler ids; ``map_id``, ``ts`` (epoch s), ``a_won``:
    (N,); ``tier``: (N,) Ranked tier 1-22, 0 = unknown, or ``None`` for no bracket tables.
    ``analysis_start_ts`` drops games before it (inclusive start) and is stamped on every table
    with ``analysis_era_id``, like ``build_bracketed``. Each table's ``ts_max`` is set."""
    team_a, team_b = np.asarray(team_a), np.asarray(team_b)
    map_id = np.asarray(map_id)
    ts = np.asarray(ts).astype(np.int64, copy=False)
    won = np.asarray(a_won).astype(bool, copy=False)
    tier = None if tier is None else np.asarray(tier)
    n = ts.shape[0]
    if team_a.ndim != 2 or team_a.shape != team_b.shape or team_a.shape[0] != n:
        raise ValueError(f"teams must both be (N, k) with N = {n}: got {team_a.shape} and {team_b.shape}")
    if map_id.shape != (n,) or won.shape != (n,) or (tier is not None and tier.shape != (n,)):
        raise ValueError("map_id, a_won and tier must be (N,) arrays aligned with ts")
    if analysis_start_ts:
        keep = ts >= analysis_start_ts
        if not keep.all():
            team_a, team_b, map_id, ts, won = team_a[keep], team_b[keep], map_id[keep], ts[keep], won[keep]
            tier = None if tier is None else tier[keep]
            n = ts.shape[0]

    brawlers, maps = _Vocab([team_a, team_b], chunk_rows), _Vocab([map_id], chunk_rows)
    if len(brawlers) ** 2 > MAX_PAIR_CELLS:
        raise ValueError(f"{len(brawlers)} distinct brawler ids: too many for dense pair tables")
    k = team_a.shape[1]

    def table(stats: DraftStats, ts_max: int, ts_min: int) -> _Table:
        stats.ts_max = ts_max
        return _Table(stats, ts_min, len(brawlers), len(maps), k)

    common = dict(halflife_days=halflife_days, analysis_start_ts=analysis_start_ts,
                  analysis_era_id=analysis_era_id)
    g = DraftStats(matches=[], **common)
    tables: List[Tuple[Optional[int], _Table]] = [
        (None, table(g, int(ts.max()) if n else 0, int(ts.min()) if n else 0))]
    pos = None
    if tier is not None and n:
        pos = _bracket_positions(tier)
        counts = np.bincount(pos[pos >= 0], minlength=len(BRACKETS))
        for b, count in enumerate(counts.tolist()):
            if count and count >= min_bracket_matches:
                bracket_ts = ts[pos == b]
                stats = DraftStats(matches=[], bracket=BRACKETS[b], fallback=g,
                                   recent_anchor_ts=g.ts_max, **common)
                tables.append((b, table(stats, int(bracket_ts.max()), int(bracket_ts.min()))))
                del bracket_ts

    for start in range(0, n, chunk_rows):
        rows = slice(start, start + chunk_rows)
        ia, ib, mi = brawlers.codes(team_a[rows]), brawlers.codes(team_b[rows]), maps.codes(map_id[rows])
        t, wn = ts[rows], won[rows]
        for b, tab in tables:
            if b is None:
                tab.add(ia, ib, mi, t, wn)
            else:
                sel = pos[rows] == b
                if sel.any():
                    tab.add(ia[sel], ib[sel], mi[sel], t[sel], wn[sel])
    for _, tab in tables:
        tab.finish(brawlers.ids, maps.ids)
    return g, {BRACKETS[b]: tab.stats for b, tab in tables if b is not None}
