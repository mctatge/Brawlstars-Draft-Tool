"""Empirical draft statistics from collected matches.

Per-map and global brawler win/use rates, pair synergies, and matchup counters, each with
Bayesian (shrink-to-0.5) smoothing so thin samples aren't over-trusted, and exponential
recency weighting so the numbers track the live meta within the active balance era. This is the
robust, interpretable signal the engine fuses with the learned model, and the source of
the "why this pick" explanations and confidence indicators. The raw archive can span older
eras, but callers should pass an explicit ``analysis_start_ts`` for live analysis.

Recency: each match is weighted by ``0.5 ** (age / half_life)``, with age measured from the
newest match in the dataset (deterministic, independent of when the build runs). With the
default ~3-week half-life a month-old game counts about a third of a fresh one, and brawlers
that fall out of rotation after a nerf shed effective sample — and thus confidence — on their
own. This mirrors the recency weighting used to train the win-prob model. Pass
``halflife_days <= 0`` to disable it (uniform weighting), e.g. for backtests.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from contextlib import contextmanager
from itertools import islice
import pickle
from tempfile import TemporaryFile
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from bsdraft.data import reference as R
from bsdraft.data.dataset import iter_matches, recent_matches
from bsdraft.engine import freebrawlers, pick_confidence
from bsdraft.engine.tiers import match_bracket

PRIOR = 20.0                   # pseudo-games at 0.5 used for smoothing
DEFAULT_HALFLIFE_DAYS = 21.0   # matches fade to half weight every ~3 weeks
MIN_BRACKET_MATCHES = 300      # only build a per-bracket table above this many matches
RECENT_WINDOW_DAYS = 3.0       # "is this map in the live rotation right now" horizon
_DAY = 86400.0


@contextmanager
def _match_passes(matches):
    """Replay a source without retaining decoded rows.

    The normal on-disk build reopens the append-only JSONL source. Explicit sequences
    (including the capped recent-match list) need no copy. Other iterables
    spill to an automatically removed temporary file rather than growing a Python list.
    """
    if matches is None:
        yield iter_matches
    elif isinstance(matches, Sequence):
        yield lambda: iter(matches)
    else:
        with TemporaryFile(mode="w+b") as spool:
            for row in matches:
                pickle.dump(row, spool, protocol=pickle.HIGHEST_PROTOCOL)
            end = spool.tell()

            def replay():
                spool.seek(0)
                while spool.tell() < end:
                    yield pickle.load(spool)

            yield replay


@dataclass
class Rate:
    games: float         # effective (recency-weighted) sample size
    winrate: float       # smoothed toward 0.5
    raw_winrate: float
    confidence: float    # games / (games + PRIOR)  in [0, 1)


def _rate(wins: float, games: float, prior: float = PRIOR, prior_rate: float = 0.5) -> Rate:
    """Smooth ``wins/games`` toward ``prior_rate`` (0.5 globally, or the global rate when a
    bracket table backs off)."""
    raw = wins / games if games else prior_rate
    smoothed = (wins + prior * prior_rate) / (games + prior)
    return Rate(games=games, winrate=smoothed, raw_winrate=raw, confidence=games / (games + prior))


def _stats_fields(row: dict) -> dict:
    """Keep only the fields used when materializing archived rows for draft statistics."""
    compact = {key: row.get(key) for key in ("ts", "map_id", "a_won")}
    if compact["a_won"] is None:
        return compact
    for side in ("team_a", "team_b"):
        compact[side] = [{key: player.get(key) for key in ("brawler_id", "power", "trophies")}
                         for player in row.get(side, [])]
    return compact


class DraftStats:
    def __init__(
        self,
        matches: Optional[Iterable[dict]] = None,
        halflife_days: float = DEFAULT_HALFLIFE_DAYS,
        bracket: Optional[str] = None,
        fallback: Optional["DraftStats"] = None,
        recent_anchor_ts: int = 0,
        analysis_start_ts: int = 0,
        analysis_era_id: str = "",
    ):
        self.n = 0
        self.halflife_days = halflife_days
        self.bracket = bracket       # if set, only matches in this rank bracket are counted
        self.fallback = fallback     # rates shrink toward this (global) table when a cell is thin
        # Anchor for the recent window. 0 = this table's own newest match. A bracket table must
        # be handed the DATASET's newest ts instead: a thin bracket's own newest match can be
        # days old, and self-anchoring would report its pre-flip rotation as currently live.
        self.recent_anchor_ts = recent_anchor_ts
        # The raw archive remains available for drift and research, but pre-era rows must not
        # silently influence live map/counter/synergy rates.
        self.analysis_start_ts = int(analysis_start_ts or 0)
        self.analysis_era_id = str(analysis_era_id or "")
        self.ts_max = 0              # newest match ts seen by this table's build (0 = none)
        self.b_games: dict = defaultdict(float)
        self.b_wins: dict = defaultdict(float)
        self.bm_games: dict = defaultdict(float)   # (map_id, brawler)
        self.bm_wins: dict = defaultdict(float)
        self.map_games: dict = defaultdict(float)
        # Raw (unweighted) games per map within RECENT_WINDOW_DAYS of the newest match: the
        # rotation-liveness signal. `map_games` answers "how much does the model know about this
        # map" (slow, 21-day half-life); this answers "is it queueable right now" (a rotation
        # flip empties/fills it within the window). Anchored to the newest match, not the wall
        # clock, so a stalled crawl freezes the live set instead of draining it.
        self.map_games_recent: dict = defaultdict(float)
        self.recent_open_picks: dict[int, dict[int, tuple[int, int]]] = {}
        # Per-brawler power histogram over the free-detection window (raw counts, recent only):
        # the free/"boosted" signal. A free brawler is handed out fully maxed, so its slots are
        # ~100% Power 11 with no levelling tail — see :mod:`bsdraft.engine.freebrawlers`. Filled
        # only within FREE_WINDOW_DAYS of the anchor; `free_brawler_ids` is derived after build.
        self.pw_recent: dict = defaultdict(lambda: defaultdict(float))  # brawler -> {power: count}
        self.free_brawler_ids: frozenset = frozenset()
        self.syn_games: dict = defaultdict(float)  # frozenset{b1, b2}
        self.syn_wins: dict = defaultdict(float)
        self.cnt_games: dict = defaultdict(float)  # (attacker, defender)
        self.cnt_wins: dict = defaultdict(float)
        self._build(matches)

    def _build(self, matches: Optional[Iterable[dict]]) -> None:
        # Establish the final anchor before adding any weights: rescaling an online
        # accumulator changes floating-point sums and recent/free-window boundaries.
        with _match_passes(matches) as replay:
            count = 0
            newest = None
            for r in replay():
                count += 1
                if r.get("a_won") is None:
                    continue
                if self.analysis_start_ts and int(r.get("ts") or 0) < self.analysis_start_ts:
                    continue
                if self.bracket is not None and match_bracket(r) != self.bracket:
                    continue
                ts = int(r.get("ts") or 0)
                newest = ts if newest is None else max(newest, ts)
            self.ts_max = newest if newest is not None else 0
            # Bound pass two to the first-pass prefix if the crawler appends meanwhile.
            for r in islice(replay(), count):
                if r.get("a_won") is None:
                    continue
                if self.analysis_start_ts and int(r.get("ts") or 0) < self.analysis_start_ts:
                    continue
                if self.bracket is not None and match_bracket(r) != self.bracket:
                    continue
                self._add(r)
        self._finish()

    def _add(self, r: dict) -> None:
        ts = int(r.get("ts") or 0)
        w = (0.5 ** ((self.ts_max - ts) / (self.halflife_days * _DAY))
             if self.halflife_days > 0 and self.ts_max > 0 else 1.0)
        anchor = self.recent_anchor_ts or self.ts_max
        recent_min = anchor - RECENT_WINDOW_DAYS * _DAY
        free_min = anchor - freebrawlers.FREE_WINDOW_DAYS * _DAY
        won = r["a_won"]
        a = [p["brawler_id"] for p in r["team_a"]]
        b = [p["brawler_id"] for p in r["team_b"]]
        mid = r.get("map_id")
        self.n += 1
        self.map_games[mid] += w
        if anchor > 0 and ts >= recent_min:  # a timestamp-less row can't claim liveness
            self.map_games_recent[mid] += 1.0
        # Free status is global (a free brawler is free in every bracket), so only the global
        # table accumulates the signal — a thin bracket table would just smear it.
        if self.bracket is None and 0 < anchor < freebrawlers.POWER_INFERENCE_END_TS and ts >= free_min:
            for p in r["team_a"] + r["team_b"]:
                pw = p.get("power")
                if pw is not None:
                    self.pw_recent[p["brawler_id"]][int(pw)] += 1.0
        for team, win in ((a, won), (b, not won)):
            for x in team:
                self.b_games[x] += w
                self.bm_games[(mid, x)] += w
                if win:
                    self.b_wins[x] += w
                    self.bm_wins[(mid, x)] += w
            for i in range(len(team)):
                for j in range(i + 1, len(team)):
                    key = frozenset((team[i], team[j]))
                    self.syn_games[key] += w
                    if win:
                        self.syn_wins[key] += w
        for x in a:
            for y in b:
                self.cnt_games[(x, y)] += w
                self.cnt_games[(y, x)] += w
                if won:
                    self.cnt_wins[(x, y)] += w
                else:
                    self.cnt_wins[(y, x)] += w

    def _finish(self) -> None:
        # Derive the free set from the recent power histogram (global table only; empty otherwise).
        self.free_brawler_ids = freebrawlers.detect_free(self.pw_recent)

    # --- accessors (a bracket table shrinks each rate toward its global fallback) ---
    def brawler_rate(self, brawler_id: int, map_id: Optional[int] = None) -> Rate:
        if map_id is None:
            w, g = self.b_wins[brawler_id], self.b_games[brawler_id]
        else:
            w, g = self.bm_wins[(map_id, brawler_id)], self.bm_games[(map_id, brawler_id)]
        pr = self.fallback.brawler_rate(brawler_id, map_id).winrate if self.fallback else 0.5
        return _rate(w, g, prior_rate=pr)

    def use_rate(self, brawler_id: int, map_id: int) -> float:
        games = self.map_games.get(map_id, 0.0)
        if games:
            return self.bm_games[(map_id, brawler_id)] / games
        return self.fallback.use_rate(brawler_id, map_id) if self.fallback else 0.0

    def synergy(self, b1: int, b2: int) -> Rate:
        key = frozenset((b1, b2))
        pr = self.fallback.synergy(b1, b2).winrate if self.fallback else 0.5
        return _rate(self.syn_wins[key], self.syn_games[key], prior_rate=pr)

    def counter(self, attacker: int, defender: int) -> Rate:
        pr = self.fallback.counter(attacker, defender).winrate if self.fallback else 0.5
        return _rate(self.cnt_wins[(attacker, defender)], self.cnt_games[(attacker, defender)], prior_rate=pr)

    def top_brawlers(self, map_id: Optional[int] = None, n: int = 15, min_games: float = 10) -> List[Tuple[int, Rate]]:
        rows = []
        for brawler_id in R.brawler_index():
            rate = self.brawler_rate(brawler_id, map_id)
            if rate.games >= min_games:
                rows.append((brawler_id, rate))
        rows.sort(key=lambda t: t[1].winrate, reverse=True)
        return rows[:n]


def build_bracketed(
    halflife_days: float = DEFAULT_HALFLIFE_DAYS,
    min_matches: int = MIN_BRACKET_MATCHES,
    matches: Optional[Iterable[dict]] = None,
    max_matches: int = 0,
    analysis_start_ts: int = 0,
    analysis_era_id: str = "",
) -> Tuple["DraftStats", Dict[str, "DraftStats"]]:
    """Build global and per-bracket tables in two streaming passes.

    Memory scales with distinct stat cells, not historical match count. The first pass
    finds each table's decay anchor and bracket eligibility; the second adds each row
    to the global table and its eligible bracket, preserving input/summation order.
    Recent/free windows use the dataset anchor, while decay retains each bracket's
    own anchor. ``max_matches`` retains the existing most-recent-N cap (0 = all). When
    ``analysis_start_ts`` is set, both the cap and the aggregate tables are restricted to that
    inclusive timestamp. This keeps a pre-change archive available without letting stale map
    cells leak into live recommendations.
    """
    if matches is None and max_matches > 0:
        matches = recent_matches(max_matches, min_ts=analysis_start_ts, project=_stats_fields)
    with _match_passes(matches) as replay:
        counts = Counter()
        newest = {}
        total = 0
        for r in replay():
            total += 1
            if r.get("a_won") is None:
                continue
            if analysis_start_ts and int(r.get("ts") or 0) < analysis_start_ts:
                continue
            ts = int(r.get("ts") or 0)
            bk = match_bracket(r)
            for key in (None, bk) if bk else (None,):
                counts[key] += 1
                newest[key] = max(newest.get(key, ts), ts)
        global_stats = DraftStats([], halflife_days=halflife_days,
                                  analysis_start_ts=analysis_start_ts,
                                  analysis_era_id=analysis_era_id)
        global_stats.ts_max = newest.get(None, 0)
        brackets = {
            bk: DraftStats([], halflife_days=halflife_days, bracket=bk,
                           fallback=global_stats, recent_anchor_ts=global_stats.ts_max,
                           analysis_start_ts=analysis_start_ts,
                           analysis_era_id=analysis_era_id)
            for bk, n in counts.items() if bk and n >= min_matches
        }
        for bk, stats in brackets.items():
            stats.ts_max = newest[bk]
        recent = {rank: pick_confidence.RecentDrafts(global_stats.ts_max)
                  for rank in pick_confidence.RANK_WEIGHTS if rank in brackets}
        for r in islice(replay(), total):
            if analysis_start_ts and int(r.get("ts") or 0) < analysis_start_ts:
                continue
            rank = match_bracket(r)
            # A drawn round can still show a valid draft. Never use its result.
            if rank in recent:
                recent[rank].add(r)
            if r.get("a_won") is None:
                continue
            global_stats._add(r)
            bracket_stats = brackets.get(rank)
            if bracket_stats is not None:
                bracket_stats._add(r)
        if recent:
            bids = [b.id for b in R.pickable_brawlers()]
            for rank, drafts in recent.items():
                brackets[rank].recent_open_picks = drafts.counts(bids)
        global_stats._finish()
        for stats in brackets.values():
            stats._finish()
    return global_stats, brackets


def _name(brawler_id: int) -> str:
    idx = {b.id: b.name for b in R.load_brawlers()}
    return idx.get(brawler_id, str(brawler_id))


if __name__ == "__main__":
    stats = DraftStats()
    names = {b.id: b.name for b in R.load_brawlers()}
    map_names = {m.id: (m.name, m.mode) for m in R.load_ranked_maps()}
    print(f"matches: {stats.n}  (recency half-life: {stats.halflife_days:g} days)")

    print("\nGlobal top 10 brawlers (smoothed win-rate):")
    for bid, rt in stats.top_brawlers(n=10, min_games=50):
        print(f"  {names.get(bid, bid):<16} wr={rt.winrate:.3f}  games={rt.games:.0f}")

    busiest = max(stats.map_games, key=stats.map_games.get)
    mname, mmode = map_names.get(busiest, ("?", "?"))
    print(f"\nTop 10 on most-played map: {mname} ({mmode}, {stats.map_games[busiest]:.0f} games):")
    for bid, rt in stats.top_brawlers(map_id=busiest, n=10, min_games=8):
        ur = stats.use_rate(bid, busiest)
        print(f"  {names.get(bid, bid):<16} wr={rt.winrate:.3f}  use={ur:.0%}  games={rt.games:.0f}")
