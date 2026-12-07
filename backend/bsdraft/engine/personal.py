"""One player's *personal* win rates, derived from collected matches.

Where ``DraftStats`` is the population meta, this is the same idea narrowed to a single
player and scored from *their* perspective: how often does *this* tag win with a given
brawler. Each match already records all six ``player_tags`` plus every player's
``tag``/``brawler_id`` and an absolute ``a_won`` (see :mod:`bsdraft.collect.match`), so
nothing new has to be collected — we just filter the dataset to matches the player appears
in and flip the label to their side.

A tiny sample stays honest through **Bayesian shrinkage** toward the population rate for
the brawler on the map being drafted, with a prior strength (:data:`PERSONAL_PRIOR`) fitted
out of sample rather than borrowed from the population tables. The player's record is pooled
across maps: a per-map personal split was measured to add nothing, and shrinking it toward an
all-maps record that already contains the same games counted them twice.

Matches are recency-weighted with the same half-life as the empirical stats, so the
number tracks the player's *current* form. Duplicate copies of one game (the crawler
stores it once per crawled participant) are de-duplicated by ``match_key``.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional

from bsdraft.collect.client import normalize_tag
from bsdraft.collect.match import parse_match
from bsdraft.data.tagindex import iter_tag_matches
from bsdraft.engine.stats import DEFAULT_HALFLIFE_DAYS, DraftStats, Rate, _rate, _DAY

# Pseudo-games at the population rate that a player's own record on a brawler is shrunk toward.
# Fitted, not assumed: `backend/scripts/calibrate_personal_prior.py` splits every (player, brawler)
# record by alternate calendar days — so one Ranked set's games, which share a matchup and agree
# ~60% of the time, never land in both halves — and picks the prior that best predicts one half from
# the other. On the 2026-11-11 era (244k matches, 21.9k records with games in both halves) the loss
# bottoms out at 50 (bootstrap K* 40/50/60 at 5/50/95%); the population tables' PRIOR=20 predicted
# *worse than ignoring personal history*, and a per-map split shrunk toward the all-maps record (the
# old design) was worse still. Measured spread of true per-player brawler rates: tau ~ 6-10 points.
# A first-ever 2-0 on a 55% brawler now moves its rate +1.7 points; the map split, counting those
# two games at both levels, moved it +7.8.
# See docs/readiness.md#personal-history. Re-run the script after a big change in data volume.
PERSONAL_PRIOR = 50.0


class PersonalStats:
    """Per-brawler win rates for a single player tag, pooled across maps."""

    def __init__(
        self,
        tag: str,
        matches: Iterable[dict],
        fallback: Optional[DraftStats] = None,
        halflife_days: float = DEFAULT_HALFLIFE_DAYS,
        analysis_start_ts: int = 0,
    ):
        self.tag = normalize_tag(tag)
        self.fallback = fallback     # rates shrink toward this (global/bracket) table
        self.analysis_start_ts = int(analysis_start_ts or 0)
        self.n = 0                   # de-duplicated matches this player appears in
        self.b_games: dict = defaultdict(float)
        self.b_wins: dict = defaultdict(float)
        self._build(matches, halflife_days)

    def _build(self, matches: Iterable[dict], halflife_days: float) -> None:
        # Keep only labeled matches the player actually played, de-duped by match_key
        # (the same game is stored once per crawled participant — counting every copy
        # would inflate and bias the player's record toward heavily-crawled lobbies).
        rows: List[dict] = []
        seen: set = set()
        for r in matches:
            if self.analysis_start_ts and int(r.get("ts") or 0) < self.analysis_start_ts:
                continue
            if r.get("a_won") is None:
                continue
            if self.tag not in set(r.get("player_tags") or []):
                continue
            key = r.get("match_key")
            if key is not None:
                if key in seen:
                    continue
                seen.add(key)
            rows.append(r)

        for r, w in zip(rows, self._recency_weights(rows, halflife_days)):
            on_a = self.tag in {p["tag"] for p in r["team_a"]}
            team = r["team_a"] if on_a else r["team_b"]
            won = r["a_won"] if on_a else (not r["a_won"])
            bid = next((p["brawler_id"] for p in team if p["tag"] == self.tag), None)
            if bid is None:
                continue
            self.n += 1
            self.b_games[bid] += w
            if won:
                self.b_wins[bid] += w

    @staticmethod
    def _recency_weights(rows: List[dict], halflife_days: float) -> List[float]:
        """``0.5 ** (age / half_life)`` per match, age from the player's newest game."""
        if halflife_days <= 0:
            return [1.0] * len(rows)
        tss = [int(r.get("ts") or 0) for r in rows]
        tmax = max(tss, default=0)
        if tmax <= 0:
            return [1.0] * len(rows)
        half = halflife_days * _DAY
        return [0.5 ** ((tmax - ts) / half) for ts in tss]

    def games_on(self, brawler_id: int) -> float:
        """Effective (recency-weighted) games this player has on a brawler. 0 = never
        played it, so callers can omit a personal signal rather than echo the prior."""
        return self.b_games.get(brawler_id, 0.0)

    def brawler_rate(self, brawler_id: int, map_id: Optional[int] = None) -> Rate:
        """Smoothed personal win rate on a brawler, shrunk with :data:`PERSONAL_PRIOR` toward
        :meth:`baseline_rate` — the population rate on ``map_id`` (or overall). ``map_id`` picks
        that anchor only; the player's record itself is pooled across maps. The returned
        ``Rate.games`` is the player's *own* effective sample (0 when unplayed), not the prior's —
        so confidence reflects how much we actually know about this player."""
        w = self.b_wins.get(brawler_id, 0.0)
        g = self.b_games.get(brawler_id, 0.0)
        return _rate(w, g, prior=PERSONAL_PRIOR, prior_rate=self.baseline_rate(brawler_id, map_id))

    def baseline_rate(self, brawler_id: int, map_id: Optional[int] = None) -> float:
        """The *population* rate this player's record is measured against — what
        :meth:`brawler_rate` converges to when they have never played the brawler.

        Exposed so a caller can take a clean ``personal - baseline`` difference. Subtracting some
        other table's rate instead would conflate the player's edge with the gap between two
        populations: personal stats fall back to the GLOBAL table while a pick is scored against
        the rank-BRACKET table, so those two numbers are not the same quantity."""
        if self.fallback is None:
            return 0.5
        return self.fallback.brawler_rate(brawler_id, map_id).winrate

    def overall_rate(self) -> Rate:
        """This player's win rate across every brawler, smoothed toward 0.5.

        0.5 is the correct anchor rather than a population average: ranked 3v3 is symmetric, so the
        population wins exactly half its games by construction.

        For DISPLAY — it belongs in a column header, stated once. It deliberately does not enter
        the pick score: being a per-player constant it shifts every candidate identically, so it
        cannot reorder a list, and folding it in only moves the level (on a 40%-overall account it
        added ~5.5 points to every row). See the history-edge block in ``engine/scoring.py``."""
        wins = sum(self.b_wins.values())
        games = sum(self.b_games.values())
        return _rate(wins, games, prior_rate=0.5)


def matches_from_battlelog(battles: Iterable[dict], tag: str) -> List[dict]:
    """Normalize a live battle log into Match dicts (ranked 3v3 only), shaped exactly like
    the stored dataset rows so they merge by ``match_key``. Used to augment the dataset
    with a player's freshest games when an API key is available (local/home only)."""
    from dataclasses import asdict

    out: List[dict] = []
    for entry in battles:
        m = parse_match(entry, tag)
        if m is not None:
            out.append(asdict(m))
    return out


def build_personal_stats(
    tag: str,
    fallback: Optional[DraftStats] = None,
    extra_matches: Optional[Iterable[dict]] = None,
    halflife_days: float = DEFAULT_HALFLIFE_DAYS,
    analysis_start_ts: int = 0,
) -> Optional[PersonalStats]:
    """Build personal stats for ``tag`` from the synced dataset, optionally augmented with
    freshly-fetched matches (e.g. a live battle log). Returns ``None`` when the player has
    no labeled games anywhere, so callers can cleanly skip personalization."""
    tag_n = normalize_tag(tag)
    if not tag_n:
        return None
    # Stream-filter to just this player's games (bounded memory) instead of materializing the
    # whole dataset — PersonalStats only ever uses matches the tag appears in. The raw-substring
    # prefilter (contains=tag_n) skips json.loads on every line the tag doesn't appear in; the
    # exact membership check then drops the rare line where tag_n is only a substring.
    # iter_tag_matches reads just this tag's lines through the in-process tag index (or, until
    # it is built, scans from the era start); either way a superset, so the checks below stay.
    rows = [
        r for r in iter_tag_matches(tag_n, analysis_start_ts)
        if (not analysis_start_ts or int(r.get("ts") or 0) >= analysis_start_ts)
        and tag_n in (r.get("player_tags") or ())
    ]
    if extra_matches:
        rows.extend(extra_matches)
    ps = PersonalStats(
        tag_n,
        rows,
        fallback=fallback,
        halflife_days=halflife_days,
        analysis_start_ts=analysis_start_ts,
    )
    return ps if ps.n > 0 else None
