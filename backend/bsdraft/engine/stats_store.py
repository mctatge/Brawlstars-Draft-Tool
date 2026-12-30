"""Serialize built ``DraftStats`` to a compact artifact, load it back, and merge two of them.

Lets the deployed API **load** precomputed current-balance-era empirical stats instead of
replaying the match history at boot. This originally prevented list-based builds from exhausting
Render's 512 MB free tier. Builders now stream, but replay still takes minutes. The home machine
publishes ``stats.json.gz``; the API syncs and loads it in tens of MB, with the match data never
resident. Era provenance is serialized so an old all-era artifact cannot be mistaken for a live
one. Mirrors the model's publish/load split.

A second, one-off artifact (``stats_archive.json.gz``, the 11.5M-game Ranked archive) is folded
into the live tables at load by :func:`merge_stats`. It is merged on the API side rather than
baked into ``stats.json.gz`` because the home crawler republishes that file every hour, so an
archive-fed upload under that name would be overwritten within the hour.

Format: gzipped JSON. The ``DraftStats`` tables are sparse dicts keyed by ints / int-pairs /
brawler-pairs, which JSON's string keys fit more naturally than a numeric array archive.
"""
from __future__ import annotations

import gzip
import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional, Tuple

from bsdraft.engine import pick_confidence
from bsdraft.engine.stats import _DAY, DraftStats

logger = logging.getLogger(__name__)

FORMAT_VERSION = 2
_DICTS_1 = ("b_games", "b_wins", "map_games")                # int key
# Int-keyed tables absent from artifacts published before they existed: the loader defaults
# them empty instead of raising, so an old artifact stays loadable (empty just means "no
# recent-window signal" and consumers fall back). Same lesson as the singleton-syn-key note
# below — one missing/odd key must never poison the whole load.
_DICTS_1_OPT = ("map_games_recent",)                         # int key, added 2026-08-25
_DICTS_2 = ("bm_games", "bm_wins", "cnt_games", "cnt_wins")  # (int, int) key  -> "a_b"
_DICTS_S = ("syn_games", "syn_wins")                         # frozenset{int,int} -> "a_b" (sorted)
# The recency-weighted sums: two sources on one recency clock combine by plain addition.
# `map_games_recent` (raw games in the last few days = "is this map queueable right now") and the
# free-brawler set are deliberately absent — they describe the present, which only the crawler
# observes, so a merge takes them from the live side alone.
_ADDITIVE = _DICTS_1 + _DICTS_2 + _DICTS_S
# What the format itself writes at the payload top level. Caller ``meta`` never overwrites these:
# a stray "version" or "global" in meta would otherwise corrupt the artifact silently.
_PAYLOAD_KEYS = frozenset({"version", "analysis_start_ts", "analysis_era_id", "global", "brackets"})


class _KeyMemo:
    """Parse each distinct serialized key once per payload and hand back the SAME object.

    ``b_games``/``b_wins``, ``cnt_games``/``cnt_wins`` (and so on) share their key sets, and
    every bracket table repeats the global's keys, so a naive load builds the same tuple or
    frozenset up to twelve times (a frozenset pair alone is ~270 bytes). Sharing them cut a dense
    six-table archive's parse from 59.7 MB to 20.9 MB (tracemalloc, 2026-12-01), which is what
    lets the API hold the parsed archive and the merged tables at once on the 512 MB Render box.
    Keys are immutable, so sharing is invisible to every consumer."""

    __slots__ = ("ints", "pairs", "sets")

    def __init__(self) -> None:
        self.ints: Dict[str, int] = {}
        self.pairs: Dict[str, Tuple[int, int]] = {}
        self.sets: Dict[str, frozenset] = {}

    def int_(self, k: str) -> int:
        v = self.ints.get(k)
        if v is None:
            v = self.ints[k] = int(k)
        return v

    def pair(self, k: str) -> Tuple[int, int]:
        v = self.pairs.get(k)
        if v is None:
            a, b = k.split("_")
            v = self.pairs[k] = (self.int_(a), self.int_(b))
        return v

    def set_(self, k: str) -> frozenset:
        v = self.sets.get(k)
        if v is None:
            # A team that fielded the same brawler twice (a rare battle-log glitch) collapses its
            # pair frozenset to a single element, which serializes without a "_". Parse however
            # many ids are present — exactly what the in-memory build holds — instead of
            # demanding two: one such key once made every artifact load raise, silently dropping
            # the API to the capped 60k rebuild for weeks.
            v = self.sets[k] = frozenset(self.int_(x) for x in k.split("_"))
        return v


def _table_to_dict(s: DraftStats) -> dict:
    out: dict = {
        "n": s.n,
        "halflife_days": s.halflife_days,
        "bracket": s.bracket,
        "analysis_start_ts": getattr(s, "analysis_start_ts", 0),
        "analysis_era_id": getattr(s, "analysis_era_id", ""),
        # Newest game the table was built from — the anchor of its recency weights. A merge needs
        # it to put a second source on the same clock (see merge_stats). 0 = unknown/empty.
        "ts_max": int(getattr(s, "ts_max", 0) or 0),
    }
    for name in _DICTS_1 + _DICTS_1_OPT:
        out[name] = {str(k): round(v, 6) for k, v in getattr(s, name).items()}
    for name in _DICTS_2:
        out[name] = {f"{a}_{b}": round(v, 6) for (a, b), v in getattr(s, name).items()}
    for name in _DICTS_S:
        out[name] = {"_".join(map(str, sorted(fs))): round(v, 6) for fs, v in getattr(s, name).items()}
    # Preserve historical pre-November inferred ids for offline readers of stats artifacts.
    # Live availability comes from the dated Ranked reference.
    out["free_brawler_ids"] = sorted(s.free_brawler_ids)
    if getattr(s, "recent_open_picks", None):
        out["recent_open_picks"] = s.recent_open_picks
    return out


def _dict_to_table(d: dict, fallback=None, memo: Optional[_KeyMemo] = None) -> DraftStats:
    memo = memo or _KeyMemo()
    # Build a blank DraftStats (empty matches -> no build work), then fill its tables.
    s = DraftStats(
        matches=[],
        halflife_days=d["halflife_days"],
        bracket=d.get("bracket"),
        fallback=fallback,
        analysis_start_ts=int(d.get("analysis_start_ts") or 0),
        analysis_era_id=str(d.get("analysis_era_id") or ""),
    )
    s.n = d["n"]
    # Optional: artifacts published before 2026-12 carry no ts_max (0 = unknown).
    s.ts_max = int(d.get("ts_max") or 0)
    # Optional, live-only counts. Archive merge leaves this window untouched.
    if s.bracket in pick_confidence.RANK_WEIGHTS:
        s.recent_open_picks = {
            int(mid): {int(b): (opened, picked) for b, (opened, picked) in counts.items()
                       if type(opened) is int and type(picked) is int and 0 <= picked <= opened}
            for mid, counts in (d.get("recent_open_picks") or {}).items()
        }
    for name in _DICTS_1:
        setattr(s, name, defaultdict(float, {memo.int_(k): v for k, v in d[name].items()}))
    for name in _DICTS_1_OPT:
        setattr(s, name, defaultdict(float, {memo.int_(k): v for k, v in (d.get(name) or {}).items()}))
    for name in _DICTS_2:
        setattr(s, name, defaultdict(float, {memo.pair(k): v for k, v in d[name].items()}))
    for name in _DICTS_S:
        setattr(s, name, defaultdict(float, {memo.set_(k): v for k, v in d[name].items()}))
    # Optional (absent from artifacts published before the free detector existed → empty set).
    s.free_brawler_ids = frozenset(int(x) for x in (d.get("free_brawler_ids") or ()))
    return s


def stats_payload(global_stats: DraftStats, brackets: Dict[str, DraftStats],
                  meta: Optional[dict] = None) -> dict:
    """The artifact as a JSON-ready dict. ``meta`` (e.g. ``{"source": ..., "ts_max": ...}``) is
    written at the payload top level for provenance; it can add keys but never overwrite the
    format's own (a colliding key is skipped with a warning), so a caller's meta cannot break a
    v2 reader."""
    payload = {
        "version": FORMAT_VERSION,
        "analysis_start_ts": getattr(global_stats, "analysis_start_ts", 0),
        "analysis_era_id": getattr(global_stats, "analysis_era_id", ""),
        "global": _table_to_dict(global_stats),
        "brackets": {name: _table_to_dict(s) for name, s in brackets.items()},
    }
    for key, value in (meta or {}).items():
        if key in payload:
            logger.warning("stats meta key %r collides with the artifact format; keeping the "
                           "format's value", key)
            continue
        payload[key] = value
    return payload


def payload_meta(payload: dict) -> dict:
    """The caller-supplied provenance keys of a payload — everything but the format's own."""
    return {k: v for k, v in payload.items() if k not in _PAYLOAD_KEYS}


def load_payload(payload: dict) -> Tuple[DraftStats, Dict[str, DraftStats]]:
    """``(global_stats, {bracket: stats})`` from a payload dict. The global table also carries the
    payload's provenance keys as ``artifact_meta`` (``{}`` when there are none)."""
    global_dict = dict(payload["global"])
    # Accept artifacts written during the metadata transition where provenance lived only at
    # payload level. Truly old artifacts remain identifiable as all-era (0 / "") and are
    # rejected by the live API when a current era is configured.
    global_dict.setdefault("analysis_start_ts", payload.get("analysis_start_ts", 0))
    global_dict.setdefault("analysis_era_id", payload.get("analysis_era_id", ""))
    # Same idea for the newest-game stamp: a builder that fills tables directly (the vectorized
    # archive exporter) may record it only as top-level meta, leaving the table's own at 0.
    if not global_dict.get("ts_max"):
        global_dict["ts_max"] = payload.get("ts_max") or 0
    memo = _KeyMemo()
    g = _dict_to_table(global_dict, memo=memo)
    br = {name: _dict_to_table(d, fallback=g, memo=memo)
          for name, d in payload.get("brackets", {}).items()}
    g.artifact_meta = payload_meta(payload)
    return g, br


def save_stats(global_stats: DraftStats, brackets: Dict[str, DraftStats], path,
               meta: Optional[dict] = None) -> Path:
    """Write the global + per-bracket tables to ``path`` (gzipped JSON if it ends in ``.gz``).
    ``meta`` adds top-level provenance keys (see :func:`stats_payload`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(stats_payload(global_stats, brackets, meta=meta),
                      separators=(",", ":")).encode("utf-8")
    if path.suffix == ".gz":
        with gzip.open(path, "wb", compresslevel=6) as fh:
            fh.write(data)
    else:
        path.write_bytes(data)
    return path


def load_stats(path) -> Tuple[DraftStats, Dict[str, DraftStats]]:
    """Load ``(global_stats, {bracket: stats})`` from a (optionally gzipped) JSON artifact."""
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return load_payload(json.loads(raw))


# --- merging a second source (the Ranked archive) into the live tables ----------------------

StatsPair = Tuple[DraftStats, Dict[str, DraftStats]]


def _require_mergeable(live: DraftStats, archive: DraftStats) -> None:
    """Refuse to add tables that were not built on the same window and recency clock: summing a
    stale-era archive into current-era stats would quietly resurrect the pre-patch meta the era
    cutoff exists to drop, and a different half-life puts the two weight scales out of step."""
    checks = (
        ("analysis_era_id", str(getattr(live, "analysis_era_id", "") or ""),
         str(getattr(archive, "analysis_era_id", "") or "")),
        ("analysis_start_ts", int(getattr(live, "analysis_start_ts", 0) or 0),
         int(getattr(archive, "analysis_start_ts", 0) or 0)),
        ("halflife_days", float(live.halflife_days), float(archive.halflife_days)),
    )
    for name, ours, theirs in checks:
        if ours != theirs:
            raise ValueError(f"cannot merge stats: {name} differs (live {ours!r}, archive {theirs!r})")


def _require_finite_counts(table: DraftStats, label: str) -> None:
    """Every archive cell must be a finite, non-negative number BEFORE the merge touches the live
    tables: a NaN would poison every rate it reaches, and a bad cell found halfway through the
    adds would leave the live tables half-merged when the caller falls back to serving them."""
    for name in _ADDITIVE:
        for v in getattr(table, name).values():
            if not (isinstance(v, (int, float)) and math.isfinite(v) and v >= 0):
                raise ValueError(f"cannot merge stats: {label} {name} holds {v!r}")


def _add_scaled(dst: DraftStats, src: DraftStats, factor: float) -> None:
    """``dst += src * factor`` over every additive table, in place on ``dst``; ``src`` is only
    read. Keys new to ``dst`` reuse ``src``'s (immutable) key objects rather than copying them."""
    for name in _ADDITIVE:
        out = getattr(dst, name)
        for k, v in getattr(src, name).items():
            out[k] = out.get(k, 0.0) + v * factor
    dst.n += src.n
    dst.ts_max = max(int(dst.ts_max or 0), int(src.ts_max or 0))


def _scaled_copy(src: DraftStats, factor: float) -> DraftStats:
    """A new table holding ``src * factor`` — for a bracket only the archive has, which must not
    be served (or later mutated) as the cached archive object itself. Its recent-window table and
    free set stay empty: those come from the live side only, which has nothing for this bracket."""
    t = DraftStats(
        matches=[],
        halflife_days=src.halflife_days,
        bracket=src.bracket,
        analysis_start_ts=getattr(src, "analysis_start_ts", 0),
        analysis_era_id=getattr(src, "analysis_era_id", ""),
    )
    t.n = src.n
    t.ts_max = int(src.ts_max or 0)
    for name in _ADDITIVE:
        setattr(t, name, defaultdict(float, {k: v * factor for k, v in getattr(src, name).items()}))
    return t


def archive_factor(live_ts_max: int, archive_ts_max: int, halflife_days: float) -> float:
    """The weight that puts one archive table on its live counterpart's recency clock.

    Each source weighted its games ``0.5 ** ((own_newest - ts) / half_life)``, anchored at that
    table's own newest game (its ``ts_max``). Multiplying an archive table by
    ``0.5 ** ((max(live_ts_max, archive_ts_max) - archive_ts_max) / half_life)`` turns that into
    ``0.5 ** ((live_ts_max - ts) / half_life)``: exactly the weight one build over both sources
    gives the same game. The anchor is clamped to at least ``archive_ts_max``, so the archive is
    never weighted UP.

    Only the two stamps enter: never a file time or the wall clock, so the same two artifacts
    merge to the same tables on every restart (DESIGN.md, v2 merge anchor). Factor 1 when the live
    table has no ``ts_max`` (artifacts published before 2026-12 have none): there is no live clock
    to discount to, so the archive keeps its own. Factor 1 also when ``halflife_days <= 0``
    (uniform weighting, as in :class:`DraftStats`)."""
    live_ts_max, archive_ts_max = int(live_ts_max or 0), int(archive_ts_max or 0)
    if halflife_days <= 0 or live_ts_max <= 0:
        return 1.0
    if archive_ts_max <= 0:
        # Without the archive's newest game there is no defined age to discount by: the formula
        # would date the archive to 1970 and silently zero it.
        raise ValueError("cannot merge stats: archive has no ts_max to anchor its recency weights")
    return 0.5 ** ((max(live_ts_max, archive_ts_max) - archive_ts_max) / (halflife_days * _DAY))


def _table_factor(label: str, live_t: DraftStats, archive_t: DraftStats,
                  halflife_days: float) -> float:
    """:func:`archive_factor` for one table pair, naming the table when its stamp is missing."""
    try:
        return archive_factor(live_t.ts_max, archive_t.ts_max, halflife_days)
    except ValueError as e:
        raise ValueError(f"{e} ({label})") from None


def merge_stats(live: StatsPair, archive: StatsPair) -> StatsPair:
    """Fold ``archive`` into ``live`` and return the merged ``(global, {bracket: stats})``.

    * Every additive table ``t``: ``live_t + archive_t * factor_t``, where ``factor_t`` is
      :func:`archive_factor` of that table pair's own ``ts_max`` stamps, because each table was
      weighted from its own newest game. A bracket only the archive has takes the GLOBAL table's
      factor (it has no live clock of its own). A bracket only live has is left as it is.
    * The factors depend on the two pairs alone (no file time, no wall clock), so the same two
      artifacts give the same merged tables on every restart.
    * ``n`` is the sum of both sources (it drives the site's MATCHES counter); each merged table's
      newest-game stamp is the later of the two.
    * ``map_games_recent`` and ``free_brawler_ids`` come from live only.
    * Brackets are merged by name; a bracket present in only one source is still served. Every
      merged bracket backs off to the MERGED global table.
    * The merged global records ``stats_sources = {"live": n, "archive": n}`` and ``merge_info``:
      the global ``archive_factor`` (what /api/health reports), both global ``ts_max`` stamps, and
      the factor each archive bracket was added with (``bracket_factors``).

    Raises ``ValueError`` (before touching anything) when the two were built for a different era
    window or half-life, an archive table holds a non-finite cell, or an archive table whose
    factor needs its ``ts_max`` has none. The live tables are updated IN PLACE — pass a freshly
    loaded pair, never one being served — which saves holding a third copy of the dense tables in
    memory. The archive pair is only read, so a cached parse can be merged into every hourly live
    reload."""
    live_g, live_br = live
    arch_g, arch_br = archive
    if live_g is arch_g or any(live_br.get(k) is t for k, t in arch_br.items()):
        raise ValueError("cannot merge stats: live and archive are the same objects")
    _require_mergeable(live_g, arch_g)
    for label, table in (("global", arch_g), *((f"bracket {k}", t) for k, t in arch_br.items())):
        _require_finite_counts(table, f"archive {label}")
    # Every factor (and every missing-stamp refusal) is settled before any table is touched.
    half = float(live_g.halflife_days)
    global_factor = _table_factor("global", live_g, arch_g, half)
    factors = {name: (_table_factor(f"bracket {name}", live_br[name], t, half)
                      if name in live_br else global_factor)
               for name, t in arch_br.items()}

    sources = {"live": int(live_g.n), "archive": int(arch_g.n)}
    info = {"archive_factor": global_factor,
            "live_ts_max": int(live_g.ts_max or 0), "archive_ts_max": int(arch_g.ts_max or 0),
            "bracket_factors": dict(factors)}
    # Ranked debut detection needs only the original crawler counts, even after a merge.
    live_g.live_b_games = dict(live_g.b_games)
    _add_scaled(live_g, arch_g, global_factor)
    merged_br: Dict[str, DraftStats] = {}
    for name in list(live_br) + [k for k in arch_br if k not in live_br]:
        ours, theirs = live_br.get(name), arch_br.get(name)
        if ours is None:
            table = _scaled_copy(theirs, factors[name])
        else:
            table = ours
            if theirs is not None:
                _add_scaled(table, theirs, factors[name])
        table.fallback = live_g
        merged_br[name] = table
    live_g.stats_sources = sources
    live_g.merge_info = info
    return live_g, merged_br
