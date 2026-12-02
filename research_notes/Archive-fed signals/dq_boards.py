"""Boards and leak-free stats arms for the board-level draft-quality evaluation (DESIGN.md, v2).

A *board* is one lobby-board: the same six players (``lobby_id``, computed by
``build_holdout.prepare``), the same map and mode, and the same two brawler trios. Its label is
the majority winner of its decisive rounds (exact ties dropped). Bans are the union of the
banned ids recorded on its raw rows, with a consistency check across rounds. Its bracket is
``tiers.match_bracket`` of its earliest raw row, and it is blind when that bracket is in
``tiers.BLIND_PICK_BRACKETS``.

Fit boards come from crawler rows in (FIT0, FIT1]. Test boards come from the holdout jsonl files
(already oriented by ``prepare``), joined to raw rows by ``match_key`` for bans and tiers. Holdout
lobbies are embargoed from fit rows and from every stats input.

Stats arms: ``live`` = ``build_bracketed`` over crawler rows (era start .. cutoff, embargoed
lobbies removed), round-tripped through the stats_store payload exactly as production publishes
and loads it; ``merged`` = ``stats_store.merge_stats(live, archive)`` (v2 anchor rule).
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[1]
MAIN = Path("/Users/mitchelltatge/Projects/Brawl Draft")
SCRATCH = Path("/private/tmp/claude-501/-Users-mitchelltatge-Second-Brain/"
               "a58d66f8-e79e-40cf-a9d8-1f4f8910e113/scratchpad")

CRAWLER_ERA = SCRATCH / "eval" / "crawler_era.jsonl"
ARCHIVE_STATS = SCRATCH / "stats_archive_full.json.gz"
HOLDOUT_DIR = MAIN / "data" / "processed" / "post-fix-comparison"
ARCHIVE_BATTLES = MAIN / "data" / "raw" / "ranked-balance-2026-12-01" / "ranked-battles.jsonl.gz"
MODEL_PATH = WORKTREE / "data" / "processed" / "winprob.npz"
OUT_DIR = MAIN / "data" / "processed" / "archive-signals"
BUILD_HOLDOUT = WORKTREE / "research_notes" / "Post-fix model comparison" / "build_holdout.py"
EVALUATE = WORKTREE / "research_notes" / "Post-fix model comparison" / "evaluate.py"

ERA_START = 1794355200            # 2026-11-11 00:00Z
ERA_ID = "2026-11-11"
FIT0 = 1795668913                 # published model's training end = archive ts_max
FIT1 = 1796056424                 # model publication (holdout boundary)
ARCHIVE_GAMES = 11_482_633
MODEL_SHA256 = "f746d4e97e5b0a81f3102fc8549101a72db5640cdd0aebd1bd6e8fed403e498d"

HOLDOUT_FILES = {
    "primary": ("holdout_battles.jsonl", "holdout_sets.jsonl"),
    "supplemental": ("holdout_supplemental_battles.jsonl", "holdout_supplemental_sets.jsonl"),
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- raw rows ------------------------------------------------------------------------------------

_PLAYER_KEYS = ("tag", "brawler_id", "power", "trophies", "banned_brawler_id")


def _slim(raw: dict) -> dict:
    """The fields the boards and DraftStats read (combat stats dropped to save memory)."""
    return {
        "match_key": raw["match_key"], "ts": raw["ts"], "map_id": raw["map_id"],
        "map_name": raw.get("map_name"), "mode": raw["mode"], "a_won": raw.get("a_won"),
        "queue_type": raw.get("queue_type"),
        "team_a": [{k: p.get(k) for k in _PLAYER_KEYS} for p in raw["team_a"]],
        "team_b": [{k: p.get(k) for k in _PLAYER_KEYS} for p in raw["team_b"]],
    }


def read_crawler(path: Path = CRAWLER_ERA) -> List[dict]:
    rows, keys = [], set()
    with open(path) as f:
        for line in f:
            if line.strip():
                r = _slim(json.loads(line))
                if r["match_key"] in keys:
                    raise ValueError(f"duplicate crawler match_key {r['match_key']}")
                keys.add(r["match_key"])
                rows.append(r)
    return rows


def read_archive_battles(path: Path, keys: Set[str]) -> Dict[str, dict]:
    """Raw rows of the archive battle file whose match_key is in ``keys`` (streamed)."""
    out: Dict[str, dict] = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            raw = json.loads(line)
            if raw["match_key"] in keys:
                if raw["match_key"] in out:
                    raise ValueError(f"duplicate archive match_key {raw['match_key']}")
                out[raw["match_key"]] = _slim(raw)
    return out


def lobby_of(raw: dict, bh) -> str:
    """``build_holdout``'s lobby id: digest of the six sorted tags (``prepare`` computes it from
    the two per-team sorted tag tuples concatenated, which sorts to the same list)."""
    return bh.digest(sorted(p["tag"] for p in raw["team_a"] + raw["team_b"]))


def row_bans(raw: dict) -> Tuple[int, ...]:
    return tuple(sorted({int(p["banned_brawler_id"]) for p in raw["team_a"] + raw["team_b"]
                         if p.get("banned_brawler_id") is not None}))


# --- boards --------------------------------------------------------------------------------------

@dataclass
class Board:
    board_id: str
    source: str                  # fit | primary | supplemental
    lobby_id: str
    map_id: int
    mode: str                    # camelCase, as in the rows
    team_a: Tuple[int, int, int]  # sorted ids, prepare orientation
    team_b: Tuple[int, int, int]
    a_won: bool                  # majority label
    a_rounds: int
    rounds: int                  # decisive rounds
    bans: Tuple[int, ...]        # union over the board's raw rows
    bans_recovered: bool
    bans_consistent: bool
    ban_rows: int                # raw rows that recorded bans
    raw_rows: int                # raw rows joined
    tier: Optional[int]
    bracket: Optional[str]
    blind: bool
    ts_first: int
    ts_last: int
    match_keys: Tuple[str, ...]

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> "Board":
        d = dict(d)
        for k in ("team_a", "team_b", "bans", "match_keys"):
            d[k] = tuple(d[k])
        return Board(**d)


def board_key(row: dict) -> tuple:
    return (row["lobby_id"], int(row["map_id"]), row["mode"], tuple(sorted(row["team_a"])),
            tuple(sorted(row["team_b"])))


def _group_boards(source: str, rows: Sequence[dict], raw_by_key: Dict[str, dict],
                  audit: Counter) -> List[Board]:
    """Group prepared (oriented, decisive) rows into lobby-boards; label by majority."""
    from bsdraft.constants import MODE_CAMEL_TO_DISPLAY
    from bsdraft.engine.tiers import BLIND_PICK_BRACKETS, match_bracket, match_tier
    groups: Dict[tuple, List[dict]] = defaultdict(list)
    for r in rows:
        groups[board_key(r)].append(r)
    boards: List[Board] = []
    for key, members in groups.items():
        members.sort(key=lambda r: (r["ts"], r["match_key"]))
        lobby, map_id, mode, ta, tb = key
        audit["boards_grouped"] += 1
        raws = [raw_by_key[r["match_key"]] for r in members if r["match_key"] in raw_by_key]
        tier = match_tier(raws[0]) if raws else None
        bracket = match_bracket(raws[0]) if raws else None
        blind = bracket in BLIND_PICK_BRACKETS
        if len(ta) != 3 or len(tb) != 3 or len(set(ta)) != 3 or len(set(tb)) != 3:
            audit["drop_board_short_team_or_within_team_duplicate"] += 1
            continue
        if set(ta) & set(tb):
            # Blind pick (Diamond and below) does not exclude the enemy's picks, so a mirror pick
            # is legal there. The revealed snake (Mythic+) has unique picks across both teams.
            if not blind:
                audit["drop_board_snake_cross_team_duplicate"] += 1
                continue
            audit["boards_blind_mirror_pick"] += 1
        if mode not in MODE_CAMEL_TO_DISPLAY:
            audit["drop_board_unknown_mode"] += 1
            continue
        a_rounds = sum(bool(r["a_won"]) for r in members)
        n = len(members)
        if 2 * a_rounds == n:
            audit["drop_board_tied_rounds"] += 1
            audit[f"drop_board_tied_rounds_{a_rounds}-{n - a_rounds}"] += 1
            continue
        ban_sets = [row_bans(x) for x in raws]
        recorded = [b for b in ban_sets if b]
        union = tuple(sorted(set().union(*recorded))) if recorded else ()
        consistent = len(set(recorded)) <= 1
        if not consistent:
            audit["boards_inconsistent_bans_across_rounds"] += 1
        if set(union) & set(ta + tb):
            audit["drop_board_pick_in_recovered_bans"] += 1
            continue
        if not raws:
            audit["boards_without_raw_row"] += 1
        bid = hashlib.sha256(json.dumps([source, lobby, map_id, mode, ta, tb]).encode()).hexdigest()[:24]
        boards.append(Board(
            board_id=bid, source=source, lobby_id=lobby, map_id=int(map_id), mode=mode,
            team_a=ta, team_b=tb, a_won=2 * a_rounds > n, a_rounds=a_rounds, rounds=n,
            bans=union, bans_recovered=bool(union), bans_consistent=consistent,
            ban_rows=len(recorded), raw_rows=len(raws), tier=tier, bracket=bracket,
            blind=blind, ts_first=int(members[0]["ts"]),
            ts_last=int(members[-1]["ts"]), match_keys=tuple(r["match_key"] for r in members)))
        audit["boards_kept"] += 1
        audit[f"boards_rounds_{min(n, 4)}{'+' if n >= 4 else ''}"] += 1
    boards.sort(key=lambda b: (b.ts_first, b.board_id))
    return boards


def read_holdout(name: str) -> Tuple[List[dict], List[dict]]:
    battles_f, sets_f = HOLDOUT_FILES[name]
    rd = lambda p: [json.loads(x) for x in open(HOLDOUT_DIR / p) if x.strip()]   # noqa: E731
    return rd(battles_f), rd(sets_f)


def holdout_lobbies_and_keys() -> Tuple[Set[str], Set[str], Dict[str, dict]]:
    """Embargo set (lobby ids in any holdout file), every holdout match key (battle keys and set
    round keys), and per-holdout summaries."""
    lobbies, keys, info = set(), set(), {}
    for name in HOLDOUT_FILES:
        battles, sets = read_holdout(name)
        lob = {r["lobby_id"] for r in battles} | {r["lobby_id"] for r in sets}
        mk = {r["match_key"] for r in battles} | {k for r in sets for k in r["round_keys"]}
        lobbies |= lob
        keys |= mk
        info[name] = {"battles": len(battles), "sets": len(sets), "lobbies": len(lob),
                      "min_ts": min(r["ts"] for r in battles)}
    return lobbies, keys, info


def fit_boards(crawler: Sequence[dict], embargo: Set[str], bh, audit: Counter) -> List[Board]:
    rows = []
    raw_by_key = {}
    for raw in crawler:
        if not (FIT0 < raw["ts"] <= FIT1):
            continue
        audit["fit_window_rows"] += 1
        if raw["a_won"] is None:
            audit["fit_rows_undecided"] += 1
            continue
        if len({p["tag"] for p in raw["team_a"] + raw["team_b"]}) != 6:
            audit["fit_rows_not_six_tags"] += 1
            continue
        row, _board, _mythic = bh.prepare(raw)
        if row["lobby_id"] in embargo:
            audit["fit_rows_embargoed_lobby"] += 1
            continue
        rows.append(row)
        raw_by_key[raw["match_key"]] = raw
    audit["fit_rows_used"] = len(rows)
    return _group_boards("fit", rows, raw_by_key, audit)


def test_boards(name: str, crawler_by_key: Dict[str, dict], audit: Counter) -> List[Board]:
    """Boards from a holdout battles file. Raw rows: crawler rows (primary) or the archive battle
    file (supplemental). Labels keep the holdout orientation."""
    battles, _ = read_holdout(name)
    if name == "primary":
        raw_by_key = {k: crawler_by_key[k] for k in (r["match_key"] for r in battles)
                      if k in crawler_by_key}
    else:
        raw_by_key = read_archive_battles(ARCHIVE_BATTLES, {r["match_key"] for r in battles})
    audit[f"{name}_battles"] = len(battles)
    audit[f"{name}_battles_raw_joined"] = len(raw_by_key)
    rows = [dict(r) for r in battles]
    return _group_boards(name, rows, raw_by_key, audit)


# --- stats arms ----------------------------------------------------------------------------------

def stats_rows(crawler: Sequence[dict], cutoff: int, embargo: Set[str], bh, audit: Counter,
               label: str) -> List[dict]:
    """Crawler rows with ERA_START <= ts <= cutoff whose lobby is not embargoed."""
    out = []
    for raw in crawler:
        if not (ERA_START <= raw["ts"] <= cutoff):
            continue
        audit[f"{label}_rows_in_window"] += 1
        if lobby_of(raw, bh) in embargo:
            audit[f"{label}_rows_embargoed"] += 1
            continue
        out.append(raw)
    audit[f"{label}_rows_used"] = len(out)
    audit[f"{label}_rows_decisive"] = sum(r["a_won"] is not None for r in out)
    return out


def live_payload(rows: Sequence[dict], meta: dict) -> dict:
    """``build_bracketed`` over ``rows`` (era-stamped like production), as the stats_store payload
    production publishes (values rounded to 6 dp by the format)."""
    from bsdraft.engine.stats import build_bracketed
    from bsdraft.engine.stats_store import stats_payload
    g, br = build_bracketed(matches=list(rows), analysis_start_ts=ERA_START, analysis_era_id=ERA_ID)
    # json round trip: exactly what a loader of the gzipped artifact sees
    return json.loads(json.dumps(stats_payload(g, br, meta=meta), separators=(",", ":")))


class Arms:
    """``live`` and ``merged`` (global, {bracket: table}) pairs for one window, built from a live
    payload and the archive artifact. Tables are what production serves: a bracket table when the
    board's bracket has one, else the global table; the data-backed rule reads the global."""

    def __init__(self, live_payload_: dict, archive_path: Path = ARCHIVE_STATS):
        from bsdraft.engine.stats_store import load_payload, load_stats, merge_stats
        self.live = load_payload(live_payload_)
        live_for_merge = load_payload(live_payload_)          # merge_stats mutates its live pair
        archive = load_stats(archive_path)
        self.archive_n = int(archive[0].n)
        self.archive_ts_max = int(archive[0].ts_max)
        self.archive_brackets = {k: int(v.n) for k, v in archive[1].items()}
        self.merged = merge_stats(live_for_merge, archive)
        del archive

    @staticmethod
    def table(pair, bracket: Optional[str]):
        g, br = pair
        return br.get(bracket, g)

    def describe(self) -> dict:
        lg, lb = self.live
        mg, mb = self.merged
        return {
            "live": {"n": int(lg.n), "ts_max": int(lg.ts_max),
                     "brackets": {k: int(v.n) for k, v in sorted(lb.items())}},
            "archive": {"n": self.archive_n, "ts_max": self.archive_ts_max,
                        "brackets": dict(sorted(self.archive_brackets.items()))},
            "merged": {"n": int(mg.n), "ts_max": int(mg.ts_max),
                       "brackets": {k: int(v.n) for k, v in sorted(mb.items())},
                       "stats_sources": getattr(mg, "stats_sources", None),
                       "merge_info": getattr(mg, "merge_info", None)},
        }
