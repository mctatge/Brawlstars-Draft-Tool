"""Expand the pinned Ranked set archive into per-game arrays for the draft-stats build.

The archive (``data/raw/ranked-balance-2026-12-01/``) holds ~5M solo Ranked *set* records: both
teams' final brawlers, the map, every player's ``*_elo`` tier and a game-by-game ``record`` such
as ``T1-D-T2-T1``. The draft-stats tables count single games, so each set is expanded to one row
per decisive game with exactly the rules the November model comparison trained on
(``research_notes/Post-fix model comparison/prepare_games.py`` and ``prepare_sets.py``), so the
stats and the challenger model see the same 11.5M games:

* ``record`` is read first-to-two (:func:`record_label`): a set counts only when a side reaches
  its second win on the record's last token. Each non-draw token is one game; draws are dropped.
* A lone ``T1``/``T2`` is a whole set only in the one-game low tiers, so it is kept only when
  all six ``*_elo`` are 1-12. Anywhere higher it is a fragment of a longer set and is dropped.
* The provider dedupes on (time, map, star player); a set seen from two perspectives can still
  repeat. Identity is (final-game ts, the six player tags unordered); the first valid copy wins.
* Window: ``min_ts <= ts`` (the balance-era start) and, for evaluation builds, ``ts <= max_ts``.

Every game inherits its set's final-game timestamp. Its tier is ``int(median)`` of the six
``*_elo`` (``tiers.match_tier``'s rule) when all six are Ranked tiers 1-22, else 0 (unknown).

Ids are OFFICIAL (``16000xxx`` brawlers, ``15000xxx`` maps), the space ``DraftStats`` and the API
use. Brawlers resolve by canonical name (``8-BIT`` -> ``8Bit``). Maps cannot: the catalog reuses a
name across reworked ids (seven ``Hard Rock Mine`` ids), so the archive's own official battle logs
decide which id each name meant, using only battles up to the archive's newest set.

Memory: per-row Python dicts for 11.5M games would need ~17 GB. Everything here is vectorized
per parquet batch: each distinct name or record string is decoded once, broadcast with numpy,
and games are emitted with ``np.repeat``. pyarrow is imported inside the functions because it is a
home-build dependency (``requirements.txt``), absent from the deployed API's serve requirements.
"""
from __future__ import annotations

import gzip
import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from bsdraft.constants import MODE_CAMEL_TO_DISPLAY, RANKED_MODES
from bsdraft.data import reference as R
from bsdraft.data.balance_eras import current_balance_era

SETS_DIRNAME = "ranked-sets"
BATTLES_FILENAME = "ranked-battles.jsonl.gz"
SLOTS = tuple(f"t{side}_b{slot}" for side in (1, 2) for slot in range(3))
COLUMNS = (("battle_time", "map", "mode", "record")
           + tuple(f"{s}_{k}" for k in ("name", "elo", "tag") for s in SLOTS))
LOW_TIER_MAX = 12          # all six at or below Diamond III: the tiers where one game is a set
MAX_TIER = 22              # Pro, the top of the 1-22 ladder (tiers.py)
MAX_GAMES_PER_SET = 3      # first to two: at most three decisive games
DEFAULT_BATCH_ROWS = 65536


@dataclass
class ArchiveGames:
    """One row per decisive game, in archive order (set by set, rounds in record order)."""
    team_a: np.ndarray       # (N, 3) int64 official brawler ids, the archive's t1 slots
    team_b: np.ndarray       # (N, 3) int64 official brawler ids, t2 slots
    map_id: np.ndarray       # (N,) int64 official map id
    ts: np.ndarray           # (N,) int64 epoch seconds of the set's final game
    a_won: np.ndarray        # (N,) bool: team_a (t1) won this game
    tier: np.ndarray         # (N,) int16 median Ranked tier 1-22, 0 = unknown
    audit: Counter = field(default_factory=Counter)
    map_name_ids: Dict[str, int] = field(default_factory=dict)
    archive_last_ts: int = 0  # newest set in the files, whatever the window (map-lookup cutoff)

    def __len__(self) -> int:
        return int(self.ts.shape[0])


def canonical(name: str) -> str:
    """Upper-case alphanumerics only. The archive writes ``8-BIT`` and ``MR. P`` where the
    catalog has ``8-Bit`` and ``Mr. P``."""
    return re.sub("[^A-Z0-9]", "", name.upper())


def record_label(record: str) -> int:
    """1/0 = team 1 won/lost a decided first-to-two set, 3/2 = a lone ``T1``/``T2`` game, -1 =
    unusable. Only a set whose last token gives a side its second win is decided: a record that
    keeps going after that point is malformed. Verbatim ``prepare_sets.record_label``."""
    tokens = record.split("-")
    if len(tokens) == 1 and record in ("T1", "T2"):
        return 3 if record == "T1" else 2
    wins: Counter = Counter()
    for i, token in enumerate(tokens):
        if token not in ("T1", "T2", "D"):
            return -1
        if token != "D":
            wins[token] += 1
        if wins[token] == 2:
            return int(token == "T1") if i == len(tokens) - 1 else -1
    return -1


def game_winners(record: str) -> Optional[List[int]]:
    """Per-game winners (1 = team 1) for a usable record, draws dropped, else ``None``."""
    label = record_label(record)
    if label < 0:
        return None
    if label >= 2:
        return [label - 2]
    return [int(t == "T1") for t in record.split("-") if t != "D"]


def _battle_cutoff(last_ts: int) -> str:
    """``battle_time``'s ``YYYYMMDDTHHMMSS`` prefix for an epoch second; fixed width, so string
    order is time order (``prepare_sets`` compared the raw strings the same way)."""
    return time.strftime("%Y%m%dT%H%M%S", time.gmtime(int(last_ts)))


def map_name_ids(battles_path: Path, last_ts: int) -> Dict[str, int]:
    """Archive map name -> official map id, from the archive's official battle logs.

    The catalog alone cannot answer this: it reuses a name across reworked maps, and only a log
    from the archive's own period says which id that name meant then. Battles after ``last_ts``
    (the newest set) are ignored, since a later rotation can bring back another map under a
    name. Each battle must agree with the catalog on name and mode, and each name must resolve to
    exactly one id. Mirrors ``prepare_sets.map_lookup`` with the raised errors made explicit."""
    ranked = {m.id: m for m in R.load_ranked_maps()}
    cutoff = _battle_cutoff(last_ts)
    by_name: Dict[str, Set[int]] = defaultdict(set)
    with gzip.open(battles_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row["battle_time"][:15] > cutoff:
                continue
            game_map = ranked.get(row["map_id"])
            if game_map is None:
                raise ValueError(f"battle {row.get('match_key')} has map id {row['map_id']}, "
                                 "which is not a Ranked map in the reference catalog")
            if canonical(game_map.name) != canonical(row["map_name"]):
                raise ValueError(f"battle {row.get('match_key')}: map {row['map_id']} is "
                                 f"{game_map.name!r} in the catalog but {row['map_name']!r} in the log")
            if game_map.mode != MODE_CAMEL_TO_DISPLAY.get(row["mode"]):
                raise ValueError(f"battle {row.get('match_key')}: mode {row['mode']!r} does not "
                                 f"match the catalog mode {game_map.mode!r} of map {row['map_id']}")
            by_name[row["map_name"]].add(game_map.id)
    ambiguous = {name: sorted(ids) for name, ids in by_name.items() if len(ids) != 1}
    if ambiguous:
        raise ValueError(f"ambiguous Ranked map name(s) in the official logs: {ambiguous}")
    return {name: next(iter(ids)) for name, ids in by_name.items()}


def _decode(arr, fn, dtype) -> np.ndarray:
    """``fn`` applied once per distinct string of ``arr``, broadcast back to every row."""
    enc = arr.dictionary_encode()
    lut = np.array([fn(v) for v in enc.dictionary.to_pylist()], dtype=dtype)
    return lut[enc.indices.to_numpy(zero_copy_only=False)]


class _RecordTable:
    """Decoded ``record`` strings: games per set, single-game flag and per-game winners.

    A season has a few dozen distinct records, so each is parsed once (cached across batches)
    and every row then indexes small numpy lookup tables."""

    def __init__(self) -> None:
        self._cache: Dict[str, Tuple[int, ...]] = {}

    def winners(self, record: str) -> Tuple[int, ...]:
        got = self._cache.get(record)
        if got is None:
            got = self._cache[record] = tuple(game_winners(record) or ())
        return got

    def batch(self, arr) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(code, n_games, single, winner)`` for a batch's record column: per-row dictionary
        codes plus per-code games (0 = unusable), single-game flag and (codes, 3) winners."""
        enc = arr.dictionary_encode()
        records = enc.dictionary.to_pylist()
        n_games = np.zeros(len(records), dtype=np.int64)
        single = np.zeros(len(records), dtype=bool)
        winner = np.zeros((len(records), MAX_GAMES_PER_SET), dtype=np.int8)
        for i, rec in enumerate(records):
            games = self.winners(rec)
            n_games[i] = len(games)
            single[i] = record_label(rec) >= 2
            winner[i, :len(games)] = games
        return enc.indices.to_numpy(zero_copy_only=False), n_games, single, winner


def _set_ts(pa, pc, column) -> np.ndarray:
    """Epoch seconds of ``YYYYMMDDTHHMMSS.fffZ`` strings (fraction dropped, as prepare_games)."""
    return (pc.strptime(pc.utf8_slice_codeunits(column, 0, 15), format="%Y%m%dT%H%M%S", unit="s")
            .cast(pa.int64()).to_numpy())


class _Deduper:
    """First valid copy of each (final-game ts, six tags unordered) across the whole archive.

    Rows are time-sorted, so a duplicate can only share a timestamp with its original. Inside
    a batch the six tags are dictionary-coded and sorted per row, which identifies the
    unordered six without materializing strings. Codes are batch-local, so the one timestamp
    group a batch boundary can split is carried over as sorted tag tuples."""

    def __init__(self) -> None:
        self.carry_ts: Optional[int] = None
        self.carry_keys: Set[Tuple[str, ...]] = set()

    def duplicates(self, pa, batch, ts: np.ndarray, cand: np.ndarray, kept_last_ts: int) -> np.ndarray:
        """Mask of the ``cand`` rows that repeat an earlier candidate. ``kept_last_ts`` is the
        batch's newest in-window timestamp, whose group may continue in the next batch.

        Only candidates (decided, in-window rows) are ever remembered, as in prepare_games: an
        unusable first copy does not shadow a usable second one."""
        n = len(ts)
        dup = np.zeros(n, dtype=bool)
        fresh: Set[Tuple[str, ...]] = set()
        rows = np.flatnonzero(cand)
        if rows.size:
            tags = pa.concat_arrays([batch.column(s + "_tag") for s in SLOTS]).dictionary_encode()
            codes = tags.indices.to_numpy(zero_copy_only=False).reshape(len(SLOTS), n).T

            def tag_key(i: int) -> Tuple[str, ...]:
                return tuple(sorted(tags.dictionary.take(pa.array(codes[i])).to_pylist()))

            key = np.column_stack([ts[rows], np.sort(codes[rows], axis=1)])
            _, first = np.unique(key, axis=0, return_index=True)   # stable: the first copy
            repeat = np.ones(rows.size, dtype=bool)
            repeat[first] = False
            dup[rows[repeat]] = True
            if self.carry_keys:
                for i in rows[~repeat & (ts[rows] == self.carry_ts)]:
                    dup[i] = tag_key(i) in self.carry_keys
            fresh = {tag_key(i) for i in np.flatnonzero(cand & ~dup & (ts == kept_last_ts))}
        if kept_last_ts == self.carry_ts:
            self.carry_keys |= fresh
        else:
            self.carry_ts, self.carry_keys = kept_last_ts, fresh
        return dup


def load_games(
    archive_dir: Path,
    *,
    min_ts: Optional[int] = None,
    max_ts: Optional[int] = None,
    batch_rows: int = DEFAULT_BATCH_ROWS,
) -> ArchiveGames:
    """Expand ``archive_dir/ranked-sets/*.parquet`` into per-game arrays (see module doc).

    ``min_ts`` defaults to the current balance era's start (0 disables it); ``max_ts`` is an
    inclusive cutoff for evaluation builds that must stop at a timestamp. Map names resolve
    through ``archive_dir/ranked-battles.jsonl.gz`` up to the archive's newest set whatever the
    window, so a cutoff never changes which id a map name means. Raises ``ValueError`` on what
    the research encoders also refused: nulls, unsorted input, unknown brawler/map/mode names."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    archive_dir = Path(archive_dir)
    set_paths = sorted((archive_dir / SETS_DIRNAME).glob("*.parquet"))
    battles_path = archive_dir / BATTLES_FILENAME
    if not set_paths:
        raise FileNotFoundError(f"no set files at {archive_dir / SETS_DIRNAME}/*.parquet")
    if not battles_path.exists():
        raise FileNotFoundError(f"no official battle log at {battles_path}")
    if min_ts is None:
        era = current_balance_era()
        min_ts = era.start_ts if era else 0

    brawlers = R.load_brawlers()
    brawler_code = {canonical(b.name): i + 1 for i, b in enumerate(brawlers)}   # 0 = unknown
    code_to_brawler = np.array([0] + [b.id for b in brawlers], dtype=np.int64)
    map_code: Dict[str, int] = {}          # archive map name -> code, resolved after the pass
    kept_map_codes: Set[int] = set()
    records = _RecordTable()
    dedupe = _Deduper()
    audit: Counter = Counter()
    parts: Dict[str, list] = defaultdict(list)
    prev_ts = archive_last = -1

    for path in set_paths:
        audit["files"] += 1
        for batch in pq.ParquetFile(path).iter_batches(columns=list(COLUMNS), batch_size=batch_rows):
            n = batch.num_rows
            if not n:
                continue
            ts = _set_ts(pa, pc, batch.column("battle_time"))
            if np.any(ts[1:] < ts[:-1]) or ts[0] < prev_ts:
                raise ValueError(f"{path.name}: sets must be sorted by battle time")
            prev_ts = archive_last = int(ts[-1])
            keep = ts >= min_ts
            if max_ts is not None:
                keep &= ts <= max_ts
            n_keep = int(keep.sum())
            audit["rows_read"] += n
            audit["input_sets"] += n_keep
            audit["sets_outside_window"] += n - n_keep
            if not n_keep:
                continue
            if any(batch.column(c).null_count for c in COLUMNS):
                raise ValueError(f"{path.name}: unexpected null field in the pinned archive")

            mode_ok = _decode(batch.column("mode"),
                              lambda m: MODE_CAMEL_TO_DISPLAY.get(m, m) in RANKED_MODES, bool)
            if not mode_ok[keep].all():
                bad = sorted(set(np.asarray(batch.column("mode").to_pylist())[keep & ~mode_ok]))
                raise ValueError(f"{path.name}: unknown mode(s) {bad}")
            codes = np.column_stack([_decode(batch.column(s + "_name"),
                                             lambda n: brawler_code.get(canonical(n), 0), np.int16)
                                     for s in SLOTS])
            if (codes[keep] == 0).any():
                seen = {n for s in SLOTS for n in pc.unique(batch.column(s + "_name")).to_pylist()}
                unknown = sorted(n for n in seen if canonical(n) not in brawler_code)
                raise ValueError(f"{path.name}: unknown brawler name(s) {unknown}")
            maps = _decode(batch.column("map"), lambda m: map_code.setdefault(m, len(map_code)),
                           np.int16)
            kept_map_codes.update(np.unique(maps[keep]).tolist())

            rec, n_games, single, winner = records.batch(batch.column("record"))
            row_games, row_single = n_games[rec], single[rec]
            elo = np.column_stack([batch.column(s + "_elo").to_numpy() for s in SLOTS])
            low = np.all((elo >= 1) & (elo <= LOW_TIER_MAX), axis=1)
            decided = keep & (row_games > 0)
            audit["no_decisive_record"] += int((keep & (row_games == 0)).sum())
            fragment = decided & row_single & ~low
            audit["single_record_not_low_tier"] += int(fragment.sum())
            cand = decided & ~fragment
            kept_last_ts = int(ts[np.flatnonzero(keep)[-1]])
            dup = dedupe.duplicates(pa, batch, ts, cand, kept_last_ts)
            audit["duplicate_final_time_and_lobby"] += int(dup.sum())
            used = np.flatnonzero(cand & ~dup)
            audit["sets_used"] += int(used.size)
            audit["single_game_sets_used"] += int(row_single[used].sum())
            if not used.size:
                continue

            # One output row per decisive game: repeat each set's row by its game count; the
            # offset inside the set picks that round's winner from the record's lookup row.
            counts = row_games[used]
            rep = np.repeat(used, counts)
            offset = np.arange(rep.size) - np.repeat(np.cumsum(counts) - counts, counts)
            valid_tier = np.all((elo >= 1) & (elo <= MAX_TIER), axis=1)
            mid = np.sort(elo, axis=1)
            tier = np.where(valid_tier, (mid[:, 2] + mid[:, 3]) // 2, 0).astype(np.int16)
            parts["codes"].append(codes[rep])
            parts["map"].append(maps[rep])
            parts["ts"].append(ts[rep])
            parts["won"].append(winner[rec[rep], offset] == 1)
            parts["tier"].append(tier[rep])

    lookup = map_name_ids(battles_path, archive_last)
    names = list(map_code)               # insertion order == code order
    missing = sorted(names[c] for c in kept_map_codes if names[c] not in lookup)
    if missing:
        raise ValueError(f"archive map name(s) with no official id in {battles_path.name}: {missing}")
    code_to_map = np.array([lookup.get(name, 0) for name in names] or [0], dtype=np.int64)

    def take(key: str, dtype, width: int = 0) -> np.ndarray:
        chunks = parts.pop(key, [])
        if not chunks:
            return np.zeros((0, width) if width else 0, dtype=dtype)
        return np.concatenate(chunks)

    # Concatenate one array at a time, releasing its parts first, to keep the peak near one copy.
    codes = take("codes", np.int16, 6)
    team_a, team_b = code_to_brawler[codes[:, :3]], code_to_brawler[codes[:, 3:]]
    del codes
    map_id = code_to_map[take("map", np.int16)]
    out = ArchiveGames(team_a=team_a, team_b=team_b, map_id=map_id, ts=take("ts", np.int64),
                       a_won=take("won", bool), tier=take("tier", np.int16), audit=audit,
                       map_name_ids={n: lookup[n] for n in sorted({names[c] for c in kept_map_codes})},
                       archive_last_ts=archive_last)
    audit["games"] = len(out)
    audit["games_a_won"] = int(out.a_won.sum())   # prepare_games' label 1 count, for cross-checks
    audit["games_unknown_tier"] = int((out.tier == 0).sum())
    return out
