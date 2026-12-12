"""Build model-ready arrays from collected matches (data/raw/matches.jsonl).

Each labeled ranked match becomes: team_a/team_b brawler indices (3 each), a map index,
a mode index, the label (did team_a win), the timestamp (for recency weighting), and the
queue type (solo vs premade). Draws / unlabeled / unknown-brawler rows are dropped.
"""
from __future__ import annotations

import io
import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

import numpy as np

from bsdraft.constants import RAW_DIR
from bsdraft.data import encoders as E


@dataclass
class Dataset:
    team_a: np.ndarray     # (N, 3) int64 brawler index
    team_b: np.ndarray     # (N, 3) int64
    map_idx: np.ndarray    # (N,)   int64
    mode_idx: np.ndarray   # (N,)   int64
    y: np.ndarray          # (N,)   float32  (1 if team_a won)
    ts: np.ndarray         # (N,)   int64    epoch seconds
    queue_type: np.ndarray  # (N,)  object

    def __len__(self) -> int:
        return int(self.y.shape[0])


# --- Skipping the file's pre-window prefix ------------------------------------------------------
# matches.jsonl is appended in crawl order, so it is roughly (not strictly: battle logs overlap by
# days, backfills by weeks) time-ordered, and a balance-era window lives in its tail — the
# 2026-11-11 era was the last ~13% of the 4.4 GB file. A per-tag scan that only keeps rows with
# ts >= the era start (the personal-stats build) read the other ~87% for nothing: ~27 s per tag
# on the free tier, the first-personalized-pick "analyzing…" stall (measured 2026-12-06).
#
# ``since_offset`` finds the byte offset of the FIRST line whose ts reaches ``min_ts``: every
# line before it is older, so a scan may start there and lose nothing. It costs one pass over the
# prefix, then is cached per (path, min_ts). A re-synced or appended-to file keeps the offset when
# its first bytes and the bytes around the offset are unchanged — true for an append-only file,
# which is what the crawler writes and the sync republishes — and is rescanned otherwise.
_TS_FIELD = re.compile(rb'"ts":\s*"?(\d+)')   # a string-typed ts still counts (int() takes it)
_SINCE_CHUNK = 4 << 20
_SINCE_CHECK = 4096          # bytes compared at the head and on each side of the offset
_since_lock = threading.Lock()
_since_cache: dict = {}      # (resolved path, min_ts) -> _SinceEntry


@dataclass(frozen=True)
class _SinceEntry:
    ident: tuple             # (st_dev, st_ino, st_size, st_mtime_ns) of the file it was taken on
    offset: int
    head: bytes              # the file's first bytes
    anchor_at: int
    anchor: bytes            # the bytes around ``offset``


def _max_ts(buf: bytes) -> int:
    """Largest ts in ``buf``. Over-matching is safe (it can only move the offset EARLIER); the
    pattern must just never miss a real top-level ts, or a newer row could be skipped."""
    return max(map(int, _TS_FIELD.findall(buf)), default=-1)


def _ident(st: os.stat_result) -> tuple:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _scan_since(fh, min_ts: int) -> int:
    """Byte offset of the first line in binary file ``fh`` with ts >= ``min_ts`` (EOF if none)."""
    fh.seek(0)
    base, carry = 0, b""
    while True:
        buf = fh.read(_SINCE_CHUNK)
        data = carry + buf
        if buf:
            cut = data.rfind(b"\n") + 1          # whole lines only; the remainder carries over
            block, carry = data[:cut], data[cut:]
        else:
            block, carry = data, b""             # EOF: a last line may lack its newline
        if block and _max_ts(block) >= min_ts:   # whole-block test in C; refine only on a hit
            pos = 0
            for line in block.split(b"\n"):
                if _max_ts(line) >= min_ts:
                    return base + pos
                pos += len(line) + 1
        base += len(block)
        if not buf:
            return base


def _snapshot(fh, offset: int) -> tuple:
    fh.seek(0)
    head = fh.read(_SINCE_CHECK)
    anchor_at = max(0, offset - _SINCE_CHECK)
    fh.seek(anchor_at)
    return head, anchor_at, fh.read(offset + _SINCE_CHECK - anchor_at)


def since_offset(min_ts: int, path: Optional[Path] = None) -> int:
    """Byte offset (a line start) before which every match in ``path`` has ts < ``min_ts``.
    0 when ``min_ts`` is unset or the file is missing. Lines AFTER the offset are not all newer,
    so callers still filter on ts. Thread-safe; concurrent callers share one scan."""
    if not min_ts or min_ts <= 0:
        return 0
    path = Path(path or (RAW_DIR / "matches.jsonl"))
    try:
        fh = open(path, "rb")
    except OSError:
        return 0
    with fh:
        return _since_offset_of(fh, path, min_ts)


def _since_offset_of(fh, path: Path, min_ts: int) -> int:
    """:func:`since_offset` for an already-open binary handle, so the offset is taken on the very
    file the caller then reads — a sync swapping the path mid-call can't pair one file's offset
    with another file's bytes."""
    with _since_lock:
        key = (str(Path(path).resolve()), int(min_ts))
        ident = _ident(os.fstat(fh.fileno()))
        hit: Optional[_SinceEntry] = _since_cache.get(key)
        if hit is not None:
            if hit.ident == ident:
                return hit.offset
            fh.seek(0)
            if fh.read(len(hit.head)) == hit.head:
                fh.seek(hit.anchor_at)
                if fh.read(len(hit.anchor)) == hit.anchor:   # same prefix: appended or re-synced
                    _since_cache[key] = _SinceEntry(ident, hit.offset, hit.head, hit.anchor_at, hit.anchor)
                    return hit.offset
        offset = _scan_since(fh, int(min_ts))
        _since_cache[key] = _SinceEntry(ident, offset, *_snapshot(fh, offset))
        return offset


def iter_matches(path: Optional[Path] = None, contains: Optional[str] = None,
                 min_ts: int = 0) -> Iterator[dict]:
    """Yield each stored match as a dict. ``contains`` is an optional raw-substring prefilter:
    lines that don't contain it are skipped *before* ``json.loads``. A normalized player tag is
    serialized verbatim into the line (see :mod:`bsdraft.collect.match`), so every match a tag
    appears in must contain it as a substring — passing ``contains=tag`` lets a per-player scan
    skip parsing the ~99.9% of lines the tag never appears in (seconds saved on the full dataset).
    The substring test admits rare false positives, so callers still apply an exact check.

    ``min_ts`` starts the scan at :func:`since_offset`, skipping the prefix where every row is
    older. It is a skip, not a filter: some older rows after the offset are still yielded, so a
    caller that passes it must keep its own ``ts >= min_ts`` check."""
    path = path or (RAW_DIR / "matches.jsonl")
    if not Path(path).exists():
        return  # no data yet (e.g. cloud cold start before the first sync) -> empty iterator
    raw = open(path, "rb")
    if min_ts and min_ts > 0:
        try:
            raw.seek(_since_offset_of(raw, Path(path), min_ts))
        except BaseException:
            raw.close()
            raise
    if contains:
        with raw:   # per-tag scan: find candidate lines in C, decode only those
            for b in _lines_containing(raw, contains.encode("utf-8")):
                try:
                    line = b.decode("utf-8").strip()
                except UnicodeDecodeError:
                    continue
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
        return
    with io.TextIOWrapper(raw, encoding="utf-8") as fh:
        for line in fh:
            if contains is not None and contains not in line:
                continue
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def _lines_containing(raw, needle: bytes) -> Iterator[bytes]:
    """Each whole line of binary file ``raw``, from its current position, that contains
    ``needle`` (non-empty), once per line. Searches each block with ``bytes.find`` instead of
    decoding and testing every line in Python: the per-tag tail scan is ~600 MB, and this halves
    its CPU (0.7 s vs 1.1-2.1 s locally, 2026-12-06), which is what the free tier is short of."""
    carry = b""
    while True:
        buf = raw.read(_SINCE_CHUNK)
        data = carry + buf
        if buf:
            cut = data.rfind(b"\n") + 1          # whole lines only; the remainder carries over
            block, carry = data[:cut], data[cut:]
        else:
            block, carry = data, b""             # EOF: a last line may lack its newline
        i = block.find(needle)
        while i != -1:
            start = block.rfind(b"\n", 0, i) + 1
            end = block.find(b"\n", i)
            if end == -1:
                end = len(block)
            yield block[start:end]
            i = block.find(needle, end)          # resume past this line: one yield per line
        if not buf:
            return


def recent_matches(n: int, path: Optional[Path] = None, min_ts: int = 0, *,
                   project: Optional[Callable[[dict], dict]] = None) -> list:
    """The ``n`` most-recent matches (by ``ts``), loaded with bounded memory via a size-``n``
    min-heap — so the stats build's peak RAM stays flat as the dataset grows past what a small
    instance (e.g. Render's 512 MB free tier) can hold. ``n <= 0`` loads everything. When
    ``min_ts`` is set, the selection happens within that analysis window rather than selecting
    stale rows first and filtering them after the cap. An optional projection keeps only
    the fields a caller needs in memory. By default the full archived records are returned."""
    # Seek past the old prefix, then filter each row. Out-of-order backfills can
    # put older games anywhere after the first match in the window.
    rows = iter_matches(path, min_ts=min_ts)
    if not n or n <= 0:
        return [project(r) if project else r for r in rows
                if not min_ts or int(r.get("ts") or 0) >= min_ts]
    import heapq
    from itertools import count
    tie = count()                       # unique tiebreak so dicts are never compared
    heap: list = []                     # (ts, tiebreak, match) — keeps the n largest ts
    for r in rows:
        ts = int(r.get("ts") or 0)
        if (min_ts and ts < min_ts) or (len(heap) == n and ts <= heap[0][0]):
            continue
        item = (ts, next(tie), project(r) if project else r)
        if len(heap) < n:
            heapq.heappush(heap, item)
        else:
            heapq.heapreplace(heap, item)
    heap.sort()
    return [r for _, _, r in heap]


def count_matches(path: Optional[Path] = None) -> int:
    """Total number of stored matches — a fast newline count over matches.jsonl that never parses
    JSON, so it stays cheap on the full multi-GB dataset (peak RAM = one 1 MB chunk). Each match is
    serialized as exactly one line (see :mod:`bsdraft.collect.match`), so the newline count is the
    match count. Returns 0 when there's no data yet (e.g. a cloud cold start before the first sync)."""
    path = path or (RAW_DIR / "matches.jsonl")
    if not Path(path).exists():
        return 0
    total = 0
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            total += chunk.count(b"\n")
    return total


def build_dataset(path: Optional[Path] = None, ranked_maps_only: bool = True,
                  min_ts: int = 0) -> Dataset:
    bidx = E.brawler_encoder()
    a_rows, b_rows, maps, modes, ys, tss, qs = [], [], [], [], [], [], []
    for r in iter_matches(path, min_ts=min_ts):
        if min_ts and int(r.get("ts") or 0) < min_ts:
            continue
        if r.get("a_won") is None:
            continue
        a_ids = [p["brawler_id"] for p in r["team_a"]]
        b_ids = [p["brawler_id"] for p in r["team_b"]]
        if any(b not in bidx for b in a_ids + b_ids):
            continue
        map_idx = E.encode_map(r.get("map_id"))
        if ranked_maps_only and map_idx == 0:
            continue
        a_rows.append([bidx[b] for b in a_ids])
        b_rows.append([bidx[b] for b in b_ids])
        maps.append(map_idx)
        modes.append(E.encode_mode(r.get("mode", "")))
        ys.append(1.0 if r["a_won"] else 0.0)
        tss.append(int(r.get("ts", 0)))
        qs.append(r.get("queue_type", ""))

    return Dataset(
        team_a=np.array(a_rows, dtype=np.int64).reshape(-1, 3),
        team_b=np.array(b_rows, dtype=np.int64).reshape(-1, 3),
        map_idx=np.array(maps, dtype=np.int64),
        mode_idx=np.array(modes, dtype=np.int64),
        y=np.array(ys, dtype=np.float32),
        ts=np.array(tss, dtype=np.int64),
        queue_type=np.array(qs, dtype=object),
    )


def summary(ds: Dataset) -> str:
    n = len(ds)
    if n == 0:
        return "samples=0 (no labeled matches yet)"
    solo = int((ds.queue_type == "soloRanked").sum())
    team = int((ds.queue_type == "teamRanked").sum())
    return (
        f"samples={n}  team_a win-rate={ds.y.mean():.3f}  "
        f"distinct maps={len(set(ds.map_idx.tolist()))}  "
        f"modes={len(set(ds.mode_idx.tolist()))}  "
        f"solo={solo} team={team}"
    )


if __name__ == "__main__":
    print(summary(build_dataset()))
