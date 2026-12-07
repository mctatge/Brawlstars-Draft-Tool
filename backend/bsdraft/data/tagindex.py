"""Per-tag line index over matches.jsonl's balance-era tail, built inside the API process.

A personal-stats build needs only the ~150 lines one player appears in, but finding them meant
scanning the era tail: ~600 MB, ~10 s on the Render free tier, whose disk reads at ~60 MB/s
(measured 2026-12-06). This index maps each tag in ``player_tags`` to the byte offsets of its
lines, so a build reads just those lines.

Layout: one sorted ``uint64`` array, ``key = crc32(tag) << 32 | (line offset - start)``, where
``start`` is the era's first line (:func:`dataset.since_offset`). About 3.6M keys, ~29 MB
resident, for the 2026-11-11 era; a build peaks at roughly twice that. A crc32 collision only
adds candidate lines: each line read back must contain the tag, and callers keep their exact
``player_tags`` check, as they do for the scan.

Built here rather than published by the crawler so the offsets always describe the very file
this host serves from: no second artifact to sync, no skew between the two downloads.

Lifecycle: :func:`refresh` runs off the request path (API boot and every refresh tick). The
file is append-only, so after a sync it indexes only the new bytes; a rewritten prefix or a new
era rebuilds it. Lookups read the last published snapshot and never wait on a build. They also
scan whatever follows the indexed end (data appended since the last refresh, normally nothing).
With no usable snapshot they return None and the caller scans.
"""
from __future__ import annotations

import json
import os
import re
import threading
import zlib
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np

from bsdraft.constants import RAW_DIR
from bsdraft.data import dataset as D

_PLAYER_TAGS = re.compile(rb'"player_tags":\s*\[([^\]\n]*)\]')
_QUOTED = re.compile(rb'"([^"\\\n]*)"')
_CHUNK = 4 << 20
_CHECK = 4096                 # bytes compared at the head and just before the indexed end
_MAX_SPAN = (1 << 32) - 1     # offsets are stored relative to ``start`` in 32 bits
_LOW = np.uint64(0xFFFFFFFF)


@dataclass(frozen=True)
class _Snapshot:
    path: str
    min_ts: int
    start: int                # absolute offset of the era's first line
    end: int                  # absolute offset indexed up to (a line start)
    ident: tuple
    head: bytes               # file's first bytes
    tail: bytes               # the bytes just before ``end``; an appended copy keeps them
    keys: np.ndarray          # sorted uint64

    @property
    def size_bytes(self) -> int:
        return int(self.keys.nbytes)


_refresh_lock = threading.Lock()
_snap: Optional[_Snapshot] = None   # replaced whole; readers take one reference and use it


def _resolved(path: Optional[Path]) -> Path:
    return Path(path or (RAW_DIR / "matches.jsonl")).resolve()


def _ident(fh) -> tuple:
    st = os.fstat(fh.fileno())
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _same_prefix(fh, snap: _Snapshot) -> bool:
    """Whether ``fh`` still holds the bytes ``snap`` indexed (checked at both ends), i.e. it is
    the same file grown by appends or a re-synced copy of one."""
    fh.seek(0)
    if fh.read(len(snap.head)) != snap.head:
        return False
    fh.seek(snap.end - len(snap.tail))
    return fh.read(len(snap.tail)) == snap.tail


def _scan_keys(fh, frm: int, start: int):
    """Index the whole lines from absolute offset ``frm`` to the file's last newline.
    Returns ``(keys array('Q'), end)``; a final line with no newline is left to the lookup's
    trailing scan. Raises OverflowError if an offset no longer fits in 32 bits."""
    keys = array("Q")
    fh.seek(frm)
    pos, carry = frm, b""                       # pos = absolute offset of ``carry``'s start
    while True:
        buf = fh.read(_CHUNK)
        if not buf:
            return keys, pos
        data = carry + buf
        cut = data.rfind(b"\n") + 1
        if cut == 0:                            # no complete line yet: keep reading
            carry = data
            continue
        block, carry = data[:cut], data[cut:]
        base = pos - start
        if base + cut > _MAX_SPAN:
            raise OverflowError("era tail exceeds 4 GiB; tag index disabled")
        for m in _PLAYER_TAGS.finditer(block):
            rel = base + block.rfind(b"\n", 0, m.start()) + 1
            for tag in _QUOTED.findall(m.group(1)):
                keys.append((zlib.crc32(tag) << 32) | rel)
        pos += cut


def _np(keys: array) -> np.ndarray:
    """Zero-copy view of an array('Q') (it stays alive as the view's base)."""
    return np.frombuffer(keys, dtype=np.uint64) if len(keys) else np.empty(0, dtype=np.uint64)


def _sorted(keys: array) -> np.ndarray:
    arr = _np(keys)
    arr.sort()                                  # in place, over the array's own buffer
    return arr


def _snapshot(fh, path: Path, min_ts: int, start: int, end: int, keys: np.ndarray) -> _Snapshot:
    fh.seek(0)
    head = fh.read(_CHECK)
    tail_at = max(0, end - _CHECK)
    fh.seek(tail_at)
    tail = fh.read(end - tail_at)
    return _Snapshot(str(path), int(min_ts), start, end, _ident(fh), head, tail, keys)


def refresh(min_ts: int, path: Optional[Path] = None) -> Optional[_Snapshot]:
    """Bring the index up to date with the file: nothing if unchanged, index the appended bytes
    if it only grew, rebuild otherwise. Blocking; run it off the request path. Returns the live
    snapshot (None when disabled or the file is missing)."""
    global _snap
    if not min_ts or min_ts <= 0:
        return None
    p = _resolved(path)
    with _refresh_lock:
        try:
            fh = open(p, "rb")
        except OSError:
            return None
        with fh:
            snap = _snap
            if snap is not None and snap.path == str(p) and snap.min_ts == int(min_ts):
                if snap.ident == _ident(fh):
                    return snap
                if _same_prefix(fh, snap):
                    try:
                        new, end = _scan_keys(fh, snap.end, snap.start)
                    except OverflowError:
                        _snap = None
                        return None
                    merged = np.concatenate([snap.keys, _np(new)])
                    del new
                    merged.sort(kind="stable")      # two sorted runs: a linear merge
                    _snap = _snapshot(fh, p, min_ts, snap.start, end, merged)
                    return _snap
            start = D._since_offset_of(fh, p, int(min_ts))
            try:
                new, end = _scan_keys(fh, start, start)
            except OverflowError:
                _snap = None
                return None
            fresh = _snapshot(fh, p, min_ts, start, end, _sorted(new))
            _snap = fresh        # the old snapshot (if any) is released only now
            return fresh


def _lines(snap: _Snapshot, fh, tag: bytes) -> List[bytes]:
    h = np.uint64(zlib.crc32(tag) << 32)
    lo = int(np.searchsorted(snap.keys, h, side="left"))
    hi = int(np.searchsorted(snap.keys, h | _LOW, side="right"))
    out: List[bytes] = []
    if hi > lo:
        for rel in np.unique(snap.keys[lo:hi] & _LOW).tolist():
            fh.seek(snap.start + rel)
            line = fh.readline()
            if tag in line:                      # drops crc32 collisions
                out.append(line)
    fh.seek(snap.end)                            # anything appended since the last refresh
    out.extend(D._lines_containing(fh, tag))
    return out


def lines_for(tag: str, min_ts: int, path: Optional[Path] = None) -> Optional[List[bytes]]:
    """Raw lines from the era start on whose ``player_tags`` may hold ``tag``, in file order —
    or None when no snapshot describes this file and era (the caller then scans)."""
    snap = _snap
    if snap is None or not tag or snap.min_ts != int(min_ts or 0):
        return None
    p = _resolved(path)
    if snap.path != str(p):
        return None
    try:
        fh = open(p, "rb")
    except OSError:
        return None
    with fh:
        if snap.ident != _ident(fh) and not _same_prefix(fh, snap):
            return None                          # rewritten since the build: scan instead
        return _lines(snap, fh, tag.encode("utf-8"))


def iter_tag_matches(tag: str, min_ts: int = 0, path: Optional[Path] = None) -> Iterator[dict]:
    """Matches from the era start on that ``tag`` may appear in, in file order: through the index
    when one fits, else :func:`dataset.iter_matches` with the same prefilter. Either way a
    superset of the tag's games, so callers keep their exact ``player_tags`` and ts checks."""
    lines = lines_for(tag, min_ts, path)
    if lines is None:
        yield from D.iter_matches(path, contains=tag, min_ts=min_ts)
        return
    for b in lines:
        try:
            line = b.decode("utf-8").strip()
        except UnicodeDecodeError:
            continue
        if line:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def status() -> dict:
    """For /api/health: whether the index is live and what it covers."""
    snap = _snap
    if snap is None:
        return {"ready": False}
    return {"ready": True, "min_ts": snap.min_ts, "keys": int(snap.keys.size),
            "mb": round(snap.size_bytes / 1e6, 1), "indexed_bytes": snap.end - snap.start}
