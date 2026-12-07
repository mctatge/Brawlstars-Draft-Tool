"""``since_offset`` / ``iter_matches(min_ts=...)``: skipping matches.jsonl's pre-era prefix.

The per-tag personal-stats build only keeps rows with ts >= the era start, and the file is
appended in crawl order, so the scan can start at the first in-era line. The contract pinned
here is the one that matters for correctness: skipping must never drop a row the full scan
would have kept, including when the file is only roughly time-ordered, re-synced, appended to,
or rewritten.
"""
from __future__ import annotations

import json
import os

import pytest

from bsdraft.data import dataset as D
from bsdraft.engine.personal import build_personal_stats

ERA = 1_794_355_200
TAG = "RL2JY9CV"


def _row(ts, tag=TAG, key=None, fmt=None):
    r = {"match_key": key or f"k{ts}", "ts": ts, "queue_type": "soloRanked", "mode": "gemGrab",
         "map_id": 15000115, "a_won": True,
         "team_a": [{"tag": tag, "brawler_id": 16000000, "power": 11, "trophies": 16}],
         "team_b": [{"tag": "9GL9RLV2L", "brawler_id": 16000001, "power": 11, "trophies": 16}],
         "player_tags": [tag, "9GL9RLV2L"]}
    line = json.dumps(r)
    if fmt == "compact":
        line = json.dumps(r, separators=(",", ":"))
    elif fmt == "string-ts":
        line = line.replace(f'"ts": {ts}', f'"ts": "{ts}"')
    return line


def _write(path, lines, trailing_newline=True):
    path.write_text("\n".join(lines) + ("\n" if trailing_newline else ""), encoding="utf-8")


def _kept(path, min_ts, contains=None):
    """Rows a ts-filtered caller keeps, with and without the skip."""
    full = [r["match_key"] for r in D.iter_matches(path, contains=contains)
            if int(r.get("ts") or 0) >= min_ts]
    skipped = [r["match_key"] for r in D.iter_matches(path, contains=contains, min_ts=min_ts)
               if int(r.get("ts") or 0) >= min_ts]
    return full, skipped


@pytest.fixture(autouse=True)
def _fresh_cache():
    D._since_cache.clear()
    yield
    D._since_cache.clear()


def _jittered():
    # Roughly time-ordered with overlap, like battle-log crawls: an old row AFTER the first new one.
    old = [ERA - 90 * 86400 + i * 3600 for i in range(300)]
    return ([_row(t) for t in old]
            + [_row(ERA + 5, key="first-new"), _row(ERA - 40 * 86400, key="late-old"),
               _row(ERA + 99, key="second-new")])


def test_offset_is_the_first_in_era_line_and_nothing_is_lost(tmp_path):
    p = tmp_path / "m.jsonl"
    lines = _jittered()
    _write(p, lines)
    off = D.since_offset(ERA, p)
    assert off == sum(len(l) + 1 for l in lines[:300])
    assert p.read_bytes()[off:].startswith(lines[300].encode())
    full, skipped = _kept(p, ERA)
    assert skipped == full == ["first-new", "second-new"]


@pytest.mark.parametrize("fmt", ["compact", "string-ts"])
def test_ts_serialization_variants_are_not_skipped(tmp_path, fmt):
    p = tmp_path / "m.jsonl"
    _write(p, [_row(ERA - 100 + i) for i in range(50)] + [_row(ERA + 1, key="new", fmt=fmt)]
           + [_row(ERA + 2, key="newer")])
    full, skipped = _kept(p, ERA)
    assert skipped == full == ["new", "newer"]


def test_no_in_era_rows_skips_to_eof_and_picks_up_appends(tmp_path):
    p = tmp_path / "m.jsonl"
    old = [_row(ERA - 1000 + i) for i in range(20)]
    _write(p, old)
    assert D.since_offset(ERA, p) == p.stat().st_size
    assert list(D.iter_matches(p, min_ts=ERA)) == []
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(_row(ERA + 7, key="appended") + "\n")
    full, skipped = _kept(p, ERA)
    assert skipped == full == ["appended"]


def test_last_line_without_newline(tmp_path):
    p = tmp_path / "m.jsonl"
    _write(p, [_row(ERA - 5), _row(ERA + 5, key="tail")], trailing_newline=False)
    full, skipped = _kept(p, ERA)
    assert skipped == full == ["tail"]


def test_append_and_resync_reuse_the_offset_without_rescanning(tmp_path, monkeypatch):
    p = tmp_path / "m.jsonl"
    lines = _jittered()
    _write(p, lines)
    off = D.since_offset(ERA, p)
    scans = []
    real = D._scan_since
    monkeypatch.setattr(D, "_scan_since", lambda fh, m: scans.append(1) or real(fh, m))
    # Append in place (the home crawler) ...
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(_row(ERA + 500, key="appended") + "\n")
    assert D.since_offset(ERA, p) == off
    # ... and an atomic replace with the same prefix plus more rows (the cloud sync).
    tmp = tmp_path / "m.jsonl.tmp"
    tmp.write_bytes(p.read_bytes() + (_row(ERA + 600, key="synced") + "\n").encode())
    tmp.replace(p)
    assert D.since_offset(ERA, p) == off
    assert scans == []
    full, skipped = _kept(p, ERA)
    assert skipped == full and full[-2:] == ["appended", "synced"]


def test_a_rewritten_file_is_rescanned(tmp_path):
    p = tmp_path / "m.jsonl"
    lines = _jittered()
    _write(p, lines)
    D.since_offset(ERA, p)
    # Rewrite: an in-era row now sits near the top, before the cached offset.
    rewritten = [lines[0], _row(ERA + 1, key="moved-up")] + lines[1:]
    tmp = tmp_path / "m.jsonl.tmp"
    _write(tmp, rewritten)
    os.replace(tmp, p)
    full, skipped = _kept(p, ERA)
    assert skipped == full and "moved-up" in full


def test_missing_file_and_unset_min_ts(tmp_path):
    assert D.since_offset(ERA, tmp_path / "nope.jsonl") == 0
    assert list(D.iter_matches(tmp_path / "nope.jsonl", min_ts=ERA)) == []
    p = tmp_path / "m.jsonl"
    _write(p, [_row(ERA - 5), _row(ERA + 5)])
    assert D.since_offset(0, p) == 0
    assert len(list(D.iter_matches(p, min_ts=0))) == 2


def test_offset_survives_lines_spanning_chunk_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "_SINCE_CHUNK", 97)   # far smaller than one line
    p = tmp_path / "m.jsonl"
    lines = _jittered()
    _write(p, lines)
    assert D.since_offset(ERA, p) == sum(len(l) + 1 for l in lines[:300])


def test_personal_build_matches_the_full_scan(tmp_path, monkeypatch):
    p = tmp_path / "m.jsonl"
    lines = ([_row(ERA - 86400 * 30 + i * 60, key=f"o{i}") for i in range(200)]
             + [_row(ERA + i * 60, key=f"n{i}") for i in range(40)]
             + [_row(ERA - 3600, key="late-old")]
             + [_row(ERA + 10_000 + i, key=f"x{i}", tag="2PP00YCV") for i in range(5)])
    _write(p, lines)
    import bsdraft.engine.personal as P
    from bsdraft.data import tagindex as T
    monkeypatch.setattr(T, "_snap", None)        # no index: the era-skipping scan path
    seen = []

    def spy(tag, min_ts=0, path=None):
        seen.append(min_ts)
        return T.iter_tag_matches(tag, min_ts, p)

    monkeypatch.setattr(P, "iter_tag_matches", spy)
    ps = build_personal_stats(TAG, analysis_start_ts=ERA)
    assert seen == [ERA]
    assert ps is not None and ps.n == 40


def _per_line_reference(path, contains, start=0):
    """The pre-chunking implementation: decode every line and test it in Python."""
    out = []
    with open(path, "rb") as raw:
        raw.seek(start)
        import io as _io
        for line in _io.TextIOWrapper(raw, encoding="utf-8"):
            if contains not in line:
                continue
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


@pytest.mark.parametrize("chunk", [7, 97, 4096, 4 << 20])
@pytest.mark.parametrize("trailing_newline", [True, False])
def test_chunked_tag_search_matches_the_per_line_scan(tmp_path, monkeypatch, chunk, trailing_newline):
    monkeypatch.setattr(D, "_SINCE_CHUNK", chunk)
    p = tmp_path / "m.jsonl"
    lines = []
    for i in range(120):
        tag = TAG if i % 7 == 0 else ("9GL9RLV2L" if i % 3 else "2PP00YCV")
        line = _row(ERA - 5000 + i * 10, tag=tag, key=f"k{i}")
        if i % 11 == 0:
            line = line.replace('"mode": "gemGrab"', '"mode": "gemGrab", "note": "é—ü ✓"')
        lines.append(line)
    lines.insert(50, "")                                  # blank line
    lines.insert(60, '{"broken": ' + TAG)                 # contains the tag, not valid JSON
    lines.append(_row(ERA + 1, tag=TAG, key="last"))      # tag at the very end
    _write(p, lines, trailing_newline=trailing_newline)
    for needle in (TAG, "9GL9RLV2L", "é—ü", "NOPE00", '"ts"'):
        got = list(D.iter_matches(p, contains=needle))
        assert got == _per_line_reference(p, needle), needle
    # And combined with the era skip.
    got = [r["match_key"] for r in D.iter_matches(p, contains=TAG, min_ts=ERA)
           if r["ts"] >= ERA]
    assert got == ["last"]


def test_empty_contains_keeps_every_line(tmp_path):
    p = tmp_path / "m.jsonl"
    _write(p, [_row(ERA - 1, key="a"), _row(ERA + 1, key="b")])
    assert [r["match_key"] for r in D.iter_matches(p, contains="")] == ["a", "b"]
