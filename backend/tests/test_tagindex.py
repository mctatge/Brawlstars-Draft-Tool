"""The in-process per-tag line index (``data/tagindex.py``).

Its one job is speed; the contract pinned here is that it never changes WHICH games a
personal build sees. Every test compares the index path against the scan it replaces, after
the same exact filter the build applies (ts >= era start, tag in player_tags), across appends,
re-syncs, rewrites, era changes, hash collisions and a final line with no newline.
"""
from __future__ import annotations

import json
import os
import random
import threading
import time

import pytest

from bsdraft.data import dataset as D
from bsdraft.data import tagindex as T
from bsdraft.engine.personal import build_personal_stats

ERA = 1_794_355_200
POOL = ["RL2JY9CV", "9GL9RLV2L", "2PP00YCV", "PP00YC", "9U0GY9PR2", "2CJ8C8RY0", "8QLL0P",
        "Y2GCV9", "LQ0RJ8U2", "C0P9QG"]


def _line(rng, i, ts, tags=None, raw_tags=True):
    tags = tags or rng.sample(POOL, 6)
    r = {"match_key": f"k{i % 997}", "ts": ts, "queue_type": "soloRanked", "mode": "knockout",
         "map_id": 15000703, "a_won": bool(i % 2),
         "team_a": [{"tag": t, "brawler_id": 16000000 + j, "power": 11} for j, t in enumerate(tags[:3])],
         "team_b": [{"tag": t, "brawler_id": 16000010 + j, "power": 11} for j, t in enumerate(tags[3:])]}
    if raw_tags:
        r["player_tags"] = tags
    return json.dumps(r)


def _dataset(seed=7, n=600):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        # Roughly time-ordered with overlap; the era starts ~70% of the way in.
        ts = ERA + (i - int(n * 0.7)) * 600 + rng.randint(-20_000, 20_000)
        if i % 97 == 5:
            out.append(_line(rng, i, ts, raw_tags=False))         # no player_tags at all
        elif i % 89 == 3:
            out.append('{"broken": "RL2JY9CV", "player_tags": ["RL2JY9CV"')  # tag, bad JSON
        else:
            out.append(_line(rng, i, ts))
    return out


def _write(path, lines, trailing_newline=True):
    path.write_text("\n".join(lines) + ("\n" if trailing_newline else ""), encoding="utf-8")


def _exact(rows, tag, min_ts=ERA):
    return [json.dumps(r, sort_keys=True) for r in rows
            if int(r.get("ts") or 0) >= min_ts and tag in (r.get("player_tags") or ())]


def _scan(p, tag, min_ts=ERA):
    D._since_cache.clear()
    return _exact(D.iter_matches(p, contains=tag, min_ts=min_ts), tag, min_ts)


def _indexed(p, tag, min_ts=ERA):
    assert T.lines_for(tag, min_ts, p) is not None, "expected the index path"
    return _exact(T.iter_tag_matches(tag, min_ts, p), tag, min_ts)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(T, "_snap", None)
    D._since_cache.clear()
    yield
    D._since_cache.clear()


def test_index_returns_exactly_the_scans_games_for_every_tag(tmp_path):
    p = tmp_path / "m.jsonl"
    _write(p, _dataset())
    snap = T.refresh(ERA, p)
    assert snap is not None and snap.keys.size > 0
    for tag in POOL + ["NOPE00"]:
        assert _indexed(p, tag) == _scan(p, tag), tag
    assert _scan(p, "RL2JY9CV")       # the comparison is not vacuous


def test_appends_are_seen_before_and_indexed_after_the_next_refresh(tmp_path, monkeypatch):
    p = tmp_path / "m.jsonl"
    base = _dataset()
    _write(p, base)
    first = T.refresh(ERA, p)
    rng = random.Random(3)
    more = [_line(rng, 10_000 + i, ERA + 900_000 + i) for i in range(50)]
    with open(p, "a", encoding="utf-8") as fh:          # in-place append (home crawler)
        fh.write("\n".join(more[:25]) + "\n")
    tmp = tmp_path / "m.jsonl.tmp"                        # atomic replace (cloud sync)
    tmp.write_bytes(p.read_bytes() + ("\n".join(more[25:]) + "\n").encode())
    os.replace(tmp, p)
    # Before a refresh: the un-indexed tail is scanned on lookup.
    for tag in POOL:
        assert _indexed(p, tag) == _scan(p, tag), tag
    # The refresh indexes only the new bytes: no new era locate, same start, more keys.
    with monkeypatch.context() as m:
        m.setattr(D, "_since_offset_of", lambda *a: pytest.fail("rebuilt instead of extending"))
        second = T.refresh(ERA, p)
    assert second.start == first.start and second.end > first.end
    assert second.keys.size == first.keys.size + 50 * 6
    assert list(second.keys) == sorted(second.keys)
    for tag in POOL:
        assert _indexed(p, tag) == _scan(p, tag), tag


def test_a_rewritten_file_falls_back_then_rebuilds(tmp_path):
    p = tmp_path / "m.jsonl"
    lines = _dataset()
    _write(p, lines)
    T.refresh(ERA, p)
    rng = random.Random(11)
    rewritten = [lines[0], _line(rng, 1, ERA + 5, tags=["RL2JY9CV"] + POOL[1:6])] + lines[1:]
    tmp = tmp_path / "m.jsonl.tmp"
    _write(tmp, rewritten)
    os.replace(tmp, p)
    assert T.lines_for("RL2JY9CV", ERA, p) is None          # stale snapshot is not used
    got = _exact(T.iter_tag_matches("RL2JY9CV", ERA, p), "RL2JY9CV")
    assert got == _scan(p, "RL2JY9CV")
    T.refresh(ERA, p)
    for tag in POOL:
        assert _indexed(p, tag) == _scan(p, tag), tag


def test_another_era_is_not_served_from_this_index(tmp_path):
    p = tmp_path / "m.jsonl"
    _write(p, _dataset())
    T.refresh(ERA, p)
    later = ERA + 100_000
    assert T.lines_for("RL2JY9CV", later, p) is None
    assert T.lines_for("RL2JY9CV", 0, p) is None
    got = _exact(T.iter_tag_matches("RL2JY9CV", later, p), "RL2JY9CV", later)
    assert got == _scan(p, "RL2JY9CV", later)
    T.refresh(later, p)
    assert _indexed(p, "RL2JY9CV", later) == _scan(p, "RL2JY9CV", later)


def test_hash_collisions_only_add_candidates(tmp_path, monkeypatch):
    monkeypatch.setattr(T.zlib, "crc32", lambda b: 42)       # every tag collides
    p = tmp_path / "m.jsonl"
    _write(p, _dataset())
    T.refresh(ERA, p)
    for tag in POOL:
        assert _indexed(p, tag) == _scan(p, tag), tag


def test_last_line_without_newline_and_chunk_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "_CHUNK", 113)
    monkeypatch.setattr(D, "_SINCE_CHUNK", 101)
    p = tmp_path / "m.jsonl"
    rng = random.Random(5)
    lines = _dataset(n=200) + [_line(rng, 9999, ERA + 10**6, tags=["RL2JY9CV"] + POOL[1:6])]
    _write(p, lines, trailing_newline=False)
    T.refresh(ERA, p)
    for tag in POOL:
        assert _indexed(p, tag) == _scan(p, tag), tag
    assert _indexed(p, "RL2JY9CV")[-1] == json.dumps(json.loads(lines[-1]), sort_keys=True)


def test_overflow_disables_the_index_and_the_scan_takes_over(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "_MAX_SPAN", 1000)
    p = tmp_path / "m.jsonl"
    _write(p, _dataset())
    assert T.refresh(ERA, p) is None and T.status() == {"ready": False}
    got = _exact(T.iter_tag_matches("RL2JY9CV", ERA, p), "RL2JY9CV")
    assert got == _scan(p, "RL2JY9CV")


def test_missing_file(tmp_path):
    assert T.refresh(ERA, tmp_path / "none.jsonl") is None
    assert list(T.iter_tag_matches("RL2JY9CV", ERA, tmp_path / "none.jsonl")) == []


def test_lookups_never_wait_on_a_build(tmp_path, monkeypatch):
    p = tmp_path / "m.jsonl"
    _write(p, _dataset())
    gate = threading.Event()
    real = T._scan_keys

    def slow(*a):
        gate.wait(5)
        return real(*a)

    monkeypatch.setattr(T, "_scan_keys", slow)
    th = threading.Thread(target=T.refresh, args=(ERA, p))
    th.start()
    try:
        t0 = time.monotonic()
        got = _exact(T.iter_tag_matches("RL2JY9CV", ERA, p), "RL2JY9CV")
        assert time.monotonic() - t0 < 2
        assert got == _scan(p, "RL2JY9CV")
    finally:
        gate.set()
        th.join(5)
    assert T.status()["ready"]


def test_personal_stats_are_identical_with_and_without_the_index(tmp_path, monkeypatch):
    p = tmp_path / "m.jsonl"
    _write(p, _dataset(n=900))
    import bsdraft.engine.personal as P
    monkeypatch.setattr(P, "iter_tag_matches", lambda tag, min_ts=0, path=None:
                        T.iter_tag_matches(tag, min_ts, p))
    for tag in POOL:
        T._snap = None
        D._since_cache.clear()
        a = build_personal_stats(tag, analysis_start_ts=ERA)
        T.refresh(ERA, p)
        assert T.lines_for(tag, ERA, p) is not None
        b = build_personal_stats(tag, analysis_start_ts=ERA)
        assert (a is None) == (b is None), tag
        if a is not None:
            assert (a.n, dict(a.b_games), dict(a.b_wins)) == (b.n, dict(b.b_games), dict(b.b_wins)), tag
