"""The collector's disk-backed rank export must match its historical in-memory result."""
from __future__ import annotations

import gzip
import json
import os
import selectors
import signal
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from bsdraft.engine import playerrank as PR
from bsdraft.engine import rank_store as RS


def _row(ts, *players):
    return {"ts": ts, "team_a": [{"tag": tag, "trophies": tier} for tag, tier in players],
            "team_b": []}


def test_disk_export_matches_both_old_formats_and_timestamp_ties(tmp_path):
    rows = [
        _row(50, ("éA", 4), ("A", 8), ("AB", 6), ("Aé", 9)),
        _row(40, ("A", 1), ("AB", 2)),
        _row(50, ("A", 3)),       # Equal ts retains the first tier.
        _row(60, ("éA", 7)),      # Newest ts wins without changing first-seen sort order.
        _row(None, ("MISSING_TS", 3)),
        _row(1, ("", 2), (None, 2), ("ZERO", 0), ("HIGH", 23), ("STR", "9")),
    ]
    expected = PR.build_rank_index(rows)
    paths = [tmp_path / "r.json", tmp_path / "r.json.gz", tmp_path / "r.npz"]
    assert PR.export_rank_indexes(paths, iter(rows)) == len(expected)
    reference = json.dumps(RS.index_payload(expected), separators=(",", ":")).encode()
    assert paths[0].read_bytes() == reference
    assert gzip.decompress(paths[1].read_bytes()) == reference
    got = RS.load_rank_index(paths[2])
    wanted = RS.RankIndex.from_mapping(expected)
    assert got._tags.dtype == wanted._tags.dtype
    assert np.array_equal(got._tags, wanted._tags)
    assert np.array_equal(got._tiers, wanted._tiers)


@pytest.mark.parametrize("suffix", ["json", "json.gz", "npz"])
def test_empty_disk_export(tmp_path, suffix):
    path = tmp_path / f"r.{suffix}"
    assert PR.export_rank_indexes((path,), iter(())) == 0
    assert len(RS.load_rank_index(path)) == 0


def test_default_source_is_scanned_once_for_both_artifacts(tmp_path, monkeypatch):
    calls = []

    def source():
        calls.append(1)
        yield _row(10, ("AAA", 1), ("BBB", 5))
        yield _row(11, ("AAA", 9))

    monkeypatch.setattr(PR, "iter_matches", source)
    paths = [tmp_path / "r.json.gz", tmp_path / "r.npz"]
    PR.export_rank_indexes(paths)
    assert calls == [1]
    for path in paths:
        got = RS.load_rank_index(path)
        assert got.get("AAA") == 9
        assert got.get("BBB") == 5


def test_chunk_seams_preserve_every_tag_and_tier(tmp_path):
    # Cross the database batch boundary and both .npy output chunk boundaries. Descending
    # input distinguishes sorting from accidental insertion-order serialization.
    count = 33001
    source = (_row(i, (f"T{i:08d}", i % 22 + 1)) for i in reversed(range(count)))
    path = tmp_path / "r.npz"
    assert PR.export_rank_indexes((path,), source) == count
    got = RS.load_rank_index(path)
    assert got._tags.dtype.itemsize == 9
    assert np.array_equal(got._tiers, np.arange(count) % 22 + 1)
    assert got.get("T00000000") == 1
    assert got.get(f"T{count - 1:08d}") == (count - 1) % 22 + 1


def test_export_failure_keeps_old_artifact_and_removes_scratch(tmp_path):
    path = tmp_path / "r.npz"
    old = b"existing artifact"
    path.write_bytes(old)
    with pytest.raises(ValueError, match="exceeds"):
        PR.export_rank_indexes((path,), [_row(1, ("A" * 40, 3))])
    assert path.read_bytes() == old
    assert not path.with_name(path.name + ".tmp").exists()


def test_changed_replay_is_rejected_without_replacing_artifact(tmp_path):
    path = tmp_path / "r.json.gz"
    path.write_bytes(b"old")
    calls = 0

    def rows():
        nonlocal calls
        calls += 1
        return iter([("AAA", 3)] if calls == 1 else [])

    with pytest.raises(ValueError, match="changed size"):
        RS.save_rank_index_rows(rows, 1, path, tag_width=3)
    assert path.read_bytes() == b"old"
    assert not path.with_name(path.name + ".tmp").exists()


def test_low_disk_fails_cleanly_before_replacing_artifacts(tmp_path, monkeypatch):
    path = tmp_path / "r.npz"
    path.write_bytes(b"old")
    remaining = iter((1024 * 1024 * 1024, 200 * 1024 * 1024))
    monkeypatch.setattr(PR.shutil, "disk_usage", lambda _: SimpleNamespace(free=next(remaining)))
    with pytest.raises(OSError, match="256 MiB"):
        PR.export_rank_indexes((path,), [_row(1, ("AAA", 3))])
    assert path.read_bytes() == b"old"


@pytest.mark.skipif(os.name != "posix", reason="daemon runs on POSIX; signal and fd semantics")
@pytest.mark.parametrize("stop_signal", [signal.SIGTERM, signal.SIGKILL])
def test_killed_export_leaves_no_database_or_sort_files(tmp_path, stop_signal):
    # Exceed the 8 MiB cache so this tests real disk storage. Stop while the sorted cursor
    # is open: both the reduced table and SQLite's sort scratch must be delete-on-close.
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    script = r'''
import json, os, stat, sys
from pathlib import Path
from bsdraft.engine import playerrank as PR, rank_store as RS

def pause(rows, count, path, **kwargs):
    cursor = rows()
    db = cursor.connection
    size = db.execute("PRAGMA page_count").fetchone()[0] * db.execute("PRAGMA page_size").fetchone()[0]
    files = []
    for name in os.listdir("/dev/fd"):
        try:
            info = os.fstat(int(name))
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode) and info.st_size > 1024 * 1024:
            files.append([info.st_size, info.st_nlink])
    print(json.dumps({"size": size, "files": files}), flush=True)
    os.read(0, 1)
    raise RuntimeError("child should have been terminated")

RS.save_rank_index_rows = pause
rows = ({"ts": 100, "team_a": [{"tag": f"T{i:09d}", "trophies": i % 22 + 1}]}
        for i in reversed(range(200000)))
PR.export_rank_indexes((Path(sys.argv[1]),), rows)
'''
    env = {**os.environ, "TMPDIR": str(scratch), "SQLITE_TMPDIR": str(scratch),
           "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.Popen([sys.executable, "-c", script, str(tmp_path / "r.npz")],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=env)
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ)
            assert selector.select(30), "rank export did not reach the spill checkpoint"
        line = proc.stdout.readline()
        assert line, proc.stderr.read()
        state = json.loads(line)
        assert state["size"] > 8 * 1024 * 1024
        assert state["files"], "SQLite never opened a real disk file"
        assert all(links == 0 for _, links in state["files"])
        proc.send_signal(stop_signal)
        proc.wait(timeout=10)
        assert proc.returncode == -stop_signal
        assert list(scratch.iterdir()) == []
        assert not (tmp_path / "r.npz").exists()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate(timeout=10)
