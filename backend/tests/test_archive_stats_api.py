"""The API side of the archive stats merge: ``_build_stats`` + ``/api/health``.

``stats_n`` on /api/health drives the board's MATCHES counter, so it must report live + archive
once the archive is merged — and a missing, corrupt or wrong-era archive must cost nothing but
the archive: the API keeps serving the live tables (``stats_archive`` says why, and
``archive_factor`` is null). The merge weights come from the two artifacts' own ``ts_max`` stamps
only, so a restart that re-downloads the same files (new mtimes, a later clock) serves the same
tables. The parsed archive is cached across the hourly live hot-swaps, which is only sound
because the merge never mutates it; the re-merge test pins that end to end.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
import types
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from bsdraft.api import main as M
from bsdraft.data import balance_eras, dataset, sync
from bsdraft.data.balance_eras import current_balance_era
from bsdraft.engine.stats import build_bracketed
from bsdraft.engine.stats_store import save_stats
from bsdraft.models import serve

ERA = current_balance_era()
DAY = 86400
HALF = M.settings.stats_halflife_days
TABLES = ("b_games", "b_wins", "bm_games", "bm_wins", "map_games", "map_games_recent",
          "syn_games", "syn_wins", "cnt_games", "cnt_wins")


def _match(team_a, team_b, a_won, ts, tier=17, map_id=7):
    player = {"brawler_id": 0, "trophies": tier}
    return {"team_a": [dict(player, brawler_id=b) for b in team_a],
            "team_b": [dict(player, brawler_id=b) for b in team_b],
            "a_won": a_won, "map_id": map_id, "ts": ts}


def _pair(n_games, newest_ts, era_id=ERA.id, start_ts=ERA.start_ts, tier=17):
    rows = [_match([1, 2, 3], [4, 5, 6], a_won=bool(i % 2), ts=newest_ts - i * 3600, tier=tier)
            for i in range(n_games)]
    return build_bracketed(matches=rows, min_matches=1, halflife_days=M.settings.stats_halflife_days,
                           analysis_start_ts=start_ts, analysis_era_id=era_id)


@pytest.fixture
def api(tmp_path, monkeypatch):
    """Point the sync paths at tmp files, enable both URLs, and reset the merge state."""
    monkeypatch.setattr(sync, "STATS_PATH", tmp_path / "stats.json")
    monkeypatch.setattr(sync, "ARCHIVE_STATS_PATH", tmp_path / "stats_archive.json")
    monkeypatch.setattr(sync, "_ARCHIVE_STATS_SHA_PATH", tmp_path / ".stats_archive.sha")
    monkeypatch.setattr(M.settings, "stats_url", "https://example.invalid/stats.json.gz")
    monkeypatch.setattr(M.settings, "archive_stats_url",
                        "https://example.invalid/stats_archive.json.gz")
    monkeypatch.setattr(M, "_archive_cache", None)
    monkeypatch.setattr(M, "_archive_status", "")
    monkeypatch.setattr(M, "_stats_source", "")
    monkeypatch.setattr(M, "_engine", None)

    def health():
        g, br = M._build_stats()
        M._engine = types.SimpleNamespace(stats=g, bracket_stats=br, model=None, roster=None)
        return TestClient(M.app).get("/api/health").json()

    live = _pair(40, ERA.start_ts + 19 * DAY)
    save_stats(*live, sync.STATS_PATH)
    return types.SimpleNamespace(health=health, live_n=live[0].n, tmp=tmp_path)


def _write_archive(n_games=30, **kw):
    archive = _pair(n_games, ERA.start_ts + 14 * DAY, **kw)
    save_stats(*archive, sync.ARCHIVE_STATS_PATH, meta={"source": "test-archive"})
    return archive[0].n


def _served(pair) -> dict:
    """Everything the built pair serves, exactly: every cell in order, counts, stamps, merge record."""
    g, br = pair

    def table(t):
        return {name: list(getattr(t, name).items()) for name in TABLES}, t.n, t.ts_max

    return {"global": table(g), "brackets": {k: table(t) for k, t in br.items()},
            "info": getattr(g, "merge_info", None), "sources": getattr(g, "stats_sources", None)}


def _restart():
    """A fresh process: no parsed-archive cache, no recorded outcome, no engine."""
    M._archive_cache = None
    M._archive_status = M._stats_source = ""
    M._engine = None


def test_health_counts_live_plus_archive(api):
    arch_n = _write_archive()
    body = api.health()
    assert body["stats_source"] == "artifact"
    assert body["stats_archive"] == "merged"
    assert body["stats_n"] == api.live_n + arch_n
    assert body["stats_sources"] == {"live": api.live_n, "archive": arch_n}
    # Live's newest game is day 19 of the era, the archive's day 14.
    assert body["archive_factor"] == pytest.approx(0.5 ** (5 / HALF))
    assert body["live_ts_max"] > 0


def test_a_missing_archive_serves_live_only(api):
    body = api.health()
    assert body["stats_archive"] == "missing"
    assert body["stats_n"] == api.live_n
    assert body["stats_sources"] == {"live": api.live_n, "archive": 0}
    assert body["archive_factor"] is None


def test_a_corrupt_archive_serves_live_only(api):
    sync.ARCHIVE_STATS_PATH.write_bytes(b"{not json")
    body = api.health()
    assert body["stats_source"] == "artifact"
    assert body["stats_archive"] == "rejected"
    assert body["stats_n"] == api.live_n
    assert body["stats_sources"] == {"live": api.live_n, "archive": 0}
    assert body["archive_factor"] is None


def test_a_stale_era_archive_is_rejected(api):
    # Built for the previous balance era: merging it would resurrect the pre-patch meta.
    _write_archive(era_id="2026-09-16", start_ts=ERA.start_ts - 56 * DAY)
    body = api.health()
    assert body["stats_archive"] == "rejected"
    assert body["stats_n"] == api.live_n
    assert body["archive_factor"] is None
    assert M._archive_cache[1] is None   # remembered by its reason, not by its tables


def test_an_unset_url_ignores_a_leftover_archive_file(api, monkeypatch):
    _write_archive()
    monkeypatch.setattr(M.settings, "archive_stats_url", "")
    body = api.health()
    assert body["stats_archive"] == ""
    assert body["stats_n"] == api.live_n
    assert body["archive_factor"] is None


def test_health_reports_the_global_factor_while_each_bracket_uses_its_own(api):
    # Live: Legendary games up to day 19 plus one Masters game on day 20, so live's global clock
    # runs a day ahead of its Legendary table. Archive: Legendary only, newest game on day 14.
    rows = [_match([1, 2, 3], [4, 5, 6], a_won=bool(i % 2), ts=ERA.start_ts + 19 * DAY - i * 3600)
            for i in range(20)]
    rows.append(_match([1, 2, 3], [4, 5, 7], a_won=True, ts=ERA.start_ts + 20 * DAY, tier=20))
    save_stats(*build_bracketed(matches=rows, min_matches=1, halflife_days=HALF,
                                analysis_start_ts=ERA.start_ts, analysis_era_id=ERA.id),
               sync.STATS_PATH)
    _write_archive()
    live_legendary = M.load_stats(sync.STATS_PATH)[1]["Legendary"]
    arch_legendary = M.load_stats(sync.ARCHIVE_STATS_PATH)[1]["Legendary"]

    body = api.health()

    assert body["archive_factor"] == pytest.approx(0.5 ** (6 / HALF))   # global: day 20 vs 14
    legendary_factor = 0.5 ** (5 / HALF)                                # Legendary: day 19 vs 14
    assert M._engine.stats.merge_info["bracket_factors"] == pytest.approx(
        {"Legendary": legendary_factor})
    served = M._engine.bracket_stats["Legendary"]
    for name in ("b_games", "cnt_wins"):
        live_t, arch_t = getattr(live_legendary, name), getattr(arch_legendary, name)
        for k in set(live_t) | set(arch_t):
            want = live_t.get(k, 0.0) + arch_t.get(k, 0.0) * legendary_factor
            assert getattr(served, name)[k] == pytest.approx(want, rel=1e-12), (name, k)
    assert set(M._engine.bracket_stats) == {"Legendary", "Masters"}   # Masters: live only


def test_a_restart_serves_identical_tables_whatever_the_file_times_or_clock(api, monkeypatch):
    # Render re-downloads both files on every boot, so their mtimes and the clock differ from one
    # restart to the next. Only the artifacts' own ts_max stamps may set the archive's weight.
    _write_archive()
    first = _served(M._build_stats())
    assert first["info"]["archive_factor"] == pytest.approx(0.5 ** (5 / HALF))

    for path, shift in ((sync.STATS_PATH, 40 * DAY), (sync.ARCHIVE_STATS_PATH, -3 * DAY)):
        st = path.stat()
        os.utime(path, (st.st_atime + shift, st.st_mtime + shift))
    clock = time.time() + 90 * DAY
    monkeypatch.setattr(time, "time", lambda: clock)
    _restart()

    assert _served(M._build_stats()) == first


def test_an_old_live_artifact_takes_the_archive_at_full_weight_whatever_its_mtime(api):
    # Live stats published before 2026-12 carry no ts_max. The archive then counts at factor 1 in
    # every table; it is never discounted to the file's download time, which every restart moves.
    raw = json.loads(sync.STATS_PATH.read_bytes())
    for table in [raw["global"], *raw["brackets"].values()]:
        del table["ts_max"]
    sync.STATS_PATH.write_text(json.dumps(raw))
    _write_archive()

    served = []
    for mtime in (ERA.start_ts + 15 * DAY, ERA.start_ts + 60 * DAY):
        os.utime(sync.STATS_PATH, (mtime, mtime))
        _restart()
        served.append(_served(M._build_stats()))

    assert served[0] == served[1]
    assert served[0]["info"]["archive_factor"] == 1.0
    assert served[0]["info"]["bracket_factors"] == {"Legendary": 1.0}
    assert api.health()["archive_factor"] == 1.0
    assert api.health()["live_ts_max"] == 0     # health says why the archive is not ageing


def test_the_rebuild_fallback_is_merged_too(api, monkeypatch):
    arch_n = _write_archive()
    sync.STATS_PATH.write_bytes(b"garbage")              # live artifact unreadable -> rebuild
    rebuilt = _pair(25, ERA.start_ts + 19 * DAY)
    monkeypatch.setattr(M, "build_bracketed", lambda **kw: rebuilt)
    body = api.health()
    assert body["stats_source"] == "rebuild"
    assert body["stats_archive"] == "merged"
    assert body["stats_n"] == 25 + arch_n


def test_patch_boot_follows_raw_syncs_until_the_collector_catches_up(api, monkeypatch):
    # Simulate a deployment with a newer manifest than both stats artifacts and the model.
    _write_archive()
    start = ERA.start_ts + 40 * DAY
    manifest = api.tmp / "balance_eras.json"
    manifest.write_text(json.dumps({"current_era": "next", "eras": [{
        "id": "next", "effective_from": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(start))
    }]}))
    monkeypatch.setattr(balance_eras, "MANIFEST_PATH", manifest)
    model = api.tmp / "old.npz"
    np.savez(model, _analysis=json.dumps({"era_id": ERA.id, "start_ts": ERA.start_ts}))
    monkeypatch.setattr(serve, "DEFAULT_PATH", model)
    monkeypatch.setattr(dataset, "RAW_DIR", api.tmp)
    path = api.tmp / "matches.jsonl"

    def write_rows(times):
        with path.open("a") as out:
            for ts in times:
                row = _match([11, 12, 13], [14, 15, 16], True, ts, map_id=8)
                out.write(json.dumps(row) + "\n")

    for key in ("model_url", "rank_index_url", "meta_report_url", "itemstats_url", "player_tag"):
        monkeypatch.setattr(M.settings, key, "")
    for key in ("_last_change", "_last_check", "_dataset_count"):
        monkeypatch.setattr(M, key, 0)
    monkeypatch.setattr(M.settings, "data_url", "https://example.invalid/matches.jsonl.gz")
    monkeypatch.setattr(M.settings, "refresh_seconds", 0)
    monkeypatch.setattr(M.settings, "stats_max_matches", 10)
    monkeypatch.setattr(M, "_warm_tag_index", lambda: None)
    monkeypatch.setattr(sync, "sync_matches", lambda url: False)
    monkeypatch.setattr(sync, "sync_stats", lambda url: False)
    monkeypatch.setattr(sync, "sync_archive_stats", lambda url: False)

    def refresh(*, data_changed, stats_changed=False):
        # Stop at the start of the second pass.
        monkeypatch.setattr(sync, "sync_matches", Mock(side_effect=[data_changed, asyncio.CancelledError()]))
        monkeypatch.setattr(sync, "sync_stats", lambda url: stats_changed)
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(M._refresh_loop())

    write_rows([start - 1])
    with TestClient(M.app) as client:
        boot = client.get("/api/health").json()
        assert boot["current_era"] == boot["stats_era"] == "next"
        assert boot["stats_source"] == "rebuild" and boot["stats_archive"] == "rejected"
        assert boot["stats_n"] == 0 and not boot["model"]

        write_rows([start + 10, start - 5, start])
        refresh(data_changed=True)
        assert client.get("/api/health").json()["stats_sources"] == {"live": 2, "archive": 0}
        assert set(M._engine.stats.map_games) == {8}

        save_stats(*_pair(5, start + DAY, era_id="next", start_ts=start), sync.STATS_PATH)
        refresh(data_changed=False, stats_changed=True)
        restored = client.get("/api/health").json()
        assert restored["stats_source"] == "artifact" and restored["stats_n"] == 5
        current = M._engine.stats
        refresh(data_changed=True)
        assert M._engine.stats is current


def test_hot_swaps_reuse_one_archive_parse_and_never_double_count(api, monkeypatch):
    arch_n = _write_archive()
    sync._ARCHIVE_STATS_SHA_PATH.write_text("sha-1")
    loads = []
    real_load = M.load_stats
    monkeypatch.setattr(M, "load_stats", lambda path: loads.append(path) or real_load(path))

    first = M._build_stats()
    second = M._build_stats()                          # an hourly live hot-swap
    assert loads.count(sync.ARCHIVE_STATS_PATH) == 1
    assert loads.count(sync.STATS_PATH) == 2
    assert second[0] is not first[0]
    assert second[0].n == first[0].n == api.live_n + arch_n
    assert dict(second[0].b_games) == dict(first[0].b_games)

    sync._ARCHIVE_STATS_SHA_PATH.write_text("sha-2")   # the sync landed new archive bytes
    M._build_stats()
    assert loads.count(sync.ARCHIVE_STATS_PATH) == 2


def test_health_payload_shape_before_the_engine_loads(api):
    body = TestClient(M.app).get("/api/health").json()
    assert body["stats_n"] == 0
    assert body["stats_sources"] == {"live": 0, "archive": 0}
    assert body["archive_factor"] is None
    assert body["live_ts_max"] is None


def _run_refresh_once(monkeypatch, *, live_changed, archive_changed):
    """Drive ``_refresh_loop`` until one sync round has run, then cancel it. Returns the number
    of stats rebuilds it triggered."""
    for name in ("data_url", "model_url", "rank_index_url", "meta_report_url", "itemstats_url"):
        monkeypatch.setattr(M.settings, name, "")
    monkeypatch.setattr(M.settings, "refresh_seconds", 0)
    monkeypatch.setattr(M, "_last_check", M._last_check)   # the loop stamps it; restore after
    rounds = {"archive": 0}

    def fake_archive_sync(url):
        rounds["archive"] += 1
        return archive_changed and rounds["archive"] == 1
    monkeypatch.setattr(M.sync, "sync_stats", lambda url: live_changed and rounds["archive"] == 0)
    monkeypatch.setattr(M.sync, "sync_archive_stats", fake_archive_sync)
    built = []
    new_pair = (types.SimpleNamespace(n=1), {})
    monkeypatch.setattr(M, "_build_stats", lambda: built.append(1) or new_pair)
    engine = types.SimpleNamespace(stats=None, bracket_stats=None)
    monkeypatch.setattr(M, "_engine", engine)

    async def drive():
        task = asyncio.create_task(M._refresh_loop())
        for _ in range(500):
            await asyncio.sleep(0.005)
            if rounds["archive"] >= 2:
                break
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    asyncio.run(drive())
    assert rounds["archive"] >= 2, "the refresh loop never completed a round"
    if built:
        assert engine.stats is new_pair[0]
    return len(built)


def test_refresh_rebuilds_when_only_the_archive_changes(api, monkeypatch):
    assert _run_refresh_once(monkeypatch, live_changed=False, archive_changed=True) == 1


def test_refresh_rebuilds_when_only_the_live_stats_change(api, monkeypatch):
    assert _run_refresh_once(monkeypatch, live_changed=True, archive_changed=False) == 1


def test_refresh_leaves_the_stats_alone_when_neither_changes(api, monkeypatch):
    assert _run_refresh_once(monkeypatch, live_changed=False, archive_changed=False) == 0


def test_the_synced_plain_json_archive_keeps_its_meta_and_stamp(api):
    # The sync gunzips to stats_archive.json; the loader reads it as plain JSON.
    _write_archive()
    raw = json.loads(sync.ARCHIVE_STATS_PATH.read_bytes())
    assert raw["source"] == "test-archive"
    assert raw["global"]["ts_max"] == ERA.start_ts + 14 * DAY
    g, _ = M.load_stats(sync.ARCHIVE_STATS_PATH)
    assert g.artifact_meta == {"source": "test-archive"}
    assert g.ts_max == ERA.start_ts + 14 * DAY
