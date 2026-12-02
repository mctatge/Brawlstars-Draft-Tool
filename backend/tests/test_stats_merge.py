"""The archive stats merge (``stats_store.merge_stats``) and the artifact fields it relies on.

The deployed API folds the one-off 11.5M-game Ranked archive into the hourly live stats at every
load. Each table weighted its own games ``0.5 ** (age / 21 d)`` from its own newest game, so every
archive table must be re-expressed on its live counterpart's clock before the two add up —
otherwise a two-week-old archive would count as if it were played this morning and drown out the
live meta. The v2 rule (DESIGN.md, "Merge anchor"): per table,
``factor = 0.5 ** ((max(live.ts_max, archive.ts_max) - archive.ts_max) / half_life)`` when the
live table has a ``ts_max``, else 1; a bracket only the archive has takes the global factor; no
file time or clock ever enters. These tests pin that arithmetic, the bracket union, the refusals
that keep a wrong-era archive out, and the one invariant the API's parse cache depends on: the
archive object is never mutated.
"""
from __future__ import annotations

import gzip
import inspect
import json

import pytest

from bsdraft.engine.stats import DraftStats, build_bracketed
from bsdraft.engine.stats_store import (
    FORMAT_VERSION,
    archive_factor,
    load_payload,
    load_stats,
    merge_stats,
    payload_meta,
    save_stats,
    stats_payload,
)

DAY = 86400
ERA_ID, ERA_START = "era-x", 1_790_000_000
ARCH_TS = ERA_START + 10 * DAY          # newest archive game
LIVE_TS = ARCH_TS + 7 * DAY             # newest live game: the archive is one week older
HALF = 21.0
ADDITIVE = ("b_games", "b_wins", "bm_games", "bm_wins", "map_games",
            "syn_games", "syn_wins", "cnt_games", "cnt_wins")
DIAMOND, LEGENDARY, MASTERS = 11, 17, 20   # one tier inside each bracket
GLOBAL_FACTOR = 0.5 ** (7 / 21)         # _live() vs _archive(): LIVE_TS vs ARCH_TS
LEGENDARY_FACTOR = 0.5 ** (6 / 21)      # their Legendary tables: LIVE_TS - 1 d vs ARCH_TS


def _match(team_a, team_b, a_won=True, map_id=7, ts=ARCH_TS, tier=None):
    player = {"brawler_id": 0} if tier is None else {"brawler_id": 0, "trophies": tier}
    return {
        "team_a": [dict(player, brawler_id=b) for b in team_a],
        "team_b": [dict(player, brawler_id=b) for b in team_b],
        "a_won": a_won,
        "map_id": map_id,
        "ts": ts,
    }


def _build(rows, **kw):
    kw = {"min_matches": 1, "halflife_days": HALF, "analysis_start_ts": ERA_START,
          "analysis_era_id": ERA_ID, **kw}
    return build_bracketed(matches=rows, **kw)


def _archive(tiers=(LEGENDARY, MASTERS)):
    # Newest games: global and Legendary ARCH_TS, Masters ARCH_TS - 1 d.
    rows = []
    for i, tier in enumerate(tiers):
        rows += [
            _match([1, 2, 3], [4, 5, 6], a_won=True, map_id=7, ts=ARCH_TS - i * DAY, tier=tier),
            _match([1, 4, 8], [2, 5, 9], a_won=False, map_id=8, ts=ARCH_TS - 3 * DAY, tier=tier),
            _match([7, 2, 3], [1, 5, 6], a_won=True, map_id=7, ts=ARCH_TS - 9 * DAY, tier=tier),
        ]
    return _build(rows)


def _live(tiers=(DIAMOND, LEGENDARY)):
    # Newest games: global and Diamond LIVE_TS, Legendary LIVE_TS - 1 d.
    rows = []
    for i, tier in enumerate(tiers):
        rows += [
            _match([1, 2, 3], [4, 5, 6], a_won=False, map_id=7, ts=LIVE_TS - i * DAY, tier=tier),
            _match([1, 2, 10], [4, 5, 11], a_won=True, map_id=9, ts=LIVE_TS - 2 * DAY, tier=tier),
        ]
    return _build(rows)


def _tables(s: DraftStats) -> dict:
    return {name: dict(getattr(s, name)) for name in ADDITIVE + ("map_games_recent",)}


def _snapshot(pair) -> dict:
    """Everything a merge could touch, deep-copied, plus the identity of every object."""
    g, br = pair
    return {
        "global": (_tables(g), g.n, g.ts_max, g.fallback, sorted(g.free_brawler_ids)),
        "brackets": {k: (_tables(t), t.n, t.ts_max, t.fallback, t.bracket) for k, t in br.items()},
        "ids": (id(g), {k: id(t) for k, t in br.items()}),
    }


def _assert_close(got: dict, want: dict) -> None:
    """Table equality up to the artifact's 6-decimal rounding of recency weights."""
    assert got.keys() == want.keys()
    for name, cells in want.items():
        assert set(got[name]) == set(cells), name
        for k, v in cells.items():
            assert got[name][k] == pytest.approx(v, abs=1e-6), (name, k)


def _expect_sum(merged: dict, live: dict, archive: dict, factor: float) -> None:
    for name in ADDITIVE:
        keys = set(live[name]) | set(archive[name])
        assert set(merged[name]) == keys, name
        for k in keys:
            want = live[name].get(k, 0.0) + archive[name].get(k, 0.0) * factor
            assert merged[name][k] == pytest.approx(want, rel=1e-12), (name, k)


def test_merge_adds_the_archive_discounted_to_the_live_clock():
    live, archive = _live(), _archive()
    live_before, arch_before = _tables(live[0]), _tables(archive[0])
    live_n, arch_n = live[0].n, archive[0].n

    g, _ = merge_stats(live, archive)

    _expect_sum(_tables(g), live_before, arch_before, GLOBAL_FACTOR)
    assert g.n == live_n + arch_n
    assert g.ts_max == LIVE_TS
    assert g.stats_sources == {"live": live_n, "archive": arch_n}
    assert g.merge_info["archive_factor"] == pytest.approx(GLOBAL_FACTOR)
    assert (g.merge_info["live_ts_max"], g.merge_info["archive_ts_max"]) == (LIVE_TS, ARCH_TS)


def test_each_merged_table_equals_one_build_over_both_sources():
    # The point of the per-table factor: the same game gets the same weight whichever artifact
    # carried it. Splitting one match list at a time boundary and merging must reproduce the
    # single build in the global table AND in every bracket. Each bracket's newest game differs
    # from the global's in at least one half, so one factor shared by every table would miss.
    tiers = (LEGENDARY, MASTERS, DIAMOND)
    rows = [_match([1, 2, 3], [4, 5, 6 + i % 2], a_won=bool(i % 2), map_id=7 + i % 3,
                   ts=ERA_START + i * DAY, tier=tiers[i % 3]) for i in range(12)]
    one_g, one_br = _build(rows)
    early, late = _build(rows[:7]), _build(rows[7:])   # newest: early day 6, late day 11

    g, br = merge_stats(late, early)

    assert set(br) == set(one_br) == {"Legendary", "Masters", "Diamond"}
    for merged, single in [(g, one_g), *((br[k], one_br[k]) for k in one_br)]:
        for name in ADDITIVE:
            assert set(getattr(merged, name)) == set(getattr(single, name)), (single.bracket, name)
            for k, v in getattr(single, name).items():
                assert getattr(merged, name)[k] == pytest.approx(v, rel=1e-12), (single.bracket, name, k)
        assert (merged.n, merged.ts_max) == (single.n, single.ts_max), single.bracket
    # Legendary's newest games: early day 6, late day 9. Masters: 4 and 10. Diamond: 5 and 11.
    assert g.merge_info["archive_factor"] == pytest.approx(0.5 ** (5 / 21))
    assert g.merge_info["bracket_factors"] == pytest.approx(
        {"Legendary": 0.5 ** (3 / 21), "Masters": 0.5 ** (6 / 21), "Diamond": 0.5 ** (6 / 21)})


def test_recent_window_and_free_set_come_from_live_only():
    live, archive = _live(), _archive()
    archive[0].free_brawler_ids = frozenset({999})
    live[0].free_brawler_ids = frozenset({5})
    assert archive[0].map_games_recent        # the archive build has its own recent window...
    recent = dict(live[0].map_games_recent)

    g, br = merge_stats(live, archive)

    assert dict(g.map_games_recent) == recent  # ...which never leaks into "is it live right now"
    assert g.free_brawler_ids == frozenset({5})
    assert dict(br["Masters"].map_games_recent) == {}
    assert br["Masters"].free_brawler_ids == frozenset()


def test_brackets_are_a_union_each_on_its_own_clock():
    live, archive = _live(), _archive()              # live: Diamond+Legendary; archive: +Masters
    assert set(live[1]) == {"Diamond", "Legendary"} and set(archive[1]) == {"Legendary", "Masters"}
    before_live = {k: _tables(t) for k, t in live[1].items()}
    before_arch = {k: _tables(t) for k, t in archive[1].items()}
    arch_masters = archive[1]["Masters"]
    assert arch_masters.ts_max == ARCH_TS - DAY != archive[0].ts_max

    g, br = merge_stats(live, archive)

    assert set(br) == {"Diamond", "Legendary", "Masters"}
    assert all(t.fallback is g for t in br.values())
    # In both: summed with the factor of the bracket's OWN pair (live Legendary ends a day before
    # live global). Live only: untouched. Archive only: a scaled COPY, never the cached object,
    # on the GLOBAL factor; its own newest game (a day before the archive's) plays no part.
    assert g.merge_info["bracket_factors"] == pytest.approx(
        {"Legendary": LEGENDARY_FACTOR, "Masters": GLOBAL_FACTOR})
    _expect_sum(_tables(br["Legendary"]), before_live["Legendary"], before_arch["Legendary"],
                LEGENDARY_FACTOR)
    assert _tables(br["Diamond"]) == before_live["Diamond"]
    assert br["Masters"] is not arch_masters
    empty = {name: {} for name in ADDITIVE}
    _expect_sum(_tables(br["Masters"]), empty, before_arch["Masters"], GLOBAL_FACTOR)
    assert br["Masters"].n == arch_masters.n and br["Masters"].bracket == "Masters"
    # An unseen cell in the archive-only bracket shrinks to the merged global, not to 0.5.
    assert br["Masters"].brawler_rate(10).winrate == pytest.approx(g.brawler_rate(10).winrate)
    assert g.brawler_rate(10).winrate != 0.5


def test_a_live_table_without_ts_max_takes_its_archive_table_at_full_weight():
    # Per table: a live bracket with no stamp has no clock to discount to, even when the live
    # global has one, so its archive counterpart is added at factor 1.
    live, archive = _live(), _archive()
    live[1]["Legendary"].ts_max = 0
    before_live, before_arch = _tables(live[1]["Legendary"]), _tables(archive[1]["Legendary"])

    g, br = merge_stats(live, archive)

    assert g.merge_info["archive_factor"] == pytest.approx(GLOBAL_FACTOR)
    assert g.merge_info["bracket_factors"]["Legendary"] == 1.0
    _expect_sum(_tables(br["Legendary"]), before_live, before_arch, 1.0)


@pytest.mark.parametrize("attr, value", [
    ("analysis_era_id", "2026-09-16"),
    ("analysis_start_ts", ERA_START - DAY),
    ("halflife_days", 14.0),
])
def test_a_different_era_or_half_life_is_refused_before_any_change(attr, value):
    live, archive = _live(), _archive()
    setattr(archive[0], attr, value)
    before = _snapshot(live)
    with pytest.raises(ValueError, match=attr):
        merge_stats(live, archive)
    assert _snapshot(live) == before


def test_a_non_finite_archive_cell_is_refused_before_any_change():
    live, archive = _live(), _archive()
    archive[1]["Masters"].cnt_wins[(1, 4)] = float("nan")   # in the LAST bracket checked
    before = _snapshot(live)
    with pytest.raises(ValueError, match="cnt_wins"):
        merge_stats(live, archive)
    assert _snapshot(live) == before


def test_merging_a_pair_into_itself_is_refused():
    live = _live()
    with pytest.raises(ValueError, match="same objects"):
        merge_stats(live, live)


def test_the_archive_is_never_mutated_so_one_parse_serves_every_reload():
    archive = _archive()
    before = _snapshot(archive)
    first, _ = merge_stats(_live(), archive)
    second, _ = merge_stats(_live(), archive)   # the API's hourly re-merge, same cached archive
    assert _snapshot(archive) == before
    assert archive[1]["Legendary"].fallback is archive[0]
    assert _tables(second) == _tables(first)   # no double counting across re-merges
    assert second.n == first.n


def test_archive_factor_is_the_v2_anchor_rule():
    # Live newer than the archive: discounted by the gap between the two newest games.
    assert archive_factor(LIVE_TS, ARCH_TS, HALF) == pytest.approx(0.5 ** (7 / 21))
    assert archive_factor(ARCH_TS + 21 * DAY, ARCH_TS, HALF) == pytest.approx(0.5)
    assert archive_factor(ARCH_TS, ARCH_TS, HALF) == 1.0
    # Live older than the archive: clamped, so the archive is never weighted UP.
    assert archive_factor(ARCH_TS - 5 * DAY, ARCH_TS, HALF) == 1.0
    # Live has no stamp (published before 2026-12): no live clock, so factor 1, archive stamp
    # or not. Nothing else (a file time, the clock) can stand in for it.
    assert archive_factor(0, ARCH_TS, HALF) == 1.0
    assert archive_factor(0, 0, HALF) == 1.0
    # Decay disabled -> uniform weights, as in DraftStats.
    assert archive_factor(LIVE_TS, ARCH_TS, 0.0) == 1.0
    # A live clock but no archive stamp: no defined age, refused rather than zeroed.
    with pytest.raises(ValueError, match="ts_max"):
        archive_factor(LIVE_TS, 0, HALF)


@pytest.mark.parametrize("table", ["global", "Legendary"])
def test_an_archive_table_without_ts_max_is_refused_before_any_change(table):
    live, archive = _live(), _archive()
    (archive[0] if table == "global" else archive[1][table]).ts_max = 0
    before = _snapshot(live)
    with pytest.raises(ValueError, match=f"ts_max.*{table}"):
        merge_stats(live, archive)
    assert _snapshot(live) == before


def test_an_archive_only_bracket_needs_no_stamp_of_its_own():
    live, archive = _live(), _archive()
    archive[1]["Masters"].ts_max = 0           # it takes the global factor either way
    g, _ = merge_stats(live, archive)
    assert g.merge_info["bracket_factors"]["Masters"] == pytest.approx(GLOBAL_FACTOR)


def test_an_old_live_artifact_takes_the_archive_at_full_weight():
    # Published before 2026-12: no ts_max in any table, so there is no live clock to discount
    # to. Every table adds its archive counterpart at factor 1 — no stand-in anchor (the file's
    # download time once was one) that would change from one restart to the next.
    live, archive = _live(), _archive()
    payload = stats_payload(*live)
    for table in [payload["global"], *payload["brackets"].values()]:
        del table["ts_max"]                       # as published before 2026-12
    old_live = load_payload(payload)
    assert old_live[0].ts_max == 0
    live_before, arch_before = _tables(old_live[0]), _tables(archive[0])

    g, _ = merge_stats(old_live, archive)

    assert g.merge_info["archive_factor"] == 1.0
    assert g.merge_info["bracket_factors"] == {"Legendary": 1.0, "Masters": 1.0}
    _expect_sum(_tables(g), live_before, arch_before, 1.0)
    assert g.ts_max == ARCH_TS                    # the merged stamp is the newest one known


def test_the_same_two_artifacts_merge_to_identical_tables_on_every_restart():
    # A restart re-downloads the same two files and merges again. The merge takes the two pairs
    # and nothing else (no anchor, no clock), and two fresh loads of the same payloads merge to
    # the same cells, in the same order, bit for bit.
    assert list(inspect.signature(merge_stats).parameters) == ["live", "archive"]
    live_json, arch_json = json.dumps(stats_payload(*_live())), json.dumps(stats_payload(*_archive()))

    def exact(t: DraftStats) -> tuple:
        return ({name: list(getattr(t, name).items()) for name in ADDITIVE + ("map_games_recent",)},
                t.n, t.ts_max, t.bracket, sorted(t.free_brawler_ids))

    def restart() -> tuple:
        g, br = merge_stats(load_payload(json.loads(live_json)), load_payload(json.loads(arch_json)))
        return exact(g), {k: exact(t) for k, t in br.items()}, g.merge_info, g.stats_sources

    first, second = restart(), restart()
    assert first == second
    assert first[2]["archive_factor"] == pytest.approx(GLOBAL_FACTOR)


def test_ts_max_round_trips_per_table(tmp_path):
    g, br = _live()
    assert g.ts_max == LIVE_TS and br["Diamond"].ts_max == LIVE_TS
    assert br["Legendary"].ts_max == LIVE_TS - DAY    # a bracket's own newest game
    path = save_stats(g, br, tmp_path / "stats.json.gz")
    lg, lbr = load_stats(path)
    assert lg.ts_max == g.ts_max
    assert {k: t.ts_max for k, t in lbr.items()} == {k: t.ts_max for k, t in br.items()}


def test_meta_round_trips_without_clobbering_the_format(tmp_path):
    g, br = _archive()
    meta = {"source": "ranked-archive", "ts_max": ARCH_TS, "version": 99, "global": "oops"}
    path = save_stats(g, br, tmp_path / "stats_archive.json.gz", meta=meta)

    raw = json.loads(gzip.decompress(path.read_bytes()))
    assert raw["version"] == FORMAT_VERSION              # the format's keys win
    assert isinstance(raw["global"], dict)
    assert raw["source"] == "ranked-archive" and raw["ts_max"] == ARCH_TS
    assert payload_meta(raw) == {"source": "ranked-archive", "ts_max": ARCH_TS}

    lg, lbr = load_stats(path)
    assert lg.artifact_meta == {"source": "ranked-archive", "ts_max": ARCH_TS}
    _assert_close(_tables(lg), _tables(g))
    assert set(lbr) == set(br)


def test_a_table_level_zero_ts_max_falls_back_to_the_top_level_stamp():
    # A builder that fills tables directly (the vectorized archive exporter) may leave each
    # table's ts_max at 0 and record the newest game only as top-level meta.
    g, br = _archive()
    g.ts_max = 0
    lg, _ = load_payload(stats_payload(g, br, meta={"ts_max": ARCH_TS}))
    assert lg.ts_max == ARCH_TS


def test_an_old_artifact_without_ts_max_or_meta_still_loads():
    g, br = _live()
    payload = stats_payload(g, br)
    for table in [payload["global"], *payload["brackets"].values()]:
        del table["ts_max"]
    lg, lbr = load_payload(payload)
    assert lg.ts_max == 0 and all(t.ts_max == 0 for t in lbr.values())
    assert lg.artifact_meta == {}
    _assert_close(_tables(lg), _tables(g))
    assert all(t.fallback is lg for t in lbr.values())


def test_loaded_tables_share_key_objects():
    # Memory: the paired tables (games/wins) and every bracket reuse one parsed key object per
    # distinct key instead of re-parsing it up to twelve times. Pinned because the archive merge
    # holds the parsed archive and the merged tables at once on a 512 MB box.
    g, br = load_payload(stats_payload(*_archive()))
    games = {k: k for k in g.cnt_games}
    assert all(games[k] is k for k in g.cnt_wins)
    syn = {k: k for k in g.syn_games}
    assert all(syn[k] is k for k in g.syn_wins)
    assert all(games[k] is k for k in br["Masters"].cnt_games)


def test_merge_reuses_archive_keys_instead_of_copying_them():
    live, archive = _live(), _archive()
    live_keys = set(live[0].cnt_games)
    arch_keys = {k: k for k in archive[0].cnt_games}
    g, _ = merge_stats(live, archive)
    added = [k for k in g.cnt_games if k not in live_keys]
    assert added and all(arch_keys[k] is k for k in added)
