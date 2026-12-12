"""Numerical contract for replacing materialized match history with streaming stats.

The oracle deliberately retains the pre-streaming algorithm (2026-09-15). It uses only
small synthetic fixtures; it must not call the implementation's build/weight helpers.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from types import SimpleNamespace

import pytest

from bsdraft.engine import freebrawlers
from bsdraft.engine import stats as stats_module
from bsdraft.data.balance_eras import current_balance_era, load_balance_eras
from bsdraft.data import dataset
from bsdraft.engine.stats import DraftStats, build_bracketed
from bsdraft.engine.stats_store import load_stats, save_stats, stats_payload
from bsdraft.engine.tiers import match_bracket


DAY = 86400
NOW = 1_800_000_000
TABLES = (
    "b_games", "b_wins", "bm_games", "bm_wins", "map_games", "map_games_recent",
    "syn_games", "syn_wins", "cnt_games", "cnt_wins",
)


def _match(ts=NOW, tier=2, a_won=True, map_id=7, a=(1, 2, 3), b=(4, 5, 6)):
    def player(bid):
        p = {"brawler_id": bid, "power": 11 if bid % 2 else 10}
        if tier is not None:
            p["trophies"] = tier
        return p

    return {"ts": ts, "a_won": a_won, "map_id": map_id,
            "team_a": [player(x) for x in a], "team_b": [player(x) for x in b]}


def _legacy_table(matches, half=21.0, bracket=None, fallback=None, recent_anchor_ts=0):
    """Frozen list-based build, independent of the production streaming implementation."""
    s = SimpleNamespace(n=0, halflife_days=half, bracket=bracket, fallback=fallback,
                        recent_anchor_ts=recent_anchor_ts,
                        pw_recent=defaultdict(lambda: defaultdict(float)))
    for name in TABLES:
        setattr(s, name, defaultdict(float))
    rows = [r for r in matches if r.get("a_won") is not None]
    if bracket is not None:
        rows = [r for r in rows if match_bracket(r) == bracket]
    tss = [int(r.get("ts") or 0) for r in rows]
    s.ts_max = max(tss, default=0)
    anchor = recent_anchor_ts or s.ts_max
    # These constants are intentionally frozen alongside the old algorithm.
    recent_min, free_min = anchor - 3.0 * DAY, anchor - 2.0 * DAY
    weights = ([1.0] * len(tss) if half <= 0 or s.ts_max <= 0 else
               [0.5 ** ((s.ts_max - ts) / (half * DAY)) for ts in tss])
    for r, w, ts in zip(rows, weights, tss):
        won = r["a_won"]
        a = [p["brawler_id"] for p in r["team_a"]]
        b = [p["brawler_id"] for p in r["team_b"]]
        mid = r.get("map_id")
        s.n += 1
        s.map_games[mid] += w
        if anchor > 0 and ts >= recent_min:
            s.map_games_recent[mid] += 1.0
        if bracket is None and 0 < anchor < freebrawlers.POWER_INFERENCE_END_TS and ts >= free_min:
            for p in r["team_a"] + r["team_b"]:
                pw = p.get("power")
                if pw is not None:
                    s.pw_recent[p["brawler_id"]][int(pw)] += 1.0
        for team, win in ((a, won), (b, not won)):
            for x in team:
                s.b_games[x] += w
                s.bm_games[(mid, x)] += w
                if win:
                    s.b_wins[x] += w
                    s.bm_wins[(mid, x)] += w
            for i in range(len(team)):
                for j in range(i + 1, len(team)):
                    key = frozenset((team[i], team[j]))
                    s.syn_games[key] += w
                    if win:
                        s.syn_wins[key] += w
        for x in a:
            for y in b:
                s.cnt_games[(x, y)] += w
                s.cnt_games[(y, x)] += w
                if won:
                    s.cnt_wins[(x, y)] += w
                else:
                    s.cnt_wins[(y, x)] += w
    s.free_brawler_ids = freebrawlers.detect_free(s.pw_recent)
    return s


def _legacy_bracketed(rows, half=21.0, min_matches=3):
    g = _legacy_table(rows, half)
    counts = Counter(b for b in (match_bracket(r) for r in rows
                                if r.get("a_won") is not None) if b)
    br = {bk: _legacy_table(rows, half, bk, g, g.ts_max)
          for bk, count in counts.items() if count >= min_matches}
    return g, br


def _assert_table(actual, expected):
    for name in ("n", "halflife_days", "bracket", "recent_anchor_ts", "ts_max",
                 "free_brawler_ids"):
        assert getattr(actual, name) == getattr(expected, name), name
    for name in TABLES:
        # Same addition order permits exact equality, including tiny recency weights.
        assert dict(getattr(actual, name)) == dict(getattr(expected, name)), name
    assert {k: dict(v) for k, v in actual.pw_recent.items()} == {
        k: dict(v) for k, v in expected.pw_recent.items()}


def _corpus():
    # Unsorted timestamps, stale Bronze bracket, a thin Gold bracket, unknown tier,
    # draws, absent/None/zero timestamps, duplicate brawlers, and cross-team mirrors.
    missing_ts = _match(tier=None, a=(9, 9, 3), b=(9, 5, 6))
    del missing_ts["ts"]
    missing_ts["team_a"][0].pop("power")
    missing_ts["team_a"][1]["power"] = None
    return [
        _match(NOW - 42 * DAY, tier=2, a_won=False, map_id=10),
        _match(NOW, tier=16),
        {"a_won": None, "ts": NOW + 100 * DAY},  # must not set any anchor
        _match(NOW - 21 * DAY, tier=2, map_id=10),
        _match(NOW - 3 * DAY, tier=16, a_won=False, map_id=8),
        _match(NOW - 3 * DAY - 1, tier=16, map_id=9),
        _match(NOW - 10 * DAY, tier=2, map_id=10),
        _match(NOW - 2 * DAY, tier=16, a=(9, 9, 3), b=(9, 5, 6)),
        _match(NOW - 2 * DAY - 1, tier=16),
        _match(NOW - DAY, tier=8),
        _match(0, tier=8),
        _match(None, tier=None, a_won=False),
        missing_ts,
    ]


class _SinglePass:
    """An Iterable (not Iterator) that refuses a second traversal of its source."""
    def __init__(self, rows):
        self.rows = rows
        self.iterated = False

    def __iter__(self):
        assert not self.iterated, "attempted to reopen a single-pass input"
        self.iterated = True
        yield from self.rows


@pytest.mark.parametrize("half", [21.0, 0.0, -1.0, 0.125])
@pytest.mark.parametrize("source", [list, tuple, iter, _SinglePass])
def test_all_tables_match_legacy_for_every_supported_input(half, source):
    rows = _corpus()
    expected_g, expected_br = _legacy_bracketed(rows, half)
    g, br = build_bracketed(matches=source(rows), halflife_days=half, min_matches=3)
    _assert_table(g, expected_g)
    assert list(br) == list(expected_br)
    assert set(br) == {"Bronze", "Legendary"}
    for bk in br:
        assert br[bk].fallback is g
        _assert_table(br[bk], expected_br[bk])
    # The complete serialized shape and six-decimal values remain unchanged.
    assert stats_payload(g, br) == stats_payload(expected_g, expected_br)


def test_decay_uses_brackets_own_anchor_but_rotation_uses_dataset_anchor():
    g, br = build_bracketed(matches=_corpus(), min_matches=3)
    bronze = br["Bronze"]
    assert bronze.ts_max == NOW - 10 * DAY
    assert bronze.recent_anchor_ts == g.ts_max == NOW
    assert bronze.map_games[10] == 0.5 ** (32 / 21) + 0.5 ** (11 / 21) + 1.0
    assert bronze.map_games_recent == {}
    assert bronze.pw_recent == {}
    assert bronze.free_brawler_ids == frozenset()
    assert g.map_games_recent[8] == 1.0  # inclusive three-day edge
    assert 9 not in g.map_games_recent


@pytest.mark.parametrize("rows", [[], [{"a_won": None, "ts": NOW}],
                                  [_match(0), _match(None)]])
def test_empty_draw_only_and_timestamp_less_sources(rows):
    actual = DraftStats(matches=_SinglePass(rows))
    _assert_table(actual, _legacy_table(rows))
    assert actual.ts_max == 0
    assert actual.map_games_recent == {}
    assert actual.pw_recent == {}


def test_direct_filtered_build_keeps_external_recent_anchor():
    rows = _corpus()
    global_stats = DraftStats(matches=rows)
    actual = DraftStats(matches=iter(rows), bracket="Bronze", fallback=global_stats,
                        recent_anchor_ts=NOW + DAY)
    expected = _legacy_table(rows, bracket="Bronze", recent_anchor_ts=NOW + DAY)
    _assert_table(actual, expected)
    assert actual.fallback is global_stats
    # Frozen smoothing formula: a sparse bracket shrinks toward the global smoothed rate.
    global_prior = (global_stats.b_wins[1] + 10) / (global_stats.b_games[1] + 20)
    expected_rate = (expected.b_wins[1] + 20 * global_prior) / (expected.b_games[1] + 20)
    assert actual.brawler_rate(1).winrate == expected_rate
    assert actual.use_rate(1, 7) == global_stats.use_rate(1, 7)


def test_free_detection_inclusive_window_and_sample_threshold(monkeypatch):
    # Power-based detection is switched off after the November update (POWER_INFERENCE_END_TS);
    # this test covers the window/threshold logic, so move the cutoff past the fixture's dates.
    monkeypatch.setattr(freebrawlers, "POWER_INFERENCE_END_TS", NOW + DAY)
    rows = []
    for i in range(300):
        r = _match(NOW - 2 * DAY, a=(101, 102, 103), b=(104, 105, 106))
        for p in r["team_a"] + r["team_b"]:
            p["power"] = 11
        if i < 2:
            r["team_a"][1]["power"] = 10  # 2/300 excludes 102
        if i == 0:
            r["team_a"][2].pop("power")  # 299 slots excludes 103
        rows.append(r)
    rows.extend([_match(NOW, tier=16),
                 _match(NOW - 2 * DAY - 1, a=(101, 102, 103))])
    rows[-1]["team_a"][0]["power"] = 1  # one second too old to contaminate 101
    g, br = build_bracketed(matches=iter(rows), min_matches=300)
    _assert_table(g, _legacy_table(rows))
    assert g.free_brawler_ids == frozenset({101, 104, 105, 106})
    assert br["Bronze"].free_brawler_ids == frozenset()


def test_generated_artifact_roundtrips_with_brackets_and_singleton_synergy(tmp_path):
    expected_g, expected_br = _legacy_bracketed(_corpus())
    g, br = build_bracketed(matches=iter(_corpus()), min_matches=3)
    path = save_stats(g, br, tmp_path / "stats.json.gz")
    loaded, loaded_br = load_stats(path)
    assert stats_payload(loaded, loaded_br) == stats_payload(expected_g, expected_br)
    assert frozenset({9}) in loaded.syn_games
    assert all(s.fallback is loaded for s in loaded_br.values())


def test_explicit_matches_continue_to_take_precedence_over_max_matches():
    rows = _corpus()
    g, br = build_bracketed(matches=iter(rows), max_matches=1, min_matches=3)
    expected_g, expected_br = _legacy_bracketed(rows)
    assert stats_payload(g, br) == stats_payload(expected_g, expected_br)


@pytest.mark.parametrize("bracketed", [False, True])
def test_default_source_excludes_rows_appended_between_passes(monkeypatch, bracketed):
    rows = _corpus()
    calls = 0

    def reopening_source():
        nonlocal calls
        calls += 1
        yield from rows
        if calls > 1:
            # Both the sample count and anchors must describe the first-pass prefix.
            yield _match(NOW + 90 * DAY, tier=22, map_id=99)

    monkeypatch.setattr(stats_module, "iter_matches", reopening_source)
    if bracketed:
        g, br = build_bracketed(min_matches=3)
        expected_g, expected_br = _legacy_bracketed(rows)
        assert stats_payload(g, br) == stats_payload(expected_g, expected_br)
    else:
        _assert_table(DraftStats(), _legacy_table(rows))
    assert calls == 2


@pytest.mark.parametrize("cap", [1, 5, 100])
def test_default_source_preserves_most_recent_cap_before_label_filter(monkeypatch, cap):
    rows = _corpus()
    monkeypatch.setattr(dataset, "iter_matches", lambda path=None, *, min_ts: iter(rows))

    def uncapped_source():
        raise AssertionError("max_matches must not reopen the uncapped dataset")

    monkeypatch.setattr(stats_module, "iter_matches", uncapped_source)
    # recent_matches historically selects by timestamp before draws are filtered.
    # In particular, cap=1 selects only the future draw and produces empty stats.
    selected = dataset.recent_matches(cap)
    expected_g, expected_br = _legacy_bracketed(selected, min_matches=1)
    g, br = build_bracketed(max_matches=cap, min_matches=1)
    assert stats_payload(g, br) == stats_payload(expected_g, expected_br)


def test_balance_cutoff_excludes_old_map_and_pair_cells():
    old = _match(NOW - 2 * DAY, map_id=1, a=(1, 2, 3), b=(4, 5, 6))
    current = _match(NOW, map_id=2, a=(7, 8, 9), b=(10, 11, 12), a_won=False)
    g, br = build_bracketed(
        matches=[old, current],
        min_matches=1,
        analysis_start_ts=NOW - DAY,
        analysis_era_id="test-era",
    )

    assert g.n == 1
    assert g.ts_max == NOW
    assert set(g.map_games) == {2}
    assert set(g.b_games) == {7, 8, 9, 10, 11, 12}
    assert frozenset({1, 2}) not in g.syn_games
    assert (1, 4) not in g.cnt_games
    assert g.analysis_start_ts == NOW - DAY
    assert g.analysis_era_id == "test-era"
    assert br["Bronze"].n == 1
    assert br["Bronze"].analysis_era_id == "test-era"


def test_recent_cap_is_applied_after_balance_cutoff(monkeypatch):
    rows = [
        _match(NOW - 10 * DAY, map_id=1),
        _match(NOW - 2 * DAY, map_id=2),
        _match(NOW, map_id=3),
    ]

    def source(path, *, min_ts):
        assert min_ts == NOW - 3 * DAY
        return iter(rows)

    monkeypatch.setattr(dataset, "iter_matches", source)
    selected = dataset.recent_matches(1, min_ts=NOW - 3 * DAY)
    assert [r["map_id"] for r in selected] == [3]


def test_balance_manifest_has_a_selected_current_era():
    eras = load_balance_eras()
    current = current_balance_era()
    assert current is not None
    assert current in eras
    assert current.start_ts > 0
    assert current.source_url.startswith("https://")
