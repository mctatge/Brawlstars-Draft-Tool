"""The archive-fed stats build: vectorized tables and the set-archive expansion behind them.

``build_tables`` replaces ``DraftStats._build``'s per-match dict loops for the 11.5M-game Ranked
archive. That is only safe if it builds the SAME tables, so the parity tests pin it to the dict
build on synthetic data with the awkward cases the dict loops handle implicitly: a team fielding
one brawler twice (counted twice, singleton synergy key), mirrors across teams, several maps, two
brackets above the table threshold and one below, unknown tiers, timestamps in and out of the
recent window, an era cutoff, and weights that underflow to zero.

``bsdraft.data.archive`` must expand sets exactly as the model comparison's prepare_games.py did,
or the stats and the challenger model would see different games. The tiny-parquet tests pin the
record parsing, the low-tier single-game rule, the dedupe (including across batch and file
boundaries), the era and max_ts windows, and the map-lookup cutoff.
"""
from __future__ import annotations

import gzip
import importlib.util
import inspect
import itertools
import json
import random
import statistics
import time

import numpy as np
import pytest

from bsdraft.constants import REPO_ROOT
from bsdraft.data import archive
from bsdraft.data import reference as R
from bsdraft.data.balance_eras import BalanceEra
from bsdraft.engine.stats import DraftStats, build_bracketed
from bsdraft.engine.stats_tables import build_tables
from bsdraft.engine.tiers import bracket_of_tier

TABLES = ("b_games", "b_wins", "bm_games", "bm_wins", "map_games", "map_games_recent",
          "syn_games", "syn_wins", "cnt_games", "cnt_wins")
DAY = 86400
NOW = 1_795_600_000   # after freebrawlers.POWER_INFERENCE_END_TS, like every current-era game


# --------------------------------------------------------------------------- parity with the dict build

def _tier_of(trophies) -> int:
    """The archive's per-game rule: int(median) of six Ranked tiers, 0 unless all are 1-22."""
    ok = [t for t in trophies if isinstance(t, int) and 1 <= t <= 22]
    return int(statistics.median(ok)) if len(ok) == len(trophies) == 6 else 0


def _synthetic(seed: int = 11, n: int = 700):
    """``(rows, arrays)``: the same games as match dicts and as build_tables inputs."""
    rng = random.Random(seed)
    pool = [16000000 + i for i in range(9)]          # small pool: every pair and matchup repeats
    maps = [15000007, 15000025, 15000118]
    fixed = [  # (team_a, team_b, six trophies or None) the dict loops treat specially
        ([16000001, 16000001, 16000002], [16000003, 16000004, 16000005], [14] * 6),
        ([16000006, 16000006, 16000006], [16000006, 16000007, 16000007], [14] * 6),  # mirror too
        ([16000001, 16000002, 16000003], [16000001, 16000002, 16000003], [11] * 6),  # full mirror
        ([16000004, 16000005, 16000006], [16000007, 16000008, 16000000], [12, 12, 12, 13, 13, 13]),
        ([16000004, 16000005, 16000006], [16000007, 16000008, 16000000], [13, 13, 13, 14, 14, 14]),
    ]
    rows, arrays = [], {k: [] for k in ("team_a", "team_b", "map_id", "ts", "a_won", "tier")}
    for i in range(n):
        if i < len(fixed):
            a, b, trophies = fixed[i]
        else:
            a = [rng.choice(pool) for _ in range(3)]    # with replacement: duplicates are common
            b = [rng.choice(pool) for _ in range(3)]
            roll = rng.random()
            centre = 11 if roll < 0.4 else 14 if roll < 0.8 else 17 if roll < 0.9 else None
            trophies = None if centre is None else rng.sample(
                [centre - 1, centre, centre, centre, centre + 1, centre + 1], 6)
        ts = NOW if i == n - 1 else NOW - rng.randrange(0, 30 * DAY)
        won, mid = rng.random() < 0.5, rng.choice(maps)
        players = [{"trophies": t} for t in trophies] if trophies else [{} for _ in range(6)]
        rows.append({
            "team_a": [dict(players[j], brawler_id=x) for j, x in enumerate(a)],
            "team_b": [dict(players[3 + j], brawler_id=x) for j, x in enumerate(b)],
            "a_won": won, "map_id": mid, "ts": ts,
        })
        for key, value in (("team_a", a), ("team_b", b), ("map_id", mid), ("ts", ts),
                           ("a_won", won), ("tier", _tier_of(trophies or [None] * 6))):
            arrays[key].append(value)
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    arrays["tier"] = arrays["tier"].astype(np.int16)
    return rows, arrays


def _assert_same(got: DraftStats, want: DraftStats) -> None:
    assert got.n == want.n
    assert got.ts_max == want.ts_max
    assert (got.bracket, got.halflife_days, got.recent_anchor_ts) == \
        (want.bracket, want.halflife_days, want.recent_anchor_ts)
    assert (got.analysis_start_ts, got.analysis_era_id) == (want.analysis_start_ts, want.analysis_era_id)
    assert got.free_brawler_ids == want.free_brawler_ids == frozenset()
    for name in TABLES:
        g, w = getattr(got, name), getattr(want, name)
        assert set(g) == set(w), f"{name}: key sets differ"
        off = {k: (g[k], w[k]) for k in w if abs(g[k] - w[k]) > 1e-9}
        assert not off, f"{name}: {off}"
    # JSON-serializable plain ints, as the dict build's keys are
    assert all(type(k) is int for k in got.b_games)
    assert all(type(m) is int and type(b) is int for m, b in got.bm_games)


@pytest.mark.parametrize("halflife", [21.0, 0.0, 0.001])   # 0.001 d: old weights underflow to 0
@pytest.mark.parametrize("start", [0, NOW - 20 * DAY])
@pytest.mark.parametrize("chunk", [1 << 20, 37])              # 37: many partial accumulations
def test_tables_match_the_dict_build(halflife, start, chunk):
    rows, arr = _synthetic()
    want_g, want_br = build_bracketed(halflife_days=halflife, min_matches=100, matches=rows,
                                      analysis_start_ts=start, analysis_era_id="era-x")
    got_g, got_br = build_tables(arr["team_a"], arr["team_b"], arr["map_id"], arr["ts"],
                                 arr["a_won"], arr["tier"], halflife_days=halflife,
                                 min_bracket_matches=100, analysis_start_ts=start,
                                 analysis_era_id="era-x", chunk_rows=chunk)
    _assert_same(got_g, want_g)
    _assert_same(got_g, DraftStats(rows, halflife_days=halflife, analysis_start_ts=start,
                                   analysis_era_id="era-x"))
    assert set(got_br) == set(want_br) == {bracket_of_tier(11), bracket_of_tier(14)}
    for name, table in got_br.items():
        assert table.fallback is got_g
        _assert_same(table, want_br[name])


def test_the_awkward_cases_really_occur():
    # Guards the parity test's coverage: without these the dict-loop quirks go unexercised.
    rows, arr = _synthetic()
    g, _ = build_bracketed(min_matches=100, matches=rows)
    assert frozenset({16000001}) in g.syn_games and frozenset({16000006}) in g.syn_games
    assert (16000001, 16000001) in g.cnt_games                  # a brawler on both teams
    assert any(t == 0 for t in arr["tier"]) and len(set(arr["map_id"].tolist())) == 3
    assert sum(1 for r in rows if r["ts"] < NOW - 3 * DAY) > 0 < len(g.map_games_recent)
    lone = bracket_of_tier(17)
    assert 0 < sum(1 for t in arr["tier"] if bracket_of_tier(int(t)) == lone) < 100   # below threshold
    assert bracket_of_tier(int(arr["tier"][3])) != bracket_of_tier(int(arr["tier"][4]))  # 12.5 vs 13.5


def test_no_games_gives_empty_tables():
    empty = np.zeros((0, 3), dtype=np.int64)
    g, br = build_tables(empty, empty, np.zeros(0, np.int64), np.zeros(0, np.int64),
                         np.zeros(0, bool), np.zeros(0, np.int16))
    _assert_same(g, DraftStats([]))
    assert br == {}


def test_misaligned_inputs_are_refused():
    team = np.full((2, 3), 16000000)
    with pytest.raises(ValueError):
        build_tables(team, team[:1], np.zeros(2, int), np.zeros(2, int), np.zeros(2, bool))


# --------------------------------------------------------------------------- the set archive

def _pq():
    """pyarrow is a home-build dependency (requirements.txt), not a serve one: skip without it."""
    pytest.importorskip("pyarrow")
    import pyarrow as pa_
    import pyarrow.parquet as pq_
    return pa_, pq_


T = 1_795_000_000                    # 2026-11-18, inside the 2026-11-11 era
BRAWLER = {b.name: b.id for b in R.load_brawlers()}
A_NAMES = ("Shelly", "8-Bit", "Mr. P")          # written upper-case, as the archive does
B_NAMES = ("Colt", "El Primo", "Brock")
HRM, TD = 15000007, 15000025          # Hard Rock Mine (Gem Grab), Triple Dribble (Brawl Ball)
_LOBBIES = itertools.count()          # default tags: a fresh lobby per set


def _when(ts: int) -> str:
    return time.strftime("%Y%m%dT%H%M%S.000Z", time.gmtime(ts))


def _set(ts, record, *, elo=(14,) * 6, tags=None, a=A_NAMES, b=B_NAMES, game_map="Triple Dribble"):
    lobby = next(_LOBBIES)
    tags = tags or tuple(f"#L{lobby}P{i}" for i in range(6))
    mode = "gemGrab" if game_map == "Hard Rock Mine" else "brawlBall"
    row = {"battle_time": _when(ts), "map": game_map, "mode": mode, "record": record}
    for i, (side, slot) in enumerate((s, k) for s in (1, 2) for k in range(3)):
        row[f"t{side}_b{slot}_name"] = (a + b)[i].upper()
        row[f"t{side}_b{slot}_elo"] = elo[i]
        row[f"t{side}_b{slot}_tag"] = tags[i]
    return row


LOBBY = ("#AAA", "#BBB", "#CCC", "#DDD", "#EEE", "#FFF")
SETS = [
    _set(T - 100, "T1-T1"),                                         # before the era window
    _set(T, "T1-T2-T1", tags=LOBBY, game_map="Hard Rock Mine"),     # 3 games, at min_ts
    # --- file boundary ---
    _set(T, "T2-T1-T2", tags=LOBBY[3:] + LOBBY[:3], a=B_NAMES, b=A_NAMES,
         game_map="Hard Rock Mine"),                                # same set, other perspective
    _set(T + 10, "T1-D-T2-T2"),                                     # 3 games, draw dropped
    _set(T + 10, "T1-T1-T2"),                                       # decided before its end: bad
    _set(T + 20, "D"),                                              # no decisive game
    _set(T + 20, "T2", elo=(11, 12, 11, 11, 12, 11)),               # low-tier single game
    _set(T + 30, "T1", elo=(12, 12, 12, 12, 12, 13)),               # single game, not all low
    _set(T + 40, "D-D-T1-T1"),                                      # 2 games
    _set(T + 50, "T1-T2", tags=("#M", "#N", "#O", "#P", "#Q", "#R")),  # undecided first copy...
    _set(T + 50, "T2-T2", tags=("#R", "#Q", "#P", "#O", "#N", "#M")),  # ...cannot shadow this one
    _set(T + 60, "T2-T2", elo=(13, 14, 14, 15, 15, 16)),            # tier int(14.5) = 14
    _set(T + 60, "T1-T1", elo=(14, 14, 0, 14, 14, 14)),             # an unplaced player: tier 0
    _set(T + 70, "T2-T1-T1"),                                       # at max_ts
    _set(T + 80, "T1-T1"),                                          # after max_ts; newest set
]
EXPECTED_WON = ([True, False, True] + [True, False, False] + [False] + [True, True]
                + [False, False] + [False, False] + [True, True] + [False, True, True])


def _write_archive(root, sets=SETS, split=2, battles=None):
    pa_, pq_ = _pq()
    (root / "ranked-sets").mkdir(parents=True)
    for name, chunk in (("season55", sets[:split]), ("season56", sets[split:])):
        if chunk:
            pq_.write_table(pa_.Table.from_pylist(chunk), root / "ranked-sets" / f"{name}.parquet")
    battles = battles if battles is not None else [
        {"match_key": "a", "battle_time": _when(T - 500), "map_id": HRM,
         "map_name": "Hard Rock Mine", "mode": "gemGrab"},
        # Exactly the newest set's time: still inside the archive period, so it counts.
        {"match_key": "b", "battle_time": _when(T + 80), "map_id": TD,
         "map_name": "Triple Dribble", "mode": "brawlBall"},
        # A later rotation reusing the name for another id: must be ignored, or the name is
        # ambiguous and the build refuses.
        {"match_key": "c", "battle_time": _when(T + 81), "map_id": 15000305,
         "map_name": "Hard Rock Mine", "mode": "gemGrab"},
    ]
    with gzip.open(root / "ranked-battles.jsonl.gz", "wt") as fh:
        for row in battles:
            fh.write(json.dumps(row) + "\n")
    return root


@pytest.mark.parametrize("record,label,winners", [
    ("T1-T1", 1, [1, 1]), ("T2-T1-T1", 1, [0, 1, 1]), ("T1-D-T2-T2", 0, [1, 0, 0]),
    ("D-D-T2-T2", 0, [0, 0]), ("T1", 3, [1]), ("T2", 2, [0]),
    ("D", -1, None), ("T1-T2", -1, None), ("T1-T1-T2", -1, None), ("T1-D-D", -1, None),
    ("T1-X-T1", -1, None), ("", -1, None),
])
def test_record_parsing_is_first_to_two(record, label, winners):
    assert archive.record_label(record) == label
    assert archive.game_winners(record) == winners


@pytest.mark.parametrize("batch_rows", [1, 2, 3, 64])   # splits the duplicate across batches
def test_sets_expand_to_decisive_games(tmp_path, batch_rows):
    games = archive.load_games(_write_archive(tmp_path), min_ts=T, max_ts=T + 70, batch_rows=batch_rows)
    assert games.a_won.tolist() == EXPECTED_WON
    assert games.ts.tolist() == [T] * 3 + [T + 10] * 3 + [T + 20] + [T + 40] * 2 + [T + 50] * 2 \
        + [T + 60] * 4 + [T + 70] * 3
    assert games.team_a.dtype == games.team_b.dtype == np.int64 and games.team_a.shape == (18, 3)
    assert games.team_a[0].tolist() == [BRAWLER[n] for n in A_NAMES]      # official 16000xxx ids
    assert games.team_b[0].tolist() == [BRAWLER[n] for n in B_NAMES]
    assert games.map_id.tolist() == [HRM] * 3 + [TD] * 15
    assert games.tier.dtype == np.int16
    assert games.tier.tolist() == [14] * 6 + [11] + [14] * 4 + [14, 14, 0, 0] + [14] * 3
    assert games.archive_last_ts == T + 80
    assert games.map_name_ids == {"Hard Rock Mine": HRM, "Triple Dribble": TD}
    audit = games.audit
    assert (audit["rows_read"], audit["input_sets"], audit["sets_outside_window"]) == (15, 13, 2)
    assert audit["no_decisive_record"] == 3
    assert audit["single_record_not_low_tier"] == 1
    assert audit["duplicate_final_time_and_lobby"] == 1
    assert (audit["sets_used"], audit["single_game_sets_used"]) == (8, 1)
    assert (audit["games"], audit["games_unknown_tier"]) == (18, 2)


ERA = BalanceEra(id="test-era", label="test era", start_ts=T - 1000, precision="day")


def test_window_defaults_to_the_era_and_max_ts_is_optional(tmp_path, monkeypatch):
    # Pinned era: the repo's current one moves on with every balance patch.
    monkeypatch.setattr(archive, "current_balance_era", lambda: ERA)
    games = archive.load_games(_write_archive(tmp_path))          # era start .. archive end
    assert len(games) == 18 + 2 + 2                                # + the T-100 and T+80 sets
    assert games.audit["sets_outside_window"] == 0
    monkeypatch.setattr(archive, "current_balance_era", lambda: BalanceEra("late", "late", T + 1, "day"))
    assert len(archive.load_games(tmp_path)) == 22 - 2 - 3        # without the T-100 set and T's 3
    assert len(archive.load_games(tmp_path, min_ts=T + 61, max_ts=T + 79)) == 3


def test_map_lookup_stops_at_the_newest_set(tmp_path):
    _write_archive(tmp_path, sets=SETS[:-1])          # newest set now T+70: TD's only log is later
    with pytest.raises(ValueError, match="Triple Dribble"):
        archive.load_games(tmp_path, min_ts=T)


def test_unknown_names_and_unsorted_input_are_refused(tmp_path):
    bad = [_set(T, "T1-T1", a=("Shelly", "Colt", "Not A Brawler"))]
    with pytest.raises(ValueError, match="NOT A BRAWLER"):
        archive.load_games(_write_archive(tmp_path / "names", sets=bad, split=1), min_ts=T)
    with pytest.raises(ValueError, match="sorted"):
        archive.load_games(_write_archive(tmp_path / "order", sets=[SETS[3], SETS[1]], split=2),
                           min_ts=T)


def test_archive_games_feed_build_tables(tmp_path):
    games = archive.load_games(_write_archive(tmp_path), min_ts=T, max_ts=T + 70)
    g, br = build_tables(games.team_a, games.team_b, games.map_id, games.ts, games.a_won,
                         games.tier, min_bracket_matches=1)
    assert g.n == 18 and g.ts_max == T + 70
    assert {k: s.n for k, s in br.items()} == {bracket_of_tier(11): 1, bracket_of_tier(14): 15}
    assert g.b_games[BRAWLER["Shelly"]] > 0 and g.map_games[HRM] > 0


# --------------------------------------------------------------------------- the export script

def _exporter():
    spec = importlib.util.spec_from_file_location(
        "export_archive_stats_under_test", REPO_ROOT / "backend" / "scripts" / "export_archive_stats.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_export_writes_a_mergeable_artifact(tmp_path, monkeypatch):
    from bsdraft.engine.stats_store import load_stats, save_stats
    if "meta" not in inspect.signature(save_stats).parameters:
        pytest.skip("stats_store has no meta contract yet")
    exporter = _exporter()
    monkeypatch.setattr(exporter, "current_balance_era", lambda: ERA)
    archive_dir = _write_archive(tmp_path / "archive")
    out = exporter.export(archive_dir, tmp_path / "stats_archive.json.gz", max_ts=T + 70)
    payload = json.loads(gzip.decompress(out.read_bytes()))
    assert {k: payload[k] for k in ("source", "unit", "ts_max", "games")} == {
        "source": "archive:archive", "unit": "ranked_game", "ts_max": T + 70, "games": 20}
    assert payload["global"]["ts_max"] == T + 70
    # The default window IS the era, so the stamp matches what the API's era check demands.
    assert (payload["analysis_start_ts"], payload["analysis_era_id"]) == (ERA.start_ts, ERA.id)
    g, _ = load_stats(out)
    assert g.n == 20 and g.ts_max == T + 70
    assert dict(g.map_games_recent) == {} and g.free_brawler_ids == frozenset()
    # A later window keeps the era id (its games are that era's) but stamps its own start, which
    # the API's era check then refuses to merge into the era's live tables.
    later = exporter.export(archive_dir, tmp_path / "later.json.gz", min_ts=T, max_ts=T + 70)
    payload = json.loads(gzip.decompress(later.read_bytes()))
    assert (payload["analysis_start_ts"], payload["analysis_era_id"], payload["games"]) == (T, ERA.id, 18)
