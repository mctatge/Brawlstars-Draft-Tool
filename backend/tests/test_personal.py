"""Unit tests for the personal-win-rate layer (bsdraft.engine.personal).

Pure in-memory synthetic matches — no disk, no network — so the tricky bits are pinned:
self-perspective W/L (the player isn't always on team A), match_key de-duplication, one record
pooled across maps and anchored to the drafted map's population rate, the fitted shrinkage
strength, and omitting brawlers the player never touched.

    PYTHONPATH=backend python -m pytest backend/tests/test_personal.py    # or run directly
"""
from __future__ import annotations

from bsdraft.engine.personal import PERSONAL_PRIOR, PersonalStats
from bsdraft.engine.readiness import HISTORY_CAP
from bsdraft.engine.stats import _rate

TOL = 1e-9


def mk(key, team_a, team_b, a_won, map_id, ts=0):
    """team_a/team_b: list of (tag, brawler_id). Builds a stored-shape Match dict."""
    a = [{"tag": t, "brawler_id": b} for t, b in team_a]
    b = [{"tag": t, "brawler_id": b} for t, b in team_b]
    return {
        "match_key": key, "ts": ts, "a_won": a_won, "map_id": map_id,
        "team_a": a, "team_b": b, "player_tags": [p["tag"] for p in a + b],
    }


# AAA: win w/ brawler 1 on map 100 (team A); loss w/ 1 on map 100 (team B, a_won still True);
# win w/ 1 on map 200; plus a duplicate copy of the first game (same match_key).
MATCHES = [
    mk("k1", [("AAA", 1), ("B", 2), ("C", 3)], [("D", 4), ("E", 5), ("F", 6)], True, 100),
    mk("k2", [("D", 4), ("E", 5), ("F", 6)], [("AAA", 1), ("B", 2), ("C", 3)], True, 100),
    mk("k3", [("AAA", 1), ("B", 2), ("C", 3)], [("D", 4), ("E", 5), ("F", 6)], True, 200),
    mk("k1", [("AAA", 1), ("B", 2), ("C", 3)], [("D", 4), ("E", 5), ("F", 6)], True, 100),  # dup
]


def _ps():
    return PersonalStats("AAA", MATCHES, fallback=None, halflife_days=0.0)


def test_dedup_by_match_key():
    assert _ps().n == 3  # four rows in, one duplicate dropped


def test_self_perspective_flip():
    # AAA went 2-1 with brawler 1: the team-B game (a_won=True) must count as a loss.
    r = _ps().brawler_rate(1)
    assert r.games == 3.0
    assert abs(r.raw_winrate - 2.0 / 3.0) < TOL


def test_record_is_pooled_across_maps():
    """A per-map split was measured to add nothing, and shrinking it toward an all-maps record that
    already holds the same games counted them twice. Every map reads the one pooled record."""
    ps = _ps()
    for map_id in (None, 100, 200, 300):
        r = ps.brawler_rate(1, map_id)
        assert r.games == 3.0
        assert abs(r.raw_winrate - 2.0 / 3.0) < TOL


def test_shrinks_with_the_fitted_personal_prior():
    """Not the population tables' PRIOR=20, which predicted worse than ignoring the record."""
    r = _ps().brawler_rate(1)
    assert abs(r.winrate - (2.0 + PERSONAL_PRIOR * 0.5) / (3.0 + PERSONAL_PRIOR)) < TOL
    assert 0.5 < r.winrate < r.raw_winrate
    assert abs(r.confidence - 3.0 / (3.0 + PERSONAL_PRIOR)) < TOL


class _MapStats:
    """Population stand-in whose rate depends on the map, to see which anchor a record shrinks to."""

    def __init__(self, rates):
        self.rates = rates

    def brawler_rate(self, bid, map_id=None):
        return _rate(0.0, 0.0, prior_rate=self.rates.get(map_id, 0.5))


def test_map_picks_the_anchor_not_the_sample():
    pop = _MapStats({100: 0.60, 200: 0.40})
    ps = PersonalStats("AAA", MATCHES, fallback=pop, halflife_days=0.0)
    on_100, on_200 = ps.brawler_rate(1, 100), ps.brawler_rate(1, 200)
    assert on_100.games == on_200.games == 3.0               # same record...
    assert abs(on_100.winrate - (2.0 + PERSONAL_PRIOR * 0.60) / (3.0 + PERSONAL_PRIOR)) < TOL
    assert abs(on_200.winrate - (2.0 + PERSONAL_PRIOR * 0.40) / (3.0 + PERSONAL_PRIOR)) < TOL
    assert ps.baseline_rate(1, 100) == 0.60                  # ...measured against each map's meta


def test_one_won_set_stays_a_small_fitted_move():
    """The board that motivated the fit: a 2-0 set on El Primo floated it over a meta pick 4 points
    better. Shrinkage holds a first-ever 2-0 on a 55% brawler to under two points of fitted rate
    (the raw record says +45); the game-count ramp in scoring then caps the score move at
    HISTORY_CAP * 2 / HISTORY_FULL_GAMES (pinned in test_readiness)."""
    rows = [mk(f"w{i}", [("AAA", 1)], [("D", 4)], True, 100) for i in range(2)]
    ps = PersonalStats("AAA", rows, fallback=_MapStats({100: 0.55}), halflife_days=0.0)
    edge = ps.brawler_rate(1, 100).winrate - ps.baseline_rate(1, 100)
    assert 0.0 < edge < 2 * HISTORY_CAP


def test_never_played_brawler_has_no_signal():
    ps = _ps()
    assert ps.games_on(4) == 0.0           # AAA only ever used brawler 1
    never = ps.brawler_rate(4)
    assert never.games == 0.0              # callers gate on this and omit the component
    assert abs(never.winrate - 0.5) < TOL  # echoes the prior, contributes nothing


def test_absent_tag_builds_empty():
    assert PersonalStats("ZZZ", MATCHES, fallback=None, halflife_days=0.0).n == 0


def test_analysis_cutoff_excludes_old_personal_matches():
    rows = [
        mk("old", [("AAA", 1)], [("D", 4), ("E", 5), ("F", 6)], True, 100, ts=10),
        mk("current", [("AAA", 1)], [("D", 4), ("E", 5), ("F", 6)], False, 200, ts=20),
    ]
    ps = PersonalStats("AAA", rows, halflife_days=0.0, analysis_start_ts=20)
    assert ps.n == 1
    assert ps.games_on(1) == 1.0
    assert ps.brawler_rate(1).raw_winrate == 0.0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} passed")
