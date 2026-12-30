"""The Buffy panel and its estimator, on synthetic panels with a known planted effect.

The panel's claim is that exact, visit-bracketed ownership recovers the Buffy effect even when
(a) better players own more Buffies, (b) everyone's win rate drifts over the panel, and (c) players
drop a brawler after losing with it. ``_panel`` plants the first two and ``_quitting_panel`` the
third, which broke the first design (player-brawler fixed effects).

    PYTHONPATH=backend python -m pytest backend/tests/test_buffy_build.py -q
"""
from __future__ import annotations

import math
import random

import numpy as np
import pytest

from bsdraft.collect.buffy_panel import informative, summarize_visit
from bsdraft.data.buffy_build import (
    DAY,
    DEFAULTS,
    Panel,
    _level,
    _set_numbers,
    _whiten,
    classify,
    estimate,
    event_fit,
    first_days,
    lead_indicator,
    matched_dates,
    placebo_rows,
    ship_value,
    twfe,
)

T0 = 1_796_000_000


def _panel(effect: float, n_players: int = 1500, days: int = 21, seed: int = 3,
           acquire_after_streak: float = 0.0, streak_days: int = 3):
    """Daily visits for players with one or two Buffy-brawler units.

    Skill is wide and correlated with ownership (owners are better), a common downward drift runs
    through the panel, and about half of the units with something missing acquire it mid-panel.
    ``acquire_after_streak`` plants the confound the lead test exists for: a temporary win-rate
    bump in the days right before an acquisition."""
    rng = random.Random(seed)
    visits = []
    for i in range(n_players):
        tag = f"P{i}"
        units = []
        for b in rng.sample([16000031, 16000041, 16000035], rng.choice([1, 2])):
            skill = rng.uniform(-0.15, 0.15)
            k0 = rng.choices([0, 1, 2, 3], weights=[1 + 30 * (skill + .15), 1, 1, 2])[0]
            acq = rng.randint(3, days - 3) if k0 and rng.random() < 0.5 else None
            units.append(dict(bid=b, skill=skill, k0=k0, acq=acq))
        for d in range(days):
            games, bf = [], {}
            for u in units:
                owned_all = u["acq"] is not None and d >= u["acq"]
                k = 0 if owned_all else u["k0"]
                bf[str(u["bid"])] = [1] * (3 - k) + [0] * k
                for g in range(rng.choice([0, 1, 1, 2, 3])):
                    ts = T0 + d * DAY + 3600 + g * 600
                    streak = (acquire_after_streak if u["acq"] is not None
                              and u["acq"] - streak_days <= d < u["acq"] else 0.0)
                    p = 0.5 + u["skill"] - 0.003 * d + effect * k + streak
                    won = int(rng.random() < p)
                    games.append([f"{tag}-{u['bid']}-{d}-{g}", ts, u["bid"], won, 15])
            # the visit happens at the end of the day: it sees today's ownership and games
            visits.append({"tag": tag, "ts": T0 + d * DAY + 20 * 3600, "bf": bf, "hc": {},
                           "games": games})
    return visits


def _quitting_panel(effect: float, n_players: int = 6000, days: int = 28, seed: int = 11,
                    quit_loss: float = 0.35, quit_win: float = 0.12, skill_buys: float = 0.0,
                    buyers_stay: float = 1.0, wins_buy: float = 0.0):
    """Constant skill, and players who drop a brawler after losing a set with it.

    Nobody gets worse, so any decline an estimator reports is its own. ``skill_buys`` ties the
    chance of buying to skill, ``buyers_stay`` scales the quit rate after a purchase, and
    ``wins_buy`` ties buying to the last set's result."""
    rng = random.Random(seed)
    visits = []
    for i in range(n_players):
        tag = f"Q{i}"
        units = [dict(bid=b, skill=rng.gauss(0, 0.05), k=rng.choice([1, 2, 3]), on=True,
                      first=rng.randint(0, 10), bought=False, last=0.5)
                 for b in rng.sample([16000031, 16000041, 16000035], 2)]
        for d in range(days):
            games = []
            for u in units:
                if not u["on"] or d < u["first"]:
                    continue
                hazard = 0.05 * (1 + skill_buys * u["skill"] / 0.05) * (1 + wins_buy * (u["last"] - .5))
                if u["k"] and rng.random() < hazard:
                    u["k"] -= rng.randint(1, u["k"])
                    u["bought"] = True
                p, wins, n = 0.48 + u["skill"] + effect * u["k"], 0, 0
                while wins < 2 and n - wins < 2:
                    won = int(rng.random() < p)
                    games.append([f"{tag}-{u['bid']}-{d}-{n}", T0 + d * DAY + u["bid"] % 100 * 60
                                  + 3600 + n * 120, u["bid"], won, 15])
                    wins, n = wins + won, n + 1
                u["last"] = float(wins == 2)
                stop = quit_win if wins == 2 else quit_loss
                u["on"] = rng.random() >= stop * (buyers_stay if u["bought"] else 1.0)
            # the visit opens the day, so it sees yesterday's games and no purchase made today
            bf = {str(u["bid"]): [1] * (3 - u["k"]) + [0] * u["k"] for u in units}
            visits.append({"tag": tag, "ts": T0 + d * DAY + 20 * 3600, "bf": bf, "hc": {},
                           "games": games})
    return visits


def test_recovers_planted_effect_through_selection_and_drift():
    rows = classify(_panel(effect=-0.03))
    r = twfe(rows, cap=30)
    assert r["movers"] > 300
    assert abs(r["beta"] - (-0.03)) < 3 * r["se"] + 0.003, r


def test_naive_owner_contrast_is_wrong_on_the_same_panel():
    """Owners are better players, so a raw by-k mean comparison points the wrong way."""
    rows = classify(_panel(effect=-0.03))
    by_k = {}
    for r in rows:
        by_k.setdefault(r[5], []).append(r[3])
    naive = (sum(by_k[3]) / len(by_k[3]) - sum(by_k[0]) / len(by_k[0])) / 3
    assert naive < -0.03 - 0.005         # skill selection inflates the naive deficit


def test_placebo_is_clean_when_there_is_no_effect_and_when_there_is():
    for eff in (0.0, -0.03):
        rows = classify(_panel(effect=eff, seed=5))
        plc = twfe(placebo_rows(rows, seed=7), cap=30)
        assert abs(plc["beta"]) < 3 * plc["se"] + 0.002, plc


def test_lead_test_catches_a_pre_acquisition_streak():
    rows = classify(_panel(effect=0.0, acquire_after_streak=0.12, seed=9))
    r = twfe(rows, cap=30, extra=lead_indicator(rows, 3.0))
    assert r["lead_z"] > 2.0, r
    clean = classify(_panel(effect=-0.03, seed=9))
    r2 = twfe(clean, cap=30, extra=lead_indicator(clean, 3.0))
    assert abs(r2["lead_z"]) < 3.0, r2


def test_estimate_ships_a_conservative_constant_only_through_the_gates():
    small = {"min_acquirers": 300, "placebo_max_se": 0.05, "draws": 2}
    out = estimate(classify(_panel(effect=-0.04, n_players=3000)), small)
    assert out["placebo_ok"] and out["lead_ok"] and out["shippable"], out
    assert out["ok"]
    assert 0.0 <= out["ship"] <= 0.04
    # a placebo too noisy to fail is not a pass
    strict = estimate(classify(_panel(effect=-0.04, n_players=1000)), {**small, "placebo_max_se": 1e-4})
    assert not strict["placebo_ok"] and strict["ship"] is None
    none = estimate(classify(_panel(effect=0.0, n_players=1500)), small)
    assert not none["ok"] and none["ship"] is None


# --------------------------------------------------------------------------- loss-driven quitting

def _fit(rows, **kw):
    a = Panel(rows)
    never = np.isinf(a.u_acq)
    control = matched_dates(a, a.u_acq, never & (a.u_k0 > 0), 2, np.random.default_rng(1))
    return event_fit(a, a.u_acq, control, np.ones(len(never), bool), False, DEFAULTS, **kw)


@pytest.fixture(scope="module")
def quitters():
    """No Buffy effect, constant skill, players who drop a brawler after losing."""
    return classify(_quitting_panel(effect=0.0, n_players=5000, seed=3))


def test_quitting_after_losses_breaks_unit_fixed_effects(quitters):
    """The cause of the failed placebo: nobody declines and there is no effect, yet it reads
    several points, because a unit's mean already contains its losing exit."""
    old = twfe(placebo_rows(quitters, seed=7), cap=30)
    assert old["beta"] > 0.02 and old["z"] > 5, old


def test_random_effects_read_zero_when_players_quit_after_losses(quitters):
    r = _fit(quitters)
    assert r["movers"] > 500
    assert abs(r["beta"]) < 3 * r["se"], r


@pytest.mark.parametrize("confound", [{}, {"skill_buys": 0.5, "buyers_stay": 0.4}])
def test_random_effects_recover_the_effect_when_players_quit_after_losses(confound):
    """Also when better players buy more, and when buyers stop quitting after they buy."""
    r = _fit(classify(_quitting_panel(effect=-0.03, n_players=5000, seed=4, **confound)))
    assert abs(r["beta"] + 0.03) < 3 * r["se"], r
    assert r["z"] < -3, r


def test_pretrend_catches_a_run_up_that_starts_before_the_lead_window():
    long = _fit(classify(_panel(effect=0.0, acquire_after_streak=0.12, streak_days=9, seed=9)),
                pretrend=True)
    assert long["pretrend_z"] > 2.0, long
    clean = _fit(classify(_panel(effect=-0.03, seed=9)), pretrend=True)
    assert abs(clean["pretrend_z"]) < 3.0, clean


def test_whitening_matches_the_dense_covariance():
    rng = np.random.default_rng(0)
    sets, units, players = (np.array(x) for x in
                            ([0, 0, 1, 2, 2, 2, 3, 4], [0, 0, 0, 1, 1, 1, 2, 2], [0] * 6 + [1] * 2))
    ratios = [0.4, 0.2, 0.1]
    V = np.eye(8) + sum(q * (ids[:, None] == ids[None]) for q, ids in
                        zip(ratios, (sets, units, players)))
    M = rng.normal(size=(8, 3))
    W, logdet = _whiten(M, [_level(x) for x in (sets, units, players)], ratios)
    assert np.allclose(W.T @ W, M.T @ np.linalg.inv(V) @ M)
    assert math.isclose(logdet, np.linalg.slogdet(V)[1])


def test_pretend_dates_copy_play_and_use_each_unit_once(quitters):
    a = Panel(quitters)
    pool = np.isinf(a.u_acq) & (a.u_k0 > 0)
    at = matched_dates(a, a.u_acq, pool, 2, np.random.default_rng(0))
    got = np.isfinite(at)
    assert got.sum() > 1000 and not (got & ~pool).any()
    assert (at[got] <= a.u_last[got]).all()             # inside the days the player was watched
    n, _ = a.history(np.where(got, at, a.u_first) - DAY, False)
    assert (n[got] > 0).all()                            # and after they had played the brawler


def test_set_numbers_end_at_two_wins_or_losses_a_pause_or_a_new_brawler():
    g = [["a", 0, 1, 1], ["b", 100, 1, 0], ["c", 200, 1, 1], ["d", 300, 1, 1], ["e", 900, 1, 1],
         ["f", 1000, 2, 0]]
    assert list(_set_numbers(g).values()) == [0, 0, 0, 1, 2, 3]


# --------------------------------------------------------------------------- classification

def _v(tag, ts, bf, games=()):
    return {"tag": tag, "ts": ts, "bf": bf, "hc": {}, "games": list(games)}


def test_games_between_visits_that_bracket_an_acquisition_are_dropped():
    visits = [
        _v("A", 10, {"7": [1, 1, 0]}, [["m0", 5, 7, 1, 15]]),
        _v("A", 100, {"7": [1, 1, 0]}, [["m1", 50, 7, 1, 15]]),
        _v("A", 300, {"7": [1, 1, 1]}, [["m2", 200, 7, 0, 15], ["m3", 300, 7, 1, 15]]),
        _v("A", 500, {"7": [1, 1, 1]}, [["m4", 400, 7, 1, 15]]),
    ]
    rows = {r[2]: r for r in classify(visits)}
    assert rows[50][5] == 1               # before the last missing visit -> missing
    assert 200 not in rows                # between the visits -> unknown, dropped
    assert rows[300][5] == 0 and rows[400][5] == 0
    assert rows[50][6] == 300             # acquisition time = first visit showing it owned
    # before the first visit, a slot already owned at that visit may have been bought after the
    # game: unknown, so the game is dropped rather than guessed
    assert 5 not in rows


def test_a_lost_buffy_drops_the_unit_and_duplicates_count_once():
    visits = [
        _v("B", 100, {"7": [1, 1, 1], "8": [0, 0, 0]}, [["x", 90, 7, 1, 15], ["y", 90, 8, 1, 15]]),
        _v("B", 200, {"7": [0, 1, 1], "8": [0, 0, 0]}, [["x", 90, 7, 1, 15], ["y", 90, 8, 1, 15]]),
    ]
    rows = classify(visits)
    assert [r[1] for r in rows] == [8]    # unit 7 "lost" a Buffy -> dropped; y counted once


def test_ship_value_rules():
    assert ship_value(-0.03, 0.004, 2.0, 0.005, 0.005) == 0.020
    assert ship_value(-0.03, 0.004, 2.0, 0.012, 0.005) == 0.015
    assert ship_value(+0.02, 0.001, 2.0, 0.005, 0.005) == 0.0
    assert ship_value(float("nan"), 0.01, 2.0, 0.005, 0.005) == 0.0


# --------------------------------------------------------------------------- panel collector

def _brawler(bid, buffies):
    return {"id": bid, "power": 11, "gadgets": [{"id": 1}], "starPowers": [{"id": 2}],
            "gears": [], "hyperCharges": [{"id": 3}], "buffies": buffies}


def _battle(tag, bid, result, ts="20261206T120000.000Z"):
    me = {"tag": tag, "brawler": {"id": bid, "power": 11, "trophies": 15}}
    others = [{"tag": f"#O{i}", "brawler": {"id": 16000000, "power": 11, "trophies": 15}}
              for i in range(5)]
    return {"battleTime": ts, "event": {"id": 1, "map": "M", "mode": "gemGrab"},
            "battle": {"type": "soloRanked", "result": result, "mode": "gemGrab",
                       "teams": [[me] + others[:2], others[2:]]}}


def test_summarize_visit_keeps_released_complete_buffies_and_own_ranked_games():
    player = {"brawlers": [
        _brawler(16000031, {"gadget": True, "starPower": False, "hyperCharge": False}),
        _brawler(16000000, {"gadget": False, "starPower": False, "hyperCharge": False}),
        _brawler(16000041, {"gadget": True}),            # partial object -> unknown, left out
    ]}
    log = [_battle("#ME", 16000031, "victory"), _battle("#ME", 16000031, "draw"),
           {"battle": {"type": "ranked"}}]
    v = summarize_visit("#me", player, log, 1234.9, {16000031, 16000041})
    assert v["tag"] == "ME" and v["ts"] == 1234
    assert v["bf"] == {"16000031": [1, 0, 0]}
    assert len(v["games"]) == 1 and v["games"][0][2:4] == [16000031, 1]
    assert informative(v, played=())                     # plays Mr. P, missing two slots
    full = dict(v, bf={"16000031": [1, 1, 1]})
    assert not informative(full, played=())


def test_informative_ignores_missing_buffies_on_brawlers_they_never_play():
    v = {"bf": {"16000041": [0, 0, 0]}, "games": []}
    assert not informative(v, played=[16000031])
    assert informative(v, played=[16000041])
    assert math.isfinite(1.0)


def test_a_second_panel_run_skips_while_one_holds_the_lock(tmp_path, monkeypatch):
    import fcntl
    from bsdraft.collect import buffy_panel as bp
    monkeypatch.setattr(bp, "PANEL_DIR", tmp_path)
    monkeypatch.setattr(bp, "LOCK_PATH", tmp_path / ".lock")
    monkeypatch.setattr(bp, "_run", lambda *a: (_ for _ in ()).throw(AssertionError("ran")))
    with open(tmp_path / ".lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert bp.run(0, 7.0, 28.0, 4.0)["locked"] == 1


def test_window_keeps_each_players_first_days_only():
    visits = [{"tag": t, "ts": T0 + d * DAY} for d in range(60) for t in ("OLD", "NEW")
              if t == "OLD" or d >= 24]
    kept = list(first_days(visits, 28))
    days = lambda t: [(v["ts"] - T0) // DAY for v in kept if v["tag"] == t]
    assert days("OLD") == list(range(29)) and days("NEW") == list(range(24, 53))


def test_a_longer_panel_does_not_lose_early_buyers():
    """Without the window, the newest-games cap drops the missing side of early acquisitions."""
    long = _panel(effect=-0.03, days=60)
    windowed = twfe(classify(first_days(long, 28)), cap=30)
    assert abs(windowed["beta"] - (-0.03)) < 3 * windowed["se"] + 0.003
    assert windowed["movers"] > twfe(classify(long), cap=30)["movers"]
