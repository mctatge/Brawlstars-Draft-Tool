"""The release difference-in-differences, on a synthetic match log with a planted effect.

Plants what makes the naive contrast wrong — Buffy owners are better players on that brawler, and
the release rework moves everyone — plus a known per-slot effect, and checks the estimator returns
the effect, that both placebos stay clean, and that late buyers dilute it toward zero (the reason
the shipped number is a floor).

    PYTHONPATH=backend python -m pytest backend/tests/test_buffy_release.py -q
"""
from __future__ import annotations

import random

from bsdraft.data.buffy_release import _t, collect, estimate

BATCH = [16000031, 16000041]
OTHER = [16000000, 16000001, 16000002]          # non-Buffy brawlers for the placebo and fillers
SPECS = [dict(id="R", ids=BATCH,
              pre=("2026-01-01", "2026-02-01"), post=("2026-02-02", "2026-03-01"),
              placebo=(("2026-01-01", "2026-01-16"), ("2026-01-16", "2026-02-01")))]
DAY = 86400


def _match(ts, me, bid, won, rng):
    mates = [{"tag": f"X{rng.randrange(10**9)}", "brawler_id": rng.choice(OTHER), "trophies": 15}
             for _ in range(5)]
    a = [{"tag": me, "brawler_id": bid, "trophies": 15}] + mates[:2]
    return {"ts": ts, "team_a": a, "team_b": mates[2:], "a_won": bool(won)}


def _log(effect, n_players=4000, late_buyers=0.0, seed=1, other_trend=0.0):
    """Matches + today's ownership. ``late_buyers``: share of owners who bought mid-post-window,
    so their early post games were played without the Buffy."""
    rng = random.Random(seed)
    t_pre, t_rel, t_end = _t("2026-01-01"), _t("2026-02-02"), _t("2026-03-01")
    matches, ownership = [], {}
    for i in range(n_players):
        tag = f"P{i}"
        bid = rng.choice(BATCH)
        skill = rng.uniform(-0.15, 0.15)
        k = rng.choices([0, 1, 2, 3], weights=[1, 1, 1, 1 + 30 * (skill + 0.15)])[0]
        bought = t_rel + (rng.uniform(0, t_end - t_rel) if rng.random() < late_buyers else 0)
        for _ in range(rng.randint(1, 6)):
            ts = rng.randint(t_pre, t_rel - DAY)
            matches.append(_match(ts, tag, bid, rng.random() < 0.5 + skill, rng))
            ts2 = rng.randint(t_pre, t_rel - DAY)
            matches.append(_match(ts2, tag, rng.choice(OTHER), rng.random() < 0.5 + skill / 2, rng))
        for _ in range(rng.randint(1, 6)):
            ts = rng.randint(t_rel, t_end - DAY)
            k_then = k if ts >= bought else 0
            p = 0.5 + skill + 0.04 + effect * k_then          # +0.04: the rework, for everyone
            matches.append(_match(ts, tag, bid, rng.random() < p, rng))
            ts2 = rng.randint(t_rel, t_end - DAY)
            p2 = 0.5 + skill / 2 + other_trend * k
            matches.append(_match(ts2, tag, rng.choice(OTHER), rng.random() < p2, rng))
        ownership[tag] = (t_end + DAY, {bid: k})
    return matches, ownership


def _est(matches, ownership, **params):
    data = collect(matches, SPECS, ownership, buffy_ids=BATCH)
    return estimate(data, ownership, SPECS, {"min_units": 500, **params})


def test_recovers_the_planted_effect_through_skill_selection_and_the_rework():
    out = _est(*_log(effect=0.03))
    r = out["per_slot"]
    assert abs(r["beta"] - 0.03) < 3 * r["se"] + 0.003, r
    assert out["placebo_ok"], out["placebos"]
    assert out["ok"] and 0 < out["ship"] < 0.03


def test_no_effect_ships_nothing():
    out = _est(*_log(effect=0.0, seed=2))
    assert abs(out["per_slot"]["z"]) < 3
    assert not out["ok"] and out["ship"] is None


def test_late_buyers_dilute_the_estimate_toward_zero():
    """Owners who bought mid-window played some 'owner' games without the Buffy: the estimate
    lands below the true effect. That is why it ships as a floor."""
    clean = _est(*_log(effect=0.04, seed=3))["per_slot"]["beta"]
    diluted = _est(*_log(effect=0.04, seed=3, late_buyers=0.8))["per_slot"]["beta"]
    assert diluted < clean - 0.008


def test_other_brawler_placebo_catches_owners_who_were_just_improving():
    out = _est(*_log(effect=0.0, seed=4, other_trend=0.04))
    other = out["placebos"]["R|other_brawlers"]
    assert other["z"] > 2, other
    assert not out["placebo_ok"]


def test_post_games_after_the_profile_are_not_classified():
    matches, ownership = _log(effect=0.03, n_players=300, seed=5)
    early = {t: (_t("2026-01-20"), o[1]) for t, o in ownership.items()}   # profiled pre-release
    out = _est(matches, early, min_units=1)
    assert out["per_slot"]["units"] == 0 or out["per_slot"]["units"] < 3
