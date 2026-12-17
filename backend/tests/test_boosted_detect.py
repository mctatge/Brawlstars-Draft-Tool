"""Unit tests for the live-data Ranked loan detector (bsdraft.collect.boosted_detect).

Offline: synthetic crawl files, a fake ``/players`` fetch, and a throwaway local git remote with a
stub ``gh`` for the PR path. The real-data check (Season 52 from the 2026-12-17 crawl) is a
``--dry-run`` on the home machine; see docs/deployment-topology.md.

    PYTHONPATH=backend python -m pytest backend/tests/test_boosted_detect.py    # or run directly
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import shutil
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from bsdraft.collect import boosted_detect as D
from bsdraft.data import reference as R

S52 = ["Pam", "Edgar", "Janet", "Clancy", "Sandy", "Draco"]
FLIP = 1797494400  # 2026-12-17T08:00:00Z


def _id(name: str) -> int:
    return R.brawler_by_name(name).id


def _match(key: str, ts: int, picks, queue: str = "soloRanked", tier: int = 10) -> dict:
    slots = [{"tag": t, "brawler_id": _id(n), "brawler_name": n.upper(), "power": 11,
              "trophies": tier} for t, n in picks]
    return {"match_key": key, "battle_time": "", "ts": ts, "queue_type": queue,
            "mode": "gemGrab", "team_a": slots[:3], "team_b": slots[3:]}


# --- flip detection ---------------------------------------------------------------

def _hours(spec):
    """{hour_offset_from_flip: games} -> Counter keyed by absolute hour."""
    return {FLIP // 3600 + h: c for h, c in spec.items()}


def test_flip_is_first_busy_hour_after_a_day_long_break():
    # Season 51 ended ~06Z on 12-16, Season 52 opened 08Z on 12-17 (a 25 h break).
    spec = {h: 3000 for h in range(-60, -25)}
    spec.update({h: 150 for h in range(0, 10)})
    assert D.find_season_flip(_hours(spec)) == FLIP


def test_flip_ignores_window_edges_short_gaps_and_stragglers():
    busy = {h: 500 for h in range(-48, 10)}
    assert D.find_season_flip(_hours(busy)) is None                 # no break at all
    short = dict(busy)
    for h in range(-8, 0):
        short[h] = 0                                                 # 8 h: maintenance, not a season
    assert D.find_season_flip(_hours(short)) is None
    straggle = {h: 500 for h in range(-48, -25)}
    straggle.update({-12: 1, -5: 2})                                 # a couple of stray games
    straggle.update({h: 500 for h in range(0, 10)})
    assert D.find_season_flip(_hours(straggle)) == FLIP


def test_flip_takes_the_latest_break():
    spec = {h: 500 for h in range(-24 * 30, -24 * 29)}               # an older season's start
    spec.update({h: 500 for h in range(-24 * 28 + 1, -25)})
    spec.update({h: 500 for h in range(0, 8)})
    assert D.find_season_flip(_hours(spec)) == FLIP


def test_flip_before_the_power_11_rule_is_ignored():
    # The loan test needs every Ranked pick to be P11; that only holds after 2026-11-11.
    spec = {h: 500 for h in range(-60, -25)}
    spec.update({h: 500 for h in range(0, 8)})
    assert D.find_season_flip(_hours(spec), not_before=FLIP + 1) is None


# --- reading the crawl's tail ------------------------------------------------------

def test_iter_recent_ranked_reads_backward_and_stops_at_old_data():
    since = FLIP
    lines = [_match("early-new", since + 5, [])]                     # before a long old stretch:
    lines += [_match(f"old{i}", since - 10_000 + i, []) for i in range(200)]  # never reached
    lines += [_match(f"new{i}", since + i, []) for i in range(30)]
    lines += [_match("casual", since + 99, [], queue="gemGrab")]       # not Ranked
    lines += [_match("late-old", since - 50, [])]                      # backfilled old game
    lines += [_match("tail", since + 100, [])]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "matches.jsonl"
        p.write_text("".join(json.dumps(m) + "\n" for m in lines) + '{"ts": 17974', encoding="utf-8")
        got = [json.loads(line)["match_key"]
               for _, line in D.iter_recent_ranked(p, since, chunk=700)]
    assert sorted(got) == sorted([f"new{i}" for i in range(30)] + ["tail"])


def test_collect_picks_indexes_post_flip_ranked_once():
    m1 = _match("a", FLIP + 10, [("P1", "Pam"), ("P2", "Colt"), ("P3", "Sandy"),
                                 ("P4", "Edgar"), ("P5", "Shelly"), ("P6", "Draco")], tier=7)
    m2 = _match("b", FLIP + 20, [("P1", "Janet")], tier=4)
    old = _match("c", FLIP - 10, [("P9", "Clancy")])
    rows = [(m["ts"], json.dumps(m).encode()) for m in (m1, m1, m2, old)] + [(FLIP + 30, b"{bad")]
    picks = D.collect_picks(rows, FLIP)
    assert picks.games == 2
    assert picks.by_player["P1"] == {_id("Pam"), _id("Janet")}
    assert picks.pickers[_id("Sandy")] == {"P3"}
    assert picks.tier["P1"] == 4 and "P9" not in picks.by_player


# --- loan detection ------------------------------------------------------------------

def _world(n_players=400, seed=1, extra_loans=()):
    """A synthetic season: everyone fields their picks at P11 except loans, which a share of
    pickers have under P11 or don't own. Clancy is rare and only picked by low-tier players,
    so the random sample misses it and the rarity sweep has to find it."""
    rng = random.Random(seed)
    loans = set(S52) | set(extra_loans)
    pool = ["Colt", "Shelly", "Brock", "Bull", "Nita", "Rico", "Frank", "Bibi", "Mortis", "Gene",
            "Max", "Spike", "Crow", "Leon", "Amber", "Pam", "Edgar", "Janet", "Sandy", "Draco",
            *extra_loans]
    picks = D.SeasonPicks(flip_ts=FLIP, newest_ts=FLIP + 36000)
    profiles = {}
    for i in range(n_players):
        tag = f"T{i:04d}"
        chosen = rng.sample(pool, 3)
        if i in (n_players - 1, n_players - 2):
            chosen = ["Clancy", "Colt"]
        picks.by_player[tag] = {_id(n) for n in chosen}
        picks.tier[tag] = 2 if "Clancy" in chosen else rng.randint(5, 22)
        for n in chosen:
            picks.pickers.setdefault(_id(n), set()).add(tag)
        brawlers = []
        for n in chosen:
            if n in loans and rng.random() < 0.5:
                if rng.random() < 0.5:
                    continue                                      # not owned at all
                brawlers.append({"id": _id(n), "power": rng.randint(1, 10)})
            else:
                brawlers.append({"id": _id(n), "power": 11})
        profiles[tag] = {"tag": tag, "brawlers": brawlers}
    # The rare Clancy pickers are both under-powered on it, so it can be found only by them.
    for t in (f"T{n_players - 1:04d}", f"T{n_players - 2:04d}"):
        profiles[t]["brawlers"] = [{"id": _id("Colt"), "power": 11}]
    profiles.pop(f"T{0:04d}")                                         # a tag that 404s now
    profiles[f"T{1:04d}"] = {"tag": "T0001"}                          # malformed: no brawlers list
    return picks, profiles


def _fetcher(profiles, calls):
    async def fetch(tag):
        calls.append(tag)
        return profiles.get(tag)
    return fetch


def test_detect_loans_finds_the_two_per_rarity_set_and_stops_early():
    picks, profiles = _world()
    calls = []
    det = asyncio.run(D.detect_loans(picks, _fetcher(profiles, calls), sample=60,
                                     log=lambda _m: None))
    assert det.ok, (det.missing, det.anomalies)
    assert det.names == S52                                           # Epic, Mythic, Legendary
    assert det.loans[_id("Clancy")] == 2
    assert len(calls) == len(set(calls)) < len(picks.by_player)       # each once; sweep stopped
    assert all(det.loans.get(_id(n), 0) == 0 for n in ("Colt", "Spike", "Max", "Frank"))


def test_detect_loans_reports_incomplete_and_anomalies():
    picks, profiles = _world()
    for t in picks.pickers[_id("Clancy")]:
        profiles[t]["brawlers"].append({"id": _id("Clancy"), "power": 11})   # Clancy unprovable
    det = asyncio.run(D.detect_loans(picks, _fetcher(profiles, []), sample=60, log=lambda _m: None))
    assert det.missing == ["Mythic"] and not det.ok

    picks, profiles = _world(extra_loans=("Spike",))                  # a third Legendary
    det = asyncio.run(D.detect_loans(picks, _fetcher(profiles, []), sample=400, log=lambda _m: None))
    assert det.anomalies and "Legendary has 3" in det.anomalies[0] and not det.ok


def test_detect_loans_respects_the_profile_cap():
    picks, profiles = _world()
    calls = []
    asyncio.run(D.detect_loans(picks, _fetcher(profiles, calls), sample=10, max_profiles=25,
                               log=lambda _m: None))
    assert len(calls) <= 25


# --- deciding what to write ----------------------------------------------------------

def _doc(season, names, active_from):
    return {"active": {"season": season, "brawlers": names, "active_from": active_from,
                       "valid_until": "2027-01-19"}, "upcoming": [], "grants": []}


def test_plan_update_new_season_same_set_and_correction():
    s51 = _doc("Ranked Season 51", ["Frank", "Mico", "Spike", "Bonnie", "Max", "Amber"], "2026-11-19")
    plan = D.plan_update(s51, S52, FLIP)
    assert plan.season == "Ranked Season 52" and plan.season_num == 52
    assert plan.active_from == "2026-12-17T08:00:00Z"
    assert plan.valid_until == "2027-01-20"                           # the Wednesday 5 weeks on

    s52 = _doc("Ranked Season 52", S52, "2026-12-17T08:00:00Z")
    assert D.plan_update(s52, list(reversed(S52)), FLIP) is None      # already committed
    assert D.plan_update(s52, S52, FLIP + 20 * 86400) is None         # outage-looking gap, same set

    wrong = _doc("Ranked Season 52", ["Pam"], "2026-12-17T09:00:00Z")
    fix = D.plan_update(wrong, S52, FLIP)                             # same flip, corrected set
    assert fix.season == "Ranked Season 52"
    assert D.plan_update(None, S52, FLIP).season == "Ranked season from 2026-12-17"


def test_flip_already_recorded_and_state_skips():
    s52 = _doc("Ranked Season 52", S52, "2026-12-17T08:00:00Z")
    assert D.flip_already_recorded(s52, FLIP)
    assert D.flip_already_recorded(s52, FLIP + 3600)                  # within the slack
    assert not D.flip_already_recorded(s52, FLIP + 28 * 86400)        # the next season's flip
    assert not D.flip_already_recorded(None, FLIP)
    assert D.should_skip({}, FLIP) is None
    assert D.should_skip({"flip_ts": FLIP, "status": "pr_opened"}, FLIP)
    assert D.should_skip({"flip_ts": FLIP - 1, "status": "pr_opened"}, FLIP) is None
    recent = (datetime.now(timezone.utc) - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    stale = (datetime.now(timezone.utc) - timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert D.should_skip({"flip_ts": FLIP, "status": "incomplete", "last_attempt": recent}, FLIP)
    assert D.should_skip({"flip_ts": FLIP, "status": "incomplete", "last_attempt": stale}, FLIP) is None


def test_render_pr_and_comment_carry_the_evidence():
    picks, profiles = _world()
    det = asyncio.run(D.detect_loans(picks, _fetcher(profiles, []), sample=60, log=lambda _m: None))
    plan = D.plan_update(None, det.names, FLIP)
    title, body = D.render_pr(plan, det, picks, FLIP - 26 * 3600)
    assert "Pam, Edgar, Janet, Clancy, Sandy, Draco" in title
    assert "| Clancy | Mythic |" in body and "2026-12-17T08:00:00Z" in body
    assert f"<!-- {D.FINGERPRINT_MARKER}:2026-12-17T08:00:00Z:Pam,Edgar" in body
    comment = D.document_comment(plan, det, picks, datetime(2026, 12, 17, 18, tzinfo=timezone.utc))
    assert "Clancy 2 of" in comment and "Power 11" in comment


# --- the PR path, against a throwaway remote ----------------------------------------------

def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=str(cwd), check=True, text=True,
                          capture_output=True).stdout


def test_open_pr_pushes_a_branch_without_touching_the_checkout():
    if not shutil.which("git"):
        return
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        origin, seed, repo, bindir = d / "origin.git", d / "seed", d / "repo", d / "bin"
        _git(d, "init", "--quiet", "--bare", "-b", "main", str(origin))
        _git(d, "clone", "--quiet", str(origin), str(seed))
        for c in (seed,):
            _git(c, "config", "user.name", "Test"), _git(c, "config", "user.email", "t@example.com")
        s51 = _doc("Ranked Season 51", ["Frank", "Mico", "Spike", "Bonnie", "Max", "Amber"], "2026-11-19")
        target = seed / D.BOOSTED_REL
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(s51, indent=2) + "\n", encoding="utf-8")
        _git(seed, "add", "."), _git(seed, "commit", "--quiet", "-m", "seed"), _git(seed, "push", "--quiet", "origin", "main")
        _git(d, "clone", "--quiet", str(origin), str(repo))
        _git(repo, "config", "user.name", "Test"), _git(repo, "config", "user.email", "t@example.com")

        bindir.mkdir()
        log = d / "gh.log"
        (bindir / "gh").write_text(
            "#!/bin/sh\n"
            f'echo "$@" >> "{log}"\n'
            'case "$1 $2" in\n'
            '  "pr list") [ -n "$FAKE_PR" ] && echo "$FAKE_PR" ;;\n'
            '  "pr create") echo "https://github.com/o/r/pull/99" ;;\n'
            "esac\nexit 0\n", encoding="utf-8")
        (bindir / "gh").chmod(0o755)
        old_path = os.environ["PATH"]
        os.environ["PATH"] = f"{bindir}{os.pathsep}{old_path}"
        try:
            committed = D.committed_on_main(repo)
            assert committed["active"]["season"] == "Ranked Season 51"
            picks, profiles = _world()
            det = asyncio.run(D.detect_loans(picks, _fetcher(profiles, []), sample=60,
                                             log=lambda _m: None))
            flip = int((datetime.now(timezone.utc) - timedelta(days=1)).timestamp()) // 3600 * 3600
            plan = D.plan_update(committed, det.names, flip)
            title, body = D.render_pr(plan, det, picks, None)
            overrides = {"active_from": plan.active_from, "valid_until": plan.valid_until,
                         "scraped_at": D._iso(flip + 3600), "comment": "c"}
            url = D.open_pr(repo, D.report_for(plan, det), overrides, title, body,
                            log=lambda _m: None)
            assert url == "https://github.com/o/r/pull/99"
            pushed = json.loads(_git(origin, "show", f"{D.PR_BRANCH}:{D.BOOSTED_REL}"))
            assert pushed["active"]["brawlers"] == S52
            assert pushed["active"]["season"] == "Ranked Season 52"
            assert pushed["active"]["active_from"] == plan.active_from
            # Second run: the branch exists (force-with-lease needs its basis) and the PR is updated.
            os.environ["FAKE_PR"] = "https://github.com/o/r/pull/99"
            assert D.open_pr(repo, D.report_for(plan, det), overrides, title, body,
                             log=lambda _m: None) == "https://github.com/o/r/pull/99"
        finally:
            os.environ["PATH"] = old_path
            os.environ.pop("FAKE_PR", None)
        calls = log.read_text(encoding="utf-8")
        assert "pr create" in calls and "--label needs-review" in calls and "pr edit" in calls
        assert "merge" not in calls
        assert _git(repo, "status", "--porcelain") == ""             # the checkout is untouched
        assert len(_git(repo, "worktree", "list").splitlines()) == 1  # scratch worktree removed


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} passed")
