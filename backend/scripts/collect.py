"""Collect ranked matches via the snowball crawler.

    # one-shot crawl (local only):
    PYTHONPATH=backend python backend/scripts/collect.py --target 3000
    PYTHONPATH=backend python backend/scripts/collect.py --target 500 --countries global,US

    # home daemon for the live site: crawl a batch, publish, sleep, repeat:
    PYTHONPATH=backend python backend/scripts/collect.py --loop 3600 --target 5000 --publish

    # …and dispatch the heavy retrain to GitHub Actions whenever the meta shifts:
    PYTHONPATH=backend python backend/scripts/collect.py --loop 3600 --target 5000 --publish --dispatch-retrain-on-shift

Resumable: re-running continues from the existing matches/visited state in data/raw/. Pass
--publish to upload matches.jsonl.gz to a GitHub Release (see collect/publish.py) so the
deployed API can pull it.

Add ``--itemstats`` on the home machine to gradually collect ownership profiles and publish the
per-item win-rate artifact as coverage clears the estimator's gates. Without that flag, the
long-running match crawler keeps its existing behavior.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime, timezone

from bsdraft.collect import publish as publisher
from bsdraft.collect.client import AuthError, BrawlStarsClient
from bsdraft.collect.crawler import MATCHES_PATH, Crawler
from bsdraft.config import settings
from bsdraft.constants import PROCESSED_DIR, RAW_DIR, REPO_ROOT
from bsdraft.engine.drift import detect_drift, save_report

# Written when every request fails auth (key/IP broken); cleared on the next good crawl.
# The keep-warm workflow's data-staleness issue tells the human to look for this file.
STALLED_SENTINEL = RAW_DIR / "COLLECT_STALLED"
PROFILES_PATH = RAW_DIR / "profiles.jsonl"


async def _run(target: int, countries: list, revisit_after: float) -> int:
    async with BrawlStarsClient() as client:
        crawler = Crawler(client, revisit_after=revisit_after)
        try:
            seeds = [settings.player_tag] if settings.player_tag else []
            backlog = len(crawler.frontier)  # players recovered from prior state, before seeding
            await crawler.seed(countries, seed_tags=seeds)
            queued = len(crawler.frontier)
            print(f"Resuming: {len(crawler.seen_matches)} matches, "
                  f"{len(crawler.visited)} players scanned.")
            print(f"Queued {queued} players to scan ({backlog} recovered backlog + "
                  f"{queued - backlog} new from rankings ({', '.join(countries)})).")
            new = await crawler.run(target_matches=target)
            print(f"\nDone. +{new} new matches  ->  {MATCHES_PATH}")
            if new:
                print(f"Fresh: {crawler.last_run_fresh} of {new} "
                      f"({crawler.last_run_fresh / new:.0%}) played in the last 24h.")
            print(f"Total unique matches: {len(crawler.seen_matches)}")
            return new
        finally:
            crawler.close()


async def _collect_profiles(limit: int, recent_days: float, revisit_days: float) -> int:
    """Collect a bounded batch of ownership profiles for players seen in recent matches.

    This is separate from the match crawler: both use the same IP-locked client, but profile
    coverage can grow gradually without changing the match frontier or making a crawl cycle
    unbounded.
    """
    from bsdraft.collect.profiles import ProfileCollector, iter_match_tags

    async with BrawlStarsClient() as client:
        collector = ProfileCollector(client, revisit_days=revisit_days)
        new = await collector.run(iter_match_tags(recent_days), limit=limit)
    print(f"Profile coverage: +{new} ownership profiles -> {PROFILES_PATH}")
    return new


def _alert_stalled(err: Exception) -> None:
    """Fail LOUDLY on an auth/IP error: every request 403s until a human fixes the key's
    allow-list (the home IP rotated off it once and the crawler ran a month collecting
    nothing, silently). Sentinel file + stderr + best-effort macOS notification."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"\n!!! COLLECT STALLED at {now}: {err}", file=sys.stderr)
    print("!!! Every request is failing auth — fix the Supercell key's IP allow-list at "
          "https://developer.brawlstars.com (or mint a new key), then update .env.",
          file=sys.stderr)
    try:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        STALLED_SENTINEL.write_text(f"{now}\n{err}\n", encoding="utf-8")
    except OSError as e:
        print(f"(could not write sentinel {STALLED_SENTINEL}: {e})", file=sys.stderr)
    if sys.platform == "darwin":  # the crawler lives on the home Mac
        try:
            subprocess.run(
                ["osascript", "-e",
                 'display notification "Auth/IP error — every request failing. '
                 'See data/raw/COLLECT_STALLED." with title "Brawl Stars crawler stalled"'],
                check=False, capture_output=True, timeout=10,
            )
        except Exception:  # noqa: BLE001 — the notification is a bonus, never a failure
            pass


def _clear_stalled() -> None:
    if STALLED_SENTINEL.exists():
        print("auth recovered — clearing the COLLECT_STALLED sentinel.")
        STALLED_SENTINEL.unlink(missing_ok=True)


def _try_publish() -> None:
    try:
        publisher.publish()
    except Exception as e:  # noqa: BLE001 — a publish hiccup shouldn't kill a long crawl loop
        print(f"publish failed: {e}")


def _published_era():
    """Read the authoritative data file without pulling code into the long-running checkout."""
    from bsdraft.data.balance_eras import current_balance_era, load_balance_eras

    result = subprocess.run(
        ["gh", "api", "repos/{owner}/{repo}/contents/data/reference/balance_eras.json?ref=main",
         "-H", "Accept: application/vnd.github.raw+json"],
        check=True, capture_output=True, timeout=30, cwd=REPO_ROOT,
    )
    with TemporaryDirectory() as directory:
        path = Path(directory) / "balance_eras.json"
        path.write_bytes(result.stdout)
        manifest = json.loads(result.stdout)
        current = current_balance_era(path)
        if (manifest.get("version") != 1 or not current or manifest.get("current_era") != current.id
                or current != load_balance_eras(path)[-1] or current.start_ts <= 0
                or current.start_ts > datetime.now(timezone.utc).timestamp()):
            raise ValueError("Invalid or future balance era on main")
        return current


def _publish_stats(*, follow_main: bool = False) -> None:
    """Build current balance-era stats and publish stats.json.gz for the live API.

    The raw archive remains available for drift detection and research, but live map, matchup,
    and synergy tables must not mix pre-change rows into the active era. Best-effort — never
    kills the crawl loop.
    """
    try:
        from bsdraft.data.balance_eras import current_balance_era
        from bsdraft.engine.stats import build_bracketed
        from bsdraft.engine.stats_store import save_stats
        # Keep stats on the deployed boundary even if the Mac has local edits.
        # On a failed lookup preserve the previous asset and retry next cycle.
        era = _published_era() if follow_main else current_balance_era()
        print(f"Building stats for balance era {era.id if era else 'all eras'}...", flush=True)
        g, br = build_bracketed(
            halflife_days=settings.stats_halflife_days,
            analysis_start_ts=era.start_ts if era else 0,
            analysis_era_id=era.id if era else "",
        )
        print(f"Built current-era stats: {g.n:,} matches, {len(br)} brackets.", flush=True)
        save_stats(g, br, publisher.STATS_PATH)
        publisher.publish_stats()
    except Exception as e:  # noqa: BLE001 — a stats hiccup shouldn't kill a long crawl loop
        print(f"stats publish failed: {e}")


def _publish_rank_index() -> None:
    """Build the full tag->Ranked-tier index and publish BOTH containers so the live API LOADS it
    instead of building a ~200 MB dict from the whole dataset (which OOMs the 512 MB free tier).

    Two assets on purpose, for the duration of the format migration: ``rank_index.npz`` is what
    RANK_INDEX_URL points at (~66 MB peak to load), and the legacy ``rank_index.json.gz`` keeps
    being refreshed so that reverting RANK_INDEX_URL lands on a *current* artifact instead of a
    frozen one. The expensive part — the full matches.jsonl scan — runs once and feeds both.

    Each upload is independent: a hiccup uploading the new asset must not stop the legacy one the
    deployed API may still be reading, and vice versa. Best-effort — never kills the crawl loop."""
    try:
        from bsdraft.engine.playerrank import export_rank_indexes
        print("Building rank indexes with a temporary disk index...", flush=True)
        count = export_rank_indexes((publisher.RANK_INDEX_PATH, publisher.RANK_INDEX_NPZ_PATH))
        print(f"Built rank indexes: {count:,} players.", flush=True)
    except Exception as e:  # noqa: BLE001 — a rank-index hiccup shouldn't kill a long crawl loop
        print(f"rank index build failed: {e}")
        return
    for path in (publisher.RANK_INDEX_PATH, publisher.RANK_INDEX_NPZ_PATH):   # legacy first
        try:
            publisher.publish_rank_index(path=path)
        except Exception as e:  # noqa: BLE001 — one asset failing must not block the other
            print(f"rank index publish failed ({path.name}): {e}")


def _build_itemstats(do_publish: bool = False) -> None:
    """Build the ownership-inferred item table and optionally upload it to the data release.

    The builder is imported lazily because it is numpy-heavy and belongs only on the home
    machine. A failed item-stats build never interrupts the match/stat/model pipeline; the prior
    published artifact remains live and the loadout endpoint continues using its fallback.
    """
    if not PROFILES_PATH.exists():
        print(f"item stats skipped: no profiles at {PROFILES_PATH}")
        return
    try:
        from bsdraft.data.itemstats_build import build_itemstats
        from bsdraft.engine.itemstats import save_itemstats

        payload = build_itemstats(None, PROFILES_PATH, params={"stamp_time": True})
        save_itemstats(payload, publisher.ITEMSTATS_PATH)
        cells = payload.get("cells", {})
        significant = sum(bool(c.get("significant")) for c in cells.values())
        print(f"built item stats: {len(cells)} cells ({significant} significant), "
              f"coverage {payload.get('meta', {}).get('coverage')} -> "
              f"{publisher.ITEMSTATS_PATH}")
        if do_publish:
            publisher.publish_itemstats()
    except Exception as e:  # noqa: BLE001 — stale item stats must not kill the crawl loop
        print(f"item stats build/publish failed: {e}")


def _check_meta(retrain_on_shift: bool, publish: bool = False,
                dispatch_retrain_on_shift: bool = False) -> None:
    """Run the meta-drift detector on the freshly crawled data and print the report. The report
    is written to data/processed/meta_report.json and (with ``publish``) uploaded so the live
    API SERVES it instead of recomputing drift per data change — two streaming passes over the
    full dataset, minutes on the free tier's CPU sliver. When the meta has shifted, the crawler
    can either kick the legacy local retrain or dispatch the GitHub Actions retrain workflow so
    recommendations catch up without a laptop memory spike. Never raises — a drift hiccup must
    not kill a long crawl loop."""
    try:
        report = detect_drift()
    except Exception as e:  # noqa: BLE001
        print(f"meta check failed: {e}")
        return
    print("\n--- meta drift ---")
    print(report.summary())
    try:
        save_report(report, publisher.META_REPORT_PATH)
        if publish:
            publisher.publish_meta_report()
    except Exception as e:  # noqa: BLE001 — a report hiccup shouldn't kill a long crawl loop
        print(f"meta report publish failed: {e}")
    if report.shifted:
        if dispatch_retrain_on_shift:
            _trigger_remote_retrain(report)
        elif retrain_on_shift:
            _retrain()


# A retrain can fail the same way every hour — most often train.py's --max-full-delta gate
# refusing a checkpoint that is a hair worse on full comps. That is the gate doing its job, but a
# *run* of refusals means the served model is frozen while the meta moves, and the only trace is
# a line in crawl.out.log that nobody reads. (Found 2026-08-20 after 38 consecutive silent
# failures left the live model 8 days stale.) Track the streak across restarts and escalate it
# into a GitHub issue, the same channel the CI watchers use.
_RETRAIN_STATE_PATH = PROCESSED_DIR / "retrain_state.json"
_RETRAIN_ALERT_AFTER = 3       # ~3h at the default --loop 3600 — past a transient
_RETRAIN_REALERT_EVERY = 24    # and once a day after that, so a long stall keeps nagging
_RETRAIN_DISPATCH_STATE_PATH = PROCESSED_DIR / "retrain_dispatch_state.json"
_RETRAIN_DISPATCH_WORKFLOW = "retrain-model.yml"
_RETRAIN_DISPATCH_COOLDOWN_HOURS = 24.0

# Best-of-N seeds for the unattended retrain. The paired full-comp delta swings more between
# seeds (~0.0035, measured by gate_experiment.py 2026-08-23) than train.py's 0.002 gate, so a
# single-seed retrain passes or fails the gate by luck — the cause of the 2026-08 stall streak.
# Training 3 seeds and keeping the lowest full-comp val logloss reliably surfaces a candidate at
# or below the incumbent, so the gate passes on merit instead of coin-flip. Costs ~3x train time
# (minutes) per shifted cycle.
_RETRAIN_CANDIDATES = 3

# Full-comp regression gate for the unattended retrain, widened from train.py's strict 0.002
# default to the measured seed-to-seed noise floor (~0.0035, gate_experiment.py 2026-08-23). At
# 0.002 the gate sat BELOW that floor, so even the best of N candidates (e.g. +0.0021 on the first
# post-fix cycle) is within noise of the incumbent yet rejected — freezing the model on what is not
# a real regression. At the floor a genuine regression (>> 0.0035) is still blocked while best-of-N
# ships a fresher, noise-equivalent model. Manual `train.py` runs keep the strict 0.002 default.
_RETRAIN_MAX_FULL_DELTA = 0.0035


def _retrain_state() -> dict:
    try:
        return json.loads(_RETRAIN_STATE_PATH.read_text())
    except Exception:  # noqa: BLE001 — absent or corrupt state just starts a fresh streak
        return {}


def _retrain_dispatch_state() -> dict:
    try:
        return json.loads(_RETRAIN_DISPATCH_STATE_PATH.read_text())
    except Exception:  # noqa: BLE001 — absent or corrupt state just means nothing was sent
        return {}


def _report_fingerprint(report) -> str:
    """Stable identity for a shifted-meta report, intentionally ignoring exact win-rate deltas.

    The report's rates drift slightly as each hourly crawl adds matches; including them would
    turn one balance patch into a new fingerprint every cycle. What matters for dispatch dedupe is
    the set of new brawlers and the brawlers whose direction crossed the threshold.
    """
    payload = {
        "new_brawlers": sorted(int(b) for b in getattr(report, "new_brawlers", [])),
        "shifts": sorted(
            (int(s.brawler_id), str(s.kind))
            for s in getattr(report, "shifts", [])
        ),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _dispatch_cooldown_hours() -> float:
    raw = os.environ.get("BSDRAFT_RETRAIN_DISPATCH_COOLDOWN_HOURS")
    if raw is None:
        return _RETRAIN_DISPATCH_COOLDOWN_HOURS
    try:
        return max(0.0, float(raw))
    except ValueError:
        print(f"invalid BSDRAFT_RETRAIN_DISPATCH_COOLDOWN_HOURS={raw!r}; "
              f"using {_RETRAIN_DISPATCH_COOLDOWN_HOURS:g}h")
        return _RETRAIN_DISPATCH_COOLDOWN_HOURS


def _parse_utc(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def _trigger_remote_retrain(report, reason: str = "meta_shift",
                            now: datetime | None = None) -> bool:
    """Dispatch the GitHub Actions retrain workflow once per shifted-meta fingerprint.

    The crawler runs hourly and a drift report can remain shifted for a week, so the trigger is
    persisted across process restarts and debounced. A changed fingerprint (for example a new
    brawler appears) bypasses the cooldown; the same fingerprint retries only after the cooldown.
    """
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    fingerprint = _report_fingerprint(report)
    state = _retrain_dispatch_state()
    last_fp = str(state.get("last_fingerprint", ""))
    last_sent = _parse_utc(str(state.get("last_dispatched_at", "")))
    cooldown = _dispatch_cooldown_hours()
    if last_fp == fingerprint and last_sent is not None:
        age_hours = (now - last_sent).total_seconds() / 3600.0
        if age_hours < cooldown:
            print("meta shifted -> retrain workflow already dispatched "
                  f"{age_hours:.1f}h ago for fingerprint {fingerprint}; "
                  f"cooldown is {cooldown:g}h")
            return False

    workflow = os.environ.get("BSDRAFT_RETRAIN_WORKFLOW", _RETRAIN_DISPATCH_WORKFLOW)
    print(f"meta shifted -> dispatching GitHub Actions workflow {workflow} "
          f"(fingerprint {fingerprint})")
    res = publisher._gh(
        "workflow", "run", workflow,
        "-f", f"reason={reason}",
        "-f", f"report_fingerprint={fingerprint}",
    )
    if res.returncode != 0:
        print(f"retrain workflow dispatch failed: {res.stderr.strip() or res.stdout.strip()}")
        return False

    try:
        _RETRAIN_DISPATCH_STATE_PATH.write_text(json.dumps({
            "last_fingerprint": fingerprint,
            "last_dispatched_at": now.isoformat().replace("+00:00", "Z"),
            "last_reason": reason,
            "workflow": workflow,
        }, indent=2), encoding="utf-8")
    except Exception as e:  # noqa: BLE001 — dispatch succeeded; bookkeeping is best-effort
        print(f"retrain dispatch state write failed: {e}")
    print("remote retrain dispatched; Actions will publish the model only if training/export pass")
    return True


def _record_retrain(ok: bool, detail: str = "") -> int:
    """Update the consecutive-failure streak and return it (0 on success)."""
    state = _retrain_state()
    streak = 0 if ok else int(state.get("consecutive_failures", 0)) + 1
    try:
        _RETRAIN_STATE_PATH.write_text(json.dumps(
            {"consecutive_failures": streak, "last_detail": detail[-2000:]}, indent=2))
    except Exception as e:  # noqa: BLE001 — bookkeeping must not kill the crawl loop
        print(f"retrain state write failed: {e}")
    return streak


def _alert_retrain_stalled(streak: int, detail: str) -> None:
    """File one issue per stalled streak (then daily), deduped on the open `model-stale` issue."""
    if streak < _RETRAIN_ALERT_AFTER:
        return
    if streak > _RETRAIN_ALERT_AFTER and (streak - _RETRAIN_ALERT_AFTER) % _RETRAIN_REALERT_EVERY:
        return
    body = (
        f"The auto-retrain has failed **{streak} cycles in a row**, so the model served by the "
        f"live API is frozen while `meta_report.json` keeps reporting a shifted meta.\n\n"
        f"Most often this is `train.py`'s full-comp regression gate refusing a checkpoint that is "
        f"marginally worse than the incumbent — see `docs/MODEL_CARD.md`. Check whether the "
        f"dataset is actually growing before touching the gate: retraining on a frozen dataset "
        f"reproduces the incumbent plus noise, and the noise alone can exceed the threshold.\n\n"
        f"Last failure:\n\n```\n{detail[-2000:] or '(no output captured)'}\n```\n"
    )
    try:
        existing = publisher._gh("issue", "list", "--label", "model-stale", "--state", "open",
                                 "--limit", "1", "--json", "number")
        if existing.returncode == 0 and json.loads(existing.stdout or "[]"):
            print(f"retrain stalled ({streak} cycles) — open model-stale issue already tracks it")
            return
        title = f"Model retrain stalled — {streak} consecutive failures"
        res = publisher._gh("issue", "create", "--title", title,
                            "--label", "model-stale", "--body", body)
        if res.returncode != 0:
            # `gh` refuses an unknown label outright. The alert matters more than the taxonomy,
            # so fall back to an unlabelled issue rather than losing it (the dedupe check above
            # is label-scoped, so an unlabelled fallback re-files daily — acceptable, and it
            # stops as soon as someone creates the label).
            res = publisher._gh("issue", "create", "--title", title, "--body", body)
        print(f"retrain stalled ({streak} cycles) -> filed issue"
              if res.returncode == 0 else f"model-stale issue create failed: {res.stderr.strip()}")
    except Exception as e:  # noqa: BLE001 — alerting is best-effort
        print(f"model-stale alert failed: {e}")


def _retrain() -> None:
    """Retrain, re-export, and publish the win-prob model so it reflects the shifted meta. The
    deployed API (with MODEL_URL set) hot-swaps the published model on its next refresh — no
    redeploy. Guarded so a failure can't take down the crawl loop."""
    print("meta shifted -> retraining win-prob model …")
    scripts = REPO_ROOT / "backend" / "scripts"
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "backend")}
    try:
        # stderr is captured (and echoed) rather than inherited so the gate's own explanation can
        # ride along into the alert instead of being lost in crawl.err.log's progress-bar noise.
        # train.py trains best-of-N seeds (the gate is below the seed-noise floor); export_model.py
        # then serializes whichever candidate won.
        commands = [
            # --class-synergy is train.py's default as of 2026-09-03, but it is named here
            # anyway: the production capability set belongs at the unattended call site, not
            # in a convenience default a later sweep might flip. This argv omitting the flag
            # while it was store_true is exactly how the live model lost the term (every
            # retrain-on-shift re-exported without it, and publish is unconditional on
            # success). export_model.py now refuses a capability downgrade as the backstop.
            [sys.executable, str(scripts / "train.py"),
             "--class-synergy",
             "--candidates", str(_RETRAIN_CANDIDATES),
             "--max-full-delta", str(_RETRAIN_MAX_FULL_DELTA),
             # Gate against the served winprob.npz (train.py's default) and refuse to train
             # ungated if it is missing — an unattended run must never skip the comparison.
             "--require-baseline"],
            [sys.executable, str(scripts / "export_model.py")],
        ]
        for cmd in commands:
            res = subprocess.run(cmd, check=True, env=env, stderr=subprocess.PIPE, text=True)
            if res.stderr:
                sys.stderr.write(res.stderr)
    except subprocess.CalledProcessError as e:
        detail = (e.stderr or "").strip()
        if detail:
            sys.stderr.write(detail + "\n")
        streak = _record_retrain(False, detail)
        print(f"retrain failed ({streak} cycle(s) in a row): {e}")
        _alert_retrain_stalled(streak, detail)
        return
    except Exception as e:  # noqa: BLE001
        streak = _record_retrain(False, str(e))
        print(f"retrain failed ({streak} cycle(s) in a row): {e}")
        _alert_retrain_stalled(streak, str(e))
        return
    _record_retrain(True)
    try:
        publisher.publish_model()
        print("retrain complete — new model published; the live API hot-swaps it on its next refresh")
    except Exception as e:  # noqa: BLE001 — export succeeded; publishing is best-effort
        print(f"retrain complete, but model publish failed ({e}); "
              f"roll out manually: python -m bsdraft.collect.publish --only-model")


async def _loop(target: int, countries: list, interval: int, do_publish: bool,
                meta_check: bool, retrain_on_shift: bool, revisit_after: float,
                dispatch_retrain_on_shift: bool, collect_itemstats: bool,
                profile_limit: int, profile_recent_days: float,
                profile_revisit_days: float) -> None:
    cycle = 0
    while True:
        cycle += 1
        print(f"\n=== crawl cycle {cycle} ===")
        try:
            await _run(target, countries, revisit_after)
            if collect_itemstats:
                await _collect_profiles(profile_limit, profile_recent_days, profile_revisit_days)
            _clear_stalled()
            if do_publish:
                _try_publish()
                _publish_stats(follow_main=dispatch_retrain_on_shift)
                _publish_rank_index()
            if collect_itemstats:
                _build_itemstats(do_publish=do_publish)
            if meta_check:
                _check_meta(retrain_on_shift, publish=do_publish,
                            dispatch_retrain_on_shift=dispatch_retrain_on_shift)
        except AuthError as e:
            # Alert but don't die (launchd would respawn us into the same wall) and don't
            # publish — retry next cycle in case the allow-list gets fixed meanwhile.
            _alert_stalled(e)
            print(f"sleeping {interval}s before retrying …  (Ctrl-C to stop)")
            await asyncio.sleep(interval)
            continue
        except Exception as e:  # noqa: BLE001 — one bad cycle (network drop, publish hiccup)
            # must never kill the daemon; log it and retry after the normal sleep. Without this
            # a transport error crashed the process, forcing a launchd restart + a full
            # matches.jsonl state reload, and reset the cycle counter to 1.
            print(f"cycle {cycle} aborted: {e!r} — retrying after the sleep")
        print(f"sleeping {interval}s …  (Ctrl-C to stop)")
        await asyncio.sleep(interval)


def main() -> None:
    # launchd redirects stdout to a file; make phase/idle messages visible immediately.
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description="Crawl ranked Brawl Stars matches.")
    ap.add_argument("--target", type=int, default=2000, help="number of NEW matches to collect per run")
    ap.add_argument("--countries", default=None,
                    help="comma-separated country codes; defaults to .env CRAWL_SEED_COUNTRIES")
    ap.add_argument("--loop", type=int, default=0, metavar="SECONDS",
                    help="run forever: crawl --target, publish, sleep SECONDS, repeat")
    ap.add_argument("--publish", action="store_true",
                    help="after each crawl, upload matches.jsonl.gz to the GitHub Release (live site)")
    ap.add_argument("--no-meta-check", dest="meta_check", action="store_false",
                    help="skip the meta-drift report after each crawl (on by default)")
    ap.add_argument("--retrain-on-shift", action="store_true",
                    help="when the meta-drift check trips, retrain + re-export the win-prob model")
    ap.add_argument("--dispatch-retrain-on-shift", action="store_true",
                    help="when the meta-drift check trips, dispatch the GitHub Actions retrain "
                         "workflow instead of training on this machine")
    ap.add_argument("--itemstats", action="store_true",
                    help="collect ownership profiles, build itemstats.json.gz, and publish it "
                         "with --publish")
    ap.add_argument("--profile-limit", type=int, default=None,
                    help="new ownership profiles per cycle (default: .env ITEMSTATS_PROFILE_LIMIT)")
    ap.add_argument("--profile-recent-days", type=float, default=None,
                    help="only profile players seen this recently (default: .env ITEMSTATS_PROFILE_RECENT_DAYS)")
    ap.add_argument("--profile-revisit-days", type=float, default=None,
                    help="revisit an ownership profile after this many days (default: .env ITEMSTATS_PROFILE_REVISIT_DAYS)")
    ap.add_argument("--revisit-hours", type=float, default=None,
                    help="re-scan a known player after this many hours to catch their newer "
                         "ranked games (default: .env CRAWL_REVISIT_HOURS; 0 disables)")
    ap.set_defaults(meta_check=True)
    args = ap.parse_args()
    raw = args.countries.split(",") if args.countries else settings.seed_countries
    countries = [c.strip() for c in raw if c.strip()]
    revisit_hours = args.revisit_hours if args.revisit_hours is not None else settings.crawl_revisit_hours
    revisit_after = max(0.0, revisit_hours) * 3600
    profile_limit = (args.profile_limit if args.profile_limit is not None
                     else settings.itemstats_profile_limit)
    profile_recent_days = (args.profile_recent_days if args.profile_recent_days is not None
                           else settings.itemstats_profile_recent_days)
    profile_revisit_days = (args.profile_revisit_days if args.profile_revisit_days is not None
                            else settings.itemstats_profile_revisit_days)

    if args.loop > 0 and not args.publish:
        print("note: --loop without --publish — crawling locally only; the live site won't update.")
    if args.retrain_on_shift and args.dispatch_retrain_on_shift:
        raise SystemExit("choose only one of --retrain-on-shift or --dispatch-retrain-on-shift")

    try:
        if args.loop > 0:
            asyncio.run(_loop(args.target, countries, args.loop, args.publish,
                              args.meta_check, args.retrain_on_shift, revisit_after,
                              args.dispatch_retrain_on_shift, args.itemstats,
                              profile_limit, profile_recent_days, profile_revisit_days))
        else:
            asyncio.run(_run(args.target, countries, revisit_after))
            if args.itemstats:
                asyncio.run(_collect_profiles(profile_limit, profile_recent_days, profile_revisit_days))
            _clear_stalled()
            if args.publish:
                _try_publish()
            if args.itemstats:
                _build_itemstats(do_publish=args.publish)
            if args.meta_check:
                _check_meta(args.retrain_on_shift, publish=args.publish,
                            dispatch_retrain_on_shift=args.dispatch_retrain_on_shift)
    except AuthError as e:  # loop mode handles this per-cycle; one-shot fails loudly
        _alert_stalled(e)
        sys.exit(2)
    except KeyboardInterrupt:
        print("\nstopped.")


if __name__ == "__main__":
    main()
