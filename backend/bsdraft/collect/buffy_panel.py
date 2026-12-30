"""A daily panel of players who are missing Buffies, so the Buffy effect can be measured cleanly.

Why a panel and not the match log: battle logs never say which Buffies a player owned, and
ownership is only observable live. Profiling someone today classifies their *past* games only one
way — a slot missing now was missing in every earlier game — while a slot owned now may have been
bought after any given game. Ownership also ramps fast (about 44% of profiled Nov-batch copies had
all three Buffies within four weeks of release), so "owns it now" is a poor proxy for "owned it
then", and any retrospective estimate is diluted by an unknown amount (docs/readiness.md).

The panel removes the guesswork. Each cohort player is visited once a day: ``/players/{tag}`` for
ownership and ``/players/{tag}/battlelog`` for their own recent ranked games. Because Buffies are
never lost, two visits bracket every acquisition to within a day, and every game is classified
exactly: before the last visit that showed a slot missing -> missing; after the first visit that
showed it owned -> owned; in between -> unknown and dropped. The estimator is
:mod:`bsdraft.data.buffy_build`.

Cohort: recent ranked players of Buffy brawlers (from the match log), kept only if their first
visit shows at least one missing functional Buffy on a Buffy brawler they play — players who own
everything can never contribute an acquisition. Each player stays for ``--panel-days``.

    PYTHONPATH=backend python -m bsdraft.collect.buffy_panel --seed 20000   # grow the cohort
    PYTHONPATH=backend python -m bsdraft.collect.buffy_panel                # daily visit pass
    PYTHONPATH=backend python -m bsdraft.collect.buffy_panel --extend-to 2027-02-18  # keep active players longer

The same visits supply a separate local inventory history. A complete profile
records every owned item ID, including brawler-specific gears. The new output
is separate so earlier Buffy measurements retain their format and memory use.

Two API calls per player per day. Home-only (the key is IP-locked), like the crawler.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime as dt
import fcntl
import json
import shutil
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from bsdraft.collect.client import AuthError, BrawlStarsClient, BrawlStarsError, normalize_tag
from bsdraft.collect.match import parse_match
from bsdraft.collect.panel_inventory import InventoryWriter, ownership, positive
from bsdraft.config import settings
from bsdraft.constants import RAW_DIR
from bsdraft.data.reference import BUFFIE_SLOTS, load_buffie_brawlers
from bsdraft.engine.mastery import parse_roster
from bsdraft.engine.tiers import match_tier

PANEL_DIR = RAW_DIR / "buffy_panel"
VISITS_PATH = PANEL_DIR / "visits.jsonl"
INVENTORY_PATH = PANEL_DIR / "inventory.jsonl.gz"
COHORT_PATH = PANEL_DIR / "cohort.json"
LOCK_PATH = PANEL_DIR / ".lock"
MATCHES_PATH = RAW_DIR / "matches.jsonl"

DEFAULT_PANEL_DAYS = 28.0
DEFAULT_RATE = 4.0
MIN_REVISIT_HOURS = 20.0     # a "daily" pass re-run the same day doesn't double-visit
_INFLIGHT = 8


# ---------------------------------------------------------------------------------------
# pure helpers (unit-tested)
# ---------------------------------------------------------------------------------------

def summarize_visit(tag: str, player: dict, battlelog: List[dict], fetched: float,
                    buffy_ids: Iterable[int], *, inventory: Optional[dict] = None) -> dict:
    """One panel row: functional Buffy ownership on released Buffy brawlers + own ranked games.

    ``bf`` maps brawler id -> ``[gadget, star_power, hypercharge]`` as 0/1, only for brawlers the
    player owns whose Buffies are released and whose ownership object is complete; a partial or
    absent object is unknown and left out rather than read as missing. ``games`` holds this
    player's own decided ranked 3v3 games: ``[match_key, ts, brawler_id, won, tier]``.
    Optional inventory rows append map ID, mode, focal rank, both teams' brawler
    IDs (focal team first), focal power and queue type. No other player tags."""
    buffy_ids = set(buffy_ids)
    tag = normalize_tag(tag)
    bf: Dict[str, List[int]] = {}
    hc: Dict[str, int] = {}
    if inventory is not None:
        inventory.update(b=ownership(player), games=[])
    for bid, m in parse_roster(player).items():
        if bid not in buffy_ids or not isinstance(m.buffies, dict):
            continue
        if not all(slot in m.buffies for slot in BUFFIE_SLOTS):
            continue
        bf[str(bid)] = [int(bool(m.buffies[slot])) for slot in BUFFIE_SLOTS]
        hc[str(bid)] = int(bool(m.has_hypercharge))
    games = []
    for entry in battlelog or ():
        match = parse_match(entry, tag)
        if match is None or match.a_won is None:
            continue
        on_a = any(p["tag"] == tag for p in match.team_a)
        side = match.team_a if on_a else match.team_b
        me = next((p for p in side if p["tag"] == tag), None)
        if me is None:
            continue
        won = match.a_won if on_a else not match.a_won
        tier = match_tier({"team_a": match.team_a, "team_b": match.team_b})
        game = [match.match_key, match.ts, me["brawler_id"], int(won), tier]
        games.append(game)
        if inventory is not None:
            opponents = match.team_b if on_a else match.team_a
            inventory["games"].append(game + [
                positive(match.map_id), match.mode, positive(me["trophies"]),
                [p["brawler_id"] for p in side], [p["brawler_id"] for p in opponents],
                positive(me["power"]), match.queue_type,
            ])
    return {"tag": tag, "ts": int(fetched), "bf": bf, "hc": hc, "games": games}


def informative(visit: dict, played: Iterable[int]) -> bool:
    """Whether a player can ever contribute an acquisition: at least one missing functional
    Buffy on a released-Buffy brawler they actually play (seen in the match log or this visit)."""
    played = {str(b) for b in played} | {str(g[2]) for g in visit.get("games", ())}
    return any(0 in slots for bid, slots in visit.get("bf", {}).items() if bid in played)


# ---------------------------------------------------------------------------------------
# cohort state
# ---------------------------------------------------------------------------------------

def load_cohort() -> Dict[str, dict]:
    if not COHORT_PATH.exists():
        return {}
    try:
        doc = json.loads(COHORT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return doc if isinstance(doc, dict) else {}


def save_cohort(cohort: Dict[str, dict]) -> None:
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = COHORT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(cohort, separators=(",", ":")), encoding="utf-8")
    tmp.replace(COHORT_PATH)


def backup_cohort() -> Optional[Path]:
    """Copy the cohort file beside itself before a seed or an extension rewrites it."""
    if not COHORT_PATH.exists():
        return None
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dst = COHORT_PATH.with_name(f"cohort.backup-{stamp}.json")
    shutil.copy2(COHORT_PATH, dst)
    return dst


def extend_active(cohort: Dict[str, dict], until: float, now: float) -> int:
    """Move every active player's end date out to ``until``; returns how many moved.

    Never shortens a stay, and never revives an expired player or one retired at seeding
    (``until`` 0): an expired player has an unobserved gap, and a retired one owns everything."""
    n = 0
    for entry in cohort.values():
        if now < entry.get("until", 0) < until:
            entry["until"] = int(until)
            n += 1
    return n


def recent_buffy_players(days: float, buffy_ids: Iterable[int],
                         path: Optional[Path] = None) -> Dict[str, Counter]:
    """tag -> Counter(brawler_id -> games) over Buffy brawlers in the last ``days`` days.

    Reads only the file's tail by timestamp; the match log is append-ordered by collection, so a
    line-by-line scan with a timestamp filter is enough and stays streaming."""
    buffy_ids = set(buffy_ids)
    cutoff = time.time() - days * 86400
    out: Dict[str, Counter] = {}
    with open(path or MATCHES_PATH, "r", encoding="utf-8") as fh:
        for line in fh:
            # Cheap prefilter on the top-level ts field before a full parse: the log is 4+ GB and
            # a seed only wants the last week of it.
            i = line.find('"ts": ')
            if i >= 0:
                j = line.find(",", i)
                try:
                    if int(line[i + 6:j]) < cutoff:
                        continue
                except ValueError:
                    pass
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("ts", 0) < cutoff or rec.get("a_won") is None:
                continue
            for p in (rec.get("team_a") or []) + (rec.get("team_b") or []):
                bid, tag = p.get("brawler_id"), p.get("tag")
                if tag and bid in buffy_ids:
                    out.setdefault(tag, Counter())[bid] += 1
    return out


# ---------------------------------------------------------------------------------------
# the visit pass
# ---------------------------------------------------------------------------------------

async def _visit_all(tags: List[str], cohort: Dict[str, dict], buffy_ids: frozenset,
                     rate: float, seeding: bool) -> Counter:
    stats: Counter = Counter()
    queue: asyncio.Queue = asyncio.Queue()
    for t in tags:
        queue.put_nowait(t)
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    out = open(VISITS_PATH, "a", encoding="utf-8")
    stop = asyncio.Event()
    t0 = time.time()
    inventory = None
    inventory_errors = (OSError, ValueError, zlib.error)
    try:
        if tags:
            try:
                inventory = InventoryWriter(VISITS_PATH.with_name(INVENTORY_PATH.name))
            except inventory_errors as exc:
                print(f"inventory history disabled for this pass ({type(exc).__name__})", flush=True)
                stats["inventory_error"] += 1
        async with BrawlStarsClient(rate_per_sec=rate) as client:
            async def worker() -> None:
                nonlocal inventory
                while not queue.empty() and not stop.is_set():
                    tag = queue.get_nowait()
                    try:
                        player = await client.get_player(tag)
                        fetched = time.time()
                        log = await client.get_battlelog(tag)
                    except AuthError as e:
                        # a rotated home IP invalidates the whole pass; stop, don't skip thousands
                        print(f"auth error, stopping: {e}", flush=True)
                        stop.set()
                        return
                    except BrawlStarsError:
                        stats["error"] += 1
                        continue
                    extra = {}
                    visit = summarize_visit(tag, player, log, fetched, buffy_ids, inventory=extra)
                    entry = cohort.setdefault(tag, {})
                    if seeding and not informative(visit, entry.get("b", ())):
                        entry["until"] = 0          # owns everything they play: retire at once
                        stats["uninformative"] += 1
                    else:
                        out.write(json.dumps(visit, separators=(",", ":")) + "\n")
                        out.flush()
                        stats["visited"] += 1
                        if inventory is not None:
                            try:
                                inventory.append(visit, extra["b"], extra["games"])
                                stats["inventory"] += 1
                            except inventory_errors as exc:
                                print(f"inventory history write failed ({type(exc).__name__})", flush=True)
                                stats["inventory_error"] += 1
                                with contextlib.suppress(OSError):
                                    inventory.close()
                                inventory = None
                    entry["last"] = visit["ts"]
                    done = stats["visited"] + stats["uninformative"]
                    if done % 1000 == 0:
                        print(f"  {done:,} players  {stats['error']} errors  "
                              f"{time.time() - t0:.0f}s", flush=True)

            await asyncio.gather(*(worker() for _ in range(_INFLIGHT)))
    finally:
        out.close()
        save_cohort(cohort)
        if inventory is not None:
            with contextlib.suppress(OSError):
                inventory.close()
    if stop.is_set():
        stats["auth_stopped"] = 1
    return stats


def run(seed: int, seed_days: float, panel_days: float, rate: float,
        extend_to: Optional[float] = None, matches: Optional[Path] = None) -> Counter:
    """One seed or visit pass. Exclusive: a manual seed and the launchd pass both rewrite
    ``cohort.json`` from memory at the end, so overlapping runs would lose one side's state."""
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another buffy_panel run holds the lock; skipping this one", flush=True)
            return Counter(locked=1)
        return _run(seed, seed_days, panel_days, rate, extend_to, matches)


def _run(seed: int, seed_days: float, panel_days: float, rate: float,
         extend_to: Optional[float] = None, matches: Optional[Path] = None) -> Counter:
    buffy_ids = load_buffie_brawlers()
    cohort = load_cohort()
    now = time.time()
    if seed > 0 or extend_to:
        print(f"cohort backed up to {backup_cohort()}", flush=True)
    if extend_to:
        moved = extend_active(cohort, extend_to, now)
        if moved:
            save_cohort(cohort)
        end = dt.datetime.fromtimestamp(extend_to, dt.timezone.utc)
        print(f"extended {moved:,} active players to {end:%Y-%m-%d %H:%M} UTC", flush=True)
        if seed <= 0:
            return Counter(extended=moved)
    if seed > 0:
        recent = recent_buffy_players(seed_days, buffy_ids, matches)
        fresh = [t for t, _ in sorted(recent.items(), key=lambda kv: -sum(kv[1].values()))
                 if t not in cohort][:seed]
        for t in fresh:
            cohort[t] = {"added": int(now), "until": int(extend_to or now + panel_days * 86400),
                         "b": sorted(recent[t])}
        save_cohort(cohort)
        print(f"seeding {len(fresh):,} new players", flush=True)
        return asyncio.run(_visit_all(fresh, cohort, buffy_ids, rate, seeding=True))
    due = [t for t, e in cohort.items()
           if e.get("until", 0) > now and now - e.get("last", 0) >= MIN_REVISIT_HOURS * 3600]
    print(f"visiting {len(due):,} of {len(cohort):,} cohort players", flush=True)
    return asyncio.run(_visit_all(due, cohort, buffy_ids, rate, seeding=False))


def _utc_date(text: str) -> float:
    end = dt.datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp()
    if end <= time.time():
        raise argparse.ArgumentTypeError(f"{text} is not in the future")
    return end


def main() -> None:
    ap = argparse.ArgumentParser(description="Daily Buffy-ownership panel (see module docstring).")
    ap.add_argument("--seed", type=int, default=0,
                    help="add and first-visit this many new recent Buffy-brawler players")
    ap.add_argument("--seed-days", type=float, default=7.0,
                    help="seed from players seen in matches within this many days")
    ap.add_argument("--panel-days", type=float, default=DEFAULT_PANEL_DAYS,
                    help="how long a seeded player stays in the panel")
    ap.add_argument("--extend-to", type=_utc_date, default=None, metavar="YYYY-MM-DD",
                    help="keep active players until this UTC date, then exit without visiting; "
                         "with --seed, new players also stay until then")
    ap.add_argument("--matches", type=Path, default=None,
                    help="match log to seed from (default: this checkout's data/raw/matches.jsonl)")
    ap.add_argument("--rate", type=float, default=DEFAULT_RATE,
                    help="API requests per second (the crawler runs alongside)")
    args = ap.parse_args()
    _ = settings  # load .env before the client is built
    stats = run(args.seed, args.seed_days, args.panel_days, args.rate, args.extend_to, args.matches)
    print(f"done: {dict(stats)} -> {VISITS_PATH}", flush=True)
    if stats.get("auth_stopped"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
