"""Detect the current Ranked season's free maxed ("boosted") brawlers from **live data**.

Each Ranked season lends everyone six fully-maxed brawlers — two Epic, two Mythic, two
Legendary — and ``data/reference/ranked_boosted.json`` is how the board knows which. Supercell
no longer reliably publishes the list (Season 51's came from a YouTube post, Season 52's was
never announced), so :mod:`bsdraft.collect.boosted`'s release-notes scrape can come up empty and
the board then serves no loans at all after a flip. This module infers the set instead, on the
home machine (the Supercell key is IP-locked, so CI can't run it):

1. **Find the flip.** Ranked closes between seasons, so the crawl shows a stretch of a day or so
   with no Ranked games at all (Season 51's last were ~06Z on 2026-12-16, Season 52's first at
   08Z on 12-17). :func:`find_season_flip` takes the latest run of at least
   :data:`FLIP_GAP_HOURS` quiet hours with Ranked play on both sides; the first busy hour after
   it becomes ``active_from``. Read from the tail of ``data/raw/matches.jsonl`` only (read-only —
   the crawler owns it).
2. **Test the pickers.** Since the 2026-11-11 Ranked refresh every rank requires Power 11, so a
   Ranked pick of a brawler the picker's *live* profile shows under P11 — or doesn't own — can
   only be a loan (power and ownership never go down). Non-loans show exactly zero such picks.
   :func:`detect_loans` fetches ~500 random post-flip pickers, then every remaining picker of any
   rarity still short of two loans (lowest tier first: they own the fewest maxed brawlers).
3. **Open a PR.** A clean 2/2/2 set that differs from what ``main`` already serves is written
   with :func:`bsdraft.collect.boosted.write_document` into a scratch worktree of
   ``origin/main`` and pushed as a ``needs-review`` PR on ``bot/boosted-detect`` — the same
   shape as the CI ``boosted-watch`` job. It never merges: a human confirms the set.

Anything short of a clean answer (a rarity with three candidates, a loan of another rarity, a
rarity still incomplete days after the flip) notifies instead of guessing: the list must never
claim a brawler is free when it isn't. State lives in ``data/raw/boosted_detect_state.json`` so
the hourly launchd run (``deploy/com.bsdraft.boosteddetect.plist``) is a few-second no-op except
right after a flip.

    PYTHONPATH=backend python -m bsdraft.collect.boosted_detect               # check, detect, open a PR
    PYTHONPATH=backend python -m bsdraft.collect.boosted_detect --dry-run     # detect and print only
    PYTHONPATH=backend python -m bsdraft.collect.boosted_detect --dry-run --flip 2026-12-17T08:00:00Z
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Awaitable, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Set, Tuple

from bsdraft.collect import boosted as B
from bsdraft.constants import RAW_DIR, REPO_ROOT
from bsdraft.data import reference as R
from bsdraft.engine.freebrawlers import FIELDED_POWER, POWER_INFERENCE_END_TS

MATCHES_PATH = RAW_DIR / "matches.jsonl"
STATE_PATH = RAW_DIR / "boosted_detect_state.json"
BOOSTED_REL = "data/reference/ranked_boosted.json"

# The loan format: two per rarity, these three rarities (Season 51 and 52 both followed it).
LOAN_RARITIES = ("Epic", "Mythic", "Legendary")
LOANS_PER_RARITY = 2

# Season break: every flip since the crawl went continuous (2026-06-18, 08-20, 09-17, 10-15,
# 11-19, 12-17) shows 23-26 Ranked-free hours ending at 08Z. Twelve quiet hours is far longer
# than any maintenance window, and a crawler outage leaves backfilled games in the gap (battle
# logs reach back 25 games — the 45 h outage of 2026-09-23 left no gap at all).
FLIP_GAP_HOURS = 12
QUIET_MAX = 2                 # an hour with this few Ranked games still counts as quiet
LOOKBACK_DAYS = 5.0           # how far back from the newest game the flip search reads
# Detect only once the new season has enough pickers for the full-rarity sweep to find loans.
MIN_POST_FLIP_HOURS = 6
MIN_POST_FLIP_PLAYERS = 1500
# A flip already recorded on main within this distance of the detected one is the same flip.
SAME_FLIP_SLACK_S = 6 * 3600

SAMPLE_PLAYERS = 500
PROFILE_RATE = 4.0            # req/s — the key is shared with the crawler
MAX_PROFILES = 4000           # per run (~17 min at 4/s)
CONCURRENCY = 4

# No source states a season's end. Seasons have run 4 or 5 weeks, each flipping on a Thursday at
# 08Z after a break that starts Wednesday morning, so flip + 34 days is the Wednesday a 5-week
# season's break starts. If the season runs only 4 weeks, the stale set serves only until this
# detector's next PR merges, hours after that flip. A cut at 4 weeks would leave a 5-week season
# a week without loans. The reviewer sets the announced end if there is one.
SEASON_DAYS = 34
RETRY_HOURS = 3               # an incomplete detection retries this often…
GIVE_UP_HOURS = 72            # …until this long after the flip, then asks a human

PR_BRANCH = "bot/boosted-detect"
FINGERPRINT_MARKER = "bs-boosted-detect"

_TS = re.compile(rb'"ts":\s*"?(\d+)')
_QUEUE = re.compile(rb'"queue_type":\s*"([^"]*)"')
_CHUNK = 8 << 20


# --------------------------------------------------------------------------- reading the crawl

def iter_recent_ranked(path: Path, since_ts: int, chunk: int = _CHUNK) -> Iterator[Tuple[int, bytes]]:
    """``(ts, line)`` for every Ranked match in ``path`` with ``ts >= since_ts``, reading
    **backward** from EOF so an hourly check touches only the file's tail. The file is appended in
    crawl order — roughly, not strictly, time-ordered (battle logs overlap by days) — so the scan
    stops at the first whole chunk that is entirely older than ``since_ts``. Read-only."""
    with open(path, "rb") as fh:
        pos = fh.seek(0, 2)
        carry = b""                       # head of the later chunk's first (partial) line
        while pos > 0:
            start = max(0, pos - chunk)
            fh.seek(start)
            buf = fh.read(pos - start) + carry
            pos = start
            if start > 0:
                cut = buf.find(b"\n") + 1
                carry, buf = buf[:cut], buf[cut:]   # the partial first line joins the next read
            else:
                carry = b""
            newest = -1
            for line in buf.split(b"\n"):
                m = _TS.search(line)
                if not m:
                    continue
                ts = int(m.group(1))
                newest = max(newest, ts)
                if ts < since_ts:
                    continue
                q = _QUEUE.search(line)
                if q and b"ranked" in q.group(1).lower():
                    yield ts, line
            if 0 <= newest < since_ts:
                return


def hourly_counts(timestamps: Iterable[int]) -> Counter:
    """Games per UTC hour index (``ts // 3600``)."""
    return Counter(int(ts) // 3600 for ts in timestamps)


def find_season_flip(hours: Mapping[int, int], *, gap_hours: int = FLIP_GAP_HOURS,
                     quiet_max: int = QUIET_MAX,
                     not_before: int = POWER_INFERENCE_END_TS) -> Optional[int]:
    """Epoch seconds of the first busy hour after the **latest** run of ``>= gap_hours`` quiet
    hours that has busy hours on both sides, or None. Bounding both sides keeps the edges of the
    read window (and a crawl that simply stopped) from reading as a season break. Flips before
    ``not_before`` — the 2026-11-11 Power 11 rule the loan test depends on — are ignored."""
    busy = sorted(h for h, c in hours.items() if c > quiet_max)
    for prev, nxt in zip(reversed(busy[:-1]), reversed(busy[1:])):
        if nxt * 3600 < not_before:
            return None
        if nxt - prev - 1 >= gap_hours:
            return nxt * 3600
    return None


@dataclass
class SeasonPicks:
    """Who picked what in Ranked since the flip."""
    flip_ts: int
    newest_ts: int = 0
    games: int = 0
    by_player: Dict[str, Set[int]] = field(default_factory=dict)
    pickers: Dict[int, Set[str]] = field(default_factory=dict)
    tier: Dict[str, int] = field(default_factory=dict)   # lowest Ranked tier seen (1-22)


def collect_picks(lines: Iterable[Tuple[int, bytes]], flip_ts: int) -> SeasonPicks:
    """Index post-flip Ranked picks by player and by brawler (each match counted once)."""
    out = SeasonPicks(flip_ts=flip_ts)
    seen: Set[str] = set()
    for ts, line in lines:
        if ts < flip_ts:
            continue
        try:
            m = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            continue                       # e.g. a line the crawler is still writing
        key = m.get("match_key") or ""
        if key in seen:
            continue
        seen.add(key)
        out.games += 1
        out.newest_ts = max(out.newest_ts, ts)
        for slot in (m.get("team_a") or []) + (m.get("team_b") or []):
            tag, bid = slot.get("tag"), slot.get("brawler_id")
            if not tag or not isinstance(bid, int):
                continue
            out.by_player.setdefault(tag, set()).add(bid)
            out.pickers.setdefault(bid, set()).add(tag)
            tier = slot.get("trophies")
            if isinstance(tier, int) and tier > 0:
                out.tier[tag] = min(out.tier.get(tag, tier), tier)
    return out


# --------------------------------------------------------------------------- detection

@dataclass
class Detection:
    loans: Dict[int, int]            # brawler id -> picks the live profile shows < P11 / unowned
    checked: Dict[int, int]          # brawler id -> picks checked against a live profile
    profiles: int                    # profiles fetched
    sampled: int                     # of which the random sample
    rarity_of: Dict[int, str]

    def found(self, rarity: str) -> List[int]:
        return sorted(b for b in self.loans if self.rarity_of.get(b) == rarity)

    @property
    def missing(self) -> List[str]:
        return [r for r in LOAN_RARITIES if len(self.found(r)) < LOANS_PER_RARITY]

    @property
    def anomalies(self) -> List[str]:
        out = [f"{r} has {len(self.found(r))} loan candidates (expected {LOANS_PER_RARITY})"
               for r in LOAN_RARITIES if len(self.found(r)) > LOANS_PER_RARITY]
        odd = sorted(b for b in self.loans if self.rarity_of.get(b) not in LOAN_RARITIES)
        if odd:
            out.append("loan candidate(s) outside Epic/Mythic/Legendary: "
                       + ", ".join(_name(b) for b in odd))
        return out

    @property
    def ok(self) -> bool:
        return not self.missing and not self.anomalies

    @property
    def brawler_ids(self) -> List[int]:
        """Epic, Mythic, Legendary; by id within a rarity (the committed file's order)."""
        return [b for r in LOAN_RARITIES for b in self.found(r)]

    @property
    def names(self) -> List[str]:
        return [_name(b) for b in self.brawler_ids]


def _name(bid: int) -> str:
    b = next((x for x in R.load_brawlers() if x.id == bid), None)
    return b.name if b else str(bid)


def rarity_index() -> Dict[int, str]:
    return {b.id: b.rarity for b in R.load_brawlers()}


ProfileFetch = Callable[[str], Awaitable[Optional[dict]]]


async def detect_loans(picks: SeasonPicks, fetch_profile: ProfileFetch, *,
                       rarity_of: Optional[Dict[int, str]] = None,
                       sample: int = SAMPLE_PLAYERS, max_profiles: int = MAX_PROFILES,
                       concurrency: int = CONCURRENCY, seed: int = 0,
                       log: Callable[[str], None] = print) -> Detection:
    """Check post-flip pickers against their live profiles (see the module docstring).
    ``fetch_profile`` returns the ``/players`` JSON, or None for a tag that no longer resolves."""
    rarity_of = rarity_of if rarity_of is not None else rarity_index()
    rng = random.Random(seed)
    loans: Counter = Counter()
    checked: Counter = Counter()
    fetched: Set[str] = set()

    async def visit(tags: List[str]) -> None:
        profiles = await asyncio.gather(*(fetch_profile(t) for t in tags))
        for tag, prof in zip(tags, profiles):
            fetched.add(tag)
            if not prof or not prof.get("brawlers"):
                continue        # gone, or a malformed profile: no evidence (it'd flag every pick)
            power = {b.get("id"): (b.get("power") or 0) for b in prof.get("brawlers") or []}
            for bid in picks.by_player.get(tag, ()):
                checked[bid] += 1
                if power.get(bid, 0) < FIELDED_POWER:
                    loans[bid] += 1

    def det() -> Detection:
        return Detection(dict(loans), dict(checked), len(fetched), min(sample, len(fetched)),
                         rarity_of)

    players = sorted(picks.by_player)
    first = rng.sample(players, min(sample, len(players), max_profiles))
    for i in range(0, len(first), concurrency):
        await visit(first[i:i + concurrency])
    log(f"  sample: {len(fetched)} profiles -> {_fmt(det())}")

    queue = deque(sorted(set(players) - fetched,
                         key=lambda t: (picks.tier.get(t, 99), rng.random())))
    while queue and len(fetched) < max_profiles:
        d = det()
        todo = set(d.missing)
        if not todo:
            break
        open_ids = {b for b, r in rarity_of.items() if r in todo and b not in loans}
        batch: List[str] = []
        while queue and len(batch) < min(concurrency, max_profiles - len(fetched)):
            tag = queue.popleft()
            if picks.by_player.get(tag, set()) & open_ids:
                batch.append(tag)
        if batch:
            await visit(batch)
            if len(fetched) % 200 < len(batch):
                log(f"  sweep: {len(fetched)} profiles -> {_fmt(det())}")
    d = det()
    log(f"  done: {d.profiles} profiles -> {_fmt(d)}")
    return d


def _fmt(d: Detection) -> str:
    parts = []
    for r in LOAN_RARITIES:
        names = ", ".join(f"{_name(b)} {d.loans[b]}/{d.checked.get(b, 0)}" for b in d.found(r))
        parts.append(f"{r}: {names or '—'}")
    return "; ".join(parts)


# --------------------------------------------------------------------------- deciding

def _iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _entries(doc: Optional[dict]) -> List[dict]:
    if not doc:
        return []
    return [e for e in [doc.get("active")] + list(doc.get("upcoming") or []) if isinstance(e, dict)]


def flip_already_recorded(doc: Optional[dict], flip_ts: int) -> bool:
    """True when ``doc`` already stages a rotation starting at (or after) this flip — then the
    flip is handled (by a merged detector PR or a human) and no API calls are needed."""
    for e in _entries(doc):
        start = R._parse_boundary(e.get("active_from"), end_of_day=False)
        if start is not None and start.timestamp() >= flip_ts - SAME_FLIP_SLACK_S:
            return True
    return False


@dataclass
class Plan:
    season: str
    season_num: int
    active_from: str
    valid_until: str


def plan_update(committed: Optional[dict], names: List[str], flip_ts: int, *,
                season_days: int = SEASON_DAYS) -> Optional[Plan]:
    """What to write for a detected set, or None when ``committed`` already has it. A set equal
    to the committed one is a no-op whatever the dates say: a crawl outage that happened to look
    like a break re-detects the same loans, and must not restart the season."""
    want = set(names)
    if any(set(e.get("brawlers") or []) == want for e in _entries(committed)):
        return None
    active = (committed or {}).get("active") or {}
    old = str(active.get("season") or "")
    m = re.search(r"(\d+)\s*$", old)
    start = R._parse_boundary(active.get("active_from"), end_of_day=False)
    same_season = start is not None and abs(start.timestamp() - flip_ts) <= SAME_FLIP_SLACK_S
    if m:
        num = int(m.group(1)) + (0 if same_season else 1)
        season = re.sub(r"(\d+)\s*$", str(num), old)
    else:
        num = 0
        season = old if same_season and old else f"Ranked season from {_iso(flip_ts)[:10]}"
    end = datetime.fromtimestamp(flip_ts, timezone.utc).date() + timedelta(days=season_days)
    return Plan(season=season, season_num=num, active_from=_iso(flip_ts),
                valid_until=end.isoformat())


def report_for(plan: Plan, det: Detection) -> B.BoostedReport:
    rot = B.Rotation(season=plan.season, season_num=plan.season_num, brawlers=det.names,
                     brawler_ids=list(det.brawler_ids))
    return B.BoostedReport(url="", title="live-profile detection", publish_date="",
                           fingerprint=fingerprint(plan, det), rotations=[rot])


def fingerprint(plan: Plan, det: Detection) -> str:
    return f"{plan.active_from}:{','.join(det.names)}"


def document_comment(plan: Plan, det: Detection, picks: SeasonPicks, now: datetime) -> str:
    evidence = ", ".join(f"{_name(b)} {det.loans[b]} of {det.checked.get(b, 0)}"
                         for b in det.brawler_ids)
    return (f"{plan.season}'s six loans, inferred from live data on {now:%Y-%m-%d} by "
            "backend/bsdraft/collect/boosted_detect.py (Supercell had not posted the list). "
            "Since the November 2026 Ranked refresh every rank requires Power 11, so a Ranked "
            "pick of a brawler the player's live profile shows under Power 11 or unowned can "
            f"only be a loan. Picks checked that were under P11 or unowned: {evidence}; no other "
            f"brawler had any ({det.profiles} live profiles of {len(picks.by_player)} post-flip "
            "Ranked players). The set is two per rarity, matching the six-loan format. "
            f"active_from is the first hour of Ranked play after the season break. valid_until "
            f"is a {SEASON_DAYS}-day guess: no source states the end, so set it to Supercell's "
            "announced end when known. Reverify at handover.")


def render_pr(plan: Plan, det: Detection, picks: SeasonPicks, prev_last_ts: Optional[int]
              ) -> Tuple[str, str]:
    title = f"Ranked boosted brawlers: {plan.season} — {', '.join(det.names)} (live-data detection)"
    rows = ["| Brawler | Rarity | Season picks checked | Under P11 or not owned |",
            "|---|---|---|---|"]
    for b in det.brawler_ids:
        rows.append(f"| {_name(b)} | {det.rarity_of.get(b, '?')} | {det.checked.get(b, 0)} "
                    f"| {det.loans[b]} |")
    rows.append("| every other brawler | — | — | 0 |")
    prev = f" (the previous season's last games were around {_iso(prev_last_ts)})" if prev_last_ts else ""
    lines = [
        f"The home detector (`backend/bsdraft/collect/boosted_detect.py`) found a Ranked season "
        f"flip at **{plan.active_from}**{prev} and inferred the new season's six loans from live "
        "profiles. Supercell hasn't been publishing this list, so nothing else would update "
        "`data/reference/ranked_boosted.json`.",
        "",
        "**Method.** Every rank has required Power 11 since the November 2026 Ranked refresh, so "
        "a Ranked pick of a brawler the player's live `/players` profile shows under P11, or "
        "doesn't own, can only be a loan. Non-loans show zero such picks.",
        "",
        *rows,
        "",
        f"Checked {det.profiles} live profiles: a random {det.sampled}-player sample of the "
        f"{len(picks.by_player)} players in {picks.games} post-flip Ranked games, then pickers "
        "of any rarity still short of two loans. The set is two per rarity, matching the six-loan "
        "format.",
        "",
        f"- `active` is **{plan.season}** (named from the previous entry; check the number), "
        f"`active_from` **{plan.active_from}** — the first hour of Ranked play after the break.",
        f"- `valid_until` **{plan.valid_until}** is a {SEASON_DAYS}-day guess. Set it to the "
        "announced end if Supercell posts one.",
        "",
        "Not auto-merged: confirm the set in-game, or against an announcement, then merge. "
        "Re-running the detector updates this PR in place.",
        "",
        f"<!-- {FINGERPRINT_MARKER}:{fingerprint(plan, det)} -->",
    ]
    return title[:200], "\n".join(lines)


# --------------------------------------------------------------------------- git / gh

def _run(cmd: List[str], cwd: Path, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd), check=True, text=True, capture_output=True, **kw)


def committed_on_main(repo: Path) -> Optional[dict]:
    """``ranked_boosted.json`` as it is on ``origin/main`` (fetched first): the long-running
    checkout this runs from may be behind, and main is what serves."""
    _run(["git", "fetch", "--quiet", "origin", "main"], repo)
    try:
        out = _run(["git", "show", f"origin/main:{BOOSTED_REL}"], repo).stdout
    except subprocess.CalledProcessError:
        return None
    try:
        return json.loads(out)
    except ValueError:
        return None


def open_pr(repo: Path, report: B.BoostedReport, overrides: dict, title: str, body: str, *,
            branch: str = PR_BRANCH, log: Callable[[str], None] = print) -> str:
    """Write the document into a scratch worktree of ``origin/main``, check the serving loader
    resolves it, push ``branch`` and open (or update) a ``needs-review`` PR. Returns its URL.
    Never merges, and never touches the checkout it runs from."""
    tmp = Path(tempfile.mkdtemp(prefix="boosted-detect-"))
    wt = tmp / "wt"
    _run(["git", "worktree", "add", "--quiet", "--detach", str(wt), "origin/main"], repo)
    try:
        path = B.write_document(report, wt / BOOSTED_REL, **overrides)
        doc = json.loads(path.read_text(encoding="utf-8"))
        now = datetime.now(timezone.utc)
        served = R._brawler_ids_for_names((R._rotation_for_now(doc, now) or {}).get("brawlers") or [])
        if set(served) != set(report.active.brawler_ids):
            raise RuntimeError(f"written file serves {served}, not the detected set — not pushing")
        _run(["git", "add", "--", BOOSTED_REL], wt)
        _run(["git", "commit", "--quiet", "-m", title, "-m",
              "Automated by backend/bsdraft/collect/boosted_detect.py. Confirm the set before "
              "merging."], wt)
        if _remote_has(repo, branch):   # a basis for --force-with-lease (see boosted-watch)
            _run(["git", "fetch", "--quiet", "origin",
                  f"+refs/heads/{branch}:refs/remotes/origin/{branch}"], wt)
        _run(["git", "push", "--quiet", "--force-with-lease", "origin", f"HEAD:refs/heads/{branch}"], wt)
        for label, color, desc in (
                ("boosted-change", "E8C34A", "Automated: Ranked free/boosted brawler rotation changed"),
                ("needs-review", "B60205", "Automated: needs a human before it can land")):
            subprocess.run(["gh", "label", "create", label, "--color", color, "--description", desc,
                            "--force"], cwd=str(wt), capture_output=True, text=True)
        body_file = tmp / "body.md"
        body_file.write_text(body, encoding="utf-8")
        existing = _run(["gh", "pr", "list", "--head", branch, "--state", "open", "--json", "url",
                         "--jq", ".[0].url // empty"], wt).stdout.strip()
        if existing:
            _run(["gh", "pr", "edit", existing, "--title", title, "--body-file", str(body_file),
                  "--add-label", "boosted-change", "--add-label", "needs-review"], wt)
            log(f"updated {existing}")
            return existing
        url = _run(["gh", "pr", "create", "--head", branch, "--base", "main", "--title", title,
                    "--body-file", str(body_file), "--label", "boosted-change",
                    "--label", "needs-review"], wt).stdout.strip().splitlines()[-1]
        log(f"opened {url}")
        return url
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=str(repo),
                       capture_output=True, text=True)
        shutil.rmtree(tmp, ignore_errors=True)


def _remote_has(repo: Path, branch: str) -> bool:
    out = subprocess.run(["git", "ls-remote", "--heads", "origin", branch], cwd=str(repo),
                         capture_output=True, text=True)
    return bool(out.stdout.strip())


def notify(title: str, message: str) -> None:
    """Best-effort macOS banner (the detector lives on the home Mac)."""
    print(f"!!! {title}: {message}", file=sys.stderr)
    if sys.platform != "darwin":
        return
    esc = lambda s: s.replace("\\", "\\\\").replace('"', '\\"')  # noqa: E731
    try:
        subprocess.run(["osascript", "-e",
                        f'display notification "{esc(message)}" with title "{esc(title)}"'],
                       check=False, capture_output=True, timeout=10)
    except Exception:  # noqa: BLE001 — the banner is a bonus, never a failure
        pass


# --------------------------------------------------------------------------- state

def load_state(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(path: Path, state: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


TERMINAL = ("pr_opened", "no_change", "already_recorded", "needs_human")


def should_skip(state: dict, flip_ts: int) -> Optional[str]:
    """Why this run has nothing to do for ``flip_ts``, or None to proceed."""
    if state.get("flip_ts") != flip_ts:
        return None
    status = state.get("status")
    if status in TERMINAL:
        return f"flip {_iso(flip_ts)} already handled ({status})"
    if status == "incomplete":
        last = R._parse_boundary(state.get("last_attempt"), end_of_day=False)
        if last and datetime.now(timezone.utc) - last < timedelta(hours=RETRY_HOURS):
            return f"incomplete detection retried less than {RETRY_HOURS} h ago"
    return None


# --------------------------------------------------------------------------- run

async def _detect_live(picks: SeasonPicks, args) -> Detection:
    from bsdraft.collect.client import BrawlStarsClient, BrawlStarsError

    async with BrawlStarsClient(rate_per_sec=args.rate) as client:
        async def fetch(tag: str) -> Optional[dict]:
            try:
                return await client.get_player(tag)
            except BrawlStarsError as e:
                if e.status == 404:
                    return None
                raise
        return await detect_loans(picks, fetch, sample=args.sample, max_profiles=args.max_profiles,
                                  seed=args.seed)


def run(args) -> int:
    from bsdraft.collect.client import AuthError

    matches = Path(args.matches)
    if not matches.exists():
        print(f"no {matches} — nothing to read")
        return 0
    state_path = Path(args.state)
    repo = Path(args.repo)

    # 1. The flip, from the crawl's tail (anchored to the newest game, not the wall clock). Only
    #    timestamps are kept here; the post-flip lines are re-read in step 2.
    stamps = [ts for ts, _ in iter_recent_ranked(
        matches, _newest_ts(matches) - int(args.lookback_days * 86400))]
    if not stamps:
        print("no recent Ranked games in the crawl")
        return 0
    hours = hourly_counts(stamps)
    newest = max(stamps)
    if args.flip:
        start = R._parse_boundary(args.flip, end_of_day=False)
        if start is None or start.timestamp() < POWER_INFERENCE_END_TS:
            raise SystemExit(f"--flip must be a UTC instant after the Power 11 rule "
                             f"({_iso(POWER_INFERENCE_END_TS)})")
        flip_ts = int(start.timestamp())
    else:
        flip_ts = find_season_flip(hours)
    if flip_ts is None:
        print(f"no season break in the last {args.lookback_days:g} days (newest game {_iso(newest)})")
        return 0
    prev_last = max((ts for ts in stamps if ts < flip_ts), default=None)
    print(f"season flip at {_iso(flip_ts)}"
          + (f" (previous Ranked game {_iso(prev_last)})" if prev_last else ""))

    state = {} if args.dry_run else load_state(state_path)
    if not args.force and not args.dry_run:
        why = should_skip(state, flip_ts)
        if why:
            print(why)
            return 0

    committed = committed_on_main(repo)
    if not args.force and not args.dry_run and flip_already_recorded(committed, flip_ts):
        print("main already stages a rotation from this flip — nothing to do")
        save_state(state_path, {"flip_ts": flip_ts, "status": "already_recorded",
                                "checked_at": _iso(int(datetime.now(timezone.utc).timestamp()))})
        return 0

    # 2. Readiness: enough of the new season to sweep a rarity's pickers.
    picks = collect_picks(iter_recent_ranked(matches, flip_ts), flip_ts)
    age_h = (newest - flip_ts) / 3600
    print(f"post-flip: {picks.games} Ranked games, {len(picks.by_player)} players, "
          f"{age_h:.1f} h of play")
    if not args.flip and (age_h < MIN_POST_FLIP_HOURS or len(picks.by_player) < MIN_POST_FLIP_PLAYERS):
        print(f"waiting for more of the new season (need {MIN_POST_FLIP_HOURS} h and "
              f"{MIN_POST_FLIP_PLAYERS} players)")
        return 0

    # 3. Live profiles.
    try:
        det = asyncio.run(_detect_live(picks, args))
    except AuthError as e:
        print(f"auth/IP error — the watchdog covers this; retrying next run: {e}", file=sys.stderr)
        return 2
    now = datetime.now(timezone.utc)
    attempts = int(state.get("attempts", 0)) + 1 if state.get("flip_ts") == flip_ts else 1
    base = {"flip_ts": flip_ts, "active_from": _iso(flip_ts), "attempts": attempts,
            "last_attempt": _iso(int(now.timestamp())), "profiles": det.profiles,
            "loans": {_name(b): [n, det.checked.get(b, 0)] for b, n in sorted(det.loans.items())}}
    print(f"detected: {', '.join(det.names) or '—'}")

    if args.dry_run:
        plan = plan_update(committed, det.names, flip_ts) if det.ok else None
        print(json.dumps({**base, "ok": det.ok, "missing": det.missing,
                          "anomalies": det.anomalies, "brawlers": det.names,
                          "plan": plan.__dict__ if plan else None}, indent=2))
        return 0 if det.ok else 1

    if det.anomalies:
        save_state(state_path, {**base, "status": "needs_human", "detail": det.anomalies})
        notify("Ranked loan detection needs a look", "; ".join(det.anomalies))
        return 1
    if det.missing:
        if (newest - flip_ts) / 3600 >= GIVE_UP_HOURS:
            save_state(state_path, {**base, "status": "needs_human",
                                    "detail": f"incomplete {GIVE_UP_HOURS} h after the flip: {det.missing}"})
            notify("Ranked loans not found", f"Still missing {', '.join(det.missing)} "
                   f"{GIVE_UP_HOURS} h after the {_iso(flip_ts)} flip")
            return 1
        save_state(state_path, {**base, "status": "incomplete", "detail": det.missing})
        print(f"incomplete ({', '.join(det.missing)}) — retrying in {RETRY_HOURS} h")
        return 0

    plan = plan_update(committed, det.names, flip_ts)
    if plan is None:
        save_state(state_path, {**base, "status": "no_change", "brawlers": det.names})
        print("main already has this set — nothing to do")
        return 0
    title, body = render_pr(plan, det, picks, prev_last)
    overrides = {"active_from": plan.active_from, "valid_until": plan.valid_until,
                 "scraped_at": _iso(int(now.timestamp())),
                 "comment": document_comment(plan, det, picks, now)}
    url = open_pr(repo, report_for(plan, det), overrides, title, body)
    save_state(state_path, {**base, "status": "pr_opened", "brawlers": det.names, "pr": url})
    notify("Ranked loans detected — PR to review", f"{plan.season}: {', '.join(det.names)}")
    return 0


def _newest_ts(path: Path, probe: int = 32 << 20) -> int:
    """Largest ts in the file's last ``probe`` bytes — the anchor for the look-back window."""
    with open(path, "rb") as fh:
        end = fh.seek(0, 2)
        fh.seek(max(0, end - probe))
        return max((int(x) for x in _TS.findall(fh.read())), default=0)


def main(argv: Optional[List[str]] = None) -> None:
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description="Detect the Ranked season's free maxed brawlers "
                                             "from live profiles and open a PR.")
    ap.add_argument("--matches", default=str(MATCHES_PATH), help="matches.jsonl to read (read-only)")
    ap.add_argument("--state", default=str(STATE_PATH), help="detector state file")
    ap.add_argument("--repo", default=str(REPO_ROOT), help="git checkout to fetch main / open the PR from")
    ap.add_argument("--flip", default=None,
                    help="treat this UTC instant as the season start (skips gap detection)")
    ap.add_argument("--lookback-days", type=float, default=LOOKBACK_DAYS)
    ap.add_argument("--sample", type=int, default=SAMPLE_PLAYERS)
    ap.add_argument("--max-profiles", type=int, default=MAX_PROFILES)
    ap.add_argument("--rate", type=float, default=PROFILE_RATE, help="profile requests per second")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true",
                    help="detect and print the plan against main; no state file, no PR")
    ap.add_argument("--force", action="store_true", help="ignore the state file and main's dates")
    sys.exit(run(ap.parse_args(argv)))


if __name__ == "__main__":
    main()
