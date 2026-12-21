"""Propose day-precision UTC boundaries from official Brawl Stars release notes.

PYTHONPATH=backend python -m bsdraft.collect.patch_era [--json] [--write] [--issue-body PATH]

Default output is one JSON line. The blog is a living document. Its publication
date can change independently of any rollout and is never used as a boundary.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import httpx

from bsdraft.collect import patchnotes as notes
from bsdraft.constants import REPO_ROOT
from bsdraft.data import patch_changes
from bsdraft.data.balance_eras import MANIFEST_PATH, current_balance_era, load_balance_eras

_BLOG = r"https://supercell\.com/(?:brawlstars/en|en/games/brawlstars)/blog/"
_INDEX = re.compile(_BLOG + r"(?:page/[1-3]/?)?")
_ARTICLE = re.compile(_BLOG + r"(?:game-updates|release-notes)/(release-notes-[a-z0-9-]{1,90})/?")
_MONTHS = (
    "january february march april may june july august september october november december"
).split()
_MONTH = {key: i for i, month in enumerate(_MONTHS, 1) for key in (month, month[:3])}
_MONTH_WORD = "(?:" + "|".join(_MONTH) + ")"
_OTHER_DATE = re.compile(
    rf"\b(?:\d{{4}}-\d{{1,2}}-\d{{1,2}}|{_MONTH_WORD}\.? \d{{1,2}}(?:st|nd|rd|th)?|"
    rf"\d{{1,2}}(?:st|nd|rd|th)? {_MONTH_WORD}|(?:on|from) \d{{1,2}}/\d{{1,2}})\b",
    re.I,
)
_SECTION = re.compile(r"^[^\w]*(maintenance|hotfix|balance changes?)\b(.*)$", re.I)
_EFFECTIVE = re.compile(
    r"^(?:(?:these |the )?(?:balance )?changes? )?"
    r"(?:(?:will |are |is )?(?:go live|take effect|effective)|went live|took effect)"
    r"(?: on| from)?[ :]+(.+?)\.?$",
    re.I,
)
_UNCERTAIN = re.compile(
    r"\b(?:tentative|anticipated|expected (?:on|to)|planned|proposed|preview|postponed|delayed|"
    r"rescheduled|cancelled|canceled|reverted|rolled back|subject to change|not live|not in effect)\b",
    re.I,
)
_STAT = re.compile(
    r"\b(?:health|hp|damage|speed|healing|heal|range|reload|charge|duration|cooldown|"
    r"shield|ammo|spread|delay|decay|projectiles?)\b",
    re.I,
)
_CHANGE = re.compile(
    r"\b(?:increased|decreased|reduced|raised|lowered|changed)\b.{0,50}\d|"
    r"\d[%s]?\s*(?:→|➡️?|->|to)\s*\d",
    re.I,
)


def _fetch(url: str) -> str:
    """Permit spelling and trailing-slash redirects only to the same resource."""
    article = _ARTICLE.fullmatch(url)
    if article:

        def allowed(target):
            dest = _ARTICLE.fullmatch(target)
            return dest is not None and dest[1] == article[1]
    elif _INDEX.fullmatch(url):

        def allowed(target):
            return bool(_INDEX.fullmatch(target))
    else:
        raise ValueError("Unexpected release-notes location")
    return notes._fetch(url, allowed_url=allowed)


def _anchor(title, slug):
    """A yearless date belongs to this named release, never to the polling year."""
    match = re.fullmatch(r"release notes ([a-z]+) (\d{4})", notes._canon(title))
    if not match or match[1] not in _MONTH or slug != f"release-notes-{match[1]}-{match[2]}":
        return None
    return int(match[2]), _MONTH[match[1]]


def _day(text, anchor):
    """Accept exact English calendar dates and ISO, rejecting ambiguous numeric dates."""
    text = text.strip(" \t.:–—-").lower()
    if re.fullmatch(r"\d{4}-\d\d-\d\d", text):
        day = date.fromisoformat(text)
    else:
        parts = text.replace(",", " ").split()
        if len(parts) not in (2, 3):
            raise ValueError("Ambiguous date")
        month, number = parts[:2] if parts[0] in _MONTH else parts[1::-1]
        match = re.fullmatch(r"(\d{1,2})(st|nd|rd|th)?", number)
        if month not in _MONTH or not match:
            raise ValueError("Unknown month or day")
        month, number = _MONTH[month], int(match[1])
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
        if match[2] and match[2] != ("th" if 11 <= number <= 13 else suffix):
            raise ValueError("Unexpected ordinal")
        if len(parts) == 3 and re.fullmatch(r"\d{4}", parts[2]):
            year = int(parts[2])
        elif len(parts) == 2 and anchor:
            year = anchor[0] + (month < anchor[1])
        else:
            raise ValueError("Unanchored date")
        day = date(year, month, number)
    # Monthly notes can cover the two following months (June → August).
    # Older or more distant dates cannot safely be assigned to this page.
    if anchor and not 0 <= (day.year - anchor[0]) * 12 + day.month - anchor[1] <= 2:
        raise ValueError("Date conflicts with the release month")
    return day


def _lines(block):
    text = block.get("text") or {}
    if isinstance(text, str):
        return [(line.strip(), False) for line in text.splitlines() if line.strip()]
    lines = []
    for node in text.get("json", text).get("content", []):
        chunks = (
            notes._list_items(node)
            if node.get("nodeType") in ("ordered-list", "unordered-list")
            else [notes._text_of(node)]
        )
        heading = node.get("nodeType", "").startswith("heading-")
        for chunk in chunks:
            lines.extend((line.strip(), heading) for line in chunk.splitlines() if line.strip())
    return lines


def _balance(lines, active):
    """Require a known brawler and a quantitative stat adjustment in balance context."""
    named = limited = False
    for line, heading in lines:
        key = notes._canon(line)
        if key in {"balance changes", "balance change"}:
            active, named, limited = True, False, False
            continue
        if key in {"bug fixes", "fixes", "other fixes"}:
            # Some hotfixes follow fixes with a new, directly named nerf or buff.
            active, named = False, False
            continue
        if key.endswith(" balance changes") or key in {
            "new brawlers",
            "new gadgets",
            "gadgets",
            "skins",
            "new skins",
            "game modes",
            "maps",
            "events",
            "nanopowers",
            "other changes",
            "new content",
            "other updates",
            "other improvements",
        }:
            active, named, limited = False, False, True
            continue
        if limited:
            continue
        if key in {"buffs", "nerfs"}:
            active, named = True, False
            continue
        name = notes._name_pattern().match(line.lstrip("•-* "))
        if heading and not name:
            active, named, limited = False, False, True
            continue
        if name:
            named = True
            if re.search(r"\s[-–—:]\s*(?:major |minor )?(?:buff|nerf)\b", line, re.I):
                active, limited = True, False
        if "gadget" in key:
            named = False
        if (
            not active
            or not named
            or re.search(r"\b(?:gadgets?|nanopowers?|bugs?|fix(?:es|ed)?|skins?)\b", line, re.I)
        ):
            continue
        if _STAT.search(line) and _CHANGE.search(line):
            return True
    return False


def _events(blocks, anchor):
    """Do not assign a maintenance date to an adjacent undated base release. Also returns each
    single-dated balance block's ``(day, lines)``, for the numeric changes it lists."""
    dates, undated, uncertain, dated = set(), False, False, []
    for block in blocks:
        if not isinstance(block, dict) or block.get("__typename", "TextBlock") != "TextBlock":
            continue
        title = (block.get("title") or "").strip()
        header = _SECTION.fullmatch(title)
        if not header:
            if "balance change" in notes._canon(title) and _balance(_lines(block), True):
                uncertain = True
            continue
        balance = header[1].lower().startswith("balance")
        lines = _lines(block)
        if not _balance(lines, balance):
            continue
        raw = header[2].strip(" \t:–—-")
        effective = _EFFECTIVE.fullmatch(raw)
        hints = [effective[1] if effective else raw] if raw else []
        for i, (line, _) in enumerate(lines):
            match = _EFFECTIVE.fullmatch(line)
            if match:
                # A date deep in the body can belong to a different subsection.
                # Only an opening effective-date statement can date a bare title.
                if not raw and any(notes._canon(t) != "balance changes" for t, _ in lines[:i]):
                    uncertain = True
                hints.append(match[1])
            elif _OTHER_DATE.search(line) or re.search(
                r"\b(?:effective (?:date|on|from)|go live on|take effect on|"
                r"went live on|moved to|starting on)\b",
                line,
                re.I,
            ):
                uncertain = True
        if any(_UNCERTAIN.search(line) for line, _ in lines):
            uncertain = True
        if not hints:
            if balance:
                undated = True
            else:
                uncertain = True
            continue
        try:
            days = {_day(value, anchor) for value in hints}
        except ValueError:
            uncertain = True
            continue
        if len(days) != 1:
            uncertain = True
        else:
            dated.append((next(iter(days)), lines))
        dates.update(days)
    return dates, uncertain or (undated and not dates), dated


def _evaluate(html: str, url: str, today: date, manifest: Path):
    """Pure proposal over supplied notes and a local reviewed manifest."""
    location = _ARTICLE.fullmatch(url)
    if not location:
        raise ValueError("Untrusted release-notes location")
    report = notes.parse_release_notes(html, url)
    page = notes._next_data(html)["props"]["pageProps"]
    anchor = _anchor(report.title, location[1])
    events, uncertain, dated = _events(page.get("bodyCollection") or [], anchor)
    eras = load_balance_eras(manifest)
    current = current_balance_era(manifest)
    if not eras or not current or json.loads(manifest.read_text()).get("version") != 1:
        raise ValueError("Invalid balance-era manifest")
    latest = datetime.fromtimestamp(eras[-1].start_ts, timezone.utc).date()
    dates = sorted(day.isoformat() for day in events if latest < day <= today)
    future = sorted(day.isoformat() for day in events if day > today and day > latest)
    conflicts = any(
        re.fullmatch(r"\d{4}-\d\d-\d\d", e.id)
        and e.id != datetime.fromtimestamp(e.start_ts, timezone.utc).date().isoformat()
        for e in eras
    )
    if current != eras[-1] or latest > today or conflicts or set(dates) & {e.id for e in eras}:
        status, reason = "review", "The active era conflicts with the recorded chronology."
    elif report.layout_warning:
        status, reason = "review", "The release-notes parser reported an unfamiliar layout."
    elif not anchor or uncertain or not page.get("bodyCollection"):
        status, reason = "review", "The effective balance date or release format needs review."
    elif dates:
        status, reason = "propose", "Dated brawler balance changes are effective."
    elif future:
        status, reason = "future", "Dated changes have not yet taken effect."
    else:
        status, reason = "unchanged", "No newer dated balance changes."
    if status != "propose":
        dates = []
    payload = dict(
        status=status,
        current_era=current.id,
        proposed_era=dates[-1] if dates else None,
        dates=dates,
        future_dates=future,
        reason=reason,
        source_url=url,
        written=False,
    )
    # Numeric damage/health/reload changes dated to the new active era: catalog ids and numbers
    # only (bsdraft/data/patch_changes.py). They let the API keep the previous era's model, with
    # patch offsets, until a retrain on the new era passes its gate. Empty = none read.
    patch = [c for day, lines in dated if day.isoformat() == payload["proposed_era"]
             for c in patch_changes.changes_from_lines(lines, day.isoformat())]
    token = json.dumps([report.fingerprint, payload], sort_keys=True).encode()
    title, body = notes.render_issue(report)
    # Only this issue title can contain article text. Keep it out of manifest,
    # branch names and workflow commands, and guarantee a single plain line.
    title = re.sub(r"[^\w\s.,:()!+\-]", "", " ".join(title.split()))[:200]
    result = dict(
        payload,
        fingerprint=sha256(token).hexdigest()[:16],
        notes_fingerprint=report.fingerprint,
        title=title,
        patch_changes=patch,
        has_new_brawlers=bool(report.new_brawlers),
        has_content=bool(report.new_brawlers or report.all_changes or report.content_changes),
        layout_warning=report.layout_warning,
    )
    return result, body


def propose(html: str, url: str, *, today: date, manifest: Path = MANIFEST_PATH) -> dict:
    """Inspect a previously fetched document without any network request or write."""
    return _evaluate(html, url, today, manifest)[0]


def _discover(today, fetch, manifest):
    fetch = fetch or _fetch
    found = notes.find_latest_release_notes(fetch)
    if not found or not _ARTICLE.fullmatch(found[0]):
        raise ValueError("No trusted release-notes page found")
    return _evaluate(
        fetch(found[0]), found[0], today or datetime.now(timezone.utc).date(), manifest
    )


def dry_run(today: date | None = None, *, fetch=None, manifest: Path = MANIFEST_PATH) -> dict:
    """Discover today's official notes, without writing any artifact."""
    return _discover(today, fetch, manifest)[0]


def _write(result, manifest, original, root):
    """Append only. No article text is used in the file or as a command."""
    if result["status"] != "propose":
        return
    changes = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=normal"]
    )
    if changes or manifest.is_symlink() or manifest.read_bytes() != original:
        raise ValueError("A clean, unchanged checkout is required")
    payload = json.loads(original)
    for day in result["dates"]:
        payload["eras"].append(
            dict(
                id=day,
                label=f"{day} balance changes",
                effective_from=day + "T00:00:00Z",
                precision="day",
                source_url=result["source_url"],
                note="Official balance date. The UTC day boundary follows the day-precision convention.",
            )
        )
    payload["current_era"] = result["proposed_era"]
    with tempfile.NamedTemporaryFile(dir=manifest.parent, delete=False) as stream:
        path = Path(stream.name)
        try:
            stream.write((json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode())
            stream.close()
            if current_balance_era(path).id != result["proposed_era"]:
                raise ValueError("Inconsistent proposed boundary")
            os.chmod(path, manifest.stat().st_mode & 0o777)
            path.replace(manifest)
        finally:
            path.unlink(missing_ok=True)
    _write_patch_changes(result, manifest.parent / patch_changes.MANIFEST_PATH.name)
    result["written"] = True


def _write_patch_changes(result, path):
    """Record the new era's parsed numeric changes beside the era manifest. Never overwrites an
    existing (possibly hand-corrected) entry, and writes nothing when no change was read — no
    entry keeps today's behaviour (the previous era's model is not served)."""
    era_id, changes = result["proposed_era"], result.get("patch_changes") or []
    if not changes:
        return
    payload = (json.loads(path.read_text(encoding="utf-8")) if path.exists()
               else {"version": 1, "eras": {}})
    if payload.get("version") != 1 or era_id in payload.setdefault("eras", {}):
        return
    payload["eras"][era_id] = dict(source_url=result["source_url"], changes=changes)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write((json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode())
            stream.close()
            if era_id not in patch_changes.load(tmp):          # validates ids, stats, values
                raise ValueError("Inconsistent patch changes")
            if path.exists():
                os.chmod(tmp, path.stat().st_mode & 0o777)
            else:
                os.chmod(tmp, 0o644)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="append confirmed boundaries in a clean checkout"
    )
    parser.add_argument("--json", action="store_true", help="pretty-print the JSON header")
    parser.add_argument(
        "--issue-body", type=Path, help="save the standard patchnotes issue Markdown"
    )
    args = parser.parse_args()
    try:
        original = MANIFEST_PATH.read_bytes()
        result, body = _discover(None, None, MANIFEST_PATH)
        if args.issue_body:
            if args.issue_body.resolve().is_relative_to(REPO_ROOT.resolve()):
                raise ValueError("Use a temporary issue path outside the checkout")
            args.issue_body.write_text(body, encoding="utf-8")
        if args.write:
            _write(result, MANIFEST_PATH, original, REPO_ROOT)
    except (
        ValueError,
        KeyError,
        TypeError,
        httpx.HTTPError,
        OSError,
        subprocess.CalledProcessError,
    ):
        raise SystemExit(
            "Failed to verify official notes or the balance-era manifest. No proposal written."
        ) from None
    print(json.dumps(result, indent=2 if args.json else None))


if __name__ == "__main__":
    main()
