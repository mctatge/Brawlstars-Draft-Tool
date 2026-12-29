"""Freeze per-map solo draft counts from complete ranked ban logs. Run off the serve path."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from bsdraft.data.balance_eras import current_balance_era
from bsdraft.engine.ban_rates import MIN_DRAFTS, PATH
from bsdraft.engine.tiers import match_bracket


def draft_counts(matches, start, before, exclude):
    """Count a match set once. A double ban costs two team slots but one opportunity."""
    seen = {}
    for r in matches:
        if r["queue_type"] != "soloRanked" or r["ts"] < start:
            continue
        rank = match_bracket(r)
        if rank == "Pro":
            rank = "Masters"
        if rank not in ("Masters", "Legendary", "Mythic"):
            continue
        players = r["team_a"] + r["team_b"]
        tags = sorted(p["tag"].lstrip("#") for p in players)
        picks = tuple(sorted(p["brawler_id"] for p in players))
        bans = tuple(p.get("banned_brawler_id") for p in players)
        if (
            len(r["team_a"]) != 3
            or len(r["team_b"]) != 3
            or len(set(tags)) != 6
            or exclude.intersection(tags)
            or not all(bans)
            or len(set(picks)) != 6
            or set(picks).intersection(bans)
            or len(set(bans[:3])) != 3
            or len(set(bans[3:])) != 3
        ):
            continue
        mid = r["map_id"]
        key = hashlib.blake2b(repr((mid, tags, picks, sorted(bans))).encode(), digest_size=16).digest()
        # Even an out-of-order round over the boundary invalidates the set.
        if r["ts"] >= before:
            seen[key] = None
        elif key not in seen:
            seen[key] = (rank, mid, picks, bans)

    groups = defaultdict(lambda: (Counter(), Counter(), Counter()))
    for match in seen.values():
        if match is not None:
            rank, mid, picks, bans = match
            slots, closed, locked = groups[rank, mid]
            slots.update(bans)
            closed.update(set(bans))
            locked.update(picks)

    rows = []
    for (rank, mid), (slots, closed, locked) in sorted(groups.items()):
        n = sum(locked.values()) // 6
        if n >= MIN_DRAFTS:
            counts = {x: [slots[x], closed[x], locked[x]] for x in sorted(slots.keys() | locked.keys())}
            rows.append([rank, mid, n, counts])
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("matches", type=Path)
    cli.add_argument("--before", required=True, type=datetime.fromisoformat)
    cli.add_argument("--exclude", action="append", default=[], help="evaluation player tag")
    cli.add_argument("--out", type=Path, default=PATH)
    args = cli.parse_args()
    era = current_balance_era()
    if not era or not args.before.tzinfo or args.before.timestamp() <= era.start_ts:
        cli.error("Supply a timezone-aware exclusive cutoff after the active era start")
    before = int(args.before.timestamp())
    with args.matches.open("rb") as f:
        rows = draft_counts(
            (json.loads(line) for line in f if b"banned_brawler_id" in line),
            era.start_ts,
            before,
            {x.lstrip("#") for x in args.exclude},
        )
    if not rows:
        cli.error("No supported map and bracket groups")
    # One record per line keeps map-level changes reviewable.
    meta = dict(era=era.id, start=era.start_ts, before=before)
    body = ",\n".join(json.dumps(row, separators=(",", ":")) for row in rows)
    args.out.write_text(json.dumps(meta)[:-1] + ', "rows": [\n' + body + "\n]}\n")
    print(f"{sum(row[2] for row in rows)} drafts in {len(rows)} groups -> {args.out}")


if __name__ == "__main__":
    main()
