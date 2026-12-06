"""Build the players'-choice table behind /api/loadout's gadget and star power picks.

    PYTHONPATH=backend python backend/scripts/export_loadout_usage.py

Battle logs never say which gadget or star power was equipped, and 92% of player-brawler pairs own
both of each, so per-item win rates rarely clear the measured gate (docs/item-winrate.md). What the
ownership profiles do show is which ONE item a player bought when they own only one of the two.
That choice is revealed preference: across hundreds of players per brawler it says which item
players rate, and it agrees with pro loadouts far more often than the effect heuristic does
(docs/item-winrate.md, "Players' choice").

Reads data/raw/profiles.jsonl (home box; written by the profile collector), keeps each tag's
latest profile, and counts single owners per item. Writes counts only, no tags, to
data/reference/loadout_usage.json, which ships with the code. Re-run and commit to refresh.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from bsdraft.constants import RAW_DIR, REFERENCE_DIR

DEFAULT_PROFILES = RAW_DIR / "profiles.jsonl"
DEFAULT_OUT = REFERENCE_DIR / "loadout_usage.json"
KINDS = {"gd": "gadget", "sp": "star_power"}


def build(profiles: Path) -> dict:
    latest: dict = {}
    with open(profiles, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue   # the collector may be mid-write on the last line
            tag, ts = r.get("tag"), r.get("ts") or 0
            if tag and (tag not in latest or ts >= latest[tag].get("ts", 0)):
                latest[tag] = r
    counts: dict = defaultdict(lambda: defaultdict(Counter))
    for r in latest.values():
        for bid, b in (r.get("b") or {}).items():
            for key, kind in KINDS.items():
                owned = b.get(key) or []
                if len(owned) == 1:
                    counts[str(bid)][kind][str(owned[0])] += 1
    stamps = [r.get("ts") or 0 for r in latest.values()]
    return {
        "_comment": ("Players' choice per brawler: among players who own exactly one gadget (or "
                     "star power) on that brawler, how many own each item. Built by "
                     "backend/scripts/export_loadout_usage.py from the ownership profiles; read by "
                     "engine/loadout.py, which uses an item as the pick only when its share's "
                     "Wilson 95% lower bound is above 50%. See docs/item-winrate.md."),
        "built_at": int(time.time()),
        "profiles": len(latest),
        "profile_ts": [min(stamps, default=0), max(stamps, default=0)],
        "brawlers": {bid: {kind: dict(sorted(c.items())) for kind, c in sorted(kinds.items())}
                     for bid, kinds in sorted(counts.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    if not args.profiles.exists():
        raise SystemExit(f"No profiles at {args.profiles}: run python -m bsdraft.collect.profiles first.")
    doc = build(args.profiles)
    args.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"{doc['profiles']} profiles, {len(doc['brawlers'])} brawlers -> {args.out}")


if __name__ == "__main__":
    main()
