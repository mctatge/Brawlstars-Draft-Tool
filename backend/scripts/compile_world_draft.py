"""Compile the reviewed-draft map and mechanics files into one world-model payload.

The drafts under ``data/world/drafts/`` carry sourced values *and* flagged assumptions, and stay
``unverified``.  This tool has two modes:

* default — build the payload with the drafts' real provenance labels.  Until a reviewer marks
  the map ``human_verified`` and the mechanics ``human_verified``, schema validation refuses it,
  which is the point: nothing unreviewed can reach ``data/reference/world_model.json``.
* ``--preview`` — relabel both halves ``synthetic`` in memory only, validate the result, and print
  an offline smoke report (travel time to the gem mine, a duel matrix).  Preview output is never
  written to disk, and the production loader rejects synthetic labels anyway.

    PYTHONPATH=backend python backend/scripts/compile_world_draft.py --preview
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

from bsdraft.constants import REPO_ROOT
from bsdraft.world import (
    PositionedBrawler,
    Vec2,
    WorldModel,
    evaluate_duel,
    objective_travel_time,
)

DRAFT_DIR = REPO_ROOT / "data" / "world" / "drafts"
MAP_DRAFTS = ("hard_rock_mine.json",)
MECHANICS_DRAFT = "mechanics_10_brawlers.json"
GAME_BUILD = "fandom-wiki-snapshot-2026-12-02"


def _values(fields: dict) -> dict:
    """Strip per-field provenance down to the bare schema values."""
    return {key: (_values(item) if "value" not in item else item["value"])
            for key, item in fields.items()}


def build_payload(draft_dir: Path = DRAFT_DIR, *, preview: bool = False) -> dict:
    maps = []
    for name in MAP_DRAFTS:
        entry = copy.deepcopy(json.loads((draft_dir / name).read_text())["map"])
        if preview:
            entry["annotation_method"] = "synthetic"
            entry["verified_at"] = entry["verified_at"] or "2026-12-02T00:00:00Z"
        maps.append(entry)

    mechanics_path = draft_dir / MECHANICS_DRAFT
    mechanics = json.loads(mechanics_path.read_text())
    brawlers = []
    for brawler in mechanics["brawlers"]:
        values = _values(brawler["fields"])
        brawlers.append({"brawler_id": brawler["brawler_id"], "name": brawler["name"], **values})

    return {
        "schema_version": 1,
        "artifact_id": f"draft-{GAME_BUILD}",
        "game_build": GAME_BUILD,
        "effective_at": mechanics["retrieved_at"],
        "power_level": mechanics["power_level"],
        "mechanics_source": {
            "uri": f"repo:data/world/drafts/{MECHANICS_DRAFT}",
            "sha256": hashlib.sha256(mechanics_path.read_bytes()).hexdigest(),
            "verification_method": "synthetic" if preview else "unverified",
            "verified_at": mechanics["retrieved_at"],
        },
        "maps": maps,
        "brawlers": brawlers,
    }


def _centre(cell) -> Vec2:
    return Vec2(cell[0] + 0.5, cell[1] + 0.5)


def smoke_report(world: WorldModel) -> str:
    geometry = world.maps[0]
    lines = [f"{geometry.name} ({geometry.mode}), {len(world.brawlers)} brawlers — PREVIEW, "
             "assumption-bearing values, not evidence"]
    lines.append("")
    lines.append("Seconds from the ally centre spawn to the gem-mine region:")
    middle = sorted(geometry.ally_spawn_cells, key=lambda c: c.x)[len(geometry.ally_spawn_cells) // 2]
    spawn = _centre((int(middle.x), int(middle.y)))
    for brawler in sorted(world.brawlers, key=lambda b: b.name):
        t = objective_travel_time(world, geometry.map_id, geometry.mode, brawler.brawler_id, spawn)
        lines.append(f"  {brawler.name:<9} {t:5.2f}")

    lines.append("")
    distance = 5.0
    lines.append(f"Open-ground duel edge at {distance:g} tiles (row attacks column; + favours row):")
    names = [b.name[:6] for b in world.brawlers]
    lines.append("          " + " ".join(f"{n:>6}" for n in names))
    a_pos, b_pos = Vec2(11.5, 20.5), Vec2(11.5, 20.5 - distance)
    for first in world.brawlers:
        cells = []
        for second in world.brawlers:
            read = evaluate_duel(world, geometry.map_id, geometry.mode,
                                 PositionedBrawler(first.brawler_id, a_pos),
                                 PositionedBrawler(second.brawler_id, b_pos))
            cells.append("     ." if read is None or math.isnan(read.edge) else f"{read.edge:+6.2f}")
        lines.append(f"{first.name[:9]:<9} " + " ".join(cells))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", action="store_true",
                        help="relabel synthetic in memory, validate, and print a smoke report")
    parser.add_argument("--draft-dir", type=Path, default=DRAFT_DIR)
    args = parser.parse_args(argv)
    payload = build_payload(args.draft_dir, preview=args.preview)
    try:
        world = WorldModel.from_payload(payload)
    except ValueError as exc:
        print(f"draft is not a valid verified bundle yet: {exc}", file=sys.stderr)
        return 2
    print(smoke_report(world))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
