"""Decode a Mine-environment catalog map image into a draft semantic grid (offline only).

This is a palette decoder for one rendered map style, not a general map reader.  It samples the
central 18x18 pixels of each 30-pixel cell, votes on a small fixed palette, and emits one
``maps[]`` entry in the same unverified shape as ``bootstrap_map_geometry.py``.  Every output stays
``annotation_method: "unverified"`` until a person checks it against the image; the decoder also
prints per-class counts so they can be compared with an independent object census (the wiki map
infobox for Hard Rock Mine lists them).

The catalog renders put a one-cell margin around the playable arena (23x35 image cells for a
21x33 arena).  That margin is emitted as ``#`` because nothing can stand or fire there.

Pillow is imported lazily: it is an offline tool dependency, never a serve-path one.

    PYTHONPATH=backend python backend/scripts/decode_mine_map.py map.png \
      --map-id 15000007 --name "Hard Rock Mine" --mode "Gem Grab" \
      --revision brawlify-regular-15000007 \
      --source-uri https://cdn.brawlify.com/maps/regular/15000007.png
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

PIXELS_PER_CELL = 30
SAMPLE_INSET = 6  # skip sprite outlines and drop shadows at cell edges

FLOOR = frozenset({(91, 65, 80), (96, 68, 84), (76, 54, 66), (77, 57, 76)})
RED_PAD = (153, 62, 74)
BLUE_PAD = (41, 107, 153)
MINE = (88, 36, 13)


def _pixel_class(rgb: tuple[int, int, int]) -> str:
    """One of floor/bush/metal/wall for a single rendered pixel."""
    r, g, b = rgb
    if rgb in FLOOR:
        return "floor"
    if b > r + 40 and g > r + 20:
        return "bush"
    if 50 < r < 170 and abs(r - g) < 25 and abs(g - b) < 40 and b >= r:
        return "metal"
    return "wall"


def decode(image_path: Path) -> dict:
    from PIL import Image  # offline-only dependency

    image = Image.open(image_path).convert("RGB")
    width_px, height_px = image.size
    if width_px % PIXELS_PER_CELL or height_px % PIXELS_PER_CELL:
        raise ValueError(f"{width_px}x{height_px} is not a whole number of {PIXELS_PER_CELL}px cells")
    width, height = width_px // PIXELS_PER_CELL, height_px // PIXELS_PER_CELL
    pixels = image.load()

    rows: list[str] = []
    ally, enemy, mine = [], [], []
    census: Counter = Counter()
    for y in range(height):
        row = []
        for x in range(width):
            sample = [
                pixels[x * PIXELS_PER_CELL + dx, y * PIXELS_PER_CELL + dy]
                for dx in range(SAMPLE_INSET, PIXELS_PER_CELL - SAMPLE_INSET)
                for dy in range(SAMPLE_INSET, PIXELS_PER_CELL - SAMPLE_INSET)
            ]
            exact = Counter(sample)
            n = len(sample)
            if x in (0, width - 1) or y in (0, height - 1):
                code, label = "#", "margin"
            elif exact[BLUE_PAD] / n > 0.9:
                code, label = ".", "ally_spawn"
                ally.append([x, y])
            elif exact[RED_PAD] / n > 0.9:
                code, label = ".", "enemy_spawn"
                enemy.append([x, y])
            elif exact[MINE] / n > 0.5:
                code, label = ".", "gem_mine"
                mine.append([x, y])
            else:
                label = Counter(_pixel_class(p) for p in sample).most_common(1)[0][0]
                code = {"floor": ".", "bush": "b", "metal": "#", "wall": "+"}[label]
            census[label] += 1
            row.append(code)
        rows.append("".join(row))
    return {
        "width": width,
        "height": height,
        "width_px": width_px,
        "height_px": height_px,
        "terrain": rows,
        "ally_spawn_cells": ally,
        "enemy_spawn_cells": enemy,
        "mine_cells": mine,
        "census": dict(sorted(census.items())),
    }


def build_entry(image_path: Path, *, map_id: int, name: str, mode: str, revision: str,
                source_uri: str) -> dict:
    decoded = decode(image_path)
    if len(decoded["mine_cells"]) != 1:
        raise ValueError(f"expected one gem-mine cell, found {decoded['mine_cells']}")
    mx, my = decoded["mine_cells"][0]
    objective = [
        [x, y]
        for y in range(my - 1, my + 2)
        for x in range(mx - 1, mx + 2)
        if decoded["terrain"][y][x] == "."
    ]
    return {
        "map_id": map_id,
        "name": name,
        "mode": mode,
        "revision": revision,
        "annotation_method": "unverified",
        "verified_at": None,
        "cell_size_world": 1.0,
        "width": decoded["width"],
        "height": decoded["height"],
        "terrain": decoded["terrain"],
        "objective_cells": objective,
        "ally_spawn_cells": decoded["ally_spawn_cells"],
        "enemy_spawn_cells": decoded["enemy_spawn_cells"],
        "source": {
            "uri": source_uri,
            "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
            "width_px": decoded["width_px"],
            "height_px": decoded["height_px"],
            "grid_origin_x_px": 0,
            "grid_origin_y_px": 0,
            "pixels_per_cell": PIXELS_PER_CELL,
        },
        "_decoder_census": decoded["census"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", type=Path)
    parser.add_argument("--map-id", required=True, type=int)
    parser.add_argument("--name", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--source-uri", required=True)
    args = parser.parse_args(argv)
    try:
        entry = build_entry(args.image, map_id=args.map_id, name=args.name, mode=args.mode,
                            revision=args.revision, source_uri=args.source_uri)
    except (OSError, ValueError) as exc:
        print(f"map decode failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(entry, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
