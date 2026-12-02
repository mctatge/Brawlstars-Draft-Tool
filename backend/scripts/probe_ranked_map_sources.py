"""Probe source PNG metadata for the Ranked map-geometry authoring queue.

The world model must not infer collision from rendered art, but mapping still
needs reproducible source bytes: URL, hash, dimensions, and the declared
pixels-per-cell transform.  This script captures those facts for the same
Ranked map set the API currently serves from crawl stats, then writes
``docs/world-model-source-probes.json`` only when ``--write`` is passed.

    PYTHONPATH=backend python backend/scripts/probe_ranked_map_sources.py
    PYTHONPATH=backend python backend/scripts/probe_ranked_map_sources.py --write

Downloaded PNG bytes are temporary and are not committed.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Iterable

from bsdraft.constants import PROCESSED_DIR, REPO_ROOT
from bsdraft.data import reference as R
from bsdraft.data.ranked_maps import select_current_ranked_maps
from bsdraft.engine.stats_store import load_stats
from scripts.bootstrap_map_geometry import MAX_SOURCE_BYTES, png_dimensions


DEFAULT_STATS_PATH = PROCESSED_DIR / "stats.json.gz"
DEFAULT_PROBES_PATH = REPO_ROOT / "docs" / "world-model-source-probes.json"
DEFAULT_PIXELS_PER_CELL = 30
USER_AGENT = "bsdraft-world-probe/1.0 (Brawl Stars draft tool)"


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return sha256(value).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _fetch_bytes(url: str, *, timeout_seconds: float) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            declared = response.headers.get("Content-Length")
            if declared is not None and int(declared) > MAX_SOURCE_BYTES:
                raise ValueError(
                    f"{url}: Content-Length {declared} exceeds {MAX_SOURCE_BYTES} bytes"
                )
            data = response.read(MAX_SOURCE_BYTES + 1)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"{url}: fetch failed ({exc})") from exc
    if len(data) > MAX_SOURCE_BYTES:
        raise ValueError(f"{url}: source exceeds {MAX_SOURCE_BYTES} bytes")
    if not data:
        raise ValueError(f"{url}: source is empty")
    return data


def _png_dimensions_from_bytes(data: bytes) -> tuple[int, int]:
    # Reuse the bootstrapper's PNG envelope validator without keeping source bytes in the repo.
    with tempfile.NamedTemporaryFile(suffix=".png") as fh:
        fh.write(data)
        fh.flush()
        return png_dimensions(Path(fh.name))


def _ranked_catalog_payload() -> dict:
    with (R.REFERENCE_DIR / "maps.json").open(encoding="utf-8") as fh:
        return json.load(fh)


def _raw_ranked_maps_by_id() -> dict[int, dict]:
    raw = _ranked_catalog_payload()["list"]
    return {item["id"]: item for item in raw if isinstance(item.get("id"), int)}


def _selected_maps(stats_path: Path, *, all_catalog_ranked: bool):
    maps = R.load_ranked_maps()
    if all_catalog_ranked:
        # load_ranked_maps() is now the whole ranked-mode vocab (~440, most long retired); this
        # flag means the upstream-active catalog.
        return tuple(m for m in maps if not m.catalog_disabled), None
    stats, _ = load_stats(stats_path)
    return select_current_ranked_maps(maps, stats), stats


def _grid_dimensions(width_px: int, height_px: int, pixels_per_cell: int) -> tuple[int, int]:
    if width_px % pixels_per_cell or height_px % pixels_per_cell:
        raise ValueError(
            f"{width_px}x{height_px} is not divisible by {pixels_per_cell} pixels per cell"
        )
    return width_px // pixels_per_cell, height_px // pixels_per_cell


def _probe_for_map(
    map_ref,
    raw_by_id: dict[int, dict],
    *,
    pixels_per_cell: int,
    timeout_seconds: float,
    fetch: bool,
) -> dict:
    raw = raw_by_id.get(map_ref.id, {})
    source_uri = map_ref.image_url
    base = {
        "map_id": map_ref.id,
        "map_name": map_ref.name,
        "mode": map_ref.mode,
        "catalog_map_version": raw.get("version"),
        "source_uri": source_uri,
        "semantic_status": "unverified",
        "source_bytes_committed": False,
    }
    if not fetch:
        return {**base, "retrieved_at": None}

    data = _fetch_bytes(source_uri, timeout_seconds=timeout_seconds)
    width_px, height_px = _png_dimensions_from_bytes(data)
    grid_width, grid_height = _grid_dimensions(width_px, height_px, pixels_per_cell)
    return {
        **base,
        "retrieved_at": _utc_now(),
        "sha256": _sha256_bytes(data),
        "byte_length": len(data),
        "width_px": width_px,
        "height_px": height_px,
        "candidate_pixels_per_cell": pixels_per_cell,
        "candidate_grid_width": grid_width,
        "candidate_grid_height": grid_height,
    }


def build_probe_doc(
    *,
    stats_path: Path = DEFAULT_STATS_PATH,
    pixels_per_cell: int = DEFAULT_PIXELS_PER_CELL,
    timeout_seconds: float = 20.0,
    all_catalog_ranked: bool = False,
    fetch: bool = True,
) -> dict:
    if pixels_per_cell <= 0:
        raise ValueError("pixels_per_cell must be positive")
    stats_path = Path(stats_path)
    maps, stats = _selected_maps(stats_path, all_catalog_ranked=all_catalog_ranked)
    raw_by_id = _raw_ranked_maps_by_id()

    selection = {
        "kind": "active_ranked_catalog" if all_catalog_ranked else "current_ranked_rotation",
        "map_count": len(maps),
    }
    if stats is not None:
        selection.update(
            {
                "stats_path": str(stats_path.relative_to(REPO_ROOT)),
                "stats_sha256": _sha256_file(stats_path),
                "stats_matches": stats.n,
            }
        )

    return {
        "schema_version": 1,
        "catalog": {
            "path": "data/reference/maps.json",
            "sha256": _sha256_file(R.REFERENCE_DIR / "maps.json"),
        },
        "selection": selection,
        "probes": [
            _probe_for_map(
                map_ref,
                raw_by_id,
                pixels_per_cell=pixels_per_cell,
                timeout_seconds=timeout_seconds,
                fetch=fetch,
            )
            for map_ref in maps
        ],
    }


def _write_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe source PNG metadata for Ranked map-geometry authoring."
    )
    parser.add_argument("--stats-path", type=Path, default=DEFAULT_STATS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_PROBES_PATH)
    parser.add_argument("--pixels-per-cell", type=int, default=DEFAULT_PIXELS_PER_CELL)
    parser.add_argument("--timeout-seconds", type=float, default=20.0)
    parser.add_argument(
        "--all-catalog-ranked",
        action="store_true",
        help="probe every active catalog map in supported Ranked modes instead of the stats-filtered rotation",
    )
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="emit the selected queue without downloading PNG bytes or hashes",
    )
    parser.add_argument("--write", action="store_true", help="rewrite the output JSON")
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    try:
        payload = build_probe_doc(
            stats_path=args.stats_path,
            pixels_per_cell=args.pixels_per_cell,
            timeout_seconds=args.timeout_seconds,
            all_catalog_ranked=args.all_catalog_ranked,
            fetch=not args.no_fetch,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"probe failed: {exc}") from exc

    if args.write:
        _write_atomic(args.output, payload)
        print(f"wrote {args.output} ({len(payload['probes'])} map probes)")
        return
    print(json.dumps(payload, indent=2, sort_keys=False))


if __name__ == "__main__":
    main()
