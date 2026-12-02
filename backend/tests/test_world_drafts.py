"""Contracts for the first real-source world-model drafts (Hard Rock Mine + 10 brawlers)."""
from __future__ import annotations

import importlib.util
import json
import math
from collections import Counter

import pytest

from bsdraft.constants import REFERENCE_DIR, REPO_ROOT
from bsdraft.world import (
    MOVEMENT_BLOCKING_TERRAIN,
    PositionedBrawler,
    Vec2,
    WorldModel,
    evaluate_duel,
    objective_travel_time,
)

DRAFTS = REPO_ROOT / "data" / "world" / "drafts"

_spec = importlib.util.spec_from_file_location(
    "compile_world_draft", REPO_ROOT / "backend" / "scripts" / "compile_world_draft.py"
)
compile_world_draft = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compile_world_draft)


@pytest.fixture(scope="module")
def map_draft() -> dict:
    return json.loads((DRAFTS / "hard_rock_mine.json").read_text())


@pytest.fixture(scope="module")
def mechanics_draft() -> dict:
    return json.loads((DRAFTS / "mechanics_10_brawlers.json").read_text())


@pytest.fixture(scope="module")
def preview_world() -> WorldModel:
    return WorldModel.from_payload(compile_world_draft.build_payload(preview=True))


def test_unreviewed_drafts_cannot_validate_as_a_real_bundle():
    with pytest.raises(ValueError, match="annotation_method"):
        WorldModel.from_payload(compile_world_draft.build_payload(preview=False))


def test_drafts_stay_unverified_and_out_of_the_serving_path(map_draft):
    assert map_draft["map"]["annotation_method"] == "unverified"
    assert map_draft["map"]["verified_at"] is None
    assert not (REFERENCE_DIR / "world_model.json").exists()


def test_trace_matches_the_independent_wiki_census(map_draft):
    terrain = map_draft["map"]["terrain"]
    interior = [row[1:-1] for row in terrain[1:-1]]
    counts = Counter("".join(interior))
    wiki = map_draft["review"]["independent_census"]["wiki_infobox"]
    assert counts["b"] == wiki["Bush"]
    assert counts["#"] == wiki["IndestructibleWall"]
    assert counts["+"] == wiki["Block1"] + wiki["Block2"] + wiki["Box"] + wiki["Barrel"]
    assert set(terrain[0]) == set(terrain[-1]) == {"#"}
    assert all(row[0] == row[-1] == "#" for row in terrain)


def test_trace_is_point_symmetric_like_the_map(map_draft):
    terrain = map_draft["map"]["terrain"]
    height, width = len(terrain), len(terrain[0])
    assert all(
        terrain[y][x] == terrain[height - 1 - y][width - 1 - x]
        for y in range(height) for x in range(width)
    )


def test_spawns_and_objective_are_walkable_and_mirrored(map_draft):
    entry = map_draft["map"]
    terrain = entry["terrain"]
    for key in ("ally_spawn_cells", "enemy_spawn_cells", "objective_cells"):
        assert entry[key]
        assert all(terrain[y][x] not in MOVEMENT_BLOCKING_TERRAIN for x, y in entry[key])
    mirrored = {(entry["width"] - 1 - x, entry["height"] - 1 - y)
                for x, y in entry["ally_spawn_cells"]}
    assert mirrored == {tuple(cell) for cell in entry["enemy_spawn_cells"]}


def test_every_mechanic_is_sourced_or_flagged(mechanics_draft):
    catalog = {b["id"]: b["name"] for b in
               json.loads((REFERENCE_DIR / "brawlers.json").read_text())["list"]}
    assert len(mechanics_draft["brawlers"]) == 10
    assert len(mechanics_draft["source_pages"]) == 10
    for brawler in mechanics_draft["brawlers"]:
        assert catalog[brawler["brawler_id"]] == brawler["name"]
        leaves = dict(brawler["fields"])
        leaves.update({f"attack.{k}": v for k, v in leaves.pop("attack").items()})
        for name, leaf in leaves.items():
            assert leaf["source"] in {"infobox", "article", "ASSUMPTION"}, name
            assert leaf["evidence"], name
        flagged = {name for name, leaf in leaves.items() if leaf["source"] == "ASSUMPTION"}
        assert flagged
        assert flagged <= set(brawler["assumptions"])


def test_preview_bundle_runs_the_offline_evaluator(preview_world):
    geometry = preview_world.maps[0]
    spawn = Vec2(11.5, 33.5)
    for brawler in preview_world.brawlers:
        seconds = objective_travel_time(preview_world, geometry.map_id, geometry.mode,
                                        brawler.brawler_id, spawn)
        assert seconds is not None and 0.0 < seconds < math.inf


def test_real_draft_duels_stay_antisymmetric(preview_world):
    geometry = preview_world.maps[0]
    a, b = Vec2(11.5, 20.5), Vec2(11.5, 15.5)
    ids = [brawler.brawler_id for brawler in preview_world.brawlers]
    for first in ids:
        for second in ids:
            forward = evaluate_duel(preview_world, geometry.map_id, geometry.mode,
                                    PositionedBrawler(first, a), PositionedBrawler(second, b))
            reverse = evaluate_duel(preview_world, geometry.map_id, geometry.mode,
                                    PositionedBrawler(second, b), PositionedBrawler(first, a))
            assert forward.edge == pytest.approx(-reverse.edge)
