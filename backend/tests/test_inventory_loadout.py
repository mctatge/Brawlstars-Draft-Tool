"""Regression coverage for owned gears, personal ranking and cover-dependent effects."""

from fastapi.testclient import TestClient

from bsdraft.api import main
from bsdraft.data import reference as R
from bsdraft.data.gears import UNIVERSAL_GEARS, gear_key, owned_gear_key
from bsdraft.engine import itemstats, loadout as L

SPROUT = 16000037
BELLES_ROCK = 15000368
POKE = [16000022, 16000025, 16000079]  # Tick, Carl, Angelo


def test_personal_sprout_pair_on_belles_rock(monkeypatch):
    monkeypatch.setattr(itemstats, "get_itemstats", lambda: None)
    response = TestClient(main.app).get(
        "/api/loadout",
        params={
            "brawler": SPROUT,
            "mode": "Knockout",
            "map_id": BELLES_ROCK,
            "enemies": ",".join(map(str, POKE)),
        },
    )
    response.raise_for_status()
    data = response.json()
    ranked = sorted(data["gears"], key=lambda row: row["selection_rank"])
    owned = {62000000, 62000003, 62000004, 62000006}
    assert [g["name"] for g in ranked if g["recommended"]] == ["Shield", "Damage"]
    assert [g["name"] for g in ranked if g["id"] in owned] == [
        "Shield",
        "Super Charge",
        "Vision",
        "Speed",
    ]
    special = next(g for g in ranked if g["id"] == 62000006)
    assert special["owned_only"] and "hedge" in special["context"]
    assert "two gears" in special["why"] and special["source"] == "curated"
    assert "tournament players" in data["note"]
    items = {
        i["name"]: i
        for group in ("gadgets", "star_powers", "gears")
        for i in data[group]
    }
    for name in ("Speed", "Vision", "Garden Mulcher", "Photosynthesis"):
        assert "bush" in items[name]["context"].lower()
        assert items[name]["comp_delta"] == 0 and not items[name]["comp_why"]
    assert items["Health"]["comp_delta"] > 0  # genuine sustain still gets its bonus
    assert items["Overgrowth"]["recommended"] and items["Transplant"]["recommended"]
    assert "x seconds" not in items["Overgrowth"]["description"]
    assert "blast" in items["Overgrowth"]["effect"].lower()
    assert "hedge" in items["Transplant"]["description"].lower()


def test_speed_requires_evidence_of_connected_grass_for_matchup_bonus(monkeypatch):
    monkeypatch.setattr(itemstats, "get_itemstats", lambda: None)

    def speed(mid):
        d = L.loadout_advice(SPROUT, "Knockout", mid, POKE)
        return next(g for g in d["gears"] if g["name"] == "Speed")

    assert speed(None) == speed(0) == speed(15000050)  # Sneaky Fields is Brawl Ball
    assert speed(None)["comp_delta"] == 0
    assert speed(15000440)["comp_delta"] > 0  # Flaring Phoenix
    assert speed(15000703)["fit"] == speed(None)["fit"]  # New Horizons
    assert speed(BELLES_ROCK)["fit"] < speed(None)["fit"]
    assert len(L._map_cover()) == 24


def test_map_only_changes_conditional_effects_and_preserves_measurements(monkeypatch):
    def item(brawler, name, mid):
        data = L.loadout_advice(R.brawler_by_name(brawler).id, "Knockout", mid, POKE)
        return next(
            i for i in data["gadgets"] + data["star_powers"] if i["name"] == name
        )

    monkeypatch.setattr(L, "_usage_table", lambda: {})
    monkeypatch.setattr(itemstats, "get_itemstats", lambda: None)
    assert (
        item("Sprout", "Garden Mulcher", BELLES_ROCK)["fit"]
        < item("Sprout", "Garden Mulcher", None)["fit"]
    )
    assert item("Sprout", "Transplant", BELLES_ROCK)["recommended"]
    assert "Grow Light" in item("Rosa", "Plant Life", BELLES_ROCK)["context"]
    for brawler, name in [
        ("Squeak", "Residue"),
        ("Tara", "Psychic Enhancer"),
        ("Juju", "Elementalist"),
    ]:
        assert item(brawler, name, BELLES_ROCK) == item(brawler, name, None)

    table = {"cells": {f"{SPROUT}:23000244": {"delta": 0.06, "significant": 1}}}
    monkeypatch.setattr(itemstats, "get_itemstats", lambda: table)
    measured = item("Sprout", "Garden Mulcher", BELLES_ROCK)
    assert measured["source"] == "winrate" and measured["recommended"]
    assert measured["fit"] == 0.68 and measured["comp_delta"] == 0
    assert measured["context"] and "measured" in measured["why"].lower()


def test_specialties_are_inventory_only_and_specific_to_the_kit(monkeypatch):
    monkeypatch.setattr(itemstats, "get_itemstats", lambda: None)
    profiles = L._guide("owned_gears.json")["brawlers"]
    for b in R.pickable_brawlers():
        rows = L.loadout_advice(b.id, "Knockout", BELLES_ROCK, POKE)["gears"]
        available = {g["id"]: g["name"] for g in rows if not g.get("owned_only")}
        assert available == UNIVERSAL_GEARS
        assert [g["selection_rank"] for g in rows] == list(range(1, len(rows) + 1))
        assert all(g["recommended"] == (g["selection_rank"] <= 2) for g in rows)
        extra = [g for g in rows if g.get("owned_only")]
        assert all(not g["recommended"] and g["context"] for g in extra)
        eligible = profiles.get(str(b.id), {}).get("gears", {})
        assert {g["id"] for g in extra} == set(map(int, eligible))
    # A later Buffy rollout retires a previously supported specialty.
    monkeypatch.setattr(R, "has_buffies", lambda _: True)
    assert L._specialty_gears(SPROUT, 0.63) == []


def test_optional_tables_fail_neutral_on_missing_or_inconsistent_data(monkeypatch):
    monkeypatch.setattr(
        L,
        "_guide",
        lambda _: {
            "maps": {
                str(BELLES_ROCK): {
                    "name": "different layout",
                    "mode": "Knockout",
                    "mid11": 0,
                    "patch17": 3,
                }
            },
            "items": {"62000006": {"name": "Super Charge"}},
            "brawlers": {
                str(SPROUT): {
                    "name": "Sprout",
                    "owners": 150,
                    "gears": {"62000006": 100},
                }
            },
        },
    )
    assert L._map_cover.__wrapped__() == {}
    assert L._specialty_gears(SPROUT, 0.63) == []


def test_gear_names_and_itemstats_are_legacy_compatible():
    assert gear_key("GADGET COOLDOWN") == gear_key("Gadget Charge") == "gadgetcooldown"
    assert owned_gear_key(62000017, "localized") == "gadgetcooldown"
    assert owned_gear_key(62000006, "Damage") != "damage"
    assert owned_gear_key(62000006, "A") != owned_gear_key(62000005, "A")
    for key in ("gadgetcharge", "gadgetcooldown"):
        cell = {"significant": 1, "delta": 0.05}
        table = {
            "meta": {"gear_ids_by_name": {key: 62000017}},
            "cells": {f"{SPROUT}:62000017": cell},
        }
        for label in ("Gadget Charge", "GADGET COOLDOWN"):
            assert itemstats.gear_cell(table, SPROUT, label) is cell


def test_purchase_endpoint_passes_canonical_gear_keys(monkeypatch):
    class Purchases:
        def recommend_purchases(self, owned, **kwargs):
            assert owned[SPROUT].gears == frozenset(
                {"gadgetcooldown", "shield", "gear:62000006"}
            )
            return []

    monkeypatch.setattr(main, "_engine", Purchases())
    response = TestClient(main.app).post(
        "/api/purchases",
        json={
            "roster": [
                {
                    "id": SPROUT,
                    "mastery": 0.9,
                    "power": 11,
                    "gaps": [],
                    "owned_gears": [
                        {"id": 62000017, "name": "Gadget Charge"},
                        {"id": 62000004, "name": "localized"},
                        {"id": 62000006, "name": "SUPER CHARGE"},
                    ],
                }
            ],
        },
    )
    assert response.status_code == 200, response.text


def test_global_preference_cannot_restore_a_bush_bonus_on_a_bare_middle(monkeypatch):
    monkeypatch.setattr(L, "_pro_table", lambda: {})
    fake = {str(SPROUT): {"gadget": {"23000244": 98, "23000315": 2}}}
    monkeypatch.setattr(L, "_usage_table", lambda: fake)
    monkeypatch.setattr(itemstats, "get_itemstats", lambda: None)

    def chosen(mid):
        data = L.loadout_advice(SPROUT, "Knockout", mid, POKE)
        return next(g["name"] for g in data["gadgets"] if g["recommended"])

    assert chosen(BELLES_ROCK) == "Transplant"
    assert chosen(15000440) == "Garden Mulcher"
