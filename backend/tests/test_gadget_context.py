"""Check real gadget choices through the loadout endpoint and the roster-wide selector."""
from collections import defaultdict
from functools import cache

import pytest
from fastapi.testclient import TestClient

from bsdraft.api.main import app
from bsdraft.data import reference as R
from bsdraft.engine import loadout
from bsdraft.engine.gadget_plays import PLAYS


@pytest.fixture(autouse=True)
def no_measured_cells(monkeypatch):
    monkeypatch.setattr(loadout.IS, "get_itemstats", lambda: None)
    monkeypatch.setattr(loadout, "_pro_table", lambda: {})   # these pin the map and enemy rules alone


def _ids(names):
    return [R.brawler_by_name(name).id for name in names]


def _request(name, map_id, enemies=(), mode="Heist"):
    response = TestClient(app).get("/api/loadout", params={
        "brawler": R.brawler_by_name(name).id, "mode": mode, "map_id": map_id,
        "enemies": ",".join(map(str, _ids(enemies))),
    })
    assert response.status_code == 200
    pick, = [g for g in response.json()["gadgets"] if g["recommended"]]
    return pick


def test_colt_uses_cover_and_shade_instead_of_the_global_majority():
    opponents = ("Shade", "Amber", "8-Bit")
    bridge = _request("Colt", 15000072, opponents)
    assert bridge["name"] == "Speedloader"
    assert bridge["source"] == "matchup" and bridge["usage_share"] is None
    assert "Shade" in bridge["why"] and "cover" in bridge["why"]
    assert not bridge["comp_flipped"]  # Same map-only winner.
    assert _request("Colt", 15000072)["source"] == "context"

    potato = _request("Colt", 15000053, opponents)
    assert potato["name"] == "Silver Bullet"
    assert "Shade" in potato["why"] and "wall" in potato["why"].lower()
    assert _request("Colt", 15000053, (*reversed(opponents), "Colt", "Shade")) == potato


def test_single_diver_can_cancel_a_map_only_wall_break():
    assert _request("Brock", 15000018)["name"] == "Rocket Fuel"
    jump = _request("Brock", 15000018, ("Edgar",))
    assert jump["name"] == "Rocket Laces"
    assert jump["comp_flipped"] and "Edgar" in jump["why"]
    assert jump["source"] == "matchup" and jump["usage_share"] is None


def test_projectile_and_melee_answers_on_the_same_map():
    wall = _request("Gale", 15000072, ("Piper", "Brock", "Belle"))
    assert wall["name"] == "North Wind Wall"
    assert "redirect" in wall["why"].lower()
    tornado = _request("Gale", 15000072, ("Edgar", "Mortis", "Darryl"))
    assert tornado["name"] == "Twister" and tornado["comp_flipped"]
    assert "Darryl" in tornado["why"]
    throwers = _request("Gale", 15000053, ("Dynamike", "Barley", "Tick"))
    assert throwers["name"] == "Twister"


def test_unknown_or_mismatched_map_uses_only_known_information():
    colt = R.brawler_by_name("Colt")
    for enemies in ([], _ids(("Shade", "Amber", "8-Bit"))):
        no_map = loadout.loadout_advice(colt.id, "Heist", enemies=enemies)
        for map_id in (-1, 15000005):  # Shooting Star belongs to Bounty.
            assert loadout.loadout_advice(colt.id, "Heist", map_id, enemies) == no_map
    default = _request("Colt", -1)
    assert default["name"] == "Silver Bullet" and default["source"] == "usage"


def test_measurement_takes_priority_over_map_and_opponents(monkeypatch):
    silver = {"16000001:23000319": {"significant": True, "delta": .06, "n_eff": 240}}
    monkeypatch.setattr(loadout.IS, "get_itemstats", lambda: {"cells": silver})
    pick = _request("Colt", 15000072, ("Shade", "Amber", "8-Bit"))
    assert pick["name"] == "Silver Bullet" and pick["source"] == "winrate"

    # Radio Check's measured disadvantage still leaves it with a higher rating
    # than Watchtower's generic Heist fit. The measurement must win arbitration.
    grom = R.brawler_by_name("Grom")
    radio = next(g for g in grom.gadgets if g.name == "Radio Check")
    cells = {f"{grom.id}:{radio.id}": {"significant": True, "delta": -.01, "n_eff": 240}}
    monkeypatch.setattr(loadout.IS, "get_itemstats", lambda: {"cells": cells})
    assert _request("Grom", 15000072)["name"] == "Watchtower"


def test_changed_gadget_pair_falls_back_without_misattributing_a_play(monkeypatch):
    from dataclasses import replace

    colt = R.brawler_by_name("Colt")
    revised = tuple(replace(g, name="New Gadget") if g.name == "Speedloader" else g
                    for g in colt.gadgets)
    catalog = {**loadout._by_id(), colt.id: replace(colt, gadgets=revised)}
    monkeypatch.setattr(loadout, "_by_id", lambda: catalog)
    pick = _request("Colt", 15000072, ("Shade",))
    assert pick["name"] == "Silver Bullet" and pick["source"] == "usage"


# A compact set of contrasting real layouts and synthetic enemy trios. Each row holds
# mode and enemies fixed across maps. Repeated maps also test the opposite contrast.
_BOARDS = [
    (("Shelly", "Spike", "Barley"), (15000072, 15000053)),
    (("Ash", "Rosa", "Hank"), (15000072, 15000053)),
    (("Colt", "Brock", "Piper"), (15000440, 15000703)),
    (("Shelly", "Gene", "Buzz"), (15000082, 15000005)),
    (("Shelly", "Jessie", "Pam"), (15000115, 15000010)),
    (("Shelly", "El Primo", "Leon"), (15000306, 15000300)),
    (("Shelly", "Spike", "Barley"), (15000368, 15000548)),
    (("Ash", "Rosa", "Hank"), (15000115, 15000011)),
    (("Colt", "Brock", "Barley"), (15000072, 15000053)),
    (("Colt", "Brock", "Mortis"), (15000053, 15000019)),
    (("8-Bit", "Jessie", "Penny"), (15000072, 15000053)),
    (("Colt", "Brock", "Mortis"), (15000010, 15000011)),
    (("Brock", "El Primo", "Darryl"), (15000703,)),
    (("Colt", "Brock", "Piper"), (15000082,)),
    (("8-Bit", "Jessie", "Penny"), (15000368,)),
    (("8-Bit", "Jessie", "Penny"), (15000300,)),
]


def test_every_draftable_pair_can_respond_to_each_input(monkeypatch):
    # Classifying each unchanged catalog description once keeps the matrix cheap.
    monkeypatch.setattr(loadout, "_effects", cache(loadout._effects))
    modes = {m.id: m.mode for m in R.load_ranked_maps()}
    for brawler in R.pickable_brawlers():
        assert {p.gadget for p in PLAYS[brawler.name]} == {g.name for g in brawler.gadgets}
        picks_by_map = defaultdict(set)
        map_changed_pick = False
        for opponents, maps in _BOARDS:
            if brawler.name in opponents:
                continue
            assert len({modes[mid] for mid in maps}) == 1
            picks = set()
            for mid in maps:
                advice = loadout.loadout_advice(brawler.id, modes[mid], mid, _ids(opponents))
                winner, = [g["name"] for g in advice["gadgets"] if g["recommended"]]
                picks_by_map[mid].add(winner)
                picks.add(winner)
            map_changed_pick |= len(picks) > 1
        # Hank's two gadgets rate alike by mode, so only his opponents separate them.
        assert map_changed_pick or brawler.name == "Hank", (
            f"{brawler.name} never responds to a same-mode map change")
        assert any(len(picks) > 1 for picks in picks_by_map.values()), (
            f"{brawler.name} never responds to a change of opponents"
        )


def test_the_pro_share_shows_beside_a_map_or_matchup_pick(monkeypatch):
    monkeypatch.setattr(loadout, "_pro_table", lambda: loadout._guide("pro_loadouts.json")["brawlers"])
    # Lou, Triple Dribble: the matchup read and tournament players both say Avalanche.
    lou = _request("Lou", 15000025, ("Barley", "Surge", "Gigi"), "Brawl Ball")
    assert lou["name"] == "Avalanche" and lou["source"] == "matchup"
    assert lou["pro_share"] > 0.9 and lou["pro_n"] >= 20
    assert lou["usage_share"] is None  # That field stays the share behind a majority pick.


def test_the_pro_share_stays_on_their_item_when_the_pick_differs(monkeypatch):
    brock = R.brawler_by_name("Brock")
    fuel = next(g for g in brock.gadgets if g.name == "Rocket Fuel")
    monkeypatch.setattr(loadout, "_pro_table", lambda: {str(brock.id): {"gadget": {
        "id": fuel.id, "share": 0.8, "players": 10}}})
    advice = loadout.loadout_advice(brock.id, "Heist", 15000018, _ids(("Edgar",)))
    laces, = [g for g in advice["gadgets"] if g["recommended"]]
    other, = [g for g in advice["gadgets"] if not g["recommended"]]
    assert laces["name"] == "Rocket Laces" and "pro_share" not in laces
    assert (other["pro_share"], other["pro_n"]) == (0.8, 10)
    assert "Of pros" in advice["note"]
