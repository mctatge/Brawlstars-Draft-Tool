"""The one-brawler game plan: every line must be complete, true to the board, and short."""
import random
from itertools import permutations

import pytest

from bsdraft.api import main
from bsdraft.constants import RANKED_MODES
from bsdraft.data import reference as R
from bsdraft.engine import brawler_kits, brawler_plan as BP, positioning, tactics
from bsdraft.engine.gadget_maps import map_traits

ID = {b.name: b.id for b in R.load_brawlers()}
PARALLEL_PLAYS, BELLES_ROCK, UNKNOWN_MAP = 15000293, 15000368, 99999999
PP_TEAM, PP_ENEMY = ("Sprout", "R-T", "Bull"), ("Pam", "Bibi", "Gale")


def ids(*names):
    return [ID[n] for n in names]


def plan(name, mode, map_id=UNKNOWN_MAP, allies=(), enemies=()):
    found = BP.brawler_plan(ID[name], mode, map_id, ids(*allies), ids(*enemies))
    return {line["label"]: line["text"] for line in found["lines"]}


def slots(mode, team, enemies=(), map_id=UNKNOWN_MAP):
    rows = [{"id": b.id, "name": b.name, "cls": b.cls} for n in (team, enemies) for b in R.load_brawlers() if b.name in n]
    ours, theirs = [r for r in rows if r["name"] in team], [r for r in rows if r["name"] in enemies]
    guard = tactics.dive_defense(mode, ours, theirs)
    return positioning.opening_slots(map_id, mode, ours, guard and guard["name"])


# ---- every plan ----

def test_every_brawler_gets_complete_short_lines_on_every_kind_of_board():
    rng, maps = random.Random(3), [(m.id, m.mode) for m in R.load_ranked_maps()]
    pool = [b.id for b in R.load_brawlers()]
    for me in pool:
        for blind in (False, True):
            others = rng.sample([b for b in pool if b != me], 5)
            map_id, mode = rng.choice(maps)
            found = BP.brawler_plan(me, mode, map_id, [me, *others[:2]], [] if blind else others[2:])
            labels, texts = zip(*((line["label"], line["text"]) for line in found["lines"]))
            assert labels[0] == "Start" and labels[-1] == "To win" and len(set(labels)) == len(labels) <= 5
            assert sum(len(t.split()) for t in texts) <= 110
            for text in texts:
                assert text.endswith(".") and not set("{}%'") & set(text) and len(text) <= 180, text
            if "bushy" not in map_traits(map_id, mode):
                assert not any("bush" in t for label, t in zip(labels, texts) if label == "Range")
            if blind:
                names = [b.name for b in R.load_brawlers() if b.id in others[2:] and len(b.name) > 3]
                assert "Watch out" not in labels and not any(n in t.split() for n in names for t in texts)


def test_the_rule_tables_cover_every_slot_and_super_kind():
    for mode in RANKED_MODES:
        assert mode in BP.GOAL and mode in BP._CLOSE
        assert {(mode, s) for s in positioning._MODE_SLOTS[mode]} <= set(BP._START)
    assert {(m, s) for (m, _), kinds in positioning._MAP_SLOTS.items() for s in kinds} == set(BP._START_ON_MAP)
    assert {kit.kind for kit in brawler_kits.KITS.values() if not kit.use} <= set(BP._USE)
    assert set(BP._CARRIER_USE) <= set().union(*tactics.CARRIERS.values())
    # Newer brawlers may be missing here; they still get their opening job and how to win.
    assert set(brawler_kits.KITS) <= set(ID)
    assert set(plan("Rey", "Knockout", allies=("Rey", "Mandy", "Otis"), enemies=("Gigi",))) == {"Start", "To win"}


def test_unknown_brawler_mode_and_junk_ids_are_harmless():
    assert BP.brawler_plan(1, "Knockout") is None and BP.brawler_plan(ID["Colt"], "Mystery") is None
    me = ID["Colt"]
    messy = BP.brawler_plan(me, "Heist", None, [me, me, 5], [me, 7, ID["Bull"], ID["Bull"]])
    assert messy["lines"][0]["label"] == "Range" and "Colt" not in str(messy["lines"])
    assert main.plan(brawler=1, mode="Knockout").lines == []
    wire = main.plan(brawler=me, mode="Heist", allies=f"{me},x", enemies=str(ID["Bull"]))
    assert wire.brawler_name == "Colt" and "Bull" in " ".join(line.text for line in wire.lines)


# ---- who plays where ----

def test_parallel_plays_keeps_its_own_jobs_in_any_order_and_only_in_hot_zone():
    expected = {"home_zone": "R-T", "away_zone": "Bull", "flex": "Sprout"}
    assert slots("Hot Zone", PP_TEAM, PP_ENEMY, PARALLEL_PLAYS) == expected == slots("Hot Zone", PP_TEAM, (), PARALLEL_PLAYS)
    want = plan("R-T", "Hot Zone", PARALLEL_PLAYS, PP_TEAM, PP_ENEMY)
    assert "bottom left" in want["Start"]
    for order in permutations(PP_TEAM):
        assert plan("R-T", "Hot Zone", PARALLEL_PLAYS, order, PP_ENEMY) == want
    for mode, map_id in (("Knockout", PARALLEL_PLAYS), ("Hot Zone", UNKNOWN_MAP)):
        for name in PP_TEAM:
            start = plan(name, mode, map_id, PP_TEAM, PP_ENEMY)["Start"]
            assert "bottom" not in start and "top right" not in start


def test_a_partial_team_gets_no_opening_job():
    assert "Start" not in plan("R-T", "Hot Zone", PARALLEL_PLAYS, ("R-T", "Sprout"), PP_ENEMY)


def test_carriers_take_the_objective_and_a_diver_can_reassign_them():
    team = ("Janet", "Melodie", "Amber")
    assert slots("Gem Grab", team) == {"mine": "Janet", "pressure_lane": "Melodie", "cover_lane": "Amber"}
    assert "Janet" in plan("Amber", "Gem Grab", allies=team)["Start"]
    assert "gems" in plan("Janet", "Gem Grab", allies=team)["Super"]
    assert slots("Brawl Ball", ("Melodie", "Colt", "Dynamike"))["ball_lane"] == "Melodie"
    # Gale and Amber can both hold the mine. Once Mortis is in, Gale is needed next to it.
    gale = ("Gale", "Amber", "Melodie")
    assert slots("Gem Grab", gale, ("Squeak", "Bull"))["mine"] == "Gale"
    assert slots("Gem Grab", gale, ("Squeak", "Bull", "Mortis")) == {
        "mine": "Amber", "pressure_lane": "Melodie", "cover_lane": "Gale"}


def test_the_long_lane_line_fits_throwers_and_short_range_brawlers():
    def lane(*team):
        return plan(slots("Bounty", team)["safe_lane"], "Bounty", allies=team)["Start"]
    assert "from far away" in lane("Piper", "Gene", "Leon")
    assert "wall to shoot over" in lane("Dynamike", "Gene", "Leon")
    assert "near cover" in lane("Bull", "El Primo", "Rosa")
    assert "near cover" in lane("Nita", "Draco", "Nori")       # 6 tiles can't trade down the longest lane
    assert "wall to shoot over" in lane("Berry", "Draco", "Nori")


# ---- who to watch ----

def test_the_peeler_holds_the_super_and_the_target_stays_near_them():
    team, them = ("Otis", "Brock", "Gray"), ("Rico", "Melodie", "Ash")
    assert slots("Knockout", team, them, BELLES_ROCK)["trade"] == "Otis"
    assert "Melodie goes in on Brock or Gray" in plan("Otis", "Knockout", BELLES_ROCK, team, them)["Super"]
    assert "stay near Otis" in plan("Brock", "Knockout", BELLES_ROCK, team, them)["Watch out"]
    alone = plan("Brock", "Knockout", BELLES_ROCK, ("Brock", "Colt", "Jessie"), them)
    assert "stay near a teammate" in alone["Watch out"]


@pytest.mark.parametrize("me,enemy,expected", [
    ("El Primo", "Frank", "before you go all in"),
    ("El Primo", "Spike", "spent ammo"),
    ("Bull", "Colette", "share of your health"),
    ("Piper", "Tick", "cover won’t protect you"),
    ("Piper", "Mortis", "dashes in with every attack"),
    ("Barley", "Rosa", "Back up while you shoot"),
    ("Barley", "Bibi", "from far away"),
    ("Piper", "Buzz", "keep a few tiles from teammates"),
    ("Meg", "Willow", "cover won’t protect you"),   # a Tank with long reach plays from range
])
def test_the_warning_fits_how_you_fight(me, enemy, expected):
    assert expected in plan(me, "Knockout", enemies=(enemy,))["Watch out"]


def test_throwers_are_a_warning_not_a_reason_to_hide():
    lines = plan("Sandy", "Knockout", enemies=("Tick", "Sprout"))
    assert "outrange" not in lines["Range"] and "cover won’t protect you" in lines["Watch out"]


def test_opponent_lines_speak_to_you():
    assert "blows you back" in plan("El Primo", "Knockout", enemies=("Gale",))["Watch out"]
    assert "enemies back" in plan("Gale", "Knockout")["Super"]
    assert "Thunder Frogs outrange you" in plan("Sandy", "Knockout", enemies=("Thunder Frogs",))["Range"]


def test_a_slow_super_is_not_saved_for_a_diver():
    assert "Mortis" not in plan("Frank", "Knockout", allies=("Frank",), enemies=("Mortis",))["Super"]
    assert "Save it for Mortis" in plan("Charlie", "Knockout", allies=("Charlie",), enemies=("Mortis",))["Super"]
    assert "their safe" in plan("El Primo", "Heist")["Super"] and "safe" not in plan("Lily", "Heist")["Super"]


def test_nobody_is_told_to_stand_beside_a_teammate_against_an_area_stun():
    for them in (("Buzz",), ("Buzz", "Mortis"), ("Fang", "Edgar")):
        assert "stay near" not in plan("Piper", "Knockout", enemies=them)["Watch out"]


def test_a_kit_with_its_own_advice_overrides_the_general_rule():
    assert "circling notes" in plan("Melodie", "Knockout", enemies=("Bull",))["Range"]
    assert "from anywhere" in plan("Mandy", "Heist")["Super"] and "already hurt" in plan("Mandy", "Knockout")["Super"]
    assert "dash to reach their safe" in plan("Kaze", "Heist")["Super"]
    assert "Whoever carries the ball" in plan("Sandy", "Brawl Ball")["Super"]


def test_no_warning_without_a_reason():
    assert "Watch out" not in plan("Piper", "Bounty", enemies=("Belle", "Angelo", "Brock"))


# ---- range and Super ----

def test_range_compares_you_with_the_enemies_on_the_board():
    assert "Piper outranges you" in plan("Nita", "Bounty", enemies=("Piper",))["Range"]
    assert "You outrange Bull" in plan("Piper", "Bounty", enemies=("Bull",))["Range"]
    assert "about the same" in plan("Piper", "Bounty", enemies=("Belle",))["Range"]
    assert "get close" in plan("Bull", "Bounty", enemies=("Piper",))["Range"]


def test_wall_breaking_leaves_the_cover_a_teammate_needs():
    assert "in front of their goal" in plan("Colt", "Brawl Ball")["Super"]
    assert "Leave the walls Barley needs" in plan("Colt", "Knockout", allies=("Colt", "Barley"))["Super"]
