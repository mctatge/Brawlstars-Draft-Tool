"""Tests for the loadout advice engine and the owned-item roster plumbing."""
from __future__ import annotations

import pytest

from bsdraft.data import reference as R
from bsdraft.engine import loadout as L
from bsdraft.engine import mastery


_PRO_TABLE = L._pro_table


@pytest.fixture(autouse=True)
def no_pro_table(monkeypatch):
    """Tests below pin the layers under the tournament majority. Its own tests restore the table."""
    monkeypatch.setattr(L, "_pro_table", lambda: {})


@pytest.fixture
def heuristic_only(monkeypatch):
    """No players'-choice table: the tests that pin the effect heuristic itself run on it alone."""
    monkeypatch.setattr(L, "_usage_table", lambda: {})


def _ids_by_class(cls_name: str, n: int) -> list:
    """First n brawler ids of a class from the live reference — refresh-proof, no hardcoded ids."""
    ids = [b.id for b in R.load_brawlers() if b.cls == cls_name]
    assert len(ids) >= n, f"reference needs at least {n} {cls_name}s"
    return ids[:n]


def test_classify_effect_buckets():
    assert L._classify("Shelly dashes to an aimed direction, fully reloading her ammo") == "mobility"
    assert L._classify("she instantly heals for x health") == "sustain"
    assert L._classify("Super shells slow down enemies") == "control"
    assert L._classify("deals +x extra damage at max range") == "damage"
    assert L._classify("increases her attack range by one tile") == "range"
    assert L._classify("reveals enemies hidden in a bush") == "vision"
    # No matched keyword falls back to utility rather than erroring.
    assert L._classify("some brand new mechanic with no keywords") == "utility"


def test_classify_reads_inflected_shield_and_recover_as_sustain(heuristic_only):
    # Whole-word matching missed these: Bibi's Batting Stance read as raw damage, "recovers x
    # health" items read as utility. In Heist that put Batting Stance over Home Run (pros: Home Run).
    batting_stance = "When Bibi's Home run bar is fully charged, she shields herself from all damage by x%."
    assert L._classify(batting_stance) == "sustain"
    assert L._classify("Leon recovers x health per second while his Super is active.") == "sustain"
    assert L._classify("Lola and her Ego switch locations, both recovering x health.") == "sustain"
    bibi = L.loadout_advice(16000026, "Heist")   # the classifier's own pick (heuristic_only)
    assert next(i["name"] for i in bibi["star_powers"] if i["recommended"]) == "Home Run"


def test_classify_catalog_text_is_word_aware_and_handles_projectile_defense():
    assert L._classify("Poco removes adverse effects and grants immunity") == "sustain"
    assert L._classify("Pam removes ammo from opposing Brawlers") == "reload"
    assert L._classify("El Primo flexes and destroys incoming projectiles for 2 sec") == "projectile_defense"
    assert L._classify("Sprout destroys its Hedge, but instantly has its Super fully charged") == "super_charge"
    assert L._classify("Darryl spins around, dealing damage and recharging his Super") == "damage"


def test_knockback_and_homing_in_the_catalog():
    def effects(name, gadget):
        return L._effects(next(g.description for g in R.brawler_by_name(name).gadgets if g.name == gadget))

    assert effects("Piper", "Auto Aimer") == ["control", "damage"]
    assert effects("Piper", "Homemade Recipe") == ["homing"]
    assert effects("Gene", "Vengeful Spirits") == ["damage", "homing"]
    assert effects("Pierce", "You Only Brawl Twice") == ["sustain", "control", "damage"]


def test_clean_strips_value_tokens():
    assert L._clean("slows for <!card.value1.ticks> sec") == "slows for sec"
    assert L._clean("  extra   spaces ") == "extra spaces"


def test_mode_fit_is_mode_sensitive():
    # Mobility matters more in Brawl Ball; sustain more in Knockout.
    assert L._mode_fit("mobility", "Brawl Ball") > L._mode_fit("mobility", "Heist")
    assert L._mode_fit("sustain", "Knockout") > L._mode_fit("sustain", "Heist")
    assert L._mode_fit("damage", "Heist") > L._mode_fit("damage", "Gem Grab")


def test_super_charge_is_classified_and_r_t_gadget_varies_by_mode(heuristic_only):
    rt = R.brawler_by_name("R-T")
    assert rt is not None
    assert L._classify(rt.gadgets[0].description) == "super_charge"

    picks = {
        mode: next(g["name"] for g in L.loadout_advice(rt.id, mode)["gadgets"]
                   if g["recommended"])
        for mode in ("Gem Grab", "Brawl Ball", "Knockout", "Heist", "Hot Zone", "Bounty")
    }
    assert picks["Gem Grab"] == "Out Of Line"
    assert picks["Heist"] == "Hacks"
    assert len(set(picks.values())) == 2


def test_el_primo_gadgets_match_current_rework():
    primo = R.brawler_by_name("El Primo")
    assert primo is not None
    assert primo.gadgets[0].description == (
        "El Primo Dashes, grabbing any hit enemies and suplexing them behind him."
    )
    assert primo.gadgets[1].description.startswith(
        "El primo flexes his pecs and destroys any incoming projectiles"
    )
    assert L._classify(primo.gadgets[0].description) == "mobility"
    assert L._classify(primo.gadgets[1].description) == "projectile_defense"


def test_telescope_trap_blocks_enemy_mobility():
    trap = next(g for g in R.brawler_by_name("Cosmo").gadgets if g.name == "Telescope Trap")
    assert L._effects(trap.description) == ["control", "vision"]
    assert L._effects("Cosmo jumps. " + trap.description) == ["mobility", "control", "vision"]


def test_reworked_telescope_trap_uses_its_new_catalog_description():
    description = "Cosmo dashes forward to reveal an area, including invisible enemies."
    trap = R.Accessory(23001445, "Telescope Trap", "gadget", description=description)
    advice = L._advise_accessory(trap, "Hot Zone", 16000109, None)
    assert advice["description"] == description
    assert advice["effect"] == "Mobility"
    assert "reposition" in advice["why"]


def test_cosmo_loadout_explains_trap_and_respects_players_choice(monkeypatch):
    from fastapi.testclient import TestClient
    from bsdraft.api.main import app

    monkeypatch.setattr(L.IS, "get_itemstats", lambda: None)
    monkeypatch.setattr(L, "_usage_table", lambda: {
        "16000109": {"gadget": {"23001444": 424, "23001445": 327}},
    })
    response = TestClient(app).get("/api/loadout", params={
        "brawler": 16000109, "mode": "Hot Zone", "map_id": 15000300,
        "enemies": "16000041,16000005,16000107",  # Lou, Spike, Nori on Ring of Fire
    })
    assert response.status_code == 200
    gadgets = {g["name"]: g for g in response.json()["gadgets"]}
    trap, pushback = gadgets["Telescope Trap"], gadgets["Planetary Pushback"]
    assert trap["effect"] == "Control / CC"
    assert "reveals the area" in trap["description"].lower()
    assert "blocks enemy movement abilities" in trap["description"].lower()
    assert "including invisible enemies" in trap["description"]
    assert "even while invisible" in trap["why"]
    assert "cannot dash, jump, or teleport" in trap["why"]
    assert not trap["recommended"]
    assert pushback["recommended"] and pushback["source"] == "usage"
    assert pushback["fit"] > trap["fit"]  # own-seat selection uses the highest owned fit


@pytest.fixture
def gadget_advice(monkeypatch):
    from fastapi.testclient import TestClient
    from bsdraft.api.main import app

    monkeypatch.setattr(L.IS, "get_itemstats", lambda: None)
    client = TestClient(app)

    def get(brawler: str, enemies: str, mode="Knockout"):
        params = {"brawler": R.brawler_by_name(brawler).id, "mode": mode, "enemies": enemies}
        if mode == "Knockout":
            params["map_id"] = 15000703  # New Horizons
        response = client.get("/api/loadout", params=params)
        assert response.status_code == 200
        return response.json()["gadgets"]

    return get


_RANGED_BOARD = "16000009,16000111,16000041"  # Dynamike, Thunder Frogs, Lou
_EDGAR_AND_RANGED = "16000043,16000009,16000041"


def _assert_matchup_pick(gadgets, expected, reason_words):
    pick, = (g for g in gadgets if g["recommended"])
    assert pick["name"] == expected
    # ItemRow displays these chips on the player's seat, even if the comp confirms the default.
    chips = " ".join(pick["comp_why"]).lower()
    assert any(word in chips for word in reason_words), chips


@pytest.mark.parametrize("mode", ["Knockout", "Bounty", "Gem Grab", "Heist", "Brawl Ball", "Hot Zone"])
def test_piper_gadget_matches_enemy_threat_in_ranked_modes(gadget_advice, mode):
    _assert_matchup_pick(gadget_advice("Piper", _RANGED_BOARD, mode),
                         "Homemade Recipe", ("range", "poke"))
    _assert_matchup_pick(gadget_advice("Piper", _EDGAR_AND_RANGED, mode),
                         "Auto Aimer", ("edgar", "dive", "close"))


@pytest.mark.parametrize("opponent", ["Edgar", "Bonnie", "Bolt"])
def test_piper_gadget_recognizes_single_diver(gadget_advice, opponent):
    gadgets = gadget_advice("Piper", str(R.brawler_by_name(opponent).id))
    _assert_matchup_pick(gadgets, "Auto Aimer", (opponent.lower(), "dive", "close"))


def test_piper_gadget_ignores_duplicates_unknowns_and_self(gadget_advice):
    assert gadget_advice("Piper", "16000015,999999999,junk") == gadget_advice("Piper", "")
    assert gadget_advice("Piper", "16000009,16000009,16000015,junk") == gadget_advice("Piper", "16000009")


def test_piper_gadget_distinguishes_ranged_laners_and_assassin_pressure(gadget_advice):
    def ids(*names):
        return ",".join(str(R.brawler_by_name(name).id) for name in names)

    _assert_matchup_pick(gadget_advice("Piper", ids("Colt", "Byron", "Frank")),
                         "Homemade Recipe", ("range",))
    _assert_matchup_pick(gadget_advice("Piper", ids("Stu", "Sam", "Colt"), "Bounty"),
                         "Auto Aimer", ("stu", "sam"))


def test_piper_matchup_precedes_mode_blind_purchases(gadget_advice, monkeypatch):
    monkeypatch.setattr(L, "_usage_table", lambda: {
        "16000015": {"gadget": {"23000268": 900, "23000291": 100}},
    })
    blind, = (g for g in gadget_advice("Piper", "") if g["recommended"])
    assert blind["name"] == "Auto Aimer" and blind["source"] == "usage"
    pick, = (g for g in gadget_advice("Piper", _RANGED_BOARD) if g["recommended"])
    assert pick["name"] == "Homemade Recipe" and pick["source"] == "matchup"
    assert pick["comp_flipped"] and pick["usage_share"] is None


def test_piper_gadget_matchup_respects_measured_advantage(gadget_advice, monkeypatch):
    table = {"cells": {"16000015:23000268": {"significant": 1, "delta": 0.06, "n_eff": 240}}}
    monkeypatch.setattr(L.IS, "get_itemstats", lambda: table)
    gadgets = gadget_advice("Piper", _RANGED_BOARD)
    pick, = (g for g in gadgets if g["recommended"])
    assert pick["name"] == "Auto Aimer" and pick["source"] == "winrate"
    assert "win rate" in pick["why"]


def test_piper_gadget_matchup_cannot_promote_measured_worse_item(gadget_advice, monkeypatch):
    # Even if a later profile refresh favors buying Recipe, keep the measured disadvantage.
    monkeypatch.setattr(L, "_usage_table", lambda: {
        "16000015": {"gadget": {"23000268": 100, "23000291": 900}},
    })
    table = {"cells": {"16000015:23000291": {"significant": 1, "delta": -0.06, "n_eff": 240}}}
    monkeypatch.setattr(L.IS, "get_itemstats", lambda: table)
    gadgets = gadget_advice("Piper", _RANGED_BOARD)
    pick, = (g for g in gadgets if g["recommended"])
    recipe, = (g for g in gadgets if g["name"] == "Homemade Recipe")
    assert pick["name"] == "Auto Aimer"
    assert recipe["source"] == "winrate" and "win rate" in recipe["why"]


def test_amber_gadget_matches_enemy_threat(gadget_advice):
    _assert_matchup_pick(gadget_advice("Amber", _EDGAR_AND_RANGED),
                         "Dancing Flames", ("edgar", "dive", "close"))
    gadgets = gadget_advice("Amber", _RANGED_BOARD)
    pick, = (g for g in gadgets if g["recommended"])
    assert pick["name"] == "Fire Starters"


def test_gus_gadget_uses_knockback_against_dive_and_usual_pick_against_range(gadget_advice, heuristic_only):
    _assert_matchup_pick(gadget_advice("Gus", _EDGAR_AND_RANGED, "Bounty"),
                         "Knockback Spirit", ("edgar", "dive", "close"))
    for enemies in ("", _RANGED_BOARD):
        gadgets = gadget_advice("Gus", enemies, "Bounty")
        pick, = (g for g in gadgets if g["recommended"])
        assert pick["name"] == "Kooky Popper" and pick["source"] == "heuristic"


def test_loadout_advice_shape_and_single_recommendation(heuristic_only):
    b = R.brawler_by_name("Shelly")
    adv = L.loadout_advice(b.id, "Knockout")
    assert adv is not None
    assert adv["brawler_id"] == b.id and adv["brawler_name"] == "Shelly"
    assert adv["gadgets"] and adv["star_powers"] and adv["gears"]
    # Exactly one gadget and one star power flagged as the best-fit pick.
    assert sum(g["recommended"] for g in adv["gadgets"]) == 1
    assert sum(s["recommended"] for s in adv["star_powers"]) == 1
    for item in adv["gadgets"] + adv["star_powers"]:
        assert 0.0 <= item["fit"] <= 1.0
        assert item["effect"] and item["why"]
        assert item["source"] == "heuristic"


def test_loadout_recommendation_changes_with_mode(heuristic_only):
    b = R.brawler_by_name("Shelly")
    ko = {g["name"]: g for g in L.loadout_advice(b.id, "Knockout")["star_powers"]}
    heist = {g["name"]: g for g in L.loadout_advice(b.id, "Heist")["star_powers"]}
    # Band-Aid (sustain) is the Knockout pick; it should not also be the Heist pick.
    assert ko["Band-Aid"]["recommended"] is True
    assert heist["Band-Aid"]["recommended"] is False


def test_gears_are_mode_and_role_ranked():
    # Only the six stable Super Rare gears, two flagged as the core pick.
    gears = L.loadout_advice(R.brawler_by_name("Shelly").id, "Knockout")["gears"]
    assert len(gears) == 6
    assert sum(g["recommended"] for g in gears) == 2
    # For a Damage Dealer, Shield tops a survival mode (Knockout) while the Damage gear tops a burst
    # mode (Heist) — the mode weighting flips the ranking.
    ko = {g["name"]: g["fit"] for g in L.loadout_advice(R.brawler_by_name("Shelly").id, "Knockout")["gears"]}
    heist = {g["name"]: g["fit"] for g in L.loadout_advice(R.brawler_by_name("Shelly").id, "Heist")["gears"]}
    assert ko["Shield"] > ko["Damage"]
    assert heist["Damage"] > heist["Shield"]


def test_gear_defaults_follow_pro_usage():
    # 2026-12 pro review (52 loadouts): Shield on 51, Damage the default second gear, Vision the
    # Gem Grab gear, Health on 2. Without an enemy comp, every class should get Shield, Gem Grab
    # should pair it with Vision, other modes with Damage, and Health should never be a core pick.
    for b in R.load_brawlers():
        for mode in ("Gem Grab", "Knockout", "Bounty", "Hot Zone", "Brawl Ball"):
            rec = {g["name"] for g in L.loadout_advice(b.id, mode)["gears"] if g["recommended"]}
            assert "Shield" in rec and "Health" not in rec, (b.name, mode, rec)
            assert ("Vision" in rec) == (mode == "Gem Grab"), (b.name, mode, rec)


def test_classify_phrase_patterns_from_pro_review():
    # Effects the single-keyword scan misread before 2026-12-02.
    assert L._classify("Rico runs x% faster when his health falls below x%.") == "mobility"
    assert L._classify("When Gray has full health, the next damage taken is reduced by x%.") == "sustain"
    assert L._classify("R-T and his legs take x% less damage when split.") == "sustain"
    assert L._classify("Melodie's notes last for x% longer before vanishing.") == "utility"
    assert L._classify("Place a short-lived wall that redirects enemy projectiles.") == "projectile_defense"
    assert L._classify("Ollie's next attack will hypnotize any enemies hit for x seconds.") == "control"
    assert L._classify("Gus throws a spirit, knocking back enemies and dealing x damage.") == "control"
    assert L._classify("Colette fires a projectile that charms a Brawler for x sec. Uses ammo.") == "control"
    # An ammo *cost* is not a reload effect.
    assert L._classify("Spend ammo on an aimed shot that pierces enemies and walls.") == "damage"
    assert L._classify("8-Bit fires x projectiles. Consumes ammo.") == "utility"
    assert L._classify("Amber reloads x% of her fire-breathing when an enemy takes fire damage.") == "reload"


@pytest.mark.parametrize("text,primary", [
    # Damage reduction, however it is phrased, headlines as sustain (2026-12-15 full-catalog audit).
    ("During Carl's Super, all damage he receives is reduced by x%.", "sustain"),
    ("After Barrel Roll all damage Darryl takes is reduced by x% for x seconds.", "sustain"),
    ("Jacky's Hard Hat protects her by reducing any damage she takes by x%.", "sustain"),
    ("Reduce x damage from incoming hits once every x seconds.", "sustain"),
    ("Temporarily reduce incoming damage.", "sustain"),
    ("While Lawrie is in range, transfer x% incoming damage to himself instead.", "sustain"),
    ("Crow's poison saps the strength of enemies, who deal x% less damage while poisoned.", "sustain"),
    ("Frank gains +x health.", "sustain"),
    ("Draco can not fall under one health for x seconds.", "sustain"),
    ("Barley regains x health from each attack.", "sustain"),
    # Moving yourself is mobility, not CC.
    ("Carl's next attack makes his pickaxe pull him to the farthest point of the attack.", "mobility"),
    ("Janet's next High Note pushes her back, even over walls.", "mobility"),
    ("8-Bit instantly teleports to his Damage Booster.", "mobility"),
    ("Nori gains +20% speed for 1 sec whenever he hits an enemy with his Main Attack.", "mobility"),
    # Bushes in a condition are not vision; spotting enemies is.
    ("Piper's attack deals +x extra damage (at max range) when she's hidden in a bush.", "damage"),
    ("Rosa fertilizes the ground around her and bushes instantly grow to provide great cover.", "utility"),
    ("Bo spots enemies hidden in bushes from x% longer distance than normally.", "vision"),
    # Enemy debuffs are offensive.
    ("Byron's Super will also cause opponents to receive x% less healing from any source.", "utility"),
    ("Finx reduces the reload speed of any enemy Brawlers hit by his main attack by 25%.", "control"),
    ("Pierce's last ammo also slows enemies by x%.", "control"),
    ("Aim a fishing net that roots the first Brawler hit for x sec and deals x damage.", "control"),
    ("The next attack puts enemies to sleep. Any damage wakes them.", "control"),
    # Super charge phrasings, and a "no damage received" condition isn't a damage payload.
    ("Surge always spawns with a full Super Charge.", "super_charge"),
    ("Increases Super charge rate by x% if no damage has been received for x secs", "super_charge"),
    ("Starr Nova's main attack also heals teammates for x, charging her Super based on healing.", "sustain"),
    ("Creates a wall of wind that blocks projectiles for x sec.", "projectile_defense"),
])
def test_classify_catalog_audit_2026_12(text, primary):
    assert L._classify(text) == primary


def test_byron_booster_shots_keeps_its_heal():
    # The anti-heal rewrite is for "receive less healing" debuffs, not a split heal/damage shot.
    text = "Byron's next attack shoots x darts instead of one, each dealing x% less damage and x% less healing."
    assert L._effects(text)[0] == "sustain"


def test_secondary_effect_breaks_same_bucket_ties():
    # Two items with the same headline effect used to tie and fall to catalog order. A secondary
    # effect the mode values now decides it — but only as a nudge, never past a primary-effect gap.
    assert L._effects("Gus throws a spirit, knocking back enemies and dealing x damage.") == ["control", "damage"]
    for mode in ("Gem Grab", "Knockout", "Heist", "Brawl Ball"):
        both = L._item_fit(["damage", "control"], mode)
        plain = L._item_fit(["damage"], mode)
        assert both > plain
        assert both - plain <= L._SECONDARY_WEIGHT
    # The nudge is capped at ~0.03 fit: it can settle ties and near-ties, not a real primary gap.
    top = max(L._mode_fit(e, m) for m in L._MODE_EFFECT for e in list(L._MODE_EFFECT[m]) + ["super_charge"])
    assert L._SECONDARY_WEIGHT * top <= 0.03


def test_loadout_advice_unknown_brawler_is_none():
    assert L.loadout_advice(999_999_999, "Bounty") is None


# ---- enemy-comp overlay ----------------------------------------------------------------------

def test_comp_identity_without_enemies():
    # The deploy-safety guarantee: no enemies (or only unknown ids) must be byte-identical to the
    # comp-blind call — the overlay is absent, not defaulted.
    b = R.brawler_by_name("Shelly")
    base = L.loadout_advice(b.id, "Knockout")
    for enemies in (None, [], [999_999_999]):
        assert L.loadout_advice(b.id, "Knockout", enemies=enemies) == base
    assert base["comp_reads"] == []
    assert all(it["comp_delta"] == 0.0 and it["comp_why"] == [] and it["comp_flipped"] is False
               for it in base["gadgets"] + base["star_powers"])


def test_single_enemy_fires_no_read():
    # All reads threshold at >=2, so one enemy pick changes nothing (graceful partial-draft start).
    adv = L.loadout_advice(R.brawler_by_name("Shelly").id, "Knockout", enemies=_ids_by_class("Tank", 1))
    assert adv["comp_reads"] == []
    assert all(it["comp_delta"] == 0.0 for it in adv["gadgets"] + adv["star_powers"])


def test_comp_reads_fire_and_fold_into_fit(heuristic_only):
    tanks = _ids_by_class("Tank", 2)
    b = R.brawler_by_name("Shelly")
    blind = L.loadout_advice(b.id, "Gem Grab")
    comp = L.loadout_advice(b.id, "Gem Grab", enemies=tanks)
    assert comp["comp_reads"]                                  # tanky (and aggro) fired
    assert "their picks" in comp["note"]
    boosted = 0
    for a, c in zip(blind["gadgets"] + blind["star_powers"], comp["gadgets"] + comp["star_powers"]):
        # fit - comp_delta reconstructs the comp-blind fit exactly
        assert c["fit"] - c["comp_delta"] == pytest.approx(a["fit"], abs=1e-9)
        # chips only above the display threshold, and signed to match the delta
        if abs(c["comp_delta"]) >= L._COMP_CHIP_MIN:
            assert c["comp_why"]
        else:
            assert c["comp_why"] == []
        boosted += c["comp_delta"] != 0.0
    assert boosted > 0                                          # the overlay actually moved something


def test_comp_bonus_clamped(monkeypatch):
    # A synthetic oversized table value must clamp at ±_COMP_CLAMP (real table values sum below it).
    monkeypatch.setitem(L._COMP_EFFECT, "tanky", {"control": 0.5, "range": -0.5})
    overlay = L._comp_overlay(_ids_by_class("Tank", 2))
    assert overlay["bonus"]["control"] == L._COMP_CLAMP
    assert overlay["bonus"]["range"] == -L._COMP_CLAMP


def test_comp_preserves_measured_overlay(monkeypatch):
    # Comp folds into fit AFTER the measured overlay: source/why keep the measured claim verbatim,
    # and comp_delta carries the adjustment separately.
    shelly = R.brawler_by_name("Shelly")
    gid = shelly.gadgets[0].id
    table = {"version": 1, "meta": {"gear_ids_by_name": {}}, "brawler_baseline": {},
             "cells": {f"{shelly.id}:{gid}": {"item_type": "gadget", "delta": 0.06,
                                              "item_winrate": 0.55, "significant": 1, "n_eff": 240,
                                              "n_players": 61, "n_eff_rest": 300}}}
    monkeypatch.setattr(L.IS, "get_itemstats", lambda *a, **k: table)
    adv = L.loadout_advice(shelly.id, "Knockout", enemies=_ids_by_class("Tank", 2))
    measured = next(g for g in adv["gadgets"] if g["id"] == gid)
    assert measured["source"] == "winrate"
    assert "win rate" in measured["why"]                        # measured prose not rewritten
    assert measured["fit"] - measured["comp_delta"] == pytest.approx(0.5 + 3.0 * 0.06)


def test_comp_cannot_launder_measured_negative(monkeypatch):
    # A measured-WORSE item (base fit < 0.5) must not become the pick via a comp bump: the
    # measured-better test runs on the comp-blind base fit.
    shelly = R.brawler_by_name("Shelly")
    gid = shelly.gadgets[0].id
    table = {"version": 1, "meta": {"gear_ids_by_name": {}}, "brawler_baseline": {},
             "cells": {f"{shelly.id}:{gid}": {"item_type": "gadget", "delta": -0.05,
                                              "item_winrate": 0.46, "significant": 1, "n_eff": 240,
                                              "n_players": 61, "n_eff_rest": 300}}}
    monkeypatch.setattr(L.IS, "get_itemstats", lambda *a, **k: table)
    adv = L.loadout_advice(shelly.id, "Knockout", enemies=_ids_by_class("Tank", 2))
    measured = next(g for g in adv["gadgets"] if g["id"] == gid)
    other = next(g for g in adv["gadgets"] if g["id"] != gid)
    assert measured["recommended"] is False
    assert other["recommended"] is True


def test_mark_best_flags_comp_flip():
    # The winner differs from the comp-blind winner only via its comp bump -> comp_flipped.
    a = {"name": "A", "kind": "gadget", "fit": 0.60, "comp_delta": 0.0, "comp_flipped": False,
         "recommended": False, "source": "heuristic", "why": "Mobility: reposition."}
    b = {"name": "B", "kind": "gadget", "fit": 0.64, "comp_delta": 0.10, "comp_flipped": False,
         "recommended": False, "source": "heuristic", "why": "Control: lock down."}
    L._mark_best([a, b], "Knockout")
    assert b["recommended"] is True and b["comp_flipped"] is True   # base 0.54 loses, final 0.64 wins
    assert a["recommended"] is False


def test_mark_best_flip_flag_exact_on_tied_bases():
    # fit and comp_delta are each 3-dp rounded, so a raw `fit - comp_delta` reconstruction carries
    # ~1e-16 float noise (0.59 - 0.04 != 0.55) that used to mis-resolve TRUE base-fit ties in the
    # exact max comparisons. A won the comp-blind tie (first in list) AND wins comp-adjusted — the
    # comp changed nothing, so no flip flag.
    a = {"name": "A", "kind": "gadget", "fit": 0.59, "comp_delta": 0.04, "comp_flipped": False,
         "recommended": False, "source": "heuristic", "why": "Mobility: reposition."}
    b = {"name": "B", "kind": "gadget", "fit": 0.55, "comp_delta": 0.0, "comp_flipped": False,
         "recommended": False, "source": "heuristic", "why": "Reload: uptime."}
    L._mark_best([a, b], "Knockout")
    assert a["recommended"] is True and a["comp_flipped"] is False


def test_mark_best_flip_flag_fires_on_genuine_tie_break():
    # Comp-blind the tie goes to A (list order); the comp bump flips the pick to B — flagged, even
    # though B's raw base reconstruction (0.61 - 0.06) is float-noisy.
    a = {"name": "A", "kind": "gadget", "fit": 0.55, "comp_delta": 0.0, "comp_flipped": False,
         "recommended": False, "source": "heuristic", "why": "Reload: uptime."}
    b = {"name": "B", "kind": "gadget", "fit": 0.61, "comp_delta": 0.06, "comp_flipped": False,
         "recommended": False, "source": "heuristic", "why": "Sustain: survive."}
    L._mark_best([a, b], "Knockout")
    assert b["recommended"] is True and b["comp_flipped"] is True


def test_mark_best_rank_caps_measured_negative():
    # A measured-WORSE item (base 0.44) with a big comp bump (final 0.58) must not out-rank a
    # comp-blind-better heuristic sibling (0.55): it competes at its measured base fit, so the comp
    # bump can never promote an item whose own measurement says it loses.
    neg = {"name": "N", "kind": "gadget", "fit": 0.58, "comp_delta": 0.14, "comp_flipped": False,
           "recommended": False, "source": "winrate", "why": "Measured −2.0% win rate vs siblings."}
    heur = {"name": "H", "kind": "gadget", "fit": 0.55, "comp_delta": 0.0, "comp_flipped": False,
            "recommended": False, "source": "heuristic", "why": "Reload: uptime."}
    L._mark_best([neg, heur], "Knockout")
    assert heur["recommended"] is True and neg["recommended"] is False


def test_comp_overlay_dedupes_and_ignores_self():
    # One opponent sent twice must not fire the >=2-threshold reads (public never-4xx endpoint),
    # and the queried brawler listed among its own enemies is filtered out.
    tank1, tank2 = _ids_by_class("Tank", 2)
    assert L._comp_overlay([tank1, tank1])["reads"] == []
    adv = L.loadout_advice(tank1, "Gem Grab", enemies=[tank1, tank2])
    assert adv["comp_reads"] == []          # self filtered -> one real enemy -> nothing fires


def test_cc_kit_overrides_correct_the_scan():
    # Audit corrections (2026-08-18): Carl/Janet's control keywords describe SELF-movement — denied;
    # Frank's pull and Sandy's sleep are real CC the first-match-wins scan bucketed elsewhere — added.
    cc = L._cc_kit_ids()
    assert R.brawler_by_name("Carl").id not in cc
    assert R.brawler_by_name("Janet").id not in cc
    assert R.brawler_by_name("Frank").id in cc
    assert R.brawler_by_name("Sandy").id in cc
    assert R.brawler_by_name("Darryl").id in cc          # scan-flagged, audit-confirmed (Tar Barrel)


def test_cc_heavy_fires_only_on_full_cc_team():
    # cc_heavy thresholds at 3 (the corrected CC-kit base rate is ~54% of the roster, so 2-of-3
    # would fire in most drafts): all three enemies must carry CC kits.
    cc3 = sorted(L._cc_kit_ids())[:3]
    non_cc = next(b.id for b in R.load_brawlers() if b.id not in L._cc_kit_ids())
    assert "cc_heavy" in L._comp_overlay(cc3)["fired"]
    assert "cc_heavy" not in L._comp_overlay(cc3[:2] + [non_cc])["fired"]


def test_cc_heavy_requires_the_whole_enemies_list():
    # The read means "the FULL enemy team carries CC" — a hand-crafted longer list (the public
    # endpoint accepts up to 5 ids) must not fire it at 3-of-4+, or the full-team threshold's
    # base-rate rationale collapses.
    cc3 = sorted(L._cc_kit_ids())[:3]
    non_cc = next(b.id for b in R.load_brawlers() if b.id not in L._cc_kit_ids())
    assert "cc_heavy" in L._comp_overlay(cc3)["fired"]
    assert "cc_heavy" not in L._comp_overlay(cc3 + [non_cc])["fired"]


def _synthetic_gear_guide():
    return {"note": "", "gears": [
        {"name": "Alpha", "effect": "a", "description": "", "base": 0.60},
        {"name": "Mid", "effect": "m", "description": "", "base": 0.58},
        {"name": "Bumped", "effect": "b", "description": "", "base": 0.55, "vs": {"tanky": 0.10}},
    ]}


def test_gear_comp_flip_is_flagged(monkeypatch):
    # A gear that cracks the top-2 only because of its comp offset carries comp_flipped — the same
    # contract as the accessory ★ PICK · COMP badge.
    monkeypatch.setattr(L, "_gear_guide", _synthetic_gear_guide)
    comp = L._comp_overlay(_ids_by_class("Tank", 2))          # tanky (and aggro) fire
    gears = {g["name"]: g for g in L._gear_items("Tank", "Gem Grab", 16000000, None, comp)}
    assert gears["Bumped"]["recommended"] is True and gears["Bumped"]["comp_flipped"] is True
    assert gears["Alpha"]["recommended"] is True and gears["Alpha"]["comp_flipped"] is False
    assert gears["Mid"]["recommended"] is False               # displaced by the comp pick
    # And without a comp: the blind top-2, nothing flagged.
    blind = {g["name"]: g for g in L._gear_items("Tank", "Gem Grab", 16000000, None, None)}
    assert blind["Bumped"]["recommended"] is False
    assert all(g["comp_flipped"] is False for g in blind.values())


def test_gear_comp_cannot_launder_measured_negative(monkeypatch):
    # A gear measured WORSE than its siblings (base fit <= 0.5) competes at its base fit: the comp
    # bump must not push it into the recommended top-2 — mirror of the accessory rank cap.
    monkeypatch.setattr(L, "_gear_guide", lambda: {"note": "", "gears": [
        {"name": "Good", "effect": "g", "description": "", "base": 0.55},
        {"name": "Mid", "effect": "m", "description": "", "base": 0.50},
        {"name": "Bad", "effect": "b", "description": "", "base": 0.40, "vs": {"tanky": 0.15}},
    ]})
    bid = 16000000
    table = {"version": 1, "meta": {"gear_ids_by_name": {"bad": 999}}, "brawler_baseline": {},
             "cells": {f"{bid}:999": {"item_type": "gear", "delta": -0.03, "significant": 1,
                                      "item_winrate": 0.47, "n_eff": 240, "n_players": 61,
                                      "n_eff_rest": 300}}}
    comp = L._comp_overlay(_ids_by_class("Tank", 2))
    gears = {g["name"]: g for g in L._gear_items("Tank", "Gem Grab", bid, table, comp)}
    assert gears["Bad"]["source"] == "winrate" and gears["Bad"]["comp_delta"] > 0
    assert gears["Bad"]["recommended"] is False               # rank-capped at its measured base fit
    assert gears["Good"]["recommended"] is True and gears["Mid"]["recommended"] is True


def test_malformed_gear_vs_degrades_not_errors(monkeypatch):
    # The gear guide's fail-safe contract extends to junk `vs` values: null, strings, and non-dict
    # shapes contribute nothing rather than 500ing the comp-aware endpoint.
    monkeypatch.setattr(L, "_gear_guide", lambda: {"note": "", "gears": [
        {"name": "NullVs", "effect": "x", "description": "", "base": 0.50, "vs": {"tanky": None}},
        {"name": "StrVs", "effect": "x", "description": "", "base": 0.50, "vs": {"tanky": "lots"}},
        {"name": "NonDict", "effect": "x", "description": "", "base": 0.50, "vs": "tanky"},
        {"name": "BadBase", "effect": "x", "description": "", "base": "junk", "modes": 7},
    ]})
    comp = L._comp_overlay(_ids_by_class("Tank", 2))
    gears = {g["name"]: g for g in L._gear_items("Tank", "Gem Grab", 16000000, None, comp)}
    assert all(g["comp_delta"] == 0.0 and g["comp_why"] == [] for g in gears.values())
    assert gears["BadBase"]["fit"] == pytest.approx(0.4)      # junk base -> default prior, no crash


def test_gear_comp_offsets_from_vs_dict():
    # Gears extend the curated additive idiom with a sparse per-gear "vs" dict: fired reads sum
    # into the fit (clamped), recorded on comp_delta with signed chips — same contract as
    # accessories. Gears without a matching "vs" key stay untouched.
    marks = _ids_by_class("Marksman", 2)
    b = R.brawler_by_name("Shelly")
    blind = {g["name"]: g for g in L.loadout_advice(b.id, "Knockout")["gears"]}
    comp = {g["name"]: g for g in L.loadout_advice(b.id, "Knockout", enemies=marks)["gears"]}
    assert comp["Health"]["comp_delta"] > 0 and comp["Health"]["comp_why"]      # vs: poke
    assert comp["Health"]["fit"] - comp["Health"]["comp_delta"] == pytest.approx(blind["Health"]["fit"])
    assert comp["Gadget Cooldown"]["comp_delta"] == 0.0                            # no "vs" entry
    assert comp["Gadget Cooldown"]["fit"] == blind["Gadget Cooldown"]["fit"]


def test_mark_best_no_flip_when_winner_unchanged():
    a = {"name": "A", "kind": "gadget", "fit": 0.80, "comp_delta": 0.05, "comp_flipped": False,
         "recommended": False, "source": "heuristic", "why": "Sustain: survive."}
    b = {"name": "B", "kind": "gadget", "fit": 0.60, "comp_delta": 0.0, "comp_flipped": False,
         "recommended": False, "source": "heuristic", "why": "Vision: reveal."}
    L._mark_best([a, b], "Knockout")
    assert a["recommended"] is True and a["comp_flipped"] is False  # wins with and without comp


def test_loadout_endpoint_enemies_param():
    # First API-level test for this endpoint: CSV parsing is defensive (junk tokens skipped, never
    # a 4xx) and the unknown-brawler empty-body contract survives the new param.
    from fastapi.testclient import TestClient
    from bsdraft.api.main import app, _parse_id_csv
    assert _parse_id_csv("16000010, junk,,16000024") == [16000010, 16000024]
    assert _parse_id_csv(None) == []
    assert _parse_id_csv(",".join(str(i) for i in range(10))) == list(range(5))  # capped
    client = TestClient(app)
    b = R.brawler_by_name("Shelly")
    tanks = ",".join(str(i) for i in _ids_by_class("Tank", 2))
    r = client.get("/api/loadout", params={"brawler": b.id, "mode": "Knockout", "enemies": tanks})
    assert r.status_code == 200 and r.json()["comp_reads"]
    r = client.get("/api/loadout", params={"brawler": b.id, "mode": "Knockout", "enemies": "x,y"})
    assert r.status_code == 200 and r.json()["comp_reads"] == []   # junk degrades to comp-blind
    r = client.get("/api/loadout", params={"brawler": 999_999_999, "mode": "Knockout", "enemies": tanks})
    assert r.status_code == 200 and r.json()["brawler_name"] == ""  # unknown brawler still empty body


def test_parse_roster_retains_owned_item_ids():
    player = {"brawlers": [{
        "id": 16000000, "power": 11,
        "starPowers": [{"id": 1, "name": "A"}],
        "gadgets": [{"id": 2, "name": "G"}, {"id": 3, "name": "H"}],
        "gears": [{"id": 5, "name": "Speed", "level": 3}],
    }]}
    m = mastery.parse_roster(player)[16000000]
    assert m.owned_star_powers == (1,)
    assert m.owned_gadgets == (2, 3)
    assert m.owned_gears == ({"id": 5, "name": "Speed", "level": 3},)
    # Backwards-compatible booleans still derived.
    assert m.has_starpower and m.has_gadget and m.has_gears


def test_all_false_buffies_do_not_penalize_a_brawler_without_released_buffies():
    # R-T has no Buffies in the game — its object is all-False even on maxed top-100 rosters. The
    # curated availability policy, not the fixed three-key object, must decide whether false means
    # "missing". This is the false-positive that caused Buffy scoring to be removed originally.
    rt = R.brawler_by_name("R-T")
    assert rt is not None
    player = {"brawlers": [{
        "id": rt.id, "power": 11,
        "starPowers": [{"id": 1}], "gadgets": [{"id": 2}],
        "gears": [{"id": 5, "name": "Speed", "level": 3}],
        "hyperCharges": [{"id": 9}],
        "buffies": {"gadget": False, "starPower": False, "hyperCharge": False},
    }]}
    m = mastery.parse_roster(player)[rt.id]
    assert m.build == 1.0
    assert m.gaps() == []


def test_eligible_buffies_are_normalized_into_build_and_exact_gaps():
    gus = R.brawler_by_name("Gus")
    assert gus is not None and R.has_buffies(gus.id)
    player = {"brawlers": [{
        "id": gus.id, "power": 11,
        "starPowers": [{"id": 1}], "gadgets": [{"id": 2}],
        "gears": [{"id": 5, "name": "Speed", "level": 3}],
        "hyperCharges": [{"id": 9}],
        "buffies": {"gadget": False, "starPower": True, "hyperCharge": False},
    }]}
    m = mastery.parse_roster(player)[gus.id]
    assert m.buffies == {"gadget": False, "star_power": True, "hypercharge": False}
    assert m.build == 0.8       # 7 base shares + 1 owned Buffy, over 10 known shares
    assert m.gaps() == ["no gadget buffie", "no hyper buffie"]


def test_absent_buffie_object_is_unknown_and_neutral():
    gus = R.brawler_by_name("Gus")
    player = {"brawlers": [{
        "id": gus.id, "power": 11,
        "starPowers": [{"id": 1}], "gadgets": [{"id": 2}],
        "gears": [{"id": 5, "name": "Speed", "level": 3}],
        "hyperCharges": [{"id": 9}],
    }]}
    m = mastery.parse_roster(player)[gus.id]
    assert m.buffies is None
    assert m.build == 1.0 and m.gaps() == []


# --- players' choice (single-item owners, data/reference/loadout_usage.json) ---------------------

def _two(kind: str = "gadget", fits=(0.6, 0.5)) -> list:
    return [{"id": 1, "kind": kind, "fit": fits[0], "source": "heuristic", "recommended": False,
             "comp_delta": 0.0, "comp_why": [], "why": "x"},
            {"id": 2, "kind": kind, "fit": fits[1], "source": "heuristic", "recommended": False,
             "comp_delta": 0.05, "comp_why": ["+ vs dive"], "why": "y"}]


def test_wilson_lower_bound():
    assert L._wilson_lower(0, 0) == 0.0
    assert L._wilson_lower(78, 100) == pytest.approx(0.6894, abs=1e-3)
    assert L._wilson_lower(52, 100) < 0.5 < L._wilson_lower(65, 100)


def test_players_choice_picks_bibi_heist_like_the_pro():
    # Pro row (Drage, Hot Potato): Vitamin Booster + Home Run. The heuristic had Extra Sticky.
    adv = L.loadout_advice(R.brawler_by_name("Bibi").id, "Heist")
    for kind, name in (("gadgets", "Vitamin Booster"), ("star_powers", "Home Run")):
        pick = next(i for i in adv[kind] if i["recommended"])
        assert pick["name"] == name and pick["source"] == "usage"
        assert pick["usage_share"] > 0.5 and pick["usage_n"] >= 30
        assert pick["fit"] > max(i["fit"] for i in adv[kind] if i is not pick)   # own-seat star agrees
        assert sum(i["recommended"] for i in adv[kind]) == 1
    assert "Share" in adv["note"]


def test_players_choice_lifts_the_pick_and_clears_its_comp(monkeypatch):
    monkeypatch.setattr(L, "_usage_table", lambda: {"7": {"gadget": {"1": 20, "2": 80}}})
    items = _two()
    assert L._apply_choice(items, 7) is True
    pick, other = items[1], items[0]
    assert pick["recommended"] and pick["source"] == "usage" and not other["recommended"]
    assert pick["fit"] == pytest.approx(0.61) and pick["comp_delta"] == 0.0 and pick["comp_why"] == []
    assert (pick["usage_share"], pick["usage_n"]) == (0.8, 100)


def test_players_choice_needs_a_clear_majority(monkeypatch):
    monkeypatch.setattr(L, "_usage_table", lambda: {"7": {"gadget": {"1": 48, "2": 52}}})
    items = _two()
    assert L._apply_choice(items, 7) is False
    assert not any(i["recommended"] for i in items) and all(i["source"] == "heuristic" for i in items)


def test_measured_better_cell_beats_players_choice(monkeypatch):
    monkeypatch.setattr(L, "_usage_table", lambda: {"7": {"gadget": {"1": 10, "2": 90}}})
    items = _two()
    items[0].update(source="winrate", fit=0.62, comp_delta=0.0)
    assert L._apply_choice(items, 7) is False


@pytest.mark.parametrize("table", [
    {"7": {"gadget": {"1": -5, "2": 90}}},
    {"7": {"gadget": {"1": "junk", "2": "junk"}}},
    {"7": {"gadget": ["not", "a", "dict"]}},
    {"7": "nope"},
    {},
])
def test_malformed_usage_table_degrades_to_the_heuristic(monkeypatch, table):
    monkeypatch.setattr(L, "_usage_table", lambda: table)
    items = _two()
    assert L._apply_choice(items, 7) is False
    assert all(i["source"] == "heuristic" and not i["recommended"] for i in items)


def test_tournament_majority_beats_purchases_but_not_a_measured_win_rate(monkeypatch):
    monkeypatch.setattr(L, "_usage_table", lambda: {"7": {"gadget": {"1": 90, "2": 10}}})
    monkeypatch.setattr(L, "_pro_table", lambda: {"7": {"gadget": {"id": 2, "share": 0.75, "players": 8}}})
    items = _two()
    assert L._apply_choice(items, 7) is True
    pick = items[1]
    assert pick["recommended"] and pick["source"] == "pro" and not items[0]["recommended"]
    assert (pick["usage_share"], pick["usage_n"]) == (0.75, 8) and "tournament players" in pick["why"]
    measured = _two()
    measured[0].update(source="winrate", fit=0.62, comp_delta=0.0)
    assert L._apply_choice(measured, 7) is False


@pytest.mark.parametrize("row", [
    {"id": 99, "share": 0.9, "players": 9}, {"id": 2, "share": 0.5, "players": 9},
    {"id": 2, "share": 0.9, "players": 2}, {"id": 2, "share": "junk", "players": None}, "nope",
])
def test_unusable_tournament_row_falls_back(monkeypatch, row):
    monkeypatch.setattr(L, "_usage_table", lambda: {})
    monkeypatch.setattr(L, "_pro_table", lambda: {"7": {"gadget": row}})
    assert L._apply_choice(_two(), 7) is False


def test_tournament_table_names_only_current_items(monkeypatch):
    monkeypatch.setattr(L, "_pro_table", _PRO_TABLE)
    kit = {(str(b.id), a.kind): {x.id for x in b.gadgets + b.star_powers if x.kind == a.kind}
           for b in R.load_brawlers() for a in b.gadgets + b.star_powers}
    table = L._pro_table()
    assert len(table) >= 60
    for bid, kinds in table.items():
        for kind, row in kinds.items():
            assert row["id"] in kit[bid, kind] and row["share"] > 0.5 and row["players"] >= 3
            assert set(row) == {"id", "share", "players"}   # counts only, never a player


def test_usage_reference_file_is_counts_for_known_items():
    table = L._usage_table()
    assert len(table) >= 50
    kit = {}
    for b in R.load_brawlers():
        for a in b.gadgets + b.star_powers:
            kit.setdefault((b.id, a.kind), set()).add(a.id)
    resolved = 0
    for bid, kinds in table.items():
        for kind, counts in kinds.items():
            assert kind in ("gadget", "star_power")
            assert all(isinstance(v, int) and v >= 0 for v in counts.values())
            ids = kit.get((int(bid), kind))
            resolved += bool(ids) and set(map(int, counts)) <= ids
    assert resolved >= 0.9 * sum(len(k) for k in table.values())   # catalog drift stays rare


def test_loadout_endpoint_serves_usage_fields():
    from fastapi.testclient import TestClient
    from bsdraft.api.main import app
    r = TestClient(app).get("/api/loadout", params={"brawler": 16000026, "mode": "Heist"})
    assert r.status_code == 200
    pick = next(g for g in r.json()["gadgets"] if g["recommended"])
    assert pick["source"] == "usage" and 0.5 < pick["usage_share"] <= 1 and pick["usage_n"] >= 30


@pytest.mark.parametrize("use_pros", [False, True])
def test_the_comp_flag_means_the_enemies_changed_the_gadget(monkeypatch, use_pros):
    """Compare every flag with the pick the same map shows with empty enemy slots."""
    import random
    if use_pros:
        monkeypatch.setattr(L, "_pro_table", _PRO_TABLE)
    rng, pool = random.Random(11), [b.id for b in R.pickable_brawlers()]
    maps = [(None, "Knockout"), *((m.id, m.mode) for m in R.load_ranked_maps() if m.mode in ("Bounty", "Heist"))]

    def gadget(*args, **kw):
        return next((g for g in L.loadout_advice(*args, **kw)["gadgets"] if g["recommended"]), None)
    for bid in pool:
        map_id, mode = rng.choice(maps)
        alone = gadget(bid, mode, map_id)
        facing = gadget(bid, mode, map_id, enemies=rng.sample([b for b in pool if b != bid], 3))
        if alone is None:
            continue
        assert not alone["comp_flipped"]
        assert facing["comp_flipped"] == (facing["name"] != alone["name"])


def test_the_chosen_gadget_also_leads_on_fit():
    """Tabs opened before a deploy sort your own gadgets by fit alone."""
    ids = {b.name: b.id for b in R.load_brawlers()}
    data = L.loadout_advice(ids["Gale"], "Heist", 15000072, enemies=[ids[n] for n in ("Piper", "Brock", "Belle")])
    pick = next(g for g in data["gadgets"] if g["recommended"])
    assert pick["name"] == "North Wind Wall" and pick["fit"] == max(g["fit"] for g in data["gadgets"])


def test_the_note_only_mentions_a_map_it_knows():
    ids = {b.name: b.id for b in R.load_brawlers()}
    data = L.loadout_advice(ids["Gale"], "Heist", None, enemies=[ids[n] for n in ("Colt", "Rico", "Piper")])
    assert "their picks" in data["note"] and "this map" not in data["note"]
