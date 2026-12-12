"""Unit tests for the catalog watcher (bsdraft.data.catalog).

Offline and synthetic — the diff is what gates an *auto-merging* pull request, so the safety
rules (what counts as destructive, what may land unattended) are pinned here rather than
discovered in production.

    PYTHONPATH=backend python -m pytest backend/tests/test_catalog.py    # or run directly
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from bsdraft.data import catalog as C
from bsdraft.data import reference as R


def brawler(bid, name, cls="Tank", rarity="Rare", sp=(), gadgets=()):
    return {
        "id": bid, "name": name,
        "class": {"name": cls}, "rarity": {"name": rarity},
        "starPowers": [{"id": i, "name": n} for i, n in sp],
        "gadgets": [{"id": i, "name": n} for i, n in gadgets],
    }


BASE = [
    brawler(1, "Shelly", sp=[(101, "Shell Shock")], gadgets=[(201, "Fast Forward")]),
    brawler(2, "Colt", cls="Marksman", sp=[(102, "Slick Boots")]),
]


# --- brawler-level changes ------------------------------------------------------

def test_no_change():
    d = C.diff_catalogs(BASE, BASE)
    assert not d.changed and not d.destructive
    assert not d.safe_to_automerge          # nothing to merge
    assert "unchanged" in d.summary()


def test_added_brawler_is_additive_and_automergeable():
    after = BASE + [brawler(3, "Nori", cls="Assassin", rarity="Legendary")]
    d = C.diff_catalogs(BASE, after)
    assert [c.name for c in d.new_brawlers] == ["Nori"]
    assert d.new_brawlers[0].detail == "Legendary / Assassin"
    assert d.changed and d.safe_to_automerge and not d.destructive
    assert d.n_before == 2 and d.n_after == 3


def test_removed_brawler_is_destructive_and_blocks_automerge():
    d = C.diff_catalogs(BASE, BASE[:1])
    assert [c.name for c in d.removed_brawlers] == ["Colt"]
    assert d.changed and not d.safe_to_automerge
    # Both the removal and the shrink are reported.
    assert any("absent upstream" in r for r in d.destructive)
    assert any("shrank" in r for r in d.destructive)


def test_rename_class_and_rarity_changes():
    after = [brawler(1, "Shelly", sp=[(101, "Shell Shock")], gadgets=[(201, "Fast Forward")]),
             brawler(2, "Colt Jr", cls="Assassin", rarity="Epic", sp=[(102, "Slick Boots")])]
    d = C.diff_catalogs(BASE, after)
    kinds = {c.change: c.detail for c in d.brawler_changes}
    assert kinds["renamed"] == "Colt -> Colt Jr"
    assert kinds["class"] == "Marksman -> Assassin"
    assert kinds["rarity"] == "Rare -> Epic"
    assert not d.safe_to_automerge  # names and roles affect existing references


# --- accessory-level changes ----------------------------------------------------

def _watch(before, *responses, note_classes=None):
    """Run the real writing CLI against isolated files and stubbed hosts."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        snapshot = root / "brawlers.json"
        snapshot.write_text(json.dumps(before))
        body = root / "body.md"
        out = io.StringIO()
        ov_path, restore = _isolated(root, {"Colt": "Marksman"})
        R.class_overrides.cache_clear()
        try:
            with patch.object(C, "fetch_catalog", side_effect=responses), patch(
                    "sys.argv", ["catalog", "--write", "--pr-body", str(body)]), patch.object(
                    C, "resolve_classes_from_notes", return_value=note_classes or {}), contextlib.redirect_stdout(out):
                C.main()
        finally:
            restore()
            R.class_overrides.cache_clear()
        expected = {"Colt": "Marksman"}
        if json.loads(out.getvalue())["safe_to_automerge"]:
            expected.update(note_classes or {})
        assert json.loads(ov_path.read_text())["overrides"] == expected
        return json.loads(out.getvalue()), body.read_text(), snapshot.read_text()


def test_watcher_write_skips_an_incomplete_live_catalog():
    before = {"list": BASE}
    partial = copy.deepcopy(BASE[:1])
    partial[0]["gadgets"][0]["description"] = "Different kit"
    partial[0]["starPowers"].clear()
    source = ({"list": partial}, "primary")
    result, body, written = _watch(before, source, ValueError("403"))
    assert written == json.dumps(before)
    assert result["changed"] and not result["safe_to_automerge"]
    assert "missing 1" in result["title"] and "Incomplete roster" in body
    assert "Colt" in body and "Slick Boots" not in body  # omit only the absent owner's kit
    assert "Shell Shock" in body and "Different kit" in body and "Fast Forward" in body
    assert f"<!-- bs-catalog:{result['fingerprint']} -->" in body
    again, _, _ = _watch(before, ValueError("403"), ({"list": partial}, "mirror"))
    assert again["fingerprint"] == result["fingerprint"]
    partial[0]["gadgets"][0]["description"] = "Another change"
    changed, _, _ = _watch(before, source, source)
    assert changed["fingerprint"] != result["fingerprint"]


def test_fallback_can_recover_but_cannot_replace_reviewed_metadata():
    before = {"list": copy.deepcopy(BASE), "manual": "keep"}
    before["list"][0].update(imageUrl="local", notes="curated")
    before["list"][0]["starPowers"][0]["custom"] = True
    live = copy.deepcopy(BASE)
    live[0].update(imageUrl="new")
    live[1]["gadgets"].append({"id": 202, "name": "Speedloader"})
    live.append(brawler(3, "Nori"))
    result, body, written = _watch(before, ({"list": BASE[:1]}, "primary"),
                                  ({"list": live[::-1]}, "mirror"))
    assert result["safe_to_automerge"] and "mirror" in body
    before["list"][1]["gadgets"] = live[1]["gadgets"]
    before["list"].append(live[2])
    assert json.loads(written) == before


def test_unclassified_addition_needs_verified_override_before_write():
    before = {"list": BASE}
    live = ({"list": BASE + [brawler(3, "Newcomer", cls="Unknown")]}, "primary")
    result, body, written = _watch(before, live)
    assert not result["safe_to_automerge"] and result["unclassified"] == ["Newcomer"]
    assert written == json.dumps(before)
    assert "Still unclassified" in body and result["fingerprint"] in body
    result, _, written = _watch(before, live, note_classes={"Newcomer": "Tank"})
    assert result["safe_to_automerge"] and result["class_overrides"] == {"Newcomer": "Tank"}
    assert json.loads(written) == live[0]


def test_watch_fails_when_no_host_can_be_checked():
    with pytest.raises(SystemExit, match="no valid brawler catalog"):
        _watch({"list": BASE}, ValueError("403"), ValueError("bad JSON"))


def test_moving_existing_accessories_is_not_an_addition():
    for owner, field in [(1, "gadgets"), (0, "starPowers")]:
        after = copy.deepcopy(BASE)
        after[owner][field].append(after[0]["gadgets"].pop())
        source = ({"list": after}, "source")
        result, body, written = _watch({"list": BASE}, source, source)
        assert not result["safe_to_automerge"] and "moved" in body
        assert "Fast Forward" in body and "Shelly gadget" in body
        assert json.loads(written) == {"list": BASE}


def test_release_and_regression_for_both_brawler_and_kit():
    staged = copy.deepcopy(BASE)
    staged[0]["released"] = staged[0]["gadgets"][0]["released"] = False
    released = copy.deepcopy(staged)
    released[0]["released"] = released[0]["gadgets"][0]["released"] = True
    result, _, written = _watch({"list": staged}, ({"list": released}, "primary"))
    assert result["safe_to_automerge"] and json.loads(written)["list"] == released
    for change in ("release", "missing", "kit", "description"):
        live = copy.deepcopy(released)
        if change == "release":
            live[0]["released"] = False
        if change == "missing":
            del live[0]["gadgets"][0]["released"]
        if change == "kit":
            live[0]["gadgets"][0]["released"] = False
        if change == "description":
            live[0]["gadgets"][0]["description"] = "old"
        live.append(brawler(3, "Nori"))
        result, _, written = _watch({"list": released}, ({"list": live}, "primary"))
        assert not result["safe_to_automerge"] and json.loads(written)["list"] == released


def test_invalid_membership_and_non_boolean_release_are_rejected():
    for invalid in (BASE + [BASE[0]], [dict(BASE[0], released="false")],
                    [dict(BASE[0], gadgets=[{"name": "Missing id"}])],
                    [dict(BASE[0], gadgets="unavailable")]):
        with pytest.raises(ValueError):
            C.validate({"list": invalid}, "brawlers")


def test_watcher_records_release_without_other_catalog_changes():
    staged = [dict(BASE[0], released=False)]
    released = [dict(BASE[0], released=True)]
    assert C.diff_catalogs(staged, released).safe_to_automerge
    assert not C.diff_catalogs(released, staged).safe_to_automerge
    assert not C.diff_catalogs(staged, [BASE[0]]).safe_to_automerge


def test_stale_kit_descriptions_with_identical_brawler_ids_need_review():
    before = brawler(1, "Shelly", sp=[(i, f"Star {i}") for i in range(6)])
    after = copy.deepcopy(before)
    for item in after["starPowers"]:
        item["description"] = "Old kit"
    diff = C.diff_catalogs([before], [after])
    assert not diff.safe_to_automerge
    assert any("6 existing accessories" in reason for reason in diff.destructive)


def test_accessory_added_and_renamed():
    after = [
        brawler(1, "Shelly", sp=[(101, "Shell Shock"), (103, "Band-Aid")],
                gadgets=[(201, "Fast Forward")]),
        brawler(2, "Colt", cls="Marksman", sp=[(102, "Slick Boots II")]),
    ]
    d = C.diff_catalogs(BASE, after)
    by = {(c.change, c.name): c for c in d.accessory_changes}
    assert ("added", "Band-Aid") in by
    assert by[("added", "Band-Aid")].kind == "star power"
    ren = [c for c in d.accessory_changes if c.change == "renamed"][0]
    assert (ren.old_name, ren.name) == ("Slick Boots", "Slick Boots II")
    assert not d.safe_to_automerge  # an addition cannot hide an existing kit rewrite


def test_accessory_description_change_is_reported():
    after = [brawler(1, "Shelly", sp=[(101, "Shell Shock")],
                     gadgets=[(201, "Fast Forward")]), BASE[1]]
    after[0]["gadgets"][0]["description"] = "Shelly dashes forward."
    d = C.diff_catalogs(BASE, after)
    changes = [c for c in d.accessory_changes if c.change == "description"]
    assert len(changes) == 1
    assert changes[0].old_description == ""
    assert changes[0].new_description == "Shelly dashes forward."
    assert not d.safe_to_automerge
    assert "description updated" in d.summary()


def test_refresh_accessory_details_preserves_catalog_membership():
    current = {"list": [brawler(1, "Shelly", gadgets=[(201, "Fast Forward")])]}
    current["list"][0]["gadgets"][0]["description"] = "Old description."
    current["list"].append(brawler(99, "LocalOnly", gadgets=[(999, "Local Gadget")]))
    live = {"list": [brawler(1, "Shelly", gadgets=[(201, "New Name")]),
                      brawler(2, "New Brawler", gadgets=[(202, "New Gadget")])]}
    live["list"][0]["gadgets"][0].update({
        "path": "New-Name", "description": "Current description.",
        "descriptionHtml": "Current description.", "imageUrl": "current.png",
    })
    notes = C.refresh_accessory_details(current, live)
    item = current["list"][0]["gadgets"][0]
    assert item["name"] == "New Name"
    assert item["description"] == "Current description."
    assert current["list"][1]["name"] == "LocalOnly"
    assert current["list"][1]["gadgets"][0]["name"] == "Local Gadget"
    assert len(notes) == 1 and "description" in notes[0]


def test_accessory_removal_blocks_automerge():
    after = [brawler(1, "Shelly", sp=[(101, "Shell Shock")], gadgets=[]),  # gadget gone
             BASE[1]]
    d = C.diff_catalogs(BASE, after)
    assert d.changed and not d.safe_to_automerge
    assert any("gadget absent upstream" in r for r in d.destructive)


# --- duplicated-accessory guard ---------------------------------------------------

def test_dedupe_strips_duplicate_from_the_brawler_the_description_disowns():
    # The real 2026-08 case: the live API served Brock's gadgets under Bolt too.
    brock = brawler(1, "Brock", gadgets=[(201, "Rocket Laces")])
    bolt = brawler(2, "Bolt", gadgets=[(201, "Rocket Laces"), (202, "Oil Change")])
    for b in (brock, bolt):
        b["gadgets"][0]["description"] = "Brock jumps to targeted area."
    bolt["gadgets"][1]["description"] = "Bolt gains a shield."
    notes = C.dedupe_accessories({"list": [brock, bolt]})
    assert [g["id"] for g in brock["gadgets"]] == [201]     # rightful owner keeps it
    assert [g["id"] for g in bolt["gadgets"]] == [202]      # impostor copy stripped
    assert len(notes) == 1 and "Bolt" in notes[0] and "Rocket Laces" in notes[0]


def test_dedupe_refuses_when_descriptions_cannot_pick_an_owner():
    a = brawler(1, "Shelly", gadgets=[(201, "Mystery Box")])
    b = brawler(2, "Colt", gadgets=[(201, "Mystery Box")])
    # Names neither claimant …
    a["gadgets"][0]["description"] = b["gadgets"][0]["description"] = "Does something."
    with pytest.raises(ValueError, match="Mystery Box"):
        C.dedupe_accessories({"list": [a, b]})
    # … and naming both is just as ambiguous.
    a["gadgets"][0]["description"] = b["gadgets"][0]["description"] = "Shelly and Colt swap."
    with pytest.raises(ValueError, match="single out"):
        C.dedupe_accessories({"list": [a, b]})


def test_dedupe_leaves_a_clean_catalog_untouched():
    payload = {"list": [brawler(1, "Shelly", gadgets=[(201, "Fast Forward")]),
                        brawler(2, "Colt", cls="Marksman", gadgets=[(202, "Speedloader")])]}
    before = json.dumps(payload, sort_keys=True)
    assert C.dedupe_accessories(payload) == []
    assert json.dumps(payload, sort_keys=True) == before


# --- degraded-payload safety rules ----------------------------------------------

def test_losing_a_class_is_destructive():
    # A payload that drops class data would leave the brawler UNCLASSIFIED and quietly degrade
    # composition reasoning — nothing is "removed", so the counts alone wouldn't catch it.
    after = [brawler(1, "Shelly", cls="Unknown", sp=[(101, "Shell Shock")],
                     gadgets=[(201, "Fast Forward")]), BASE[1]]
    d = C.diff_catalogs(BASE, after)
    assert not d.safe_to_automerge
    assert any("class lost" in r for r in d.destructive)


def test_gaining_a_class_needs_review_to_avoid_overriding_a_manual_class():
    before = [brawler(1, "Nori", cls="Unknown")]
    after = [brawler(1, "Nori", cls="Assassin")]
    d = C.diff_catalogs(before, after)
    assert d.changed and not d.safe_to_automerge


def test_mass_edit_burst_requires_review():
    after = [brawler(i, f"B{i}", cls="Assassin", rarity="Epic") for i in range(1, 9)]
    before = [brawler(i, f"B{i}", cls="Tank", rarity="Rare") for i in range(1, 9)]
    d = C.diff_catalogs(before, after)
    assert not d.safe_to_automerge
    assert any("edits to existing brawlers" in r for r in d.destructive)


# --- upstream schema drift: class.name became playstyle text ---------------------

def _drifted(items, texts=None):
    """Deep-copied ``items`` with every class replaced the way the live catalog serves it since
    2026-09: playstyle prose in ``class.name`` and a per-brawler ``class.id``."""
    out = json.loads(json.dumps(items))
    for i, b in enumerate(out):
        b["class"] = {"id": 100 + i, "name": (texts or {}).get(b["name"], f"Play {b['name']} Well.")}
    return out


def test_carry_forward_keeps_every_committed_class_and_tags_new_brawlers_unknown():
    before = BASE + [brawler(3, "Nori", cls="Unknown")]          # override-backed in real data
    live = {"list": _drifted(before + [brawler(4, "Cosmo"), brawler(5, "Vince")],
                             {"Cosmo": "Use Gravity To Target Enemies"})}
    notes = C.carry_forward_classes(before, live)
    classes = {b["name"]: b["class"] for b in live["list"]}
    assert classes["Shelly"] == {"name": "Tank"} and classes["Colt"] == {"name": "Marksman"}
    assert classes["Nori"] == {"name": "Unknown"}                # kept, not the drift text
    assert classes["Cosmo"] == classes["Vince"] == C.UNKNOWN_CLASS
    assert "3 brawler(s)" in notes[0]
    assert any("Cosmo" in n and "Use Gravity" in n for n in notes)
    d = C.diff_catalogs(before, live["list"])
    assert [c.change for c in d.brawler_changes] == ["added", "added"]
    assert [c.detail for c in d.new_brawlers] == ["Rare / Unknown"] * 2  # main() asks the notes
    assert d.safe_to_automerge and not d.destructive


def test_undrifted_diff_of_the_same_payload_would_be_destructive():
    # Pins why the repair is needed: diffed raw, the drift reads as a mass reclassification.
    before = BASE + [brawler(3, "Nori", cls="Unknown")] + [brawler(10 + i, f"B{i}") for i in range(4)]
    d = C.diff_catalogs(before, _drifted(before))
    assert len(d._b("class")) == len(before) and not d.safe_to_automerge


def test_carry_forward_trusts_a_real_reclassification():
    live = {"list": [brawler(1, "Shelly", cls="Assassin", sp=[(101, "Shell Shock")],
                             gadgets=[(201, "Fast Forward")]), BASE[1]]}
    assert C.carry_forward_classes(BASE, live) == []
    d = C.diff_catalogs(BASE, live["list"])
    assert [(c.change, c.detail) for c in d.brawler_changes] == [("class", "Tank -> Assassin")]


def test_carry_forward_keeps_a_class_upstream_dropped():
    live = {"list": json.loads(json.dumps(BASE))}
    live["list"][0]["class"] = {"id": 0, "name": "Unknown"}
    del live["list"][1]["class"]
    C.carry_forward_classes(BASE, live)
    assert not C.diff_catalogs(BASE, live["list"]).changed


def test_carry_forward_on_the_real_snapshot_changes_no_resolved_class():
    # Against the committed catalog: a fully drifted payload plus two new brawlers must resolve
    # every existing brawler exactly as today and add only the new ones.
    before = C.load_snapshot(R.REFERENCE_DIR / "brawlers.json")
    new = [brawler(99000001, "Newcomer A", rarity="Mythic"),
           brawler(99000002, "Newcomer B", rarity="Mythic")]
    live = {"list": _drifted(before + new)}
    C.carry_forward_classes(before, live)
    ov = R.class_overrides()
    was = {b["id"]: R._resolve_class(b, ov) for b in before}
    now = {b["id"]: R._resolve_class(b, ov) for b in live["list"]}
    assert all(now[i] == was[i] for i in was)
    assert R.UNCLASSIFIED not in was.values()                    # the snapshot is fully classified
    d = C.diff_catalogs(before, live["list"])
    assert [c.name for c in d.brawler_changes] == ["Newcomer A", "Newcomer B"]
    assert d.safe_to_automerge


def test_resolve_class_defers_playstyle_text_to_the_override():
    raw = {"name": "Nori", "class": {"id": 104, "name": "Jump Around The Map And Cause Chaos"}}
    assert R._resolve_class(raw, {"Nori": "Assassin"}) == "Assassin"
    assert R._resolve_class(raw, {}) == R.UNCLASSIFIED
    assert R._resolve_class({"name": "Colt", "class": {"name": "Marksman"}},
                            {"Colt": "Tank"}) == "Marksman"      # a real class still wins


def test_diff_against_snapshot_repairs_before_diffing():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "brawlers.json").write_text(json.dumps({"list": BASE}), encoding="utf-8")
        live = {"list": _drifted(BASE + [brawler(3, "Cosmo")])}
        prev_dir, prev_fetch = C.REFERENCE_DIR, C.fetch_catalog
        C.REFERENCE_DIR, C.fetch_catalog = tmp, lambda path, hosts: (live, "https://x/v1/brawlers")
        try:
            d, payload, _url = C.diff_against_snapshot()
        finally:
            C.REFERENCE_DIR, C.fetch_catalog = prev_dir, prev_fetch
    assert payload is live and payload["list"][0]["class"] == {"name": "Tank"}
    assert [c.name for c in d.brawler_changes] == ["Cosmo"] and d.safe_to_automerge
    assert d.repairs and "kept the committed class for 2" in d.repairs[0]
    assert "repaired:" in d.summary()
    _title, body = C.render_pr(d, "https://x/v1/brawlers", unclassified=["Cosmo"])
    assert "Upstream payload repairs" in body and "Still unclassified" in body


def _refresh_script():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "refresh_reference_under_test",
        Path(__file__).resolve().parents[1] / "scripts" / "refresh_reference.py")
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    return rr


def test_stale_catalog_cannot_roll_back_reviewed_brawlers_maps_or_kits():
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        rr = _refresh_script()
        rr.REFERENCE_DIR = tmp_path
        brawlers = {"list": BASE}
        maps = {"list": [{"id": i, "name": str(i), "gameMode": {"name": "Gem Grab"}} for i in (1, 2)]}
        before = {"brawlers": json.dumps(brawlers), "maps": json.dumps(maps)}
        for name, content in before.items():
            (tmp_path / f"{name}.json").write_text(content)
        stale_brawlers = {"list": BASE[:1]}
        stale_maps = {"list": maps["list"][:1]}
        rr._fetch_list = lambda url, path: stale_brawlers if path == "brawlers" else maps
        for accessories_only in (True, False):
            with pytest.raises(ValueError, match="incomplete brawler catalog"):
                rr.refresh(accessories_only=accessories_only)
        rr._fetch_list = lambda url, path: brawlers if path == "brawlers" else stale_maps
        with pytest.raises(ValueError, match="incomplete map catalog"):
            rr.refresh()
        for name, content in before.items():
            assert (tmp_path / f"{name}.json").read_text() == content


def test_refresh_reference_writes_carried_classes_and_note_overrides():
    rr = _refresh_script()
    live_b = {"list": _drifted(BASE + [brawler(3, "Cosmo")])}
    live_m = {"list": [{"id": 1, "name": "Hard Rock Mine", "gameMode": {"name": "Gem Grab"}}]}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "brawlers.json").write_text(json.dumps({"list": BASE}), encoding="utf-8")
        ov_path, restore = _isolated(tmp, {"Kaze": "Assassin"})
        rr.REFERENCE_DIR = tmp
        rr._fetch_list = lambda url, path: live_b if path == "brawlers" else live_m
        rr.resolve_classes_from_notes = lambda names: {n: "Controller" for n in names}
        try:
            assert rr.refresh() is True
        finally:
            restore()
        written = {b["name"]: b["class"] for b in
                   json.loads((tmp / "brawlers.json").read_text(encoding="utf-8"))["list"]}
        ov = json.loads(ov_path.read_text(encoding="utf-8"))["overrides"]
        assert (tmp / "maps.json").exists()
    assert written == {"Shelly": {"name": "Tank"}, "Colt": {"name": "Marksman"},
                       "Cosmo": C.UNKNOWN_CLASS}
    assert ov == {"Kaze": "Assassin", "Cosmo": "Controller"}


# --- apply_catalog side effects --------------------------------------------------

def _isolated(tmp: Path, overrides: dict):
    """Point catalog.py's write targets at a temp dir; returns a restore callable."""
    ov_path = tmp / "class_overrides.json"
    ov_path.write_text(json.dumps({"_updated": "2020-01-01", "overrides": overrides}),
                       encoding="utf-8")
    prev_dir, prev_ov = C.REFERENCE_DIR, R.CLASS_OVERRIDES_PATH
    C.REFERENCE_DIR = tmp
    R.CLASS_OVERRIDES_PATH = ov_path

    def restore():
        C.REFERENCE_DIR, R.CLASS_OVERRIDES_PATH = prev_dir, prev_ov
    return ov_path, restore


def test_apply_never_writes_maps():
    # The brawler watcher has no merge policy for maps; brand-new map ids go through
    # refresh_reference.py (rotation among catalog maps is read from collected games).
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _ov, restore = _isolated(tmp, {})
        try:
            written = C.apply_catalog({"list": [brawler(1, "Shelly")]})
        finally:
            restore()
        assert [p.name for p in written] == ["brawlers.json"]
        assert not (tmp / "maps.json").exists()


def test_apply_migrates_override_across_a_rename():
    # class_overrides.json is keyed by NAME; without migration a rename orphans the entry and
    # the brawler silently drops to UNCLASSIFIED.
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ov_path, restore = _isolated(tmp, {"Colt": "Marksman"})
        try:
            C.apply_catalog({"list": [brawler(1, "Colt Jr")]}, None, [("Colt", "Colt Jr")])
        finally:
            restore()
        ov = json.loads(ov_path.read_text(encoding="utf-8"))["overrides"]
        assert ov == {"Colt Jr": "Marksman"}          # moved, not duplicated or dropped


def test_apply_adds_new_overrides_without_clobbering():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ov_path, restore = _isolated(tmp, {"Kaze": "Assassin"})
        try:
            C.apply_catalog({"list": [brawler(1, "Shelly")]}, {"Nori": "Assassin", "Kaze": "Tank"})
        finally:
            restore()
        ov = json.loads(ov_path.read_text(encoding="utf-8"))["overrides"]
        assert ov["Nori"] == "Assassin"
        assert ov["Kaze"] == "Assassin"               # pre-existing entry wins


# --- validation (a bad payload must never overwrite a good snapshot) -------------

def test_validate_rejects_junk():
    good = {"list": [{"id": 1, "name": "Shelly"}]}
    assert C.validate(good, "brawlers") == good["list"]
    for bad, why in (
        ({}, "no list"),
        ({"list": []}, "empty"),
        ({"list": [{"name": "no id"}]}, "missing id"),
        ({"list": [{"id": "x", "name": "str id"}]}, "non-int id"),
        ({"list": [{"id": 1}]}, "missing name"),
        ("<html>blocked</html>", "html body"),
    ):
        try:
            C.validate(bad, "brawlers")
            raise AssertionError(f"expected ValueError for {why}")
        except ValueError:
            pass


# --- PR rendering ---------------------------------------------------------------

def test_render_pr_includes_new_brawlers_accessories_and_overrides():
    after = BASE + [brawler(3, "Nori", cls="Unknown", rarity="Legendary",
                            sp=[(103, "Big Haul")], gadgets=[(203, "Sushi Snack")])]
    d = C.diff_catalogs(BASE, after)
    title, body = C.render_pr(d, "https://api.brawlapi.com/v1/brawlers", {"Nori": "Assassin"})
    assert title == "Catalog: add Nori"
    assert "Nori" in body and "`16000107`" not in body      # id comes from the diff, not hardcoded
    assert "Big Haul" in body and "Sushi Snack" in body
    assert "**Nori** → `Assassin`" in body                   # class override surfaced
    assert "Needs review" not in body                        # additive -> no review banner


def test_render_pr_flags_destructive():
    d = C.diff_catalogs(BASE, BASE[:1])
    _title, body = C.render_pr(d, "https://api.brawlapi.com/v1/brawlers")
    assert "Needs review — not auto-merged" in body
    assert "Colt" in body


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} passed")
