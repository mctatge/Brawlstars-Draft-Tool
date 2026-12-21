"""Patch offsets: a previous-era model kept through a balance-era bump (bsdraft.data.patch_changes
and the serving model's ``allow_patch_adjusted`` mode), and the release-notes reader that records
an era's numeric changes. Offline: temporary manifests and a tiny synthetic export only.

    PYTHONPATH=backend python -m pytest backend/tests/test_patch_changes.py
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from bsdraft.data import balance_eras, patch_changes as pc
from bsdraft.models import serve as S

SHELLY, COLT, BULL, BROCK = 16000000, 16000001, 16000002, 16000003
NEW_BRAWLER = 16999999          # not in the catalog, not in the export


def _eras(tmp_path, current="2026-11-11"):
    path = tmp_path / "balance_eras.json"
    path.write_text(json.dumps(dict(version=1, current_era=current, eras=[
        dict(id="2026-09-16", effective_from="2026-09-16T00:00:00Z"),
        dict(id="2026-11-11", effective_from="2026-11-11T00:00:00Z"),
    ])))
    return path


def _changes(tmp_path, entries):
    path = tmp_path / "patch_changes.json"
    path.write_text(json.dumps(dict(version=1, eras=entries)))
    return path


def _ts(day):
    return balance_eras._timestamp(day + "T00:00:00Z")


@pytest.fixture
def manifests(tmp_path, monkeypatch):
    eras = _eras(tmp_path)
    changes = _changes(tmp_path, {"2026-11-11": {"changes": [
        dict(brawler_id=SHELLY, stat="damage", **{"from": 300, "to": 340}),
        dict(brawler_id=COLT, stat="reload", **{"from": 2000, "to": 1800}),
        dict(brawler_id=BULL, stat="health", **{"from": 5000, "to": 2000}),  # capped at -5 pts
    ]}})
    monkeypatch.setattr(balance_eras, "MANIFEST_PATH", eras)
    monkeypatch.setattr(pc, "MANIFEST_PATH", changes)
    return eras, changes


def test_power_index_reload_is_inverted_and_shift_is_capped():
    x = pc.power_index([pc.StatChange(SHELLY, "damage", 300, 340),
                        pc.StatChange(SHELLY, "health", 3000, 2700),
                        pc.StatChange(COLT, "reload", 2000, 1800)])
    assert x[SHELLY] == pytest.approx(math.log(340 / 300) + math.log(2700 / 3000))
    assert x[COLT] == pytest.approx(math.log(2000 / 1800)) and x[COLT] > 0
    assert pc.win_rate_shift(0.1) == pytest.approx(0.017451)
    assert pc.win_rate_shift(5.0) == pc.SHIFT_CAP and pc.win_rate_shift(-5.0) == -pc.SHIFT_CAP
    assert pc.logit_offset(-0.3) == pytest.approx(-pc.logit_offset(0.3))
    assert 1 / (1 + math.exp(-pc.logit_offset(0.1))) == pytest.approx(0.5 + 0.017451)


@pytest.mark.parametrize("bad", [
    dict(brawler_id=SHELLY, stat="super", **{"from": 1, "to": 2}),
    dict(brawler_id=NEW_BRAWLER, stat="damage", **{"from": 1, "to": 2}),
    dict(brawler_id=SHELLY, stat="damage", **{"from": 0, "to": 2}),
])
def test_malformed_entries_fail_loudly(tmp_path, bad):
    with pytest.raises(ValueError):
        pc.load(_changes(tmp_path, {"2026-11-11": {"changes": [bad]}}))


def test_offsets_only_bridge_one_era_with_a_listed_entry(tmp_path, manifests):
    eras, changes = manifests
    era, off = pc.offsets_for("2026-09-16", _ts("2026-09-16"))
    assert era == "2026-11-11" and set(off) == {SHELLY, COLT, BULL}
    assert off[BULL] == pytest.approx(pc.logit_offset(-1.0))           # the cap
    assert pc.offsets_for("2026-09-16", _ts("2026-09-17")) is None      # custom window
    assert pc.offsets_for("custom:1", 1) is None and pc.offsets_for("", 0) is None
    assert pc.offsets_for("2026-11-11", _ts("2026-11-11")) is None      # already current
    assert pc.offsets_for("2026-09-16", _ts("2026-09-16"), path=_changes(tmp_path, {})) is None
    # A reviewed empty entry keeps the model without shifting anyone.
    assert pc.offsets_for("2026-09-16", _ts("2026-09-16"),
                          path=_changes(tmp_path, {"2026-11-11": {"changes": []}})) == ("2026-11-11", {})


def _export(tmp_path, era_id, start_ts, ids=(SHELLY, COLT, BULL, BROCK)):
    """Synthetic partial-draft export with pinned vocab and era provenance."""
    rng = np.random.default_rng(1)
    nb, d, h, r = len(ids) + 1, 4, 5, 2                        # +1: the trained mask row
    arrays = {
        "_config": np.array(json.dumps({"mask_row": len(ids)})),
        "_analysis": np.array(json.dumps({"era_id": era_id, "start_ts": start_ts})),
        "_vocab_brawler_ids": np.array(ids, dtype=np.int64),
        "brawler.weight": rng.normal(size=(nb, d)).astype(np.float32),
        "map_emb.weight": rng.normal(size=(2, 2)).astype(np.float32),
        "mode_emb.weight": rng.normal(size=(2, 1)).astype(np.float32),
        "strength.0.weight": rng.normal(size=(h, d + 3)).astype(np.float32),
        "strength.0.bias": rng.normal(size=(h,)).astype(np.float32),
        "strength.3.weight": rng.normal(size=(1, h)).astype(np.float32),
        "strength.3.bias": rng.normal(size=(1,)).astype(np.float32),
        "counter_p.weight": rng.normal(size=(nb, r)).astype(np.float32),
        "counter_q.weight": rng.normal(size=(nb, r)).astype(np.float32),
    }
    path = tmp_path / f"winprob-{era_id}.npz"
    np.savez(path, **arrays)
    return path


def _logit(p):
    return math.log(p / (1 - p))


def test_previous_era_model_is_served_with_offsets_on_every_path(tmp_path, manifests):
    path = _export(tmp_path, "2026-09-16", _ts("2026-09-16"))
    assert not S.WinProbModel(path, validate_current_era=True).available    # strict mode unchanged
    raw = S.WinProbModel(path)                                             # no era check, no offsets
    m = S.WinProbModel(path, validate_current_era=True, allow_patch_adjusted=True)
    assert m.available and m.patch_adjusted_for == "2026-11-11"
    off = pc.offsets_for("2026-09-16", _ts("2026-09-16"))[1]
    boards = [([SHELLY, BROCK, NEW_BRAWLER], [COLT, BULL, BROCK]), ([BROCK], [SHELLY, COLT]),
              ([COLT, BULL], []), ([BROCK, NEW_BRAWLER], [BROCK])]
    for a, b in boards:
        want = _logit(raw.prob(a, b, 0, "gemGrab")) + sum(off.get(x, 0) for x in a) \
            - sum(off.get(x, 0) for x in b)
        got = m.prob(a, b, 0, "gemGrab")
        assert _logit(got) == pytest.approx(want, abs=1e-5)
        assert got + m.prob(b, a, 0, "gemGrab") == pytest.approx(1.0, abs=1e-6)   # antisymmetric
    teams_a, teams_b = [a for a, _ in boards], [b for _, b in boards]
    batch = m.prob_batch(teams_a, teams_b, 0, "gemGrab")
    assert m.prob_marginals(teams_a, teams_b, 0, "gemGrab") == [m.prob(a, b, 0, "gemGrab")
                                                                for a, b in boards]
    cross = m.prob_cross(teams_a, teams_b, 0, "gemGrab")
    assert np.allclose(np.diag(cross), batch, atol=1e-6)
    assert cross[0, 2] == pytest.approx(m.prob(teams_a[0], teams_b[2], 0, "gemGrab"), abs=1e-6)


def test_older_or_unlisted_models_are_still_refused(tmp_path, manifests, monkeypatch):
    old = _export(tmp_path, "2026-07-01", _ts("2026-07-01"))
    assert not S.WinProbModel(old, validate_current_era=True, allow_patch_adjusted=True).available
    prev = _export(tmp_path, "2026-09-16", _ts("2026-09-16"))
    monkeypatch.setattr(pc, "MANIFEST_PATH", _changes(tmp_path, {}))
    m = S.WinProbModel(prev, validate_current_era=True, allow_patch_adjusted=True)
    assert not m.available and m.patch_adjusted_for == ""
    current = _export(tmp_path, "2026-11-11", _ts("2026-11-11"))
    m = S.WinProbModel(current, validate_current_era=True, allow_patch_adjusted=True)
    assert m.available and m.patch_adjusted_for == "" and m._offset_rows is None


def test_seeded_entry_matches_the_evaluated_offsets():
    """The committed 2026-11-11 entry is the change set the pre-registered evaluation used."""
    x = pc.power_index(pc.load()["2026-11-11"])
    assert len(x) == 11
    assert pc.win_rate_shift(x[16000069]) == pytest.approx(0.17451 * math.log(6000 / 5500))  # Hank
    assert pc.win_rate_shift(x[16000073]) == pytest.approx(0.17451 * math.log(2000 / 1800))  # Chuck


@pytest.mark.parametrize("line,expected", [
    ("Health increased from 5,200 to 5,500.", ("health", 5200, 5500)),
    ("• Main Attack: Damage reduced from 1000 → 800", ("damage", 1000, 800)),
    ("- Main attack damage reduced from 420 ➡️ 380", ("damage", 420, 380)),
    ("Main Attack reload speed increased from 2000 → 1800", ("reload", 2000, 1800)),
    ("Reload time reduced from 1600 to 1400", ("reload", 1600, 1400)),
    ("Super damage increased from 1000 to 1100", None),
    ("Gadget - Fire Starters barrel health reduced from 1300 to 1000", None),
    ("Health scaling reduced from 750 to 500", None),
    ("Main Attack fire punch damage increased from 800 to 880", None),
    ("Health increased from 2000 to 5000", None),                   # rework-sized: left out
])
def test_stat_lines(line, expected):
    assert pc.parse_stat_line(line) == expected


def test_bullets_are_never_credited_to_the_previous_brawler():
    lines = [("Nerfs", True), ("Shelly", False), ("Health reduced from 3,600 to 3,400", False),
             ("Gadget - Clay Pigeons range reduced from 10 to 8", False),
             ("Main Attack damage increased from 300 to 320", False),
             ("Grey", False),                                       # a typo'd name: unknown
             ("Main Attack damage increased from 1160 to 1280", False),
             ("COLT - Buff", False), ("Main Attack: Damage increased from 360 → 380", False),
             ("Bug Fixes", True), ("Health increased from 1 to 2", False)]
    got = [(c["brawler_id"], c["stat"], c["from"], c["to"]) for c in pc.changes_from_lines(lines)]
    assert got == [(SHELLY, "health", 3600, 3400), (SHELLY, "damage", 300, 320),
                   (COLT, "damage", 360, 380)]


def test_era_writer_records_the_new_eras_numeric_changes(tmp_path, monkeypatch):
    from bsdraft.collect import patch_era as era
    from tests.test_patch_era import adjustment, block, inspect

    manifest = tmp_path / "balance_eras.json"
    manifest.write_text(json.dumps(dict(version=1, current_era="2026-11-11", eras=[
        dict(id="2026-11-11", effective_from="2026-11-11T00:00:00Z")])))
    info = inspect(manifest, adjustment("Maintenance - December 10"),
                   block("Maintenance - December 11", "⚖️ BALANCE CHANGES ⚖️", "Shelly",
                         "Main attack damage increased from 300 to 340", "Piper",
                         "Health increased from 2500 to 2800"))
    assert info["status"] == "propose" and info["proposed_era"] == "2026-12-11"
    monkeypatch.setattr(era.subprocess, "check_output", lambda cmd: b"")
    era._write(info, manifest, manifest.read_bytes(), tmp_path)
    written = pc.load(tmp_path / "patch_changes.json")
    assert list(written) == ["2026-12-11"]                       # only the new active era's block
    assert [(c.brawler_id, c.stat) for c in written["2026-12-11"]] == [
        (SHELLY, "damage"), (16000015, "health")]
    # A hand-corrected entry is never overwritten by a re-run.
    path = tmp_path / "patch_changes.json"
    doc = json.loads(path.read_text()); doc["eras"]["2026-12-11"]["changes"] = []
    path.write_text(json.dumps(doc))
    era._write_patch_changes(info, path)
    assert pc.load(path)["2026-12-11"] == []
