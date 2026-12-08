"""Contracts for the wiki mechanics extractor and its all-brawler draft (offline; no network)."""
from __future__ import annotations

import importlib.util
import json

import numpy as np
import pytest

from bsdraft.constants import REFERENCE_DIR, REPO_ROOT

DRAFTS = REPO_ROOT / "data" / "world" / "drafts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "backend" / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


X = _load("extract_wiki_mechanics")
C = _load("world_mechanics_coldstart")

SHELLY = (
    "{{Protection}}{{Brawler Infobox|Class = Damage Dealer|MovementSpeed = 800 (Fast)<br>2400 "
    "(with Fast Forward)|Health = 3900|AttackRange = 7.67 (Long)<br>10 (with Clay Pigeons)|"
    "Reload = 1.5 seconds (Normal)|AttackBullets = 5|AttackLabel = Damage per shell|Attack = 340|"
    "AttackSpeed=3100<br>4300|AttackSpread=27°|Super = 360|Note = [[Colt|a link]] {{Nested|x=1}}}}\n"
    "==Attack: Buckshot==\nShelly fires a burst of shotgun pellets.\n==Super==\n"
)


def _flat(fields, pre=""):
    for k, v in fields.items():
        if "value" in v:
            yield pre + k, v
        else:
            yield from _flat(v, pre + k + ".")


def test_infobox_parser_ignores_nested_pipes():
    p = X.infobox_params(SHELLY)
    assert p["Health"] == "3900"
    assert p["Note"].startswith("[[Colt|a link]]")
    assert "x" not in p


def test_infobox_parser_accepts_page_specific_templates():
    p = X.infobox_params("{{Kaze Infobox|Health1 = 4100|Attack1 = 750}}")
    assert p == {"Health1": "4100", "Attack1": "750"}


@pytest.mark.parametrize("raw, want", [
    ("800 (Fast)<br>2400 (with Fast Forward)", 800.0),
    ("1.5 seconds (Normal)", 1.5),
    ("1,200", 1200.0),
    ("{{Template}} 5", None),
    ("", None),
    (None, None),
])
def test_first_number_takes_the_base_variant_only(raw, want):
    assert X.first_number(raw) == want


def test_power11_matches_the_infobox_template():
    assert X.power11(3900) == 7800.0
    assert X.power11(345) == 345 + 340


def test_build_brawler_labels_every_value():
    rec = X.build_brawler({"id": 16000000}, {"title": "Shelly", "revid": 1, "timestamp": "", "wikitext": SHELLY})
    f = dict(_flat(rec["fields"]))
    assert f["max_health"]["value"] == 7800.0 and f["max_health"]["source"] == "infobox"
    assert f["attack.damage"]["value"] == 680.0
    assert f["attack.kind"]["value"] == "direct"
    assert all(v["source"] in {"infobox", "article_heuristic", "ASSUMPTION", "missing"} for v in f.values())
    assert "attack.ammo" in rec["assumptions"]


def test_falloff_attack_takes_the_max_damage_variant():
    text = "{{Brawler Infobox|Health=3000|AttackLabel=Damage at min. range|Attack=360|AttackLabel2=Damage at max. range|Attack2=1800}}"
    rec = X.build_brawler({"id": 1}, {"title": "P", "revid": 1, "timestamp": "", "wikitext": text})
    assert rec["fields"]["attack"]["damage"]["value"] == X.power11(1800)


def test_throws_is_not_read_as_a_lob():
    text = "{{Brawler Infobox|Health=1}}\n==Attack: Cards==\nTara throws three tarot cards.\n==Super==\n"
    rec = X.build_brawler({"id": 1}, {"title": "T", "revid": 1, "timestamp": "", "wikitext": text})
    assert rec["fields"]["attack"]["kind"]["value"] == "direct"


# ---------------------------------------------------------------- the committed draft

@pytest.fixture(scope="module")
def all_draft() -> dict:
    return json.loads((DRAFTS / "mechanics_all_brawlers.json").read_text())


def test_all_brawler_draft_covers_the_released_catalog(all_draft):
    released = {b["id"] for b in json.loads((REFERENCE_DIR / "brawlers.json").read_text())["list"]
                if b.get("released", True)}
    got = {b["brawler_id"] for b in all_draft["brawlers"]}
    assert got <= released
    assert len(got) >= 0.95 * len(released)
    assert all_draft["status"].startswith("unverified")
    assert len(all_draft["source_pages"]) == len(all_draft["brawlers"])
    assert all(len(s["wikitext_sha256"]) == 64 for s in all_draft["source_pages"])


def test_all_brawler_draft_agrees_with_the_hand_sourced_ten(all_draft):
    ten = json.loads((DRAFTS / "mechanics_10_brawlers.json").read_text())
    by_id = {b["brawler_id"]: dict(_flat(b["fields"])) for b in all_draft["brawlers"]}
    for b in ten["brawlers"]:
        for key, v in _flat(b["fields"]):
            if v["source"] == "infobox":
                assert by_id[b["brawler_id"]][key]["value"] == v["value"], (b["name"], key)


def test_ridge_loo_recovers_a_linear_map():
    rng = np.random.default_rng(0)
    X_ = rng.normal(size=(80, 5))
    B = rng.normal(size=(5, 3))
    Y = X_ @ B + 0.01 * rng.normal(size=(80, 3))
    pred, alpha = C.ridge_loo(X_[1:], Y[1:], X_[0])
    assert np.allclose(pred, Y[0], atol=0.1)
    assert alpha <= 1.0


def test_nll_matches_log_loss():
    logit = np.array([-2.0, 0.0, 3.0])
    y = np.array([0.0, 1.0, 1.0])
    p = 1 / (1 + np.exp(-logit))
    want = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    assert np.allclose(C.nll(logit, y), want)
