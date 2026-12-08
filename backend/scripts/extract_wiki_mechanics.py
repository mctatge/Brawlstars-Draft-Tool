"""Extract base mechanics for every catalog brawler from the Brawl Stars fandom wiki (offline only).

Scales the hand-made ``data/world/drafts/mechanics_10_brawlers.json`` to the whole catalog.  For
each brawler in ``data/reference/brawlers.json`` it fetches the wiki page through the MediaWiki
API, pins it by revision id and the SHA-256 of its wikitext, parses the ``{{Brawler Infobox}}``
template, and scales level-1 health and damage to Power 11 with the template's own formula
(``base + 10 * floor(base / 10)``).

Every value keeps the same provenance shape as the 10-brawler draft: ``source`` is ``infobox``,
``article_heuristic`` (a keyword read of the attack section) or ``ASSUMPTION``, and ``evidence``
quotes what it came from.  A field the page does not publish is ``null`` with source ``missing``;
nothing is invented.  The output is an ``unverified`` draft: the strict world-model loader
refuses it, and the experiments that read it (``world_mechanics_coldstart.py``) only use the
sourced numeric fields.

The raw API responses are cached (gitignored) so a re-run is reproducible offline and polite to
the wiki.

    PYTHONPATH=backend python backend/scripts/extract_wiki_mechanics.py \
      --out data/world/drafts/mechanics_all_brawlers.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from bsdraft.constants import REPO_ROOT

API = "https://brawlstars.fandom.com/api.php"
WIKI = "https://brawlstars.fandom.com/wiki/"
USER_AGENT = "bsdraft-research/0.1 (offline mechanics extractor)"
CATALOG = REPO_ROOT / "data" / "reference" / "brawlers.json"
DEFAULT_CACHE = REPO_ROOT / "data" / "processed" / "wiki-mechanics-cache"
UNITS_PER_TILE = 300.0          # same flagged assumption as the 10-brawler draft
BATCH = 40                      # titles per API request (MediaWiki allows 50)

# Catalog name -> wiki page title, where a plain title-case of the catalog name misses.
TITLE_OVERRIDES: Dict[str, str] = {
    "8-BIT": "8-Bit",
    "EL PRIMO": "El Primo",
    "MR. P": "Mr. P",
    "R-T": "R-T",
    "LARRY & LAWRIE": "Larry & Lawrie",
    "JAE-YONG": "Jae-Yong",
}

# Only wording that means "travels over cover".  "throws" is deliberately absent: Tara throws cards
# that fly straight (the 10-brawler draft's reviewed label is direct).
LOB_WORDS = ("lob", "over walls", "over obstacles", "over cover")
SPLASH = re.compile(r"(\d+(?:\.\d+)?)[- ]tiles?(?:-wide)? (?:splash|area|explosion|radius)")


# ---------------------------------------------------------------- wikitext parsing

def _split_top_level(body: str) -> List[str]:
    """Split a template body on '|' that is not nested inside {{ }} or [[ ]]."""
    parts, depth_t, depth_l, start, i = [], 0, 0, 0, 0
    while i < len(body):
        two = body[i:i + 2]
        if two == "{{":
            depth_t += 1; i += 2; continue
        if two == "}}":
            depth_t -= 1; i += 2; continue
        if two == "[[":
            depth_l += 1; i += 2; continue
        if two == "]]":
            depth_l -= 1; i += 2; continue
        if body[i] == "|" and depth_t == 0 and depth_l == 0:
            parts.append(body[start:i]); start = i + 1
        i += 1
    parts.append(body[start:])
    return parts


def infobox_params(wikitext: str, template: str = "Brawler Infobox") -> Optional[Dict[str, str]]:
    """The named parameters of the first ``{{<template>|...}}`` call, or None if absent.

    Falls back to any ``{{<Name> Infobox|`` call: brawlers with forms (Kaze, Chester) use a
    page-specific infobox template with the same parameter names.
    """
    m = re.search(r"\{\{\s*" + re.escape(template).replace(r"\ ", r"[ _]") + r"\s*\|", wikitext)
    if not m:
        m = re.search(r"\{\{\s*[\w .'&-]+ Infobox\s*\|", wikitext)
    if not m:
        return None
    depth, i = 0, m.start()
    while i < len(wikitext):
        if wikitext.startswith("{{", i):
            depth += 1; i += 2; continue
        if wikitext.startswith("}}", i):
            depth -= 1; i += 2
            if depth == 0:
                break
            continue
        i += 1
    body = wikitext[m.end():i - 2]
    params: Dict[str, str] = {}
    for part in _split_top_level(body):
        if "=" in part:
            key, value = part.split("=", 1)
            params[key.strip()] = value.strip()
    return params


_NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def first_number(raw: Optional[str]) -> Optional[float]:
    """Leading number of the first ``<br>``-separated variant (the base value), else None.

    ``"800 (Fast)<br>2400 (with Fast Forward)"`` -> 800.  Values that start with prose or a
    template (``"{{...}}"``) return None rather than a number pulled from the middle.
    """
    if raw is None:
        return None
    first = re.split(r"<br\s*/?>", raw, maxsplit=1)[0].strip()
    first = re.sub(r"<[^>]+>", "", first).strip()
    m = _NUM.match(first)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def power11(base: float) -> float:
    """Template:Brawler Infobox's Power-11 scaling: base + 10 * floor(base / 10)."""
    return float(base + 10 * math.floor(base / 10))


def attack_section(wikitext: str) -> str:
    m = re.search(r"==\s*Attack[^=]*==(.*?)(?:\n==[^=]|\Z)", wikitext, flags=re.S)
    return m.group(1) if m else ""


# ---------------------------------------------------------------- field building

def _field(value, source: str, evidence: str) -> dict:
    return {"value": value, "source": source, "evidence": evidence}


def _missing(name: str) -> dict:
    return _field(None, "missing", f"Infobox has no usable {name}.")


def build_brawler(entry: dict, page: dict) -> dict:
    """One brawler's draft record from its catalog entry and fetched page."""
    text = page["wikitext"]
    p = infobox_params(text) or {}
    fields: Dict[str, dict] = {}
    extra: Dict[str, dict] = {}

    # Multi-form brawlers number their keys (Health1, Attack1): the first form stands in.
    for key in ("Health", "Attack", "AttackLabel"):
        if key not in p and f"{key}1" in p:
            p[key] = p[f"{key}1"]
    hp = first_number(p.get("Health"))
    fields["max_health"] = (
        _field(power11(hp), "infobox",
               f"Health = {p.get('Health')} (level 1); Power 11 = base + 10*floor(base/10)")
        if hp is not None else _missing("Health"))

    ms = first_number(p.get("MovementSpeed"))
    fields["move_speed_world_per_second"] = (
        _field(round(ms / UNITS_PER_TILE, 4), "infobox",
               f"MovementSpeed = {ms:g} game units/s / assumed {UNITS_PER_TILE:g} units per tile")
        if ms is not None else _missing("MovementSpeed"))

    fields["collision_radius_world"] = _field(
        0.4, "ASSUMPTION", "No published value; same 0.4-tile placeholder as the 10-brawler draft.")

    atk: Dict[str, dict] = {}
    section = attack_section(text).lower()
    lob = next((w for w in LOB_WORDS if w in section), None)
    atk["kind"] = _field("lob" if lob else "direct", "article_heuristic",
                         f"attack section mentions '{lob.strip()}'" if lob
                         else "attack section has no lob/throw wording")

    # A distance-falloff attack (Piper) lists min and max damage as Attack/Attack2; schema v1 has
    # one number, so take the variant labelled "max", as the 10-brawler draft did.
    dmg_key = next((f"Attack{n}" for n in ("", "2", "3", "4")
                    if "max" in p.get(f"AttackLabel{n}", "").lower() and p.get(f"Attack{n}")), "Attack")
    dmg = first_number(p.get(dmg_key))
    atk["damage"] = (
        _field(power11(dmg), "infobox",
               f"{dmg_key} = {dmg:g} ({p.get('AttackLabel' + dmg_key[6:], 'Damage')}, level 1), scaled to Power 11")
        if dmg is not None else _missing("Attack"))

    bullets = first_number(p.get("AttackBullets"))
    atk["projectiles"] = (_field(int(bullets), "infobox", f"AttackBullets = {bullets:g}")
                          if bullets is not None
                          else _field(1, "ASSUMPTION", "No AttackBullets; one projectile assumed."))
    atk["ammo"] = _field(3, "ASSUMPTION", "Infobox has no ammo field; 3 is the standard bar.")

    reload_s = first_number(p.get("Reload"))
    atk["reload_seconds"] = (_field(reload_s, "infobox", f"Reload = {p.get('Reload')}")
                             if reload_s is not None else _missing("Reload"))
    atk["unload_seconds"] = _field(0.5, "ASSUMPTION", "No published attack duration; 0.5 s placeholder.")

    rng = first_number(p.get("AttackRange"))
    atk["range_world"] = (_field(rng, "infobox", f"AttackRange = {p.get('AttackRange')} tiles")
                          if rng is not None else _missing("AttackRange"))
    atk["min_range_world"] = _field(0.0, "ASSUMPTION", "No minimum range published; 0 assumed.")

    spd = first_number(p.get("AttackSpeed"))
    atk["projectile_speed_world_per_second"] = (
        _field(round(spd / UNITS_PER_TILE, 4), "infobox",
               f"AttackSpeed = {spd:g} game units/s / assumed {UNITS_PER_TILE:g} units per tile")
        if spd is not None else _missing("AttackSpeed"))

    width = first_number(p.get("AttackWidth"))
    atk["projectile_radius_world"] = (
        _field(round(width / 2.0, 4), "infobox", f"AttackWidth = {width:g} tiles, halved")
        if width is not None
        else _field(0.0, "ASSUMPTION", "No AttackWidth published; 0 = centre line."))
    splash = SPLASH.search(section)
    atk["splash_radius_world"] = (
        _field(float(splash.group(1)), "article_heuristic", f"attack section: '{splash.group(0)}'")
        if splash else _field(0.0, "article_heuristic", "attack section names no splash radius"))
    fields["attack"] = atk

    # Extra, non-schema features: kept for offline experiments, never for the world schema.
    for key, name in (("AttackSpread", "attack_spread_deg"), ("AttackSuperCharge", "attack_super_charge_pct"),
                      ("AttackCooldown", "attack_cooldown_seconds"),
                      ("SuperRange", "super_range_tiles"), ("SuperBullets", "super_projectiles")):
        v = first_number(p.get(key))
        extra[name] = _field(v, "infobox", f"{key} = {p.get(key)}") if v is not None else _missing(key)
    sup = first_number(p.get("Super"))
    extra["super_damage"] = (_field(power11(sup), "infobox", f"Super = {sup:g} (level 1), scaled to Power 11")
                             if sup is not None else _missing("Super"))
    extra["infobox_class"] = (_field(p["Class"].strip(), "infobox", f"Class = {p['Class'].strip()}")
                              if p.get("Class") else _missing("Class"))

    assumptions = sorted(
        [k for k, f in fields.items() if isinstance(f, dict) and f.get("source") == "ASSUMPTION"]
        + [f"attack.{k}" for k, f in atk.items() if f.get("source") == "ASSUMPTION"])
    missing = sorted(
        [k for k, f in fields.items() if isinstance(f, dict) and f.get("source") == "missing"]
        + [f"attack.{k}" for k, f in atk.items() if f.get("source") == "missing"])
    return {
        "brawler_id": entry["id"],
        "name": page["title"],
        "wiki_page": f"{WIKI}{urllib.parse.quote(page['title'].replace(' ', '_'))}?oldid={page['revid']}",
        "fields": fields,
        "extra": extra,
        "assumptions": assumptions,
        "missing": missing,
        "has_infobox": bool(p),
    }


# ---------------------------------------------------------------- fetching

def wiki_title(catalog_name: str) -> str:
    upper = catalog_name.upper()
    if upper in TITLE_OVERRIDES:
        return TITLE_OVERRIDES[upper]
    return " ".join(w[:1].upper() + w[1:].lower() for w in catalog_name.split(" "))


def _get(params: dict) -> dict:
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_pages(titles: Iterable[str], cache_dir: Path, *, refresh: bool = False,
                pause: float = 1.0) -> Dict[str, dict]:
    """title -> {title, revid, timestamp, wikitext}; requested titles are keys (redirects resolved)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    titles = list(dict.fromkeys(titles))
    out: Dict[str, dict] = {}
    todo = []
    for t in titles:
        f = cache_dir / (hashlib.sha1(t.encode()).hexdigest() + ".json")
        if f.exists() and not refresh:
            out[t] = json.loads(f.read_text())
        else:
            todo.append(t)
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        data = _get({"action": "query", "prop": "revisions", "titles": "|".join(chunk),
                     "rvprop": "content|ids|timestamp", "rvslots": "main", "redirects": 1,
                     "format": "json", "formatversion": 2})
        q = data.get("query", {})
        alias = {t: t for t in chunk}
        for n in q.get("normalized", []):
            alias = {k: (n["to"] if v == n["from"] else v) for k, v in alias.items()}
        for r in q.get("redirects", []):
            alias = {k: (r["to"] if v == r["from"] else v) for k, v in alias.items()}
        by_title = {pg["title"]: pg for pg in q.get("pages", [])}
        for t in chunk:
            pg = by_title.get(alias[t])
            if not pg or pg.get("missing") or not pg.get("revisions"):
                continue
            rev = pg["revisions"][0]
            rec = {"title": pg["title"], "revid": rev["revid"], "timestamp": rev["timestamp"],
                   "wikitext": rev["slots"]["main"]["content"]}
            (cache_dir / (hashlib.sha1(t.encode()).hexdigest() + ".json")).write_text(json.dumps(rec))
            out[t] = rec
        if i + BATCH < len(todo):
            time.sleep(pause)
    return out


def extract(catalog: List[dict], pages: Dict[str, dict]) -> Tuple[List[dict], List[dict], List[str]]:
    brawlers, sources, unresolved = [], [], []
    for entry in sorted(catalog, key=lambda e: e["id"]):
        title = wiki_title(entry["name"])
        page = pages.get(title)
        if page is None:
            unresolved.append(f"{entry['name']} (tried '{title}')")
            continue
        rec = build_brawler(entry, page)
        if not rec["has_infobox"]:
            unresolved.append(f"{entry['name']} (page '{page['title']}' has no Brawler Infobox)")
            continue
        brawlers.append(rec)
        sources.append({
            "title": page["title"], "uri": rec["wiki_page"], "revid": page["revid"],
            "revision_timestamp": page["timestamp"],
            "wikitext_sha256": hashlib.sha256(page["wikitext"].encode("utf-8")).hexdigest(),
        })
    return brawlers, sources, unresolved


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "world" / "drafts" / "mechanics_all_brawlers.json")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--refresh", action="store_true", help="ignore the cache and refetch every page")
    args = ap.parse_args(argv)

    catalog = [b for b in json.loads(CATALOG.read_text())["list"] if b.get("released", True)]
    pages = fetch_pages((wiki_title(b["name"]) for b in catalog), args.cache_dir, refresh=args.refresh)
    brawlers, sources, unresolved = extract(catalog, pages)
    payload = {
        "status": "unverified draft: machine-extracted, never reviewed; the strict world-model loader rejects it",
        "power_level": 11,
        "world_unit": "1 tile = 1 map cell",
        "units_per_tile_assumed": UNITS_PER_TILE,
        "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scope": "Base attack, body, and a few super/extra numbers. Gadgets, star powers, gears and "
                 "hypercharges are outside schema v1.",
        "method": "backend/scripts/extract_wiki_mechanics.py: Brawler Infobox level-1 values scaled with "
                  "the template's Power-11 formula; attack kind from a keyword heuristic on the attack section.",
        "coverage": {"catalog": len(catalog), "extracted": len(brawlers), "unresolved": unresolved},
        "source_pages": sources,
        "brawlers": brawlers,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(brawlers)}/{len(catalog)} brawlers -> {args.out}")
    for u in unresolved:
        print("  unresolved:", u)
    return 0


if __name__ == "__main__":
    sys.exit(main())
