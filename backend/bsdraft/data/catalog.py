"""Watch the live brawler catalog and diff it against the committed snapshot.

The reference catalog in ``data/reference/*.json`` is a *committed static snapshot*: it defines
the model's brawler vocabulary (the embedding index), the UI's pickable lists, and — through
each brawler's class — the composition/game-plan reasoning. Anything the catalog doesn't know
about is invisible to the tool, and a brand-new brawler silently encodes to embedding index 0.

This module is the **structured** half of the new-content watch, complementing the prose half in
:mod:`bsdraft.collect.patchnotes`:

  * here — ids, names, and descriptions straight from the keyless catalog API: new/removed/renamed
    **brawlers**, their **star powers** and **gadgets**, plus **class/rarity** changes (which move
    composition reasoning). Exact, machine-checkable, no parsing of English.
  * patchnotes — everything the catalog does NOT expose: **gears, hypercharges, buffies** and the
    actual balance numbers. Verified: ``/v1/{gadgets,starpowers,gears}`` are 404 and brawler
    records carry no gears/hypercharge/buffies field, so the release notes are the only source
    for those. (Buffies do show up per-player on the roster as owned/not-owned flags; the curated
    cumulative availability policy in ``data/reference/buffies.json`` supplies the missing
    existence half used by ``engine/mastery.py``.)

Source hosts: ``api.brawlify.com`` began bot-blocking automated requests (HTTP 403 "Security
Check") — ``api.brawlapi.com`` serves the identical payload and is tried first, with the
brawlify host kept as a fallback in case that flips back.

Stdlib + httpx only (no torch/pandas), so it is safe on every dependency tier.

    PYTHONPATH=backend python -m bsdraft.data.catalog             # human diff vs the snapshot
    PYTHONPATH=backend python -m bsdraft.data.catalog --json      # machine-readable (CI)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import httpx

from bsdraft.constants import BRAWLER_CLASSES, REFERENCE_DIR

# Ordered by preference: the brawlify host now 403s behind bot protection, but keep it as a
# fallback so a flip back (or an outage on the primary) doesn't break the watch.
CATALOG_HOSTS = ("https://api.brawlapi.com", "https://api.brawlify.com")
_UA = "bsdraft-catalog/1.0 (Brawl Stars draft tool)"

# Accessory kinds nested inside a brawler record. Gears/hypercharges/buffies are deliberately
# absent — the API does not expose them (see the module docstring).
ACCESSORY_FIELDS = (("starPowers", "star power"), ("gadgets", "gadget"))


# --------------------------------------------------------------------------- data

@dataclass
class AccessoryChange:
    kind: str            # "star power" | "gadget"
    change: str          # "added" | "removed" | "renamed" | "description" | "moved" | "availability"
    accessory_id: int
    brawler: str
    name: str
    old_name: str = ""   # only for "renamed"
    old_description: str = ""   # only for "description"
    new_description: str = ""   # only for "description"
    detail: str = ""     # change in owner, kind or availability
    new_status: str = ""  # for availability changes


@dataclass
class BrawlerChange:
    change: str          # "added" | "removed" | "renamed" | "class" | "rarity" | "availability"
    brawler_id: int
    name: str
    detail: str = ""     # e.g. "Damage Dealer -> Assassin"
    old_value: str = ""  # for renamed/class/rarity — the previous value
    new_value: str = ""  # …and the new one, so safety rules don't parse `detail`


@dataclass
class CatalogDiff:
    n_before: int
    n_after: int
    brawler_changes: List[BrawlerChange] = field(default_factory=list)
    accessory_changes: List[AccessoryChange] = field(default_factory=list)
    # Repairs applied to the live payload before it was diffed (see carry_forward_classes).
    # Informational only: they never count as changes and never gate a merge.
    repairs: List[str] = field(default_factory=list)
    unclassified: List[str] = field(default_factory=list)  # unresolved even after notes/overrides

    # --- convenience views -------------------------------------------------
    def _b(self, kind: str) -> List[BrawlerChange]:
        return [c for c in self.brawler_changes if c.change == kind]

    def _a(self, kind: str) -> List[AccessoryChange]:
        return [c for c in self.accessory_changes if c.change == kind]

    @property
    def new_brawlers(self) -> List[BrawlerChange]:
        return self._b("added")

    @property
    def removed_brawlers(self) -> List[BrawlerChange]:
        return self._b("removed")

    @property
    def changed(self) -> bool:
        return bool(self.brawler_changes or self.accessory_changes)

    @property
    def destructive(self) -> List[str]:
        """Only additions and explicit releases can land without a person verifying the source.

        A single stale rename or description can undo a reviewed kit, even if the roster
        count is unchanged. A removed brawler already accounts for its absent accessories.
        """
        why: List[str] = []
        if self.unclassified:
            why.append("No verified class for " + ", ".join(self.unclassified))
        if self.n_after < self.n_before:
            why.append(f"upstream catalog shrank ({self.n_before} -> {self.n_after} brawlers)")
        for c in self.removed_brawlers:
            why.append(f"brawler absent upstream: {c.name} (#{c.brawler_id})")
        for c in self._a("removed"):
            why.append(f"{c.kind} absent upstream: {c.brawler} — {c.name}")
        for c in self._a("moved"):
            why.append(f"accessory moved: {c.name} ({c.detail})")
        for c in self._a("availability"):
            if c.new_status != "released":
                why.append(f"{c.kind} release status changed: {c.brawler} — {c.name} ({c.detail})")
        for c in self._b("class"):
            if c.old_value and c.new_value in ("", "Unknown"):
                why.append(f"class lost: {c.name} ({c.old_value} -> {c.new_value or 'missing'})")
        for c in self._b("availability"):
            if c.new_value != "released":
                why.append(f"release status changed: {c.name} ({c.detail})")
        kit_edits = {c.accessory_id for c in self.accessory_changes
                     if c.change in ("renamed", "description")}
        if kit_edits:
            why.append(f"{len(kit_edits)} existing accessories changed — verify the source against the current game")
        edits = len(self._b("renamed")) + len(self._b("class")) + len(self._b("rarity"))
        if edits:
            why.append(f"{edits} edits to existing brawlers — verify names, classes and rarities")
        return why

    @property
    def safe_to_automerge(self) -> bool:
        return self.changed and not self.destructive

    @property
    def fingerprint(self) -> str:
        """Stable across host, list order and class repairs. Include actual kit text."""
        changes = [asdict(c) for c in self.brawler_changes + self.accessory_changes]
        return hashlib.sha256(json.dumps(changes, sort_keys=True).encode()).hexdigest()[:24]

    def summary(self) -> str:
        if not self.changed:
            return "\n".join([f"catalog unchanged ({self.n_after} brawlers) — snapshot is current"]
                             + [f"  repaired: {note}" for note in self.repairs])
        lines = [f"catalog changed: {self.n_before} -> {self.n_after} brawlers"]
        for label, items in (
            ("NEW brawler(s)", self.new_brawlers),
            ("MISSING upstream", self.removed_brawlers),
            ("renamed", self._b("renamed")),
            ("class change", self._b("class")),
            ("release status", self._b("availability")),
            ("rarity change", self._b("rarity")),
        ):
            for c in items:
                suffix = f"  [{c.detail}]" if c.detail else ""
                lines.append(f"  {label}: {c.name} (#{c.brawler_id}){suffix}")
        for c in self.accessory_changes:
            if c.change == "renamed":
                lines.append(f"  {c.kind} renamed: {c.brawler} — {c.old_name!r} -> {c.name!r}")
            elif c.change == "description":
                lines.append(f"  {c.kind} description updated: {c.brawler} — {c.name}")
            else:
                lines.append(f"  {c.kind} {c.change}: {c.brawler} — {c.name}")
        for note in self.repairs:
            lines.append(f"  repaired: {note}")
        if self.destructive:
            lines.append("  ⚠ DESTRUCTIVE — needs review: " + "; ".join(self.destructive))
        return "\n".join(lines)


# --------------------------------------------------------------------------- fetch / validate

def validate(payload: dict, label: str) -> List[dict]:
    """Make sure a payload looks like a real catalog before it is trusted to overwrite a good
    local snapshot. Raises ValueError on anything suspicious (wrong URL, HTML error page, empty
    list, malformed items) so a bad fetch never clobbers working data."""
    if not isinstance(payload, dict) or not isinstance(payload.get("list"), list):
        raise ValueError(f"{label}: response has no 'list' array — wrong URL or the API changed?")
    items = payload["list"]
    if not items:
        raise ValueError(f"{label}: 'list' is empty — refusing to overwrite local data")
    bad = [x for x in items
           if not isinstance(x, dict) or type(x.get("id")) is not int
           or not isinstance(x.get("name"), str) or not x["name"].strip()]
    if bad:
        raise ValueError(f"{label}: {len(bad)} item(s) missing an integer id/name — refusing to overwrite")
    if label == "brawlers":
        if len({b["id"] for b in items}) != len(items) or len(
                {b["name"].strip().casefold() for b in items}) != len(items):
            raise ValueError("duplicate brawler id or name")
        for b in items:
            for key in ("class", "rarity"):
                if b.get(key) is not None and not isinstance(b[key], dict):
                    raise ValueError(f"{b['name']}: invalid {key}")
            for key, kind in ACCESSORY_FIELDS:
                accessories = b.get(key, [])
                if not isinstance(accessories, list):
                    raise ValueError(f"{b['name']}: invalid {kind} list")
                if accessories:
                    validate({"list": accessories}, kind)
    if label in ("brawlers", "star power", "gadget"):
        for item in items:
            if "released" in item and type(item["released"]) is not bool:
                raise ValueError(f"{label}: expected a boolean release status")
            if item.get("description") is not None and not isinstance(item["description"], str):
                raise ValueError(f"{label}: invalid description")
    return items


def dedupe_accessories(payload: dict, label: str = "brawlers") -> List[str]:
    """Strip accessories the catalog serves under more than one brawler, in place.

    Accessory ids are Supercell-assigned and belong to exactly one brawler, but the live API has
    served the same gadget under two (Bolt carrying Brock's "Rocket Laces"/"Rocket Fuel",
    2026-08). A duplicated id corrupts everything keyed off a brawler's kit — loadout effect
    classification, itemstats ownership inference, mastery build scores — so it must never reach
    the snapshot.

    Resolution: the accessory's own description names its owner ("Brock jumps to targeted
    area…"), so a duplicate whose description names exactly one claimant is kept there and
    stripped from the rest. Anything the descriptions can't disambiguate raises ValueError —
    refusing to overwrite a good snapshot beats guessing. Returns notes of what was stripped,
    for the caller to log."""
    claims: Dict[int, List[Tuple[dict, dict]]] = {}
    for b in (payload.get("list") or []):
        for fieldname, _kind in ACCESSORY_FIELDS:
            for a in (b.get(fieldname) or []):
                if isinstance(a, dict) and isinstance(a.get("id"), int):
                    claims.setdefault(a["id"], []).append((b, a))
    notes: List[str] = []
    for aid, claimants in sorted(claims.items()):
        if len(claimants) < 2:
            continue
        desc = next((a.get("description") for _, a in claimants if a.get("description")), "") or ""
        named = [(b, a) for b, a in claimants
                 if b.get("name") and re.search(rf"\b{re.escape(b['name'])}\b", desc)]
        if len(named) != 1:
            owners = ", ".join(sorted({b.get("name", "?") for b, _ in claimants}))
            raise ValueError(
                f"{label}: accessory {claimants[0][1].get('name', '?')!r} (#{aid}) is claimed by "
                f"{owners} and its description does not single out an owner — refusing to trust "
                f"this payload")
        owner = named[0][0]
        for b, a in claimants:
            if b is owner:
                continue
            for fieldname, kind in ACCESSORY_FIELDS:
                if a in (b.get(fieldname) or []):
                    b[fieldname].remove(a)
                    notes.append(f"stripped {kind} {a.get('name', '?')!r} (#{aid}) from "
                                 f"{b.get('name', '?')} — description names "
                                 f"{owner.get('name', '?')}")
    return notes


UNKNOWN_CLASS = {"id": 0, "name": "Unknown"}  # the catalog's own tag for "not classified yet"


def carry_forward_classes(before: List[dict], payload: dict) -> List[str]:
    """Keep the committed class wherever the live payload's ``class.name`` is not a real class,
    in place. Returns notes of what was replaced, for the caller to log / render.

    Upstream changed schema in September 2026 (seen 2026-09-26): ``class.name`` now carries
    per-brawler playstyle text ("Counter Tanks And Assassins With Burst Damage.") and ``class.id``
    became a per-brawler number, so neither field names a class any more. Written raw, that payload
    makes :func:`bsdraft.data.reference._resolve_class` drop nearly every brawler to
    UNCLASSIFIED — silently breaking class synergy in the model, roles and composition logic.

    So only a value in ``BRAWLER_CLASSES`` is trusted (a genuine reclassification still shows up
    in the diff). Anything else — playstyle text, ``Unknown``, empty, missing — keeps the snapshot's
    class object verbatim for a brawler the snapshot already has, and becomes the catalog's own
    ``Unknown`` tag for a brand-new one, which :func:`resolve_classes_from_notes` and
    ``class_overrides.json`` then fill. Either way a refresh can add brawlers without touching an
    existing class."""
    known = {b["id"]: b for b in before if isinstance(b, dict) and isinstance(b.get("id"), int)}
    carried: List[str] = []
    notes: List[str] = []
    for b in payload.get("list") or []:
        if not isinstance(b, dict) or _class_of(b) in BRAWLER_CLASSES:
            continue
        upstream = _class_of(b)
        prev = known.get(b.get("id"))
        if prev is not None:
            b["class"] = copy.deepcopy(prev.get("class") or UNKNOWN_CLASS)
            if upstream != _class_of(b):
                carried.append(upstream)
        else:
            b["class"] = dict(UNKNOWN_CLASS)
            if upstream and upstream != UNKNOWN_CLASS["name"]:
                notes.append(f"new brawler {b.get('name', '?')} (#{b.get('id')}): upstream class "
                             f"{upstream!r} is not a class — tagged Unknown")
    if carried:
        notes.insert(0, f"kept the committed class for {len(carried)} brawler(s) whose upstream "
                        f"class is not a class (e.g. {carried[0]!r})")
    return notes


def refresh_accessory_details(current_payload: dict, live_payload: dict) -> List[str]:
    """Update known brawlers' accessory details from a validated live payload, in place.

    This deliberately preserves the current brawler list and accessory membership: a catalog
    refresh that adds brawlers or removes accessories can change model vocabulary or user-facing
    choices and needs a separate rollout. Existing accessory ids are stable, so their name/path,
    description, image, release flag, and catalog version can be refreshed safely. Returns one
    human-readable note per changed accessory.
    """
    live_brawlers = {
        b.get("id"): b for b in (live_payload.get("list") or [])
        if isinstance(b, dict) and isinstance(b.get("id"), int)
    }
    notes: List[str] = []
    detail_fields = ("name", "path", "version", "description", "descriptionHtml",
                     "imageUrl", "released")
    for current_brawler in current_payload.get("list") or []:
        if not isinstance(current_brawler, dict):
            continue
        live_brawler = live_brawlers.get(current_brawler.get("id"))
        if live_brawler is None:
            continue
        bname = current_brawler.get("name", str(current_brawler.get("id")))
        for fieldname, kind in ACCESSORY_FIELDS:
            live_items = {
                a.get("id"): a for a in (live_brawler.get(fieldname) or [])
                if isinstance(a, dict) and isinstance(a.get("id"), int)
            }
            for current_item in current_brawler.get(fieldname) or []:
                if not isinstance(current_item, dict):
                    continue
                live_item = live_items.get(current_item.get("id"))
                if live_item is None:
                    continue
                changed = []
                for key in detail_fields:
                    if key in live_item and current_item.get(key) != live_item[key]:
                        current_item[key] = live_item[key]
                        changed.append(key)
                if changed:
                    notes.append(f"updated {kind} {live_item.get('name', current_item.get('id'))!r} "
                                 f"(#{current_item.get('id')}) on {bname}: {', '.join(changed)}")
    return notes


def fetch_catalog(path: str, hosts: Iterable[str] = CATALOG_HOSTS,
                  timeout: float = 30.0, url: Optional[str] = None) -> Tuple[dict, str]:
    """GET ``/v1/<path>`` from the first host that returns a valid catalog, or exactly ``url``
    when given (an explicit override is used verbatim — never rewritten into another path).
    Returns ``(payload, source_url)``. Raises the last error if every candidate fails — a
    bot-block serves HTML under a 200/403, so the JSON decode, :func:`validate` and (for
    brawler catalogs) :func:`dedupe_accessories` are part of the liveness check, not just the
    status code. Every writer of ``brawlers.json`` fetches through here, so a duplicated
    accessory is repaired (or rejected) before it can reach the snapshot."""
    last: Optional[Exception] = None
    candidates = [url] if url else [f"{h}/v1/{path}" for h in hosts]
    for url in candidates:
        try:
            with httpx.Client(follow_redirects=True, timeout=timeout,
                              headers={"User-Agent": _UA}) as client:
                resp = client.get(url)
            resp.raise_for_status()
            payload = resp.json()
            validate(payload, path)
            if path == "brawlers":
                for note in dedupe_accessories(payload, path):
                    print(f"catalog: {note}", file=sys.stderr)
            return payload, url
        except (httpx.HTTPError, ValueError, json.JSONDecodeError) as e:
            last = e
            continue
    raise ValueError(f"no source served a valid {path} catalog ({', '.join(candidates)}): {last}")


def load_snapshot(path: Path) -> List[dict]:
    """The committed snapshot's ``list``, or [] when absent/unreadable (first run)."""
    if not path.exists():
        return []
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh).get("list", [])
    except (json.JSONDecodeError, OSError):
        return []


# --------------------------------------------------------------------------- diff

def _class_of(b: dict) -> str:
    return (b.get("class") or {}).get("name") or ""


def _rarity_of(b: dict) -> str:
    return (b.get("rarity") or {}).get("name") or ""


def _accessories(brawlers: Iterable[dict]) -> Dict[int, Tuple[str, dict, dict]]:
    """Accessory id -> (kind, owning brawler, accessory). Compare ownership by id."""
    out = {}
    for b in brawlers:
        for fieldname, kind in ACCESSORY_FIELDS:
            for a in b.get(fieldname) or []:
                if a["id"] in out:
                    raise ValueError(f"duplicate accessory id {a['id']}")
                out[a["id"]] = (kind, b, a)
    return out


def _status(record: dict) -> str:
    if "released" not in record:
        return "missing"
    return "released" if record["released"] else "unreleased"


def diff_catalogs(before: List[dict], after: List[dict]) -> CatalogDiff:
    """Compare two brawler catalogs by id. Ids are stable (Supercell assigns them), so an id
    present on one side only is a genuine add/remove, while a differing name/class/rarity on the
    same id is a rename/reclassification."""
    ob = {b["id"]: b for b in before if isinstance(b.get("id"), int)}
    nb = {b["id"]: b for b in after if isinstance(b.get("id"), int)}

    changes: List[BrawlerChange] = []
    for bid in sorted(set(nb) - set(ob)):
        changes.append(BrawlerChange("added", bid, nb[bid].get("name", str(bid)),
                                     detail=" / ".join(x for x in (_rarity_of(nb[bid]),
                                                                   _class_of(nb[bid])) if x)))
    for bid in sorted(set(ob) - set(nb)):
        changes.append(BrawlerChange("removed", bid, ob[bid].get("name", str(bid))))
    for bid in sorted(set(ob) & set(nb)):
        o, n = ob[bid], nb[bid]
        if o.get("name") != n.get("name"):
            changes.append(BrawlerChange("renamed", bid, n.get("name", ""),
                                         detail=f"{o.get('name')} -> {n.get('name')}",
                                         old_value=o.get("name", ""), new_value=n.get("name", "")))
        old_status, new_status = _status(o), _status(n)
        if old_status != new_status:
            changes.append(BrawlerChange("availability", bid, n.get("name", ""),
                                         detail=f"{old_status} -> {new_status}",
                                         old_value=old_status, new_value=new_status))
        if _class_of(o) != _class_of(n):
            changes.append(BrawlerChange("class", bid, n.get("name", ""),
                                         detail=f"{_class_of(o) or '?'} -> {_class_of(n) or '?'}",
                                         old_value=_class_of(o), new_value=_class_of(n)))
        if _rarity_of(o) != _rarity_of(n):
            changes.append(BrawlerChange("rarity", bid, n.get("name", ""),
                                         detail=f"{_rarity_of(o) or '?'} -> {_rarity_of(n) or '?'}",
                                         old_value=_rarity_of(o), new_value=_rarity_of(n)))

    oa, na = _accessories(before), _accessories(after)
    acc: List[AccessoryChange] = []
    for aid in sorted(set(na) - set(oa)):
        kind, owner, item = na[aid]
        acc.append(AccessoryChange(kind, "added", aid, owner["name"], item["name"]))
    for aid in sorted(set(oa) - set(na)):
        kind, owner, item = oa[aid]
        if owner["id"] in nb:  # Absent owners are already reported. Highlight independent losses.
            acc.append(AccessoryChange(kind, "removed", aid, owner["name"], item["name"]))
    for aid in sorted(set(oa) & set(na)):
        old_kind, old_owner, old = oa[aid]
        kind, owner, item = na[aid]
        bname, aname = owner["name"], item["name"]
        if old_owner["id"] != owner["id"] or old_kind != kind:
            acc.append(AccessoryChange(kind, "moved", aid, bname, aname,
                                       detail=f"{old_owner['name']} {old_kind} -> {bname} {kind}"))
        if old["name"] != aname:
            acc.append(AccessoryChange(kind, "renamed", aid, bname, aname, old_name=old["name"]))
        if (old.get("description") or "") != (item.get("description") or ""):
            acc.append(AccessoryChange(kind, "description", aid, bname, aname,
                                       old_description=old.get("description") or "",
                                       new_description=item.get("description") or ""))
        if _status(old) != _status(item):
            acc.append(AccessoryChange(kind, "availability", aid, bname, aname,
                                       detail=f"{_status(old)} -> {_status(item)}", new_status=_status(item)))

    return CatalogDiff(n_before=len(ob), n_after=len(nb),
                       brawler_changes=changes, accessory_changes=acc)


def diff_against_snapshot(hosts: Iterable[str] = CATALOG_HOSTS
                          ) -> Tuple[CatalogDiff, dict, str]:
    """Fetch the live brawler catalog and diff it against the committed snapshot. Returns
    ``(diff, live_payload, source_url)`` — the payload is handed back so a caller can write it
    without re-fetching (and thus without risking a different payload than the one diffed).
    Upstream classes that aren't classes are repaired first (:func:`carry_forward_classes`), so
    both the diff and any write see the repaired payload."""
    before = validate(json.loads((REFERENCE_DIR / "brawlers.json").read_text(encoding="utf-8")),
                      "brawlers")
    # A valid HTTP response can still be weeks behind. Try the mirror for missing ids,
    # but keep the primary report when both are incomplete or the mirror is unavailable.
    partial = None
    errors = []
    for host in hosts:
        try:
            payload, url = fetch_catalog("brawlers", [host])
        except (ValueError, httpx.HTTPError) as exc:
            errors.append(str(exc))
            continue
        repairs = carry_forward_classes(before, payload)
        diff = diff_catalogs(before, payload["list"])
        diff.repairs = repairs
        if not (diff.removed_brawlers or diff._a("removed") or diff._a("moved")):
            if partial:
                print(f"catalog: {partial[2]} omitted known ids, using {url}", file=sys.stderr)
            return diff, payload, url
        if partial is None:
            partial = diff, payload, url
    if partial:
        return partial
    raise ValueError("no valid brawler catalog: " + " | ".join(errors))


def _additive_payload(payload: dict) -> dict:
    """Build from the committed document. Never replace an entire reviewed record on a
    seemingly harmless addition. Retain order, artwork, local descriptions and other fields.
    """
    snapshot = json.loads((REFERENCE_DIR / "brawlers.json").read_text(encoding="utf-8"))
    before = snapshot["list"]
    if not diff_catalogs(before, payload["list"]).safe_to_automerge:
        raise ValueError("catalog update is not additive")

    def extend(existing: list, incoming: list, *, brawlers: bool = False) -> None:
        known = {item["id"]: item for item in existing}
        for item in incoming:
            previous = known.get(item["id"])
            if previous is None:
                existing.append(item)
                continue
            if item.get("released") is True:
                previous["released"] = True
            if brawlers:
                for key, _ in ACCESSORY_FIELDS:
                    if item.get(key):
                        extend(previous.setdefault(key, []), item[key])

    extend(before, payload["list"], brawlers=True)
    return snapshot


# --------------------------------------------------------------------------- apply

def _write_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp")
    # Minified, matching the committed snapshots so diffs stay small.
    tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def resolve_classes_from_notes(names: Iterable[str]) -> Dict[str, str]:
    """Look up each name's class in the latest official release notes.

    The catalog API tags brand-new brawlers as class "Unknown" (verified: 20 of 107 live
    brawlers, i.e. every recent release), and an unclassified brawler silently degrades the
    composition/game-plan reasoning. The notes print "Nori - Legendary - Assassin", so the two
    watchers together fill the gap the catalog alone leaves. Best-effort: any failure yields {}
    and the brawler simply stays unclassified until a human adds the override."""
    wanted = {n for n in names if n}
    if not wanted:
        return {}
    try:  # imported lazily so a notes/network hiccup can't break a plain catalog diff
        from bsdraft.collect import patchnotes
        report = patchnotes.fetch_latest()
    except Exception:  # noqa: BLE001 — advisory enrichment only
        return {}
    if report is None:
        return {}
    norm = {re.sub(r"[^a-z0-9]", "", n.lower()): n for n in wanted}
    out: Dict[str, str] = {}
    for info in report.new_brawler_info:
        key = re.sub(r"[^a-z0-9]", "", info.name.lower())
        if key in norm and info.cls:
            out[norm[key]] = info.cls  # keyed by the CATALOG's spelling, which reference.py reads
    return out


def apply_catalog(payload: dict, class_overrides: Optional[Dict[str, str]] = None,
                  renames: Optional[Iterable[Tuple[str, str]]] = None) -> List[Path]:
    """Write the refreshed brawler snapshot (and any class-override updates) in place. Returns
    the paths written. Callers must have validated ``payload`` first — :func:`fetch_catalog` does.

    ``maps.json`` is not written here. Rotation among catalog maps needs no refresh: the vocab is
    every ranked-mode map whatever upstream's ``disabled`` flag says, and collected Ranked games
    decide what the board shows (``data/ranked_maps.py``). A brand-new map id still comes from
    ``scripts/refresh_reference.py``. That is no longer a safety rule — exports pin map id ->
    row (``scripts/export_model.py``), so a vocab change can't shift a served row — but this
    watcher has no additive merge policy for maps yet."""
    written: List[Path] = []
    b_path = REFERENCE_DIR / "brawlers.json"
    _write_atomic(b_path, payload)
    written.append(b_path)

    from bsdraft.data.reference import CLASS_OVERRIDES_PATH
    doc = json.loads(CLASS_OVERRIDES_PATH.read_text(encoding="utf-8"))
    ov = doc.setdefault("overrides", {})
    touched = False
    # A rename would orphan the override (it is keyed by name), silently dropping the brawler to
    # UNCLASSIFIED — carry it across before adding anything new.
    for old, new in (renames or []):
        if old in ov and new and new not in ov:
            ov[new] = ov.pop(old)
            touched = True
    for k, v in (class_overrides or {}).items():
        if k not in ov:
            ov[k] = v
            touched = True
    if touched:
        doc["_updated"] = _today()
        CLASS_OVERRIDES_PATH.write_text(
            json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written.append(CLASS_OVERRIDES_PATH)
    return written


def _today() -> str:
    """UTC date stamp for the overrides file's ``_updated`` field."""
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


# --------------------------------------------------------------------------- rendering

def render_pr(diff: CatalogDiff, source_url: str,
              class_overrides: Optional[Dict[str, str]] = None,
              unclassified: Iterable[str] = ()) -> Tuple[str, str]:
    """Render ``(title, body_markdown)`` for the catalog-refresh pull request. ``unclassified``
    names new brawlers that neither the catalog, the release notes nor an existing override
    could classify."""
    new = diff.new_brawlers
    if diff.removed_brawlers:
        title = f"Catalog review: upstream is missing {len(diff.removed_brawlers)} bundled brawler(s)"
    elif diff.unclassified:
        title = "Catalog review: verify new brawler classes"
    elif diff.destructive:
        title = "Catalog review: verify changes to existing brawlers and kits"
    elif new:
        title = "Catalog: add " + ", ".join(c.name for c in new)
    elif diff.accessory_changes:
        title = f"Catalog: {len(diff.accessory_changes)} accessory change(s)"
    else:
        title = f"Catalog: {len(diff.brawler_changes)} brawler change(s)"

    lines = [f"Source: `{source_url}` · brawlers **{diff.n_before} → {diff.n_after}**", ""]
    if diff.destructive:
        lines += ["## ⚠️ Needs review — not auto-merged", "",
                  "**The committed snapshot is unchanged.** The source may be incomplete or stale. "
                  "Verify changes against Supercell before editing the catalog.", ""]
        if diff.removed_brawlers:
            lines += ["**Incomplete roster.** Missing entries do not confirm in-game removals. "
                      "The item table excludes kits omitted with their owners.", ""]
        lines += [f"- {r}" for r in diff.destructive]
        lines.append("")
    else:
        lines += ["Automated additions to `data/reference/`.", ""]
    if new:
        lines += ["## 🆕 New brawlers", "",
                  "| Brawler | Id | Rarity / class |", "|---|---|---|"]
        for c in new:
            lines.append(f"| **{c.name}** | `{c.brawler_id}` | {c.detail or '—'} |")
        lines.append("")
    if class_overrides:
        lines += ["## 🏷 Class overrides from release notes", "",
                  "The catalog tags brand-new brawlers as class `Unknown`, which would leave them "
                  "`UNCLASSIFIED` and degrade composition reasoning. Classes taken from the "
                  "official release notes:", ""]
        lines += [f"- **{k}** → `{v}`" for k, v in sorted(class_overrides.items())]
        lines.append("")
    unclassified = sorted(unclassified or diff.unclassified)
    if unclassified:
        lines += ["## ❔ Still unclassified", "",
                  "Neither the catalog nor the latest release notes give a class for "
                  + ", ".join(f"**{n}**" for n in unclassified)
                  + ". Verify and record each class in "
                    "`backend/bsdraft/data/class_overrides.json` before adding these brawlers.", ""]
    if diff.repairs:
        lines += ["## 🩹 Upstream payload repairs", "",
                  "Applied before diffing, so they are not changes; no existing class moves:", ""]
        lines += [f"- {r}" for r in diff.repairs]
        lines.append("")
    if diff.accessory_changes:
        lines += [f"## 🔧 Star power / gadget changes ({len(diff.accessory_changes)})", "",
                  "| Change | Kind | Brawler | Item ID | Name and details |", "|---|---|---|---|---|"]
        for c in diff.accessory_changes:
            if c.change == "renamed":
                nm = f"`{c.old_name}` → `{c.name}`"
            elif c.change == "description":
                nm = f"{c.name} · `{c.old_description}` → `{c.new_description}`"
            else:
                nm = f"{c.name} {c.detail}".strip()
            nm = " ".join(nm.splitlines()).replace("|", "&#124;")
            change = "absent upstream" if c.change == "removed" else c.change
            lines.append(f"| {change} | {c.kind} | {c.brawler} | `{c.accessory_id}` | {nm} |")
        lines.append("")
    rest = [c for c in diff.brawler_changes if c.change not in ("added", "removed")]
    if rest:
        lines += ["## ♻️ Other brawler changes", ""]
        lines += [f"- {c.change}: **{c.name}** (`{c.brawler_id}`) {c.detail}" for c in rest]
        lines.append("")
    if diff.destructive:
        # GitHub limits issue bodies to 65,536 characters. Keep the dedup marker even for
        # a schema-wide rewrite. The full diff remains available through --json.
        body = "\n".join(lines)
        if len(body) > 60000:
            body = body[:60000] + "\n\nTruncated. Run `python -m bsdraft.data.catalog --json` for all changes."
        return title, body + f"\n\n<!-- bs-catalog:{diff.fingerprint} -->"
    lines += ["---",
              "_Opened by the `catalog-watch` job (`.github/workflows/keepwarm.yml`) from "
              "`bsdraft.data.catalog`. Touches `brawlers.json` + `class_overrides.json` only — "
              "`maps.json` is not auto-refreshed (map rotation is read from collected games; a "
              "brand-new map id needs `scripts/refresh_reference.py`). Retraining runs in the "
              "`retrain-model.yml` Action; a new brawler gets a real embedding row then._"]
    return title, "\n".join(lines)


# --------------------------------------------------------------------------- CLI

def _to_dict(diff: CatalogDiff) -> dict:
    d = asdict(diff)
    d["changed"] = diff.changed
    d["fingerprint"] = diff.fingerprint
    d["safe_to_automerge"] = diff.safe_to_automerge
    d["destructive"] = diff.destructive
    return d


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Diff the live brawler catalog against the committed reference snapshot.")
    ap.add_argument("--json", action="store_true", help="emit the diff as JSON (for CI)")
    ap.add_argument("--write", action="store_true",
                    help="write the refreshed brawler snapshot and any class-override updates "
                         "only for safe additions and releases (brand-new maps are left to "
                         "refresh_reference.py — see "
                         "apply_catalog)")
    ap.add_argument("--pr-body", metavar="PATH", default=None,
                    help="CI mode: write the pull-request Markdown to PATH and print a one-line "
                         "JSON header {changed,safe_to_automerge,title,destructive,...}")
    args = ap.parse_args()
    try:
        diff, payload, url = diff_against_snapshot()
    except (httpx.HTTPError, ValueError) as e:
        raise SystemExit(f"catalog check failed: {e}")

    overrides: Dict[str, str] = {}
    if diff.safe_to_automerge and diff.new_brawlers:
        # Verify the same class resolution used at serving time. Unknown would silently
        # bypass the composition logic and break the fully classified snapshot invariant.
        from bsdraft.data.reference import class_overrides as committed_overrides
        known = committed_overrides()
        added = {c.brawler_id for c in diff.new_brawlers}
        unknown = [b["name"] for b in payload["list"] if b["id"] in added
                   and _class_of(b) not in BRAWLER_CLASSES and known.get(b["name"]) not in BRAWLER_CLASSES]
        overrides = resolve_classes_from_notes(unknown)
        diff.unclassified = [n for n in unknown if known.get(n, overrides.get(n)) not in BRAWLER_CLASSES]

    if args.write and diff.destructive:
        print("Catalog write skipped. Manual review required.", file=sys.stderr)
    elif args.write and diff.safe_to_automerge:
        written = apply_catalog(_additive_payload(payload), overrides)
        # stderr: --pr-body mode requires stdout to carry the JSON header and nothing else,
        # or the caller's `jq` chokes on the progress lines.
        for p in written:
            print(f"wrote {p}", file=sys.stderr)

    if args.pr_body:
        title, body = render_pr(diff, url, overrides)
        with open(args.pr_body, "w", encoding="utf-8") as fh:
            fh.write(body)
        print(json.dumps({
            "changed": diff.changed,
            "fingerprint": diff.fingerprint,
            "safe_to_automerge": diff.safe_to_automerge,
            "title": title,
            "destructive": diff.destructive,
            "n_before": diff.n_before,
            "n_after": diff.n_after,
            "new_brawlers": [c.name for c in diff.new_brawlers],
            "class_overrides": overrides,
            "unclassified": diff.unclassified,
            "repairs": diff.repairs,
        }, ensure_ascii=False))
    elif args.json:
        print(json.dumps(_to_dict(diff), ensure_ascii=False))
    else:
        print(f"source: {url}")
        print(diff.summary())


if __name__ == "__main__":
    main()
