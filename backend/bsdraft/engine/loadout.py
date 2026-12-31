"""Post-draft loadout advice: which gadget / star power / gear to equip on a drafted brawler.

Battle logs record the brawler, never the equipped item, so the data can't say which item won. The
advice combines map and matchup rules, what tournament players equip, what other players choose,
and a score for each item's *effect* (parsed from the catalog description) in this mode. Gears come from a small
curated guide (``data/reference/gears.json``) since no catalog exposes them. When the caller
passes the opposing picks, a bounded enemy-comp overlay (class-count reads -> per-effect deltas,
clamped) nudges the same fit scale — see the "enemy-comp overlay" block below.

The public pair comes from universal gears. The personal ranking adds compatible specialty
gears behind those two picks. Tile counts guard against giving bush-dependent effects a generic
matchup bonus without useful cover. Ownership counts are preferences, not wins.

Pure stdlib so it stays importable on the serve path (no torch/sklearn/pandas).
"""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from typing import List, Optional

from bsdraft.constants import REFERENCE_DIR
from bsdraft.data import reference as R
from bsdraft.data.gears import UNIVERSAL_GEARS, gear_key
from bsdraft.engine import gadget_context
from bsdraft.engine import itemstats as IS
from bsdraft.engine.composition import FRONTLINE, RANGE
from bsdraft.engine.gadget_maps import map_traits

# Maps a measured win-rate delta (points) onto the 0..1 `fit` scale the UI already sorts by, so a
# measured pick slots in beside the heuristic fits: +5% -> 0.65, +15% -> 0.95, -5% -> 0.35.
_FIT_PER_DELTA = 3.0

# ---- effect taxonomy -------------------------------------------------------------------------
# Each gadget/star power is bucketed into one effect by scanning its description for keywords.
# Order matters: the first matching bucket wins, so the list is tuned "headline effect first"
# (a dash-that-also-reloads reads as mobility) and DAMAGE sits late because many descriptions
# mention "damage" only incidentally ("deals x damage"). Matching is word-aware: raw substring
# matching turned "removes" into mobility via the word "moves", and catalog value tokens such as
# ``speedReducePercent`` into movement effects.
_EFFECT_KEYWORDS = [
    ("mobility", ("dash", "dashes", "jump", "jumps", "leap", "teleport", "teleports", "sprint",
                  "sprints", "sprinting", "roll", "charges forward", "moves to", "moves faster",
                  "movement speed", "hop", "speed boost", "travels to", "fly into the air",
                  "flies into the air")),
    ("reload",   ("reload", "reloads", "ammo", "ammunition", "attack speed")),
    # Inflections are listed out because matching is whole-word: a bare "shield" missed Bibi's
    # Batting Stance ("she shields herself from all damage") and read it as raw damage, and
    # "recovers x health" (Nita, Leon, Rosa, Emz, Sam, Meg, Lola's Stunt Double, ...) matched nothing.
    ("sustain",  ("heal", "heals", "healed", "healing", "restore", "restores", "restored",
                  "restoring", "shield", "shields", "shielded", "shielding", "recover", "recovers",
                  "recovering", "regenerat", "regain", "regains", "invulnerab", "immune", "immunity",
                  "untargetable")),
    ("control",  ("slow", "slows", "slowed", "slowing", "more slowly", "stun", "stuns", "stunned",
                  "stunning", "freeze", "freezes", "frozen", "knock", "knocks", "knocking",
                  "knockback", "push", "pushes", "pushed", "pushing", "pull", "pulls", "pulled",
                  "root", "roots", "rooted", "snare", "silence", "silenced", "hypnotiz", "fear",
                  "fears", "fearing", "feared", "from attacking", "from reloading", "to sleep",
                  "throws enemies in the air", "charm", "charms", "charmed")),
    # Vision means revealing enemies. A bare "bush" fired on conditions ("when she's hidden in a
    # bush" — Piper's Ambush is a damage star power) and on Rosa growing bushes for cover.
    ("vision",   ("vision", "reveal", "reveals", "detect", "spots", "sight into", "see into",
                  "see all enemies")),
    ("damage",   ("damage", "damages", "deals", "pierc", "poison", "poisonous", "burn", "burns",
                  "explo", "destroy")),
    # `range` sits last (before the utility fallback) and is phrase-matched only (_RANGE_RE):
    # bare "range"/"longer"/"reach" fired on "in range", "notes last longer" and "within reach".
    ("range",    ()),
    ("homing",   ("home in on", "homes in on", "homing missile")),
]
# Phrase patterns that extend a bucket beyond its single keywords (checked at the bucket's priority).
# Added 2026-12-02 after a pro-loadout review found effects the keyword scan misread: "runs faster"
# (Rico's Robo Retreat) read as utility, "the next damage taken is reduced" (Gray's Fake Injury)
# read as damage, and duration items ("notes last x% longer") read as range.
_MOBILITY_RE = re.compile(
    r"\b(?:runs?|moves?|walks?)\s+(?:\S+\s+){0,2}faster\b"
    r"|\bgains?\s+\+?\d+%\s+speed\b",
    re.IGNORECASE,
)
# Damage reduction is the item's headline whenever it appears, so it is checked before the keyword
# buckets (like projectile defense): Darryl's Steel Hoops ("After Barrel Roll all damage Darryl
# takes is reduced") otherwise read as mobility via the Super's name. The 2026-12-15 audit added the
# "damage he receives is reduced" / "reduce incoming damage" phrasings: Carl's Protective Pirouette,
# Jacky's Hardy Hard Hat, Bull's Tough Guy, Fang's Divine Soles and both Hank items read as damage.
_DAMAGE_REDUCTION_RE = re.compile(
    r"\bdamage\s+taken\b[^.!?]{0,30}\breduced\b"
    r"|\breduc\w*\b[^.!?]{0,30}\bdamage\s+taken\b"
    r"|\btakes?\s+(?:\S+\s+)?less\s+damage\b"
    r"|\bdamage\s+reduction\b"
    r"|\bdamage\s+(?:\S+\s+){0,2}(?:takes?|receives?)\s+is\s+reduced\b"
    r"|\breduc\w*\s+(?:any\s+|all\s+)?damage\s+(?:\S+\s+)?takes?\b"
    r"|\breduc\w*\s+(?:\S+\s+){0,2}(?:incoming\s+damage|damage\s+from\s+incoming)\b"
    r"|\btransfer\w*\s+(?:\S+\s+)?incoming\s+damage\b",
    re.IGNORECASE,
)
# Sustain read at the sustain bucket's priority (not a headline override): shrinking what the
# enemy deals (Crow's Extra Toxic, Trunk's ants), extra max health (Frank's Sponge, Ruffs' Field
# Promotion) and a death-floor (Draco's Last Stand) all keep you alive through trades.
_SUSTAIN_RE = re.compile(
    r"\breduc\w*\s+(?:the\s+)?(?:enemy\s+damage|damage\s+of\s+enemies)\b"
    r"|\bdeal\s+x%?\s+less\s+damage\b"
    r"|\bgains?\s+\+?x?\s*health\b"
    r"|\b(?:increased|additional|extra|bonus)\s+(?:x\s+)?(?:max(?:imum)?\s+)?health\b"
    r"|\bmax(?:imum)?\s+health\s+increased\b"
    r"|\bcan\s?not\s+fall\s+under\b",
    re.IGNORECASE,
)
# Phrases rewritten before matching because their keywords mean the opposite of the bucket:
# self-displacement is movement, not CC (Carl's Flying Hook "pull him", Janet's Backstage Pass
# "pushes her back"); anti-heal and enemy reload debuffs are offensive (Byron's Malaise, Wendy's
# Green Grenade, Willow's Love Is Blind, Finx's Hieroglyph Halt); ability names and conditions
# ("shield generator", "Super jumps", "last ammo", "doesn't stun", enemies made immune) aren't
# the item's effect.
_REWRITES = (
    (re.compile(r"\b(?:pull|pulls|push|pushes)\s+(?:him|her|himself|herself|itself)\b"), "dashes"),
    (re.compile(r"\breceives?\s+(?:x%?\s+)?less\s+healing\b|\bstops?\s+(?:them\s+)?healing\b"), "debuff"),
    (re.compile(r"\breduc\w*\s+(?:the\s+)?reload\s+speed\s+of\b"), "slows"),
    (re.compile(r"\bshield\s+generator\b"), "generator"),
    (re.compile(r"\bsuper\s+jumps?\b"), "super"),
    (re.compile(r"\blast\s+ammo\b"), "last shot"),
    (re.compile(r"\bdoesn'?t\s+stun\b"), ""),
    (re.compile(r"\bmaking\s+them\s+immune\b"), ""),
)
_RANGE_RE = re.compile(
    r"\b(?:longer|increase|increases|increased|increasing|extend|extends|extended|extra|more|bigger)"
    r"\b[^.!?]{0,25}\brange\b"
    r"|\brange\b[^.!?]{0,40}\b(?:increased|extended|longer)\b"
    r"|\btiles?\s+of\s+(?:attack\s+)?range\b"
    r"|\bfarther\b|\bfurther\s+away\b",
    re.IGNORECASE,
)
_EFFECT_PATTERNS = {"mobility": _MOBILITY_RE, "sustain": _SUSTAIN_RE, "range": _RANGE_RE}
# Ammo *cost* phrasing ("Consumes ammo", "Spend ammo to ...", "cost no ammo") is how an ability is
# paid for, not a reload effect; strip it so it can't put e.g. Mandy's slow shot in the reload bucket.
_AMMO_COST_RE = re.compile(
    r"\b(?:spend|spends|spending|use|uses|using|consume|consumes|consuming|cost|costs)\s+"
    r"(?:no\s+|a\s+full\s+|one\s+|an?\s+)?(?:ammo|ammunition)(?:\s+bar)?\b",
    re.IGNORECASE,
)
# Telescope Trap lists the movement abilities it blocks. Only the enemy clause is control;
# a separate dash by the gadget user should still count as mobility.
_ENEMY_MOVEMENT_BLOCK_RE = re.compile(
    r"\benemy brawlers (?:inside this area )?cannot use movement abilities(?:\s*\([^)]*\))?"
)
# Secondary effects break ties. Many kits put both gadgets (or both star powers) in one bucket, and
# max() then returned whichever the catalog lists first — the same arbitrary pick on every brawler
# with a same-bucket pair (17 gadget, 13 SP pairs in the 2026-12 catalog). An item that also does
# something else the mode values gets a small nudge: _SECONDARY_WEIGHT x the best secondary effect's
# mode value (<= ~0.03), so it decides ties and near-ties without overriding the primary effect.
_SECONDARY_WEIGHT = 0.035
# A few kits alter Super availability without using any of the ordinary effect words above.
# Keep this as phrase matching rather than adding bare "charge" to the keyword buckets: phrases
# such as "Super charging area" describe where an ability works, not an item that charges Super.
_SUPER_CHARGE_RE = re.compile(
    r"\b(?:re)?charg(?:e|es|ed|ing)\b[^.!?]{0,40}\bsuper\b"
    r"|\bcharg(?:e|es|ed|ing)\s+up\b[^.!?]{0,40}\bsuper\b"
    r"|\bsuper\s+(?:charge|charging)\s+rate\b"
    r"|\bsuper\s+(?:fully\s+)?charged\b"
    r"|\bsuper\b[^.!?]{0,24}\brecharge[sd]\b"
    r"|\b(?:full|extra)\s+super\s+charge\b"
    r"|\bfills\s+the\s+super\s+meter\b",
    re.IGNORECASE,
)
# "damage has been received" / "absorbing damage taken" are conditions, not a damage payload, so
# they mustn't stop an explicit Super-charge phrase from being the headline (Gigi's Plie Protection).
_DAMAGE_CONDITION_RE = re.compile(r"\bdamage\s+(?:has\s+been\s+|is\s+)?(?:received|taken)\b")
_HEAL_RE = re.compile(r"\bheal")
_EFFECT_META = {
    "mobility": ("Mobility", "reposition, engage, or escape"),
    "reload":   ("Reload / ammo", "more attack uptime and burst"),
    "sustain":  ("Sustain", "heal or shield to survive trades"),
    "control":  ("Control / CC", "slow, push, or lock down enemies"),
    "vision":   ("Vision", "reveal enemies in bushes"),
    "range":    ("Range", "poke from a safer distance"),
    "homing":   ("Homing shot", "the projectile tracks its target"),
    "damage":   ("Damage", "raw damage output"),
    "super_charge": ("Super charge", "get your Super online sooner"),
    "projectile_defense": ("Projectile defense", "deny incoming shots and cross firing lanes"),
    "utility":  ("Utility", "situational value"),
}
# How valuable each effect is per mode (0..1). Absent effects fall back to _NEUTRAL. They follow
# what each mode rewards: survival in Knockout, mobility in Brawl Ball, burst in Heist, range in
# Bounty, control and sustain in the zone modes.
_NEUTRAL = 0.35
_MODE_EFFECT = {
    "Gem Grab":   {"sustain": 0.80, "control": 0.75, "reload": 0.60, "vision": 0.60,
                   "mobility": 0.50, "damage": 0.50, "range": 0.50,
                   "projectile_defense": 0.65},
    "Brawl Ball": {"mobility": 0.85, "control": 0.70, "damage": 0.60, "sustain": 0.55,
                   "reload": 0.50, "range": 0.45, "vision": 0.45,
                   "projectile_defense": 0.75},
    "Knockout":   {"sustain": 0.80, "control": 0.70, "vision": 0.65, "range": 0.62,
                   "damage": 0.58, "reload": 0.55, "mobility": 0.55,
                   "projectile_defense": 0.70},
    "Heist":      {"damage": 0.85, "reload": 0.75, "mobility": 0.60, "range": 0.52,
                   "control": 0.50, "sustain": 0.45, "vision": 0.35,
                   "projectile_defense": 0.45},
    "Hot Zone":   {"control": 0.80, "sustain": 0.75, "damage": 0.60, "reload": 0.55,
                   "mobility": 0.50, "vision": 0.50, "range": 0.50,
                   "projectile_defense": 0.70},
    "Bounty":     {"range": 0.80, "damage": 0.70, "vision": 0.65, "mobility": 0.55,
                   "sustain": 0.55, "control": 0.55, "reload": 0.55,
                   "projectile_defense": 0.65},
}
# A faster Super is broad tempo: especially useful for objective pressure and Brawl Ball, less
# decisive than raw damage in Heist and Bounty. This is a prior, not a measured item read.
_SUPER_CHARGE_MODE = {
    "Gem Grab": 0.62, "Brawl Ball": 0.70, "Knockout": 0.64,
    "Heist": 0.55, "Hot Zone": 0.65, "Bounty": 0.60,
}
_PROJECTILE_DEFENSE_RE = re.compile(
    r"\b(?:destroy|destroys|destroying|redirect|redirects|redirecting|reflect|reflects|reflecting)"
    r"\b[^.!?]{0,30}\b(?:incoming|enemy)\s+projectiles?\b"
    r"|\bblocks?\s+(?:enemy\s+)?projectiles?\b",
    re.IGNORECASE,
)
_DIRECT_DAMAGE_RE = re.compile(
    r"\b(?:damage|damages|deals|poison|poisons|burn|burns|explode|explodes|explosion)\b",
    re.IGNORECASE,
)
_PREFIX_KEYWORDS = frozenset(("explo", "pierc", "regenerat", "invulnerab", "destroy", "hypnotiz"))

# ---- enemy-comp overlay ----------------------------------------------------------------------
# Comp-aware adjustment on top of the mode fit: enemy class counts fire coarse "reads" (all
# thresholded at >=2 so a lone enemy pick fires nothing), each read contributing small per-effect
# deltas shaped exactly like _MODE_EFFECT. Reads co-fire and sum; the total per effect is clamped
# at ±_COMP_CLAMP — calibrated so the heuristic can never claim more than a strong measured signal
# is worth (+5% measured win rate maps to +0.15 fit via _FIT_PER_DELTA). Class counts drive the
# aggro/tanky/poke reads (class is the only playstyle attribute the reference carries); the Phase-2
# cc_heavy read additionally inspects each enemy's gadget/SP KIT for control (via _cc_kit_ids). It
# never models the enemy's *specific equipped* item — logs don't record that — so the reads stay
# coarse (class counts + a has-CC-in-kit flag) by design, not a per-item enemy-loadout read.
_COMP_CLAMP = 0.15
_COMP_CHIP_MIN = 0.04   # below this applied delta, don't clutter the item with reason chips
_COMP_EFFECT = {
    # 2+ Tank/Assassin: divers reach you — control/peel and sustain gain value, poke range less so.
    "aggro": {"control": 0.10, "sustain": 0.06, "mobility": 0.04, "range": -0.03},
    # 2+ Tanks specifically: raw damage to melt HP pools, control to kite.
    "tanky": {"damage": 0.10, "control": 0.04},
    # 2+ Marksman/Controller/Artillery: close the gap or dodge — mobility and sustain to survive poke.
    "poke": {"mobility": 0.08, "sustain": 0.06},
    # ALL enemies carry CC in their gadget/SP kits: escape and sustain to survive the lock-down.
    "cc_heavy": {"mobility": 0.06, "sustain": 0.04},
}
_COMP_CHIP = {"aggro": "vs dive", "tanky": "vs tanks", "poke": "vs poke", "cc_heavy": "vs CC"}
_COMP_READ_LABEL = {"aggro": "dive-heavy ({n} Tank/Assassin)", "tanky": "{n} Tanks",
                    "poke": "poke-heavy ({n} ranged)", "cc_heavy": "CC-heavy kits ({n})"}
# Fire thresholds per read. Class reads fire at 2-of-3. cc_heavy needs the FULL enemy team:
# the 2026-08-18 kit audit put the corrected CC-kit base rate at ~54% of the roster, so a >=2
# threshold would fire in over half of all drafts — a near-constant, not a signal.
_COMP_READ_MIN = {"aggro": 2, "tanky": 2, "poke": 2, "cc_heavy": 3}

# Corrections to the keyword scan behind _cc_kit_ids, from a full-roster audit of every gadget/SP
# description (2026-08-18; item-level false-positive rate 8%). False: the control keyword refers to
# the brawler moving ITSELF. True: real enemy CC the first-match-wins scan bucketed elsewhere
# (mobility/damage/sustain won first) — pulls, knock-ups, silences, sleeps, hypnosis, zone slows.
# Name-keyed: an unknown name silently falls back to the scan, so catalog renames degrade safely.
_CC_KIT_OVERRIDES = {
    "Carl": False, "Janet": False,
    # 2026-12-15: Love Is Blind now reads as control (enemy reload debuff), but it locks nothing down.
    "Willow": False,
    "Berry": True, "Bibi": True, "Bolt": True, "Bonnie": True, "Cordelius": True, "Draco": True,
    "El Primo": True, "Finx": True, "Frank": True, "Gene": True, "Moe": True, "Ollie": True,
    "Otis": True, "Pierce": True, "Sandy": True, "Sirius": True, "Wendy": True,
}

_TOKEN_RE = re.compile(r"<!.*?>")
_WS_RE = re.compile(r"\s+")


def _clean(text: str) -> str:
    """Strip the catalog's unfilled ``<!card.value…>`` tokens and collapse whitespace."""
    return _WS_RE.sub(" ", _TOKEN_RE.sub("", text or "")).strip()


def _num(x, default: float = 0.0) -> float:
    """Defensive float for hand-curated guide values: junk (null, strings, wrong types) degrades to
    the default rather than 500ing the endpoint — the gear guide's fail-safe contract."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _classify(description: str) -> str:
    return _effects(description)[0]


def _effects(description: str) -> List[str]:
    """Every effect bucket the description matches, headline (primary) effect first; ``["utility"]``
    when nothing matches. The primary drives the item's fit; the rest only break ties."""
    # Remove the catalog's unfilled value tokens before matching. Besides making the text shown to
    # users cleaner, this prevents fields such as ``speedReducePercent`` from looking like a
    # movement effect and lets Super-charge phrases span a removed numeric token.
    d = _AMMO_COST_RE.sub(" ", _clean(description).lower())
    d = _ENEMY_MOVEMENT_BLOCK_RE.sub("silence", d)
    for pat, repl in _REWRITES:
        d = pat.sub(repl, d)
    found: List[str] = []
    super_charge = bool(_SUPER_CHARGE_RE.search(d))
    # A few gadgets trade damage for a faster Super. Only let an explicit Super-charge phrase
    # win when the description has no direct damage (or healing) payload; Darryl's spin, for
    # example, deals damage and recharges his Super, so it should remain a damage gadget, and
    # Starr Nova's heal-to-charge star power is a heal first.
    if super_charge and not _DIRECT_DAMAGE_RE.search(_DAMAGE_CONDITION_RE.sub("", d)) \
            and not _HEAL_RE.search(d):
        found.append("super_charge")
    if _PROJECTILE_DEFENSE_RE.search(d):
        found.append("projectile_defense")
    if _DAMAGE_REDUCTION_RE.search(d):
        found.append("sustain")
    for effect, keywords in _EFFECT_KEYWORDS:
        if effect in found:
            continue
        pat = _EFFECT_PATTERNS.get(effect)
        if any(_keyword_match(d, k) for k in keywords) or (pat is not None and pat.search(d)):
            found.append(effect)
    if super_charge and "super_charge" not in found:
        found.append("super_charge")   # damage-first Super chargers still carry it as a secondary
    return found or ["utility"]


def _keyword_match(text: str, keyword: str) -> bool:
    """Match a catalog phrase without letting it fire inside another word or value token."""
    token = keyword.strip().lower()
    if not token:
        return False
    if token in _PREFIX_KEYWORDS:
        return bool(re.search(rf"\b{re.escape(token)}", text))
    return bool(re.search(rf"\b{re.escape(token)}\b", text))


def _mode_fit(effect: str, mode: str) -> float:
    if effect == "super_charge":
        return _SUPER_CHARGE_MODE.get(mode, _NEUTRAL)
    # A homing shot helps land poke without extending the projectile's range.
    return _MODE_EFFECT.get(mode, {}).get("range" if effect == "homing" else effect, _NEUTRAL)


def _item_fit(effects: List[str], mode: str) -> float:
    """Primary effect's mode value plus the small secondary-effect tie-break (see _SECONDARY_WEIGHT)."""
    secondary = max((_mode_fit(e, mode) for e in effects[1:]), default=0.0)
    return _mode_fit(effects[0], mode) + _SECONDARY_WEIGHT * secondary


@lru_cache(maxsize=1)
def _by_id() -> dict:
    return {b.id: b for b in R.load_brawlers()}


@lru_cache(maxsize=1)
def _cc_kit_ids() -> frozenset:
    """Ids of brawlers whose gadget/SP kit offers real enemy-targeted CC: the control-bucket
    keyword scan, corrected by the audited ``_CC_KIT_OVERRIDES``. Kits are static per process."""
    out = set()
    for b in R.load_brawlers():
        has = any(_classify(a.description) == "control" for a in b.gadgets + b.star_powers)
        if _CC_KIT_OVERRIDES.get(b.name, has):
            out.add(b.id)
    return frozenset(out)


@lru_cache(maxsize=None)
def _guide(filename: str) -> dict:
    """A missing or malformed optional guide leaves the other advice available."""
    try:
        doc = json.loads((REFERENCE_DIR / filename).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _gear_guide() -> dict:
    doc = _guide("gears.json")
    rows = doc.get("gears")
    if not isinstance(rows, list):
        return {"note": "", "gears": []}
    valid = [row for row in rows if isinstance(row, dict) and isinstance(row.get("name"), str)]
    return {"note": doc.get("note", ""), "gears": valid}


@lru_cache(maxsize=1)
def _map_cover() -> dict:
    """Index the reviewed static layouts by map and mode. Other layouts stay unclassified."""
    maps = _guide("loadout_terrain.json").get("maps")
    result = {}
    if isinstance(maps, dict):
        for m in R.load_ranked_maps():
            row = maps.get(str(m.id))
            if not isinstance(row, dict) or (row.get("name"), row.get("mode")) != (m.name, m.mode):
                continue
            mid, patch = row.get("mid11"), row.get("patch17")
            if type(mid) is int and type(patch) is int and 0 <= mid <= 231 and 0 <= patch <= 357:
                result[m.id, m.mode] = row
    return result


# Only effects whose main benefit requires existing bushes. Grow Light creates
# bushes, Residue also slows, and Psychic Enhancer reveals outside bushes too.
_NEEDS_BUSH = {
    23000244: "Consumes a bush to heal.",         # Sprout, Garden Mulcher
    23000241: "Needs a bush for the shield.",     # Sprout, Photosynthesis
    23000091: "Requires a bush for bonus damage.",  # Piper, Ambush
    23000348: "Only hits enemies in bushes.",     # Rosa, Unfriendly Bushes
    23000090: "Extends sight into bushes.",        # Bo, Circling Eagle
    23000385: "Scouts bushes near the tower.",    # Grom, Watchtower
    23000490: "Scouts nearby bushes.",            # Buzz, X-Ray-Shades
    23000470: "Reveals bushes in flight.",        # Janet, Stage View
}
_GEAR_IDS = {gear_key(name): gid for gid, name in UNIVERSAL_GEARS.items()}


# ---- players' choice (single-item owners) ----------------------------------------------------
# Battle logs never record the equipped item, and ~92% of player-brawler pairs own both gadgets, so
# measured per-item win rates rarely clear their gate. The ownership profiles do show which ONE item
# a player bought when they own only one: revealed preference. `loadout_usage.json` (built by
# scripts/export_loadout_usage.py) holds those counts. An item becomes the pick only when its share
# is a clear majority: Wilson 95% lower bound above 50%. Checked against 52 pro loadouts
# (docs/item-winrate.md, "Players' choice"): gadgets 29 -> 33 of 51, star powers 24 -> 36 of 51.
# Gadget context can supersede this fallback. Measured advantages always have priority.
_USAGE_Z = 1.96
_USAGE_LIFT = 0.01   # the pick's fit sits just above its sibling's (see _mark_choice)


@lru_cache(maxsize=1)
def _usage_table() -> dict:
    """``{brawler_id: {kind: {item_id: single_owner_count}}}`` (string keys). Fail-safe like the
    gear guide: a missing or broken file means no players'-choice picks, never an error."""
    try:
        with open(REFERENCE_DIR / "loadout_usage.json", "r", encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return {}
    table = doc.get("brawlers") if isinstance(doc, dict) else None
    return table if isinstance(table, dict) else {}


def _wilson_lower(k: float, n: float, z: float = _USAGE_Z) -> float:
    """Lower end of the Wilson score interval for a proportion k/n."""
    if n <= 0:
        return 0.0
    p = k / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - spread) / (1 + z * z / n)


def _usage_pick(items: List[dict], brawler_id: int) -> Optional[tuple]:
    """``(item, share, n)`` when single owners clearly prefer one of exactly two items, else None."""
    if len(items) != 2:
        return None
    kinds = _usage_table().get(str(brawler_id))
    counts = kinds.get(items[0]["kind"]) if isinstance(kinds, dict) else None
    if not isinstance(counts, dict):
        return None
    c = [_num(counts.get(str(it["id"])), 0.0) for it in items]
    if any(x < 0 for x in c):
        return None
    n = c[0] + c[1]
    i = 0 if c[0] >= c[1] else 1
    if n <= 0 or _wilson_lower(c[i], n) <= 0.5:
        return None
    return items[i], c[i] / n, int(n)


# ---- tournament majority ---------------------------------------------------------------------
# `pro_loadouts.json` holds the item most tournament players equipped, one vote per player. On four
# December 2026 events it had never seen, it raised star power agreement from 73% to 81%, and gadget
# agreement from 76% to 80% where the map and enemies had no read (docs/item-winrate.md, "Tournament
# picks"). It outranks purchase counts, never a measured win rate or a map/matchup gadget read.


def _pro_table() -> dict:
    table = _guide("pro_loadouts.json").get("brawlers")
    return table if isinstance(table, dict) else {}


def _pro_pick(items: List[dict], brawler_id: int) -> Optional[tuple]:
    """``(item, share, players)`` when the tournament table names one of these items, else None."""
    row = _pro_table().get(str(brawler_id))
    lead = row.get(items[0]["kind"]) if isinstance(row, dict) and items else None
    if not isinstance(lead, dict):
        return None
    share, players = _num(lead.get("share")), int(_num(lead.get("players")))
    pick = next((it for it in items if it["id"] == lead.get("id")), None)
    return (pick, share, players) if pick and share > 0.5 and players >= 3 else None


def _tag_pro(items: List[dict], brawler_id: int) -> None:
    """Record the tournament share on the item it belongs to, picked or not. A map or matchup pick
    carries its own reason, so without this the card hides that pros agree with it, or don't."""
    found = _pro_pick(items, brawler_id)
    if found:
        item, share, players = found
        item["pro_share"], item["pro_n"] = round(share, 3), players


def _apply_choice(items: List[dict], brawler_id: int) -> bool:
    """Mark the tournament majority, else the players' choice. False when neither speaks."""
    return (_mark_choice(items, _pro_pick(items, brawler_id), "pro")
            or _mark_choice(items, _usage_pick(items, brawler_id), "usage"))


def _needs_missing_bush(item: dict) -> bool:
    return item["id"] in _NEEDS_BUSH and bool(item.get("context"))


def _lift_fit(pick: dict, items: List[dict]) -> bool:
    """Raise a chosen item above its siblings: open tabs from before a deploy sort by ``fit`` alone."""
    other = max(it["fit"] for it in items if it is not pick)
    if pick["fit"] > other:
        return False
    pick["fit"], pick["comp_delta"] = round(min(1.0, other + _USAGE_LIFT), 3), 0.0
    return True


def _mark_choice(items: List[dict], found: Optional[tuple], source: str) -> bool:
    """Mark one kind's majority pick; False (nothing marked) when there is no clear
    majority or a measured-better cell exists, which then goes to :func:`_mark_best`.

    Lift fit for older clients that sort the player's inventory by that field. Clear comp
    adjustments when lifted. Current clients preserve the server's recommendation."""
    if any(it["source"] == "winrate" and it["fit"] - it.get("comp_delta", 0.0) > 0.5 for it in items):
        return False
    if found is None:
        return False
    pick, share, n = found
    # A global purchase preference cannot establish that a conditional
    # effect is useful on a map without grass in the middle.
    if _needs_missing_bush(pick):
        return False
    if pick["source"] == "winrate":
        return False  # A purchase preference cannot erase a measured disadvantage.
    if _lift_fit(pick, items):
        pick["comp_why"] = []
    pick["source"] = source
    pick["recommended"] = True
    pick["usage_share"] = round(share, 3)
    pick["usage_n"] = n
    kind = pick["kind"].replace("_", " ")
    pick["why"] = (f"Equipped {share:.0%} of the time across {n} tournament players." if source == "pro"
                   else f"Owned by {share:.0%} of {n} players with one {kind} on this brawler.")
    return True


def _comp_overlay(enemies: Optional[List[int]], self_id: Optional[int] = None) -> Optional[dict]:
    """Characterize the enemy comp (class counts only) and derive the per-effect fit deltas.

    ``None`` when no *known* enemies were given — the comp layer is absent, not defaulted, mirroring
    how scoring leaves ``counter`` unset until ``their_team`` is non-empty. Unknown ids and
    Unclassified brawlers contribute nothing. Ids are deduped and the queried brawler is filtered
    out: the frontend can't send duplicates/self, but the endpoint is public and never-4xx, so a
    hand-crafted ``enemies=<tank>,<tank>`` must not fire the >=2-threshold reads off one opponent.
    """
    byid = _by_id()
    ids = [e for e in dict.fromkeys(enemies or []) if e != self_id and e in byid]
    if not ids:
        return None
    classes = [byid[e].cls for e in ids]
    counts = {
        "aggro": sum(c in FRONTLINE for c in classes),
        "tanky": sum(c == "Tank" for c in classes),
        "poke": sum(c in RANGE for c in classes),
        "cc_heavy": sum(e in _cc_kit_ids() for e in ids),
    }
    # cc_heavy additionally requires the WHOLE list to be CC-kit brawlers: its semantics are "the
    # full enemy team", and the public endpoint accepts up to 5 hand-crafted ids — 3-of-5 would
    # recreate the near-constant-fire problem the full-team threshold exists to avoid.
    fired = [k for k in _COMP_EFFECT
             if counts[k] >= _COMP_READ_MIN[k] and (k != "cc_heavy" or counts[k] == len(ids))]
    bonus: dict = {}
    chips: dict = {}
    for read in fired:
        for eff, d in _COMP_EFFECT[read].items():
            bonus[eff] = bonus.get(eff, 0.0) + d
            chips.setdefault(eff, []).append(("+ " if d > 0 else "− ") + _COMP_CHIP[read])
    bonus = {e: max(-_COMP_CLAMP, min(_COMP_CLAMP, v)) for e, v in bonus.items()}
    reads = [_COMP_READ_LABEL[k].format(n=counts[k]) for k in fired]
    return {"bonus": bonus, "chips": chips, "reads": reads, "fired": fired,
            "opponents": [byid[e] for e in ids]}


def _pick_gadget(brawler: R.Brawler, gadgets: List[dict], mode: str,
                 map_id: Optional[int], comp: Optional[dict]) -> bool:
    """Select one gadget and return whether it has a tactical explanation."""
    if len(gadgets) != 2 or any(g["source"] == "winrate" for g in gadgets):
        # If a single member of the pair has a measured disadvantage, the
        # other wins even when its generic mode rating is unusually low.
        eligible = [g for g in gadgets if g["source"] != "winrate"
                    or round(g["fit"] - g["comp_delta"], 3) > 0.5]
        _mark_best(eligible or gadgets, mode)
        return False

    traits = map_traits(map_id, mode)
    terrain = gadget_context.terrain_cues(traits)
    enemies = gadget_context.enemy_cues(comp["opponents"], traits) if comp else {}
    usage = _usage_pick(gadgets, brawler.id)
    share = usage[1] if usage else 0.0
    default = usage[0] if usage else max(gadgets, key=lambda g: round(g["fit"] - g["comp_delta"], 3))
    blind = gadget_context.choose(brawler, terrain, {}, default["name"], share)
    # What this same request would show with empty enemy slots.
    found = [_pro_pick(gadgets, brawler.id), usage]
    blind_name = blind.name if blind else next(
        (f[0]["name"] for f in found if f and not _needs_missing_bush(f[0])),
        max(gadgets, key=lambda g: round(g["fit"] - g["comp_delta"], 3))["name"])

    choice = blind
    if comp:
        fallback = usage[0] if usage else max(gadgets, key=lambda g: g["fit"])
        choice = gadget_context.choose(brawler, terrain, enemies, fallback["name"], share)
    if choice:
        pick = next(g for g in gadgets if g["name"] == choice.name)
        pick.update(recommended=True, why=choice.why,
                    source="matchup" if choice.opponent else "context",
                    comp_why=["+ " + choice.why.rstrip(".")] if choice.opponent else [])
        _lift_fit(pick, gadgets)
    else:
        if not _apply_choice(gadgets, brawler.id):
            _mark_best(gadgets, mode)
        pick = next(g for g in gadgets if g["recommended"])
    # Compare with the same map and empty enemy slots. A terrain change alone is not a comp flip.
    pick["comp_flipped"] = pick["name"] != blind_name
    return choice is not None


def _fold_comp(item: dict, adj: float, chips: List[str]) -> None:
    """Fold a comp adjustment into ``fit`` AFTER the measured overlay, recording the applied
    (post-clamp01) delta so ``fit - comp_delta`` reconstructs the comp-blind fit exactly. ``why`` is
    never rewritten — the measured claim stays verbatim; the signed chips are the separate channel."""
    if not adj:
        return
    base = item["fit"]
    new = max(0.0, min(1.0, base + adj))
    item["comp_delta"] = round(new - base, 3)
    item["fit"] = round(new, 3)
    if abs(item["comp_delta"]) >= _COMP_CHIP_MIN:
        item["comp_why"] = list(chips)


def _apply_comp(item: dict, effect: str, overlay: Optional[dict]) -> None:
    """Accessory path: the comp adjustment for the item's effect bucket, from the overlay tables."""
    if not overlay:
        return
    _fold_comp(item, overlay["bonus"].get(effect, 0.0), overlay["chips"].get(effect, []))


def _apply_measured(item: dict, cell: dict) -> None:
    """Overlay a *significant* measured win-rate cell onto a heuristic item: flip source to
    'winrate', set fit from the delta, and replace the reasoning with the measured number. The delta
    is the item's edge over the brawler's OTHER single-owned items of that type (already shrunk +
    BH-FDR-gated at build time), and is honestly signed — a measured negative is shown, not hidden;
    it just won't win :func:`_mark_best` (lower fit)."""
    delta = float(cell.get("delta", 0.0))
    item["source"] = "winrate"
    item["fit"] = round(min(1.0, max(0.0, 0.5 + _FIT_PER_DELTA * delta)), 3)
    sign = "+" if delta >= 0 else "−"
    kind = item["kind"].replace("_", " ")
    item["why"] = (f"Measured {sign}{abs(delta) * 100:.1f}% win rate vs this brawler's other "
                   f"{kind}s (single-item owners, n≈{cell.get('n_eff', 0):.0f})")


def _advise_accessory(acc: R.Accessory, mode: str, brawler_id: int, itemstats: Optional[dict],
                      comp: Optional[dict] = None, *, bare_mid: bool = False) -> dict:
    effects = _effects(acc.description)
    effect = effects[0]
    label, blurb = _EFFECT_META[effect]
    description = _clean(acc.description)
    # The catalog sometimes omits the cooldown. Explain the trigger without
    # displaying a placeholder or guessing a duration.
    description = re.sub(r"^Every x seconds,? ", "Periodically, ", description)
    why = f"{label}: {blurb}."
    if acc.id == 23000240 and "Seed Bomb" in description and "larger explosion radius" in description:
        label = "Wider blast"
        description = "Periodically increases the next Seed Bomb’s blast radius."
        why = "A larger blast makes it easier to hit a moving target."
    if acc.id == 23000315 and "destroys its current Hedge" in description and "fully charged" in description:
        description = "Remove the current hedge to refill your Super instantly."
    # A reworked Telescope Trap can keep its ID while acquiring a different effect.
    if (
        acc.id == 23001445
        and _ENEMY_MOVEMENT_BLOCK_RE.search(description.lower())
        and "including invisible enemies" in description.lower()
    ):
        description = "Blocks enemy movement abilities. Reveals the area, including invisible enemies."
        why = "Enemies in the area are revealed, even while invisible, and cannot dash, jump, or teleport."
    item = {
        "id": acc.id,
        "name": acc.name,
        "kind": acc.kind,
        "image_url": acc.image_url,
        "effect": label,
        "description": description,
        "fit": round(_item_fit(effects, mode), 3),
        "recommended": False,  # set by _mark_best once the whole kind is scored
        "why": why,
        "source": "heuristic",
        "comp_delta": 0.0,     # applied enemy-comp adjustment; fit - comp_delta = comp-blind fit
        "comp_why": [],        # signed reason chips, e.g. "+ vs dive"
        "comp_flipped": False, # set by _mark_best when the pick only wins because of the comp
    }
    # Keep explicit ownership/measurement evidence separate from this heuristic.
    # A kit rewrite that removes the bush condition should also remove the warning.
    if bare_mid and acc.id == 23000124 and "bush" in description.lower():
        # Rosa can create her own cover with Grow Light. Don't assume it is equipped.
        item["context"] = "Healing needs bushes. Grow Light can create them in mid."
        comp = None
    elif bare_mid and acc.id in _NEEDS_BUSH and "bush" in description.lower():
        item["fit"] = min(item["fit"], _NEUTRAL)
        item["context"] = _NEEDS_BUSH[acc.id] + " No natural bushes in mid."
        item["why"] = item["context"]
        comp = None
    cell = IS.accessory_cell(itemstats, brawler_id, acc.id)
    if cell and cell.get("significant"):
        _apply_measured(item, cell)
    _apply_comp(item, effect, comp)   # after measured: folds into fit, never touches why/source
    return item


def _mark_best(items: List[dict], mode: str) -> None:
    """Flag the single best item of a kind. Prefers a MEASURED item that is measured *better* than
    the brawler's other items of the type (positive delta, i.e. fit > 0.5) — a measured edge beats an
    effect guess. A lone measured item that's measured *worse* must NOT be recommended, so when no
    positive-measured item exists we fall back to the best fit over all items (which lets a stronger
    heuristic sibling win over a negative-measured one).

    The enemy-comp overlay folds into ``fit`` with the applied delta recorded on ``comp_delta``, so
    measured-vs-heuristic arbitration runs on the comp-blind base fit: the measured-better test uses
    it, and a measured-WORSE item competes at it (a comp bump must never promote an item whose own
    measurement says it loses to its siblings). Heuristic items rank by the final comp-adjusted fit.
    When the comp adjustment alone changes the winner, the pick is flagged ``comp_flipped``."""
    if not items:
        return

    def base(it: dict) -> float:
        # fit and comp_delta are each 3-dp rounded; round the reconstruction too, or ~1e-16 float
        # noise mis-resolves TRUE base-fit ties in the exact max comparisons below.
        return round(it["fit"] - it.get("comp_delta", 0.0), 3)

    def rank(it: dict) -> float:
        if it["source"] == "winrate" and base(it) <= 0.5:
            return base(it)   # measured-worse: the comp bump can't lift it over siblings
        return it["fit"]

    measured_better = [it for it in items if it["source"] == "winrate" and base(it) > 0.5]
    pool = measured_better or items
    best = max(pool, key=rank)
    if best is not max(pool, key=base):
        best["comp_flipped"] = True
    best["recommended"] = True
    if best["source"] == "winrate":
        best["why"] = "Top measured pick — " + best["why"][0].lower() + best["why"][1:]
    else:
        best["why"] = f"Best {best['kind'].replace('_', ' ')} fit for {mode} — {best['why'][0].lower()}{best['why'][1:]}"


def _specialty_gears(brawler_id: int, core_fit: float) -> List[dict]:
    """A fallback for restricted inventories. Never promote an item into the general pair."""
    doc = _guide("owned_gears.json")
    profiles, items = doc.get("brawlers"), doc.get("items")
    if not isinstance(profiles, dict) or not isinstance(items, dict):
        return []
    b, profile = _by_id().get(brawler_id), profiles.get(str(brawler_id))
    if not b or not isinstance(profile, dict) or b.name != profile.get("name") or R.has_buffies(b.id):
        return []  # specialties are retired when a kit gets Buffies
    n, counts = profile.get("owners"), profile.get("gears")
    if type(n) is not int or not isinstance(counts, dict):
        return []
    out = []
    for gid, count in counts.items():
        g = items.get(gid)
        if (not isinstance(g, dict) or not isinstance(gid, str) or not gid.isdecimal()
                or len(gid) != 8 or not gid.startswith("62")
                or int(gid) in UNIVERSAL_GEARS or type(count) is not int or not 100 <= count <= n
                or not all(isinstance(g.get(k), str) for k in ("name", "effect", "description"))):
            continue
        # A clear majority among owners of two gears puts this above other
        # fallback choices. Preserve both general picks whenever they are owned.
        common = _wilson_lower(count, n) > 0.5
        why = f"{count:,} of {n:,} {b.name} players with two gears owned this one."
        context = g["description"]
        if b.name == "Sprout" and int(gid) == 62000006:
            context = "10% more Super charge for Sprout’s hedge, even outside bushes."
        out.append({
            "id": int(gid), "name": g["name"], "kind": "gear", "image_url": "",
            "effect": g["effect"], "description": g["description"], "why": why,
            "context": context, "owned_only": True, "recommended": False,
            "fit": core_fit if common else min(core_fit, _NEUTRAL), "source": "curated",
            "comp_delta": 0.0, "comp_why": [], "comp_flipped": False,
        })
    return sorted(out, key=lambda it: counts[str(it["id"])], reverse=True)


def _gear_items(cls: str, mode: str, brawler_id: int, itemstats: Optional[dict],
                comp: Optional[dict] = None, top: int = 2, *, cover: Optional[dict] = None) -> List[dict]:
    guide = _gear_guide()
    out: List[dict] = []
    for g in guide["gears"]:
        modes = g.get("modes") if isinstance(g.get("modes"), dict) else {}
        roles = g.get("roles") if isinstance(g.get("roles"), dict) else {}
        fit = max(0.0, min(1.0, _num(g.get("base", 0.4), 0.4)
                           + _num(modes.get(mode)) + _num(roles.get(cls))))
        name = g.get("name", "")
        item = {
            "id": _GEAR_IDS.get(gear_key(name)),
            "name": name,
            "kind": "gear",
            "image_url": "",
            "effect": g.get("effect", ""),
            "description": g.get("description", ""),
            "fit": round(fit, 3),
            "recommended": False,
            "why": (f"Situational — {g.get('effect','').lower()}." if g.get("effect") else "Situational."),
            "source": "curated",
            "comp_delta": 0.0,
            "comp_why": [],
            "comp_flipped": False,
        }
        # No middle bushes means little opportunity to trigger these in lane.
        # Vision can still check isolated hiding spots. Speed needs a route.
        if cover and cover["mid11"] == 0 and name in ("Speed", "Vision"):
            item["fit"] = round(_NEUTRAL - (0.01 if name == "Vision" else 0.02), 3)
            item["context"] = ("No bushes in the middle third. " + (
                "Speed only works inside bushes." if name == "Speed" else "Vision can reveal enemies hit in outer bushes."
            ))
            item["why"] = item["context"]
        cell = IS.gear_cell(itemstats, brawler_id, name)
        if cell and cell.get("significant"):
            _apply_measured(item, cell)
        # Comp offsets extend the curated additive idiom (base + modes + roles + vs): each gear may
        # carry a sparse "vs" dict keyed by read keys; fired reads sum, clamped like the accessories.
        # Only award the optional dodge bonus with evidence of connected grass.
        # A short patch alone never moves Speed to the back of the list.
        can_dodge = cover and cover["mid11"] and cover["patch17"] > 4
        if comp and comp["fired"] and (name != "Speed" or can_dodge):
            vs = g.get("vs") if isinstance(g.get("vs"), dict) else {}
            adj = sum(_num(vs.get(k)) for k in comp["fired"])
            adj = max(-_COMP_CLAMP, min(_COMP_CLAMP, adj))
            chips = [("+ " if _num(vs.get(k)) > 0 else "− ") + _COMP_CHIP[k]
                     for k in comp["fired"] if _num(vs.get(k))]
            _fold_comp(item, adj, chips)
        out.append(item)

    # As in _mark_best, cap measured-negative gears at their comp-blind
    # base fit. Flag picks that only enter the pair because of the comp.
    def base_fit(it: dict) -> float:
        return round(it["fit"] - it.get("comp_delta", 0.0), 3)

    def rank(it: dict) -> float:
        if it["source"] == "winrate" and base_fit(it) <= 0.5:
            return base_fit(it)
        return it["fit"]

    out.sort(key=lambda it: it["fit"], reverse=True)
    aware = sorted(out, key=rank, reverse=True)[:top]
    blind = sorted(out, key=base_fit, reverse=True)[:top]
    for item in aware:
        item["recommended"] = True
        if not any(item is b for b in blind):
            item["comp_flipped"] = True
        if item["source"] != "winrate":
            item["why"] = (f"Core pick for {mode}" +
                           (f" — {item['effect'].lower()}." if item["effect"] else "."))
    if aware:
        # Stable sort protects the core on ties. Selection rank also preserves the
        # measured-negative cap for clients filtering to a player's owned subset.
        out.extend(_specialty_gears(brawler_id, rank(aware[-1])))
        out.sort(key=rank, reverse=True)
        for i, item in enumerate(out, 1):
            item["selection_rank"] = i
    return out


def loadout_advice(brawler_id: int, mode: str, map_id: Optional[int] = None,
                   enemies: Optional[List[int]] = None) -> Optional[dict]:
    """Loadout advice for a drafted brawler, or ``None`` if the brawler id is unknown.

    ``enemies`` (ids of the queried brawler's opponents, seat-flip resolved by the caller) turns on
    the comp-aware overlay; absent/empty keeps today's comp-blind behavior byte-identical.
    ``map_id`` activates cover checks for reviewed layouts in the matching mode.
    """
    b = _by_id().get(brawler_id)
    if b is None:
        return None
    itemstats = IS.get_itemstats()   # None until the table is built/synced -> pure heuristic
    comp = _comp_overlay(enemies, self_id=b.id)
    cover = _map_cover().get((map_id, mode))
    bare_mid = cover is not None and cover["mid11"] == 0
    gadgets = [_advise_accessory(a, mode, b.id, itemstats, comp, bare_mid=bare_mid) for a in b.gadgets]
    star_powers = [_advise_accessory(a, mode, b.id, itemstats, comp, bare_mid=bare_mid) for a in b.star_powers]
    contextual = _pick_gadget(b, gadgets, mode, map_id, comp)
    if not _apply_choice(star_powers, b.id):
        _mark_best(star_powers, mode)
    _tag_pro(gadgets, b.id)
    _tag_pro(star_powers, b.id)
    gears = _gear_items(b.cls, mode, b.id, itemstats, comp, cover=cover)
    measured = any(it["source"] == "winrate" for it in gadgets + star_powers + gears)
    sources = {it["source"] for it in gadgets + star_powers if it["recommended"]}
    notes = []
    if contextual:
        sources_used = ["this map"] * bool(map_traits(map_id, mode)) + ["their picks"] * bool(comp)
        notes.append(f"The gadget pick uses {' and '.join(sources_used)}.")
    if any(it.get("pro_share") for it in gadgets + star_powers):
        notes.append("“Of pros” is what tournament players equipped, not a win rate.")
    if "usage" in sources:
        notes.append("“Share” is among players who own just one of the two.")
    if measured:
        notes.append("Measured win rates appear where the sample is sufficient.")
    if "heuristic" in sources:
        notes.append(f"Other picks are judged by their effect in {mode}.")
    if any(item.get("context") and not item.get("owned_only") for item in gadgets + star_powers + gears):
        notes.append("Bush effects account for this map’s cover.")
    note = " ".join(notes)
    comp_reads = comp["reads"] if comp else []
    return {
        "brawler_id": b.id,
        "brawler_name": b.name,
        "cls": b.cls,
        "mode": mode,
        "gadgets": gadgets,
        "star_powers": star_powers,
        "gears": gears,
        "note": note,
        "comp_reads": comp_reads,
    }
