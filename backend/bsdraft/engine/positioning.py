"""Which opening slot each teammate takes once a team is complete.

The match corpus records draft -> outcome, not movement or lanes, so slots are curated: each mode
has three, and a class-fit table decides who takes which. A map with reviewed directions gets its
own slots. :mod:`brawler_plan` turns a slot into the sentence a player reads.
"""
from __future__ import annotations

from itertools import permutations
from typing import Dict, Mapping, Optional, Sequence

from bsdraft.constants import TEAM_SIZE
from bsdraft.engine import tactics


def _fit(**scores: float) -> Mapping[str, float]:
    """Write class-fit tables with Python-safe keys (``Damage_Dealer`` -> display name)."""
    return {name.replace("_", " "): score for name, score in scores.items()}


_FLEX = _fit(Support=8, Assassin=7, Controller=7, Damage_Dealer=6, Tank=6, Marksman=5, Artillery=5)
_MODE_SLOTS: Dict[str, Dict[str, Mapping[str, float]]] = {
    "Gem Grab": {
        "mine": _fit(Controller=8, Support=7, Marksman=6, Damage_Dealer=5, Artillery=5, Tank=3, Assassin=2),
        "pressure_lane": _fit(Tank=8, Assassin=8, Damage_Dealer=6, Controller=6, Marksman=4, Artillery=4, Support=3),
        "cover_lane": _fit(Support=8, Marksman=7, Controller=6, Artillery=6, Damage_Dealer=5, Tank=4, Assassin=4),
    },
    "Brawl Ball": {
        "ball_lane": _fit(Tank=8, Assassin=8, Controller=6, Damage_Dealer=6, Support=5, Marksman=3, Artillery=3),
        "scoring_angle": _fit(Damage_Dealer=8, Controller=7, Assassin=7, Tank=6, Marksman=5, Artillery=5, Support=4),
        "last_defender": _fit(Controller=8, Marksman=7, Damage_Dealer=6, Artillery=6, Support=6, Tank=5, Assassin=3),
    },
    "Knockout": {
        "safe_sightline": _fit(Marksman=8, Controller=7, Artillery=7, Damage_Dealer=6, Support=5, Tank=3, Assassin=3),
        "crossfire": _fit(Assassin=8, Marksman=7, Damage_Dealer=7, Controller=6, Artillery=6, Tank=5, Support=4),
        "trade": _fit(Support=8, Controller=7, Damage_Dealer=6, Tank=6, Marksman=5, Assassin=5, Artillery=4),
    },
    "Heist": {
        "safe_defense": _fit(Artillery=8, Controller=8, Damage_Dealer=7, Marksman=6, Support=5, Tank=4, Assassin=3),
        "damage_lane": _fit(Damage_Dealer=8, Marksman=8, Tank=7, Assassin=7, Controller=5, Artillery=5, Support=3),
        "flex": _FLEX,
    },
    "Hot Zone": {
        "zone_anchor": _fit(Controller=8, Tank=7, Support=6, Damage_Dealer=6, Artillery=5, Marksman=5, Assassin=3),
        "off_angle": _fit(Artillery=8, Marksman=7, Assassin=7, Damage_Dealer=6, Controller=6, Tank=5, Support=3),
        "flex": _FLEX,
    },
    "Bounty": {
        "center_control": _fit(Controller=8, Marksman=7, Support=6, Damage_Dealer=6, Artillery=5, Tank=4, Assassin=3),
        "safe_lane": _fit(Marksman=8, Artillery=8, Controller=7, Damage_Dealer=6, Support=5, Tank=3, Assassin=3),
        "pressure_angle": _fit(Assassin=8, Damage_Dealer=7, Marksman=7, Controller=6, Tank=6, Artillery=5, Support=4),
    },
}
# Keyed by map and mode: a request can pair any map id with any mode, and a mismatch must fall back.
_MAP_SLOTS = {
    (15000293, "Hot Zone"): {   # Parallel Plays: one near zone, one far zone, a fence between them
        "home_zone": _fit(Controller=8, Damage_Dealer=7, Artillery=6, Marksman=5, Support=4, Tank=3, Assassin=2),
        "away_zone": _fit(Tank=8, Assassin=8, Controller=7, Damage_Dealer=6, Artillery=5, Marksman=4, Support=3),
        "flex": _fit(Support=8, Assassin=7, Controller=6, Damage_Dealer=5, Tank=5, Marksman=4, Artillery=4),
    },
}
# R-T marks at long range and splits up close, which makes him the near-zone anchor.
_MAP_BONUS = {(15000293, "Hot Zone", 16000066, "home_zone"): 0.50}
_PEEL_SLOTS = {
    "Gem Grab": "cover_lane", "Knockout": "trade", "Bounty": "center_control",
    "Brawl Ball": "last_defender", "Hot Zone": "flex", "Heist": "safe_defense",
}


def _score(map_id: Optional[int], mode: str, slot: str, fit: Mapping[str, float],
           ally: dict, defender: Optional[str]) -> float:
    base = fit.get(ally["cls"], 1.0)
    if (map_id, mode) in _MAP_SLOTS:
        return base + _MAP_BONUS.get((map_id, mode, ally["id"], slot), 0.0)
    if defender == ally["name"] and slot == _PEEL_SLOTS.get(mode):
        return base + 12.0
    if slot == tactics.CARRIER_SLOTS.get(mode) and ally["name"] in tactics.CARRIERS[mode]:
        return base + 6.0
    return base


def opening_slots(map_id: Optional[int], mode: str, allies: Sequence[dict],
                  defender: Optional[str] = None) -> Dict[str, str]:
    """``{slot: ally name}`` for a complete team, else ``{}`` so jobs don't reshuffle mid-draft."""
    slots = _MAP_SLOTS.get((map_id, mode)) or _MODE_SLOTS.get(mode)
    if slots is None or len(allies) != TEAM_SIZE:
        return {}
    ordered = sorted(allies, key=lambda a: (a["id"], a["name"]))
    best = max(permutations(ordered), key=lambda perm: (
        round(sum(_score(map_id, mode, slot, fit, ally, defender)
                  for (slot, fit), ally in zip(slots.items(), perm)), 9),
        tuple(-a["id"] for a in perm)))   # a true tie never follows request order
    return {slot: ally["name"] for slot, ally in zip(slots, best)}
