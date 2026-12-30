"""Reviewed base kits for three team jobs: carrying, diving, and answering a dive.

No gadget, Star Power or Hypercharge is assumed. Names are catalog names. A brawler missing here
gets no claim about that job.
"""
from __future__ import annotations

from typing import List, Optional

from bsdraft.constants import RANKED_MODES

# Kits that carry well: a way home with the gems, or a way to the next touch of the ball.
CARRIERS = {
    "Gem Grab": {"Janet", "Gus", "Gene", "Pam", "Gray"},
    "Brawl Ball": {"Melodie", "Max", "Darryl"},
}
CARRIER_SLOTS = {"Gem Grab": "mine", "Brawl Ball": "ball_lane"}

# Supers that can interrupt a diver after they commit, best answer first.
_PEEL = ("Gale", "Cordelius", "Otis", "Charlie", "Maisie", "Shelly", "Lou")
# Base kits with a documented way onto the backline. Darryl counts although his class is Tank.
_DIVE = {"Mortis", "Buzz", "Edgar", "Darryl", "Fang", "Lily", "Melodie", "Gigi"}
_BACKLINE = {"Artillery", "Marksman", "Controller", "Support"}


def has_dive_profile(name: str) -> bool:
    """The base kit has a documented backline engage."""
    return name in _DIVE


def dive_defense(mode: str, allies: List[dict], enemies: List[dict]) -> Optional[dict]:
    """Who can cover whom from which divers, or None when nobody dives or nobody can cover."""
    divers = sorted(e["name"] for e in enemies if has_dive_profile(e["name"]))
    if mode not in RANKED_MODES or not divers:
        return None
    backline = [a["name"] for a in sorted(allies, key=lambda a: a["id"])
                if a["cls"] in _BACKLINE or a["name"] in ("Rico", "Colt")]
    names = {a["name"] for a in allies}
    for name in _PEEL:
        protects = [a for a in backline if a != name]
        if name in names and protects:
            return {"name": name, "protects": protects, "enemies": divers}
    return None
