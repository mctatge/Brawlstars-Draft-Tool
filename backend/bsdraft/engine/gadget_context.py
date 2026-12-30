"""Evaluate the two uses of a gadget slot against the terrain and revealed opponents.

Points express the specificity of a tactical read, never a win probability. Preserve
the usual mode/ownership choice when neither option has a clear contextual edge.
"""
from __future__ import annotations

from typing import NamedTuple

from bsdraft.data.reference import Brawler
from bsdraft.engine.composition import FRONTLINE, RANGE
from bsdraft.engine.gadget_plays import PLAYS, Play
from bsdraft.engine.tactics import has_dive_profile


class Cue(NamedTuple):
    points: int
    reason: str


class Choice(NamedTuple):
    name: str
    why: str
    opponent: str


_TERRAIN = {
    "open": Cue(1, "The lanes are open."),
    "choke": Cue(1, "Enemies funnel through narrow paths."),
    "walls": Cue(1, "Walls divide the lanes."),
    "bushy": Cue(1, "Bushes hide the approach."),
    "water": Cue(2, "Water separates the lanes."),
    "sparse_cover": Cue(3, "There is little breakable cover."),
    "long_lanes": Cue(3, "There is little cover between lanes."),
    "opening": Cue(4, "A wall blocks a key crossing."),
    "breach": Cue(2, "Walls block firing lanes."),
    "bank": Cue(4, "Walls offer bank shots."),
    "scout": Cue(3, "Bushes hide the approach."),
}

# Base-kit threats only. The wider engage set includes chases and stealth approaches.
# Artillery with an occasional jump is still a ranged lane, not a dedicated diver.
_ENGAGE = {
    "Alli", "Bolt", "Bonnie", "Bull", "Crow", "El Primo", "Kaze", "Kenji", "Kit",
    "Leon", "Mico", "Moe", "Nori", "Ollie", "Shade", "Starr Nova",
}
_RANGED_LANERS = {
    "8-Bit", "Byron", "Colt", "Eve", "Glowy", "Gus", "Lola", "Lumi", "Max", "Najia",
    "Pam", "Pearl", "R-T", "Rico", "Ruffs", "Spike", "Vince", "Wendy",
}
# Straight shots worth screening. A lobber can pressure a lane without giving
# projectile blockers a good target. Avoid treating every controller as a shooter.
_SHOOTERS = {
    "8-Bit", "Amber", "Byron", "Carl", "Chester", "Charlie", "Clancy", "Colette", "Colt", "Crow",
    "Eve", "Finx", "Gale", "Gene", "Gray", "Gus", "Jessie", "Leon", "Lola", "Lou",
    "Max", "Meg", "Najia", "Otis", "Pam", "Pearl", "Penny", "R-T", "Rico", "Ruffs", "Spike",
    "Stu", "Surge", "Tara", "Vince",
}
# Stationary shields and pets are different from projectile deletion. Avoid
# suggesting a sandbag to block piercing shots or provide a bounce target.
_BAD_SCREEN = {"Belle", "Carl", "Janet", "Jessie", "Penny", "Tara"}
_CONTROL = {"Ash", "Buzz", "Emz", "Frank", "Gale", "Gene", "Lou", "Maisie", "Otis", "Sandy", "Willow"}
_BURST = {"Bibi", "Bull", "Chester", "Clancy", "Griff", "Pearl", "R-T", "Shelly", "Spike", "Surge"}
_SUMMONERS = {"Ash", "Charlie", "Eve", "Jessie", "Larry & Lawrie", "Mr. P", "Nita", "Sirius"}
_CHIP_DAMAGE = {"Amber", "Barley", "Byron", "Crow", "Spike", "Squeak", "Willow"}
_HEALERS = {"Berry", "Byron", "Doug", "Glowy", "Jae-Yong", "Pam", "Poco"}


def terrain_cues(traits: frozenset[str]) -> dict[str, Cue]:
    # Only a gadget that can exploit cover or scout grass gets the stronger cue.
    cues = {tag: _TERRAIN[tag] for tag in traits}
    if {"open", "sparse_cover"} <= traits:
        cues["long_lanes"] = _TERRAIN["long_lanes"]
    if "walls" in traits:
        cues["breach"] = _TERRAIN["breach"]
        if "choke" in traits:
            cues["bank"] = _TERRAIN["bank"]
    if "bushy" in traits:
        cues["scout"] = _TERRAIN["scout"]
    return cues


def enemy_cues(opponents: list[Brawler], traits: frozenset[str]) -> dict[str, Cue]:
    """The caller already deduplicated IDs and excluded self and unknown entries."""
    names = {b.name for b in opponents}
    divers = {name for name in names if has_dive_profile(name)}
    engage = divers | (names & _ENGAGE)
    assassins = {b.name for b in opponents if b.cls == "Assassin"}
    ranged = {b.name for b in opponents if b.cls in RANGE or b.name in _RANGED_LANERS}
    marksmen = {b.name for b in opponents if b.cls == "Marksman"}
    throwers = {b.name for b in opponents if b.cls == "Artillery"} | (names & {"Berry", "Willow"})
    shooters = marksmen | (names & _SHOOTERS)
    cues = {}

    def add(tag: str, points: int, targets: set[str], minimum: int = 1) -> None:
        if len(targets) >= minimum:
            cues[tag] = Cue(points, " and ".join(sorted(targets)[:minimum]))

    add("dive", 4, divers)
    add("engage", 3, engage | (names & {"Mina"}))
    # A sniper who can be reached needs immediate peel even on the longest
    # lanes. Six clears the normal three-point margin against long_lanes.
    if engage:
        add("intercept", 6, engage)
    else:
        add("intercept", 6, assassins, 2)
    # Several threats of the same kind can justify a specialist answer. Keep the
    # strongest cue, so a single opponent can never count as two different threats.
    frontline = {b.name for b in opponents if b.cls in FRONTLINE}
    tanks = {b.name for b in opponents if b.cls == "Tank"}
    add("rush", 3, frontline, 2)
    add("melee", 3, tanks - engage, 2)
    add("tanks", 3, tanks, 2)
    add("ranged", 2, ranged, 2)
    if not engage:
        add("clear_lanes", 4, ranged, 2)
    add("marksman", 1, marksmen)
    add("snipers", 3, marksmen, 2)
    add("crossfire", 3, ranged, 3)
    add("shots", 4, shooters, 2)
    add("screen", 3, shooters - _BAD_SCREEN, 2)
    add("single", 1, marksmen - _BAD_SCREEN)
    add("thrower", 2, throwers)
    add("barrage", 4, throwers, 2)
    add("attrition", 3, names & _CHIP_DAMAGE, 2)
    burst = names & _BURST
    add("burst", 2, burst)
    add("burst", 3, burst, 2)
    add("summons", 2, names & _SUMMONERS)
    add("control", 4, names & _CONTROL, 2)
    add("healing", 3, names & _HEALERS)
    add("stealth", 3, names & {"Leon", "Sandy", "Kit"})
    stationary = names & {"8-Bit", "Jessie", "Pam", "Penny", "Wendy"}
    add("stationary", 2, stationary)
    add("stationary", 3, stationary, 2)
    if "walls" in traits:
        add("behind_cover", 3, throwers | (names & {"Rico", "Hank", "Shade", "Sprout"}))
        add("breaker", 3, names & {"Brock", "Colt", "Frank", "Griff", "Shelly"})
    if "bushy" in traits:
        ambushers = assassins | (names & {"Bull", "Jacky", "Rosa", "Shelly"})
        add("ambush", 2, ambushers)
        add("ambush", 3, ambushers, 2)
    return cues


_NONE = Cue(0, "")


def _strongest(tags: tuple[str, ...], cues: dict[str, Cue]) -> Cue:
    return max((cues[tag] for tag in tags if tag in cues), key=lambda cue: cue.points, default=_NONE)


def choose(brawler: Brawler, terrain: dict[str, Cue], enemies: dict[str, Cue],
           default: str, ownership_share: float) -> Choice | None:
    """Use one cue per axis to avoid stacking correlated tags from a single opponent."""
    plays = PLAYS.get(brawler.name)
    if not plays or {p.gadget for p in plays} != {g.name for g in brawler.gadgets}:
        return None

    def score(play: Play) -> tuple[int, Choice]:
        location = _strongest(play.terrain, terrain)
        opponent = _strongest(play.threats, enemies)
        action = play.action
        if opponent.reason:
            action = f"Against {opponent.reason}, {action[0].lower()}{action[1:]}"
        reason = (action + ". " + location.reason).strip()
        return location.points + opponent.points, Choice(play.gadget, reason, opponent.reason)

    (best_score, winner), (other_score, other) = sorted(
        map(score, plays), key=lambda result: result[0], reverse=True
    )
    lead = best_score - other_score
    # To overturn the default require a direct answer or two corroborating cues.
    # For strong ownership preferences, require an extra point of evidence.
    margin = 4 if ownership_share >= 2 / 3 else 3
    if lead >= margin or (lead > 0 and winner.name == default and best_score >= 2):
        return winner
    # A threat can cancel a map-only pick. Explain the counter that restored
    # the usual choice instead of crediting the change to pooled ownership.
    for option in (winner, other):
        if option.name == default and option.opponent:
            return option
    return None
