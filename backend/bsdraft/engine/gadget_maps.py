"""Curated terrain cues for gadget advice.

Reviewed against the Brawlify layouts linked from data/reference/maps.json
(https://cdn.brawlify.com/maps/regular/{map_id}.png) for the Dec 8, 2026 board
rotation and the Worlds, APAC and Drage drafts. Recheck a layout when it changes.

* open: sustained long sightlines in contested lanes.
* walls: breaking cover can open important firing lines or approaches.
* sparse_cover: few worthwhile wall breaks. Water and indestructible walls
  can still divide lanes. Intermediate maps get neither wall tag.
* opening: a central barrier can be removed to create a direct route out of spawn or across mid.
* bushy: connected grass hides approaches into fights.
* choke: traffic concentrates through narrow entrances or crossings.
* water: crossing water can bypass a significant detour.

These are independent tactical judgments. An open lane can coexist with a
valuable wall break elsewhere on the same map.
"""

_MAP_TRAITS = {
    (15000083, "Bounty"): frozenset({"open"}),                          # Dry Season
    (15000022, "Bounty"): frozenset({"open", "walls"}),                 # Hideout
    (15000082, "Bounty"): frozenset({"walls", "bushy", "choke"}),       # Layer Cake
    (15000005, "Bounty"): frozenset({"open", "sparse_cover"}),          # Shooting Star

    (15000132, "Brawl Ball"): frozenset({"walls", "bushy", "choke"}),   # Center Stage
    (15000118, "Brawl Ball"): frozenset({"walls", "choke"}),            # Pinball Dreams
    (15000050, "Brawl Ball"): frozenset({"walls", "bushy", "choke"}),   # Sneaky Fields
    (15000025, "Brawl Ball"): frozenset({"walls", "choke"}),            # Triple Dribble
    (15000026, "Brawl Ball"): frozenset({"walls", "bushy", "choke"}),   # Pinhole Punt
    (15000143, "Brawl Ball"): frozenset({"walls", "bushy"}),            # Beach Ball

    (15000115, "Gem Grab"): frozenset({"bushy", "choke"}),              # Double Swoosh
    (15000010, "Gem Grab"): frozenset({"bushy", "sparse_cover"}),       # Gem Fort
    (15000007, "Gem Grab"): frozenset({"walls", "bushy", "choke"}),     # Hard Rock Mine
    (15000011, "Gem Grab"): frozenset({"walls", "bushy"}),              # Undermine
    (15000008, "Gem Grab"): frozenset({"walls", "choke"}),              # Crystal Arcade
    (15000009, "Gem Grab"): frozenset({"walls", "bushy"}),              # Deathcap Trap

    (15000072, "Heist"): frozenset({"open", "water", "sparse_cover"}),  # Bridge Too Far
    (15000053, "Heist"): frozenset({"walls", "bushy", "choke"}),        # Hot Potato
    (15000018, "Heist"): frozenset({"open", "bushy", "choke", "water", "opening"}),  # Kaboom Canyon
    (15000019, "Heist"): frozenset({"open", "water", "choke"}),         # Safe Zone

    (15000306, "Hot Zone"): frozenset({"walls", "choke"}),              # Dueling Beetles
    (15000292, "Hot Zone"): frozenset({"walls", "choke"}),              # Open Business
    (15000293, "Hot Zone"): frozenset({"walls", "choke", "water"}),     # Parallel Plays
    (15000300, "Hot Zone"): frozenset({"open", "bushy", "water"}),      # Ring Of Fire

    (15000368, "Knockout"): frozenset({"walls", "choke"}),              # Belles Rock
    (15000440, "Knockout"): frozenset({"walls", "bushy", "choke"}),     # Flaring Phoenix
    (15000703, "Knockout"): frozenset({"open", "walls"}),               # New Horizons
    (15000548, "Knockout"): frozenset({"open", "choke", "opening"}),    # Out In The Open
    (15000367, "Knockout"): frozenset({"walls", "bushy", "water"}),     # Goldarm Gulch
}

# These event layouts retain the relevant traits of their regular counterparts.
# Other same-name variants require a separate review.
_EVENT_MAPS = {
    15001310: 15000143,  # Beach Ball
    15001311: 15000050,  # Sneaky Fields
    15001312: 15000025,  # Triple Dribble
    15001316: 15000367,  # Goldarm Gulch
    15001317: 15000368,  # Belles Rock
    15001318: 15000548,  # Out In The Open
    15001319: 15000007,  # Hard Rock Mine
    15001320: 15000115,  # Double Swoosh
    15001321: 15000011,  # Undermine
}


def map_traits(map_id: int | None, mode: str) -> frozenset[str]:
    """Skip terrain advice when the exact map and mode have no reviewed profile."""
    regular_id = _EVENT_MAPS.get(map_id, map_id)
    return _MAP_TRAITS.get((regular_id, mode), frozenset())
