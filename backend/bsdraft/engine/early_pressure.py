"""Rank-scaled correction to a supported solo continuation forecast.

This fit uses the proposed pick, visible opponents and mode. Apply it once,
after integrating future replies. See docs/model-evaluation.md#early-pressure.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from bsdraft.engine.state import DraftState

# Re-evaluate the residual if the underlying forecast is replaced.
_FORECAST = "939c28e8935d3c3564033bfedd423ea0faf196da73173f82eecfa81a0c85d7f7"
_WEIGHTS = {"Mythic": 1.5, "Legendary": 0.75, "Masters": 0.5}
_BUILDUP = -0.02808439903258164
_RANGE = 0.038212589528927095
_OBJECTIVE = 0.02151084312570033
_CONTEST = {"Bounty", "Gem Grab", "Brawl Ball", "Hot Zone"}

# Training mean of the linear correction for each rank and seat, before scaling.
_CENTER = {
    "Mythic": (0.003371680880941881, 0.007553700496548668, 0.007467991097480706,
               0.0076165658114519565, 0.007528285807225967),
    "Legendary": (0.003124433522162885, 0.007119320747877866, 0.007224650814583322,
                  0.007222391856234262, 0.007221013182601055),
    "Masters": (0.0031012962433366723, 0.007170140903860922, 0.007357379639390342,
                0.0073208998180376485, 0.007298120541801772),
}

# Movement in the regular attack counts as a fast start regardless of walk speed.
_ATTACK_MOVE = {16000011, 16000075, 16000085, 16000094, 16000095, 16000097, 16000107}
_RAMPS = {16000038, 16000072, 16000083, 16000110}  # Surge, Pearl, Clancy, Vince

# Frozen December 8 kit estimates in tiles/second and tiles. These proxies
# describe the base kit without trying to predict items or an in-game route.
_KITS = {
    16000000: (2.6667, 7.67),  # Shelly
    16000001: (2.5, 9.0),  # Colt
    16000002: (2.6667, 5.33),  # Bull
    16000003: (2.5, 9.0),  # Brock
    16000004: (2.5, 9.67),  # Rico
    16000005: (2.5, 7.67),  # Spike
    16000006: (2.5, 7.33),  # Barley
    16000007: (2.5, 9.0),  # Jessie
    16000008: (2.5, 6.0),  # Nita
    16000009: (2.6667, 7.33),  # Dynamike
    16000010: (2.6667, 3.0),  # El Primo
    16000011: (2.85, 2.67),  # Mortis
    16000012: (2.85, 8.67),  # Crow
    16000013: (2.5, 7.0),  # Poco
    16000014: (2.5, 8.67),  # Bo
    16000015: (2.5, 10.0),  # Piper
    16000016: (2.5, 9.0),  # Pam
    16000017: (2.5, 8.0),  # Tara
    16000018: (2.6667, 6.0),  # Darryl
    16000019: (2.5, 8.67),  # Penny
    16000020: (2.6667, 6.0),  # Frank
    16000021: (2.5, 5.67),  # Gene
    16000022: (2.5, 8.67),  # Tick
    16000023: (2.85, 9.67),  # Leon
    16000024: (2.6667, 3.67),  # Rosa
    16000025: (2.5, 8.33),  # Carl
    16000026: (2.85, 3.67),  # Bibi
    16000027: (2.0, 10.0),  # 8-Bit
    16000028: (2.6667, 6.0),  # Sandy
    16000029: (2.5, 10.0),  # Bea
    16000030: (2.5, 6.67),  # Emz
    16000031: (2.5, 7.0),  # Mr. P
    16000032: (2.85, 8.33),  # Max
    16000034: (2.6667, 3.33),  # Jacky
    16000035: (2.5, 8.33),  # Gale
    16000036: (2.5, 8.67),  # Nani
    16000037: (2.5, 5.0),  # Sprout
    16000038: (2.35, 6.67),  # Surge
    16000039: (2.5, 8.67),  # Colette
    16000040: (2.5, 8.33),  # Amber
    16000041: (2.5, 9.33),  # Lou
    16000042: (2.5, 10.0),  # Byron
    16000043: (2.85, 2.0),  # Edgar
    16000044: (2.5, 9.0),  # Ruffs
    16000045: (2.5, 7.67),  # Stu
    16000046: (2.5, 10.0),  # Belle
    16000047: (2.5, 7.67),  # Squeak
    16000048: (2.5, 7.67),  # Grom
    16000049: (2.6667, 2.67),  # Buzz
    16000050: (2.5, 8.33),  # Griff
    16000051: (2.5, 4.67),  # Ash
    16000052: (2.85, 9.0),  # Meg
    16000053: (2.5, 9.0),  # Lola
    16000054: (2.6667, 2.67),  # Fang
    16000056: (2.5, 9.33),  # Eve
    16000057: (2.5, 4.0),  # Janet
    16000058: (2.1, 9.0),  # Bonnie
    16000059: (2.5, 9.0),  # Otis
    16000060: (2.6667, 3.0),  # Sam
    16000061: (2.5, 9.33),  # Gus
    16000062: (2.6667, 5.33),  # Buster
    16000063: (2.6667, 8.33),  # Chester
    16000064: (2.5, 9.0),  # Gray
    16000065: (2.5, 9.0),  # Mandy
    16000066: (2.5, 10.0),  # R-T
    16000067: (2.5, 7.33),  # Willow
    16000068: (2.5, 8.67),  # Maisie
    16000069: (2.5, 3.33),  # Hank
    16000070: (2.85, 5.33),  # Cordelius
    16000071: (2.6667, 3.33),  # Doug
    16000072: (2.5, 9.0),  # Pearl
    16000073: (2.6667, 6.0),  # Chuck
    16000074: (2.5, 9.0),  # Charlie
    16000075: (2.85, 4.0),  # Mico
    16000076: (2.85, 3.67),  # Kit
    16000077: (2.6667, 7.33),  # Larry & Lawrie
    16000078: (2.5, 8.0),  # Melodie
    16000079: (2.85, 10.0),  # Angelo
    16000080: (2.5, 4.0),  # Draco
    16000081: (2.85, 2.0),  # Lily
    16000082: (2.5, 6.33),  # Berry
    16000083: (2.5, 7.67),  # Clancy
    16000084: (2.6667, 7.67),  # Moe
    16000085: (2.85, 2.67),  # Kenji
    16000086: (2.85, 3.67),  # Shade
    16000087: (2.5, 6.33),  # Juju
    16000089: (2.5, 7.67),  # Meeple
    16000090: (2.6667, 6.33),  # Ollie
    16000091: (2.5, 8.0),  # Lumi
    16000092: (2.6667, 8.33),  # Finx
    16000093: (2.6667, 8.33),  # Jae-Yong
    16000094: (2.85, 2.67),  # Kaze
    16000095: (2.6667, 2.67),  # Alli
    16000096: (2.6667, 3.33),  # Trunk
    16000097: (2.6667, 8.0),  # Mina
    16000098: (2.6667, 7.33),  # Ziggy
    16000099: (2.5, 10.0),  # Pierce
    16000100: (2.85, 2.33),  # Gigi
    16000101: (2.6667, 7.33),  # Glowy
    16000102: (2.5, 7.33),  # Sirius
    16000103: (2.6667, 6.0),  # Najia
    16000104: (2.6667, 2.67),  # Damian
    16000105: (2.85, 5.67),  # Starr Nova
    16000106: (1.8167, 0.8),  # Bolt
    16000107: (2.85, 8.33),  # Nori
    16000108: (2.6667, 8.0),  # Wendy
    16000109: (2.5, 9.0),  # Cosmo
    16000110: (2.5, 8.33),  # Vince
    16000111: (2.5, 8.67),  # Thunder Frogs
}


def _unit(value: float) -> float:
    return min(1.0, max(0.0, value))


_FAST = {bid: 1.0 if bid in _ATTACK_MOVE else _unit((speed - 2.5) / 0.35)
         for bid, (speed, _) in _KITS.items()}
_VS = {bid: _BUILDUP * (bid in _RAMPS) + _RANGE * _unit((reach - 7) / 2)
       for bid, (_, reach) in _KITS.items()}


def adjust(state: DraftState, pool: Sequence[int], forecast: np.ndarray,
           bundle_digest: str) -> np.ndarray:
    """Adjust only the covered public pool, before substituting any new entrants."""
    rank = state.rank_bracket
    pos = len(state.our_team) + len(state.their_team)
    if bundle_digest != _FORECAST or rank not in _WEIGHTS or pos >= 5:
        return forecast

    opportunity = _OBJECTIVE if state.mode in _CONTEST else 0.0
    if state.their_team:
        opportunity += sum(_VS[b] for b in state.their_team) / len(state.their_team)
    fast = np.array([_FAST[b] for b in pool])
    delta = _WEIGHTS[rank] * (fast * opportunity - _CENTER[rank][pos])
    # Shift log odds without taking log(0), including at either endpoint.
    return forecast / (forecast + (1.0 - forecast) * np.exp(-delta))
