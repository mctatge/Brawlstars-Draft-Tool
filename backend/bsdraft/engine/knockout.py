"""Masters Knockout recommendation bonuses. See docs/model-evaluation.md#knockout-ranking.

These are shared interactions between base-kit capabilities and the revealed draft.
Only the ranking score receives the bonus. The model and its rollout never see it.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from typing import NamedTuple, Sequence

import numpy as np

from bsdraft.constants import REFERENCE_DIR
from bsdraft.engine.state import DraftState

_PATH = REFERENCE_DIR / "knockout.json"
_SHA256 = "56e77dd8e0b9979c1f5bc1183112de190631d857f9ac4432ec0a6b975ca116a7"
_FORECAST = "939c28e8935d3c3564033bfedd423ea0faf196da73173f82eecfa81a0c85d7f7"


class _Kit(NamedTuple):
    # The first five columns are the capabilities being ranked.
    ranged_control: float
    pressure: float
    wide_attack: float
    breaker: float
    area: float
    # Visible situations that create a use for those capabilities.
    exposed: float
    setup: float
    mobile_range: float
    needs_cover: float
    wants_open: float
    immobile: float


@lru_cache(maxsize=1)
def _load():
    try:
        raw = _PATH.read_bytes()
    except OSError:
        return None
    # Pin the four maps, historical pick counts, column order and kit revision together.
    if hashlib.sha256(raw).hexdigest() != _SHA256:
        return None
    data = json.loads(raw)
    kits = {int(b): _Kit(*row) for b, row in data["kits"].items()}
    maps = {}
    for mid, row in data["maps"].items():
        row["picks"] = {int(b): n for b, n in row["picks"].items()}
        maps[int(mid)] = row
    return kits, maps


def _opportunities(state, position, kits, board):
    allies = [kits[b] for b in state.our_team]
    enemies = [kits[b] for b in state.their_team]
    setup = max(k.setup for k in enemies)
    mobile = max(k.mobile_range for k in enemies)
    if position <= 3:
        exposed = max((k.exposed for k in allies), default=0.0)
        covered = max((k.ranged_control for k in allies), default=0.0)
        return (0.08 * exposed * (1 - covered), 0.24 * setup, 0.12 * mobile, 0., 0.)

    wall = spawn = 0.
    if position >= 5:
        cover = max(k.needs_cover for k in enemies)
        pinned = max(k.immobile for k in enemies)
        if position == 5:
            # One enemy reply remains. Its cover dependence comes from historical
            # Masters usage among unbanned, unlocked choices, never the player's roster.
            used = state.picked_or_banned()
            total = need = 0.
            for bid, n in board["picks"].items():
                if bid not in used:
                    total += n
                    need += n * kits[bid].needs_cover
            if total:
                cover = max(cover, need / total)
            pinned = max(pinned, max(k.immobile for k in allies))
        wall = (0.23 * board["wall"] * max(cover, max(k.wants_open for k in allies))
                * (1 - 0.5 * max(k.needs_cover for k in allies))
                * (1 - max(k.breaker for k in allies)))
        spawn = 0.07 * board["choke"] * pinned * (1 - max(k.area for k in allies))
    return (0., 0.12 * setup, 0.08 * mobile, wall, spawn)


def ranking_bonus(state: DraftState, candidates: Sequence[int], probabilities: np.ndarray,
                  position: int) -> np.ndarray | None:
    """Score increments in candidate order for a supported, one-based forecast turn."""
    if (state.rank_bracket != "Masters" or state.mode != "Knockout"
            or state.blind or not state.solo_queue or not 2 <= position <= 6
            or not (state.sixth_pick_blend if position == 6 else state.counterpick_risk)
            or len(candidates) == 0):
        return None
    from bsdraft.engine import late_strength
    from bsdraft.engine.scoring import draft_position

    if late_strength._SHA256 != _FORECAST or draft_position(state) != position - 1:
        return None
    snapshot = _load()
    if snapshot is None:
        return None
    kits, maps = snapshot
    board = maps.get(state.map_id)
    if board is None or not all(b in kits for b in (*state.our_team, *state.their_team)):
        return None
    opportunity = _opportunities(state, position, kits, board)
    if not any(opportunity):
        return None
    center = board["center"]
    # New entrants without a kit keep their original score.
    skills = np.array([kits[b][:5] if b in kits else center for b in candidates])
    shift = (skills - center) @ opportunity
    # Express the tested log-odds shift in score units. This algebraic form of
    # sigmoid(logit(p) + shift) - p stays finite at 0 and 1 and is exact at zero.
    p = np.asarray(probabilities, dtype=float)
    p = np.where(np.isfinite(p), p, 0.)  # no bonus for a missing individual forecast
    change = np.expm1(shift)
    share = 0.40 / (0.75 if position == 2 else 0.80)
    return share * p * (1.0 - p) * change / (1.0 + p * change)
