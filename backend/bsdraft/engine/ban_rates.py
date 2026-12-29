"""Map and rank frequencies for solo bans and the Masters pick shortlist, frozen at a season boundary."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

from bsdraft.constants import REFERENCE_DIR
from bsdraft.data.balance_eras import current_balance_era

PATH = REFERENCE_DIR / "ban_rates.json"
MIN_DRAFTS = 100
PRIOR = 20  # pseudo-opportunities at the served map usage rate


@dataclass(frozen=True)
class BanRates:
    drafts: int
    # Brawler -> team bans, drafts closed by either team, actual selections.
    counts: dict[int, tuple[int, int, int]]

    def usage(self, bid: int, base: float) -> float:
        _, closed, picks = self.counts.get(bid, (0, 0, 0))
        return (picks + PRIOR * base) / (self.drafts - closed + PRIOR)

    def enemy_ban(self, bid: int) -> float:
        return self.counts.get(bid, (0, 0, 0))[0] / (2 * self.drafts)


@lru_cache(maxsize=1)
def _load():
    try:
        data = json.loads(PATH.read_bytes())
        era = current_balance_era()
        if not era or data["era"] != era.id or data["start"] != era.start_ts:
            return None
        if type(data["before"]) is not int or data["before"] <= era.start_ts:
            return None
        tables = {}
        observed = set()
        for rank, mid, n, raw in data["rows"]:
            if type(n) is not int or n < MIN_DRAFTS or (rank, mid) in tables:
                return None
            counts = {}
            for key, (slots, closed, picks) in raw.items():
                if not all(type(v) is int for v in (slots, closed, picks)):
                    return None
                if not (0 <= closed <= slots <= 2 * closed and 0 <= picks <= n - closed):
                    return None
                counts[int(key)] = (slots, closed, picks)
                if picks:
                    observed.add(int(key))
            if any(sum(row[i] for row in counts.values()) != 6 * n for i in (0, 2)):
                return None
            tables[rank, mid] = BanRates(n, counts)
        # Zero picks on this map and no opportunity to be picked in this era
        # are different. Never assign a future Ranked entrant a historical zero.
        for table in tables.values():
            for bid in set(table.counts) - observed:
                del table.counts[bid]
            for bid in observed:
                table.counts.setdefault(bid, (0, 0, 0))
        return era, data["before"], tables
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return None


def for_board(state, stats) -> BanRates | None:
    """Only friendly bans can be visible when pricing an opposing ban."""
    if state.our_team or state.their_team or len(state.bans) > 2:
        return None
    return for_draft(state, stats)


def for_draft(state, stats) -> BanRates | None:
    """Share the validated snapshot across phases without relaxing ban eligibility."""
    if (
        not state.solo_queue
        or state.blind
        or state.rank_bracket not in ("Masters", "Legendary", "Mythic")
        or getattr(stats, "bracket", None) != state.rank_bracket
    ):
        return None
    loaded = _load()
    if loaded is None:
        return None
    era, before, tables = loaded
    if (
        getattr(stats, "analysis_era_id", "") != era.id
        or getattr(stats, "analysis_start_ts", 0) != era.start_ts
        or getattr(stats, "ts_max", 0) < before
    ):
        return None
    return tables.get((state.rank_bracket, state.map_id))
