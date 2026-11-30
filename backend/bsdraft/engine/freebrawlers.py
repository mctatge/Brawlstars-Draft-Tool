"""Historical free-brawler inference for matches before the November 2026 Ranked refresh.

Under the former rules, free loans had no low-power tail in their Ranked usage.
Since every entrant must now be Power 11, the histogram cannot distinguish loans
from owned brawlers. Current eligibility comes from the dated reference rotation.
"""
from __future__ import annotations

from typing import Mapping

# The power a free brawler is handed out at (fully maxed). The signal is the *absence* of the
# sub-max tail that levelling owners produce.
FIELDED_POWER = 11
# Stop historical inference at the first UTC day of the November update.
POWER_INFERENCE_END_TS = 1793664000

# Recent-window horizon for the signal, anchored to the newest match (NOT the wall clock, so a
# stalled crawl freezes the live set instead of draining it — same rule as map_games_recent).
# 2 days: enough Ranked volume for a stable read (tens of thousands of slots/day) while still
# reacting to a fresh grant within a day, and short enough not to smear a brawler's own
# free/not-free transition.
FREE_WINDOW_DAYS = 2.0

# Gate. Below MIN_SLOTS the read is too thin to trust (small-sample brawlers can hit 0% by luck).
# A free brawler shows ~0% sub-max; the nearest non-free sits above 1%, so 0.5% is mid-gap — well
# clear of the free cluster (≤0.07%) and of the non-free floor (≥1.2%). Asserting "free" wrongly
# is the cardinal error (it recommends a brawler the player can't field), so both gates are
# deliberately conservative; a truly-free brawler clears them with a wide margin.
MIN_SLOTS = 300
MAX_SUBMAX_FRAC = 0.005


def submax_fraction(power_hist: Mapping[int, float]) -> float:
    """Fraction of a brawler's recent slots below :data:`FIELDED_POWER`. ``0.0`` for an empty
    histogram (no evidence — the caller's MIN_SLOTS gate rejects it before this matters)."""
    total = sum(power_hist.values())
    if total <= 0:
        return 0.0
    sub = sum(c for p, c in power_hist.items() if p < FIELDED_POWER)
    return sub / total


def detect_free(
    power_counts: Mapping[int, Mapping[int, float]],
    *,
    min_slots: int = MIN_SLOTS,
    max_submax_frac: float = MAX_SUBMAX_FRAC,
) -> frozenset:
    """Brawler ids that look **free right now**, from ``{brawler_id: {power: recent_slot_count}}``.

    A brawler qualifies when it has at least ``min_slots`` recent Ranked slots and at most
    ``max_submax_frac`` of them below :data:`FIELDED_POWER`. Both gates must hold — the sample
    gate keeps a lucky small sample out, the tail gate is the actual free signal.
    """
    out = set()
    for bid, hist in power_counts.items():
        total = sum(hist.values())
        if total < min_slots:
            continue
        if submax_fraction(hist) <= max_submax_frac:
            out.add(bid)
    return frozenset(out)


def free_report(power_counts: Mapping[int, Mapping[int, float]], names: Mapping[int, str]) -> str:
    """Human-readable audit of the detector over a histogram — every brawler sorted by sub-max
    fraction, with the free/not-free line marked. For ``scripts`` / CI diagnostics, not serving."""
    rows = []
    for bid, hist in power_counts.items():
        total = sum(hist.values())
        rows.append((submax_fraction(hist), total, names.get(bid, str(bid))))
    rows.sort()
    free = detect_free(power_counts)
    lines = [f"free brawlers ({len(free)}): " +
             ", ".join(sorted(names.get(b, str(b)) for b in free))]
    for frac, total, name in rows:
        tag = "FREE" if any(names.get(b, str(b)) == name for b in free) else ""
        flag = "" if total >= MIN_SLOTS else " (thin)"
        lines.append(f"  {name:<16} slots={int(total):<7} subP11={100*frac:.3f}%{flag}  {tag}")
    return "\n".join(lines)
