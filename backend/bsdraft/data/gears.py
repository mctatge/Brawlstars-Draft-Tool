"""Stable gear identities shared by ownership, the item table and loadout advice."""

import re

# Supercell /players gear IDs, verified against the December 6, 2026 profile batch.
# IDs take precedence over localized labels. Only these six are offered for purchase.
UNIVERSAL_GEARS = {
    62000000: "Speed",
    62000001: "Health",
    62000002: "Damage",
    62000003: "Vision",
    62000004: "Shield",
    62000017: "Gadget Cooldown",
}


def gear_key(name: str) -> str:
    """Join older guide and player names without conflating Reload Speed and Speed."""
    key = re.sub(r"[^a-z0-9]", "", (name or "").lower())
    return "gadgetcooldown" if key == "gadgetcharge" else key


def owned_gear_key(gear_id: int, name: str) -> str:
    """Keep distinct non-universal IDs as separate occupied slots."""
    if gear_id in UNIVERSAL_GEARS:
        return gear_key(UNIVERSAL_GEARS[gear_id])
    if gear_id >= 62000000:
        return f"gear:{gear_id}"
    return gear_key(name)  # legacy roster without a valid gear ID
