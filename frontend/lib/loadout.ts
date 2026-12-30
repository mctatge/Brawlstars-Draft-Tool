import type { LoadoutItem, OwnedGear } from "./api";

// Earlier guides returned null gear IDs and called Gadget Cooldown "Gadget Charge".
// Never use a name to override a conflicting ID in a newer guide.
function legacyName(name: string) {
  const key = name.toLowerCase().replace(/[^a-z0-9]/g, "");
  return key === "gadgetcharge" ? "gadgetcooldown" : key;
}

export function inventoryGears(guide: LoadoutItem[], owned: OwnedGear[]) {
  const unique = new Map(owned.map((gear) => [gear.id, gear]));
  const rows = Array.from(unique.values(), (gear) => ({
    gear,
    advice: guide.find((item) => item.id === gear.id)
      ?? guide.find((item) => item.id == null && legacyName(item.name) === legacyName(gear.name)),
  }));
  // selection_rank includes the server's measured-item safeguards. Keep unscored
  // items visible and separate, even when the guide has no matching entries.
  rows.sort(({ advice: a }, { advice: b }) => {
    if (!a || !b) return Number(!!b) - Number(!!a);
    if (a.selection_rank != null && b.selection_rank != null) return a.selection_rank - b.selection_rank;
    return b.fit - a.fit;
  });
  const scored = rows.filter((row) => row.advice).length;
  return {
    rows: rows.map((row, i) => ({ ...row, marked: scored > 2 && i < 2 })),
    scored,
  };
}

// A server recommendation can beat a higher raw fit. Only fall back to
// comparing fits if that option is unavailable in the player's inventory.
export function accessoryChoices(items: LoadoutItem[], owned?: Set<number>) {
  const available = (item: LoadoutItem) => !owned || (item.id != null && owned.has(item.id));
  const rows = [...items].sort((a, b) =>
    Number(available(b)) - Number(available(a)) ||
    Number(b.recommended) - Number(a.recommended) || b.fit - a.fit);
  const eligible = rows.filter(available);
  return rows.map((item) => ({
    item,
    locked: !available(item),
    forced: !!owned && eligible.length === 1 && item === eligible[0],
    marked: eligible.length > 1 && item === eligible[0],
  }));
}
