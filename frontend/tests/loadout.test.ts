import { strict as assert } from "node:assert";
import { test } from "node:test";
import { loadoutQuery, type LoadoutItem } from "../lib/api";
import { accessoryChoices, inventoryGears } from "../lib/loadout";

const gear = (id: number, name: string) => ({ id, name, level: 3 });
const advice = (id: number | null, name: string, fit: number, selection_rank?: number): LoadoutItem => ({
  id, name, fit, selection_rank, kind: "gear", source: "curated", recommended: false,
  description: "", effect: "", image_url: "", why: "",
});

const sprout = [
  gear(62000000, "SPEED"), gear(62000004, "SHIELD"),
  gear(62000003, "VISION"), gear(62000006, "SUPER CHARGE"),
];
const guide = [
  advice(62000004, "Shield", .8, 1),
  advice(62000002, "Damage", .6, 2),
  { ...advice(62000006, "Super Charge", .43, 3), owned_only: true },
  advice(62000003, "Vision", .45, 4),
  advice(62000000, "Speed", .47, 5),
];

test("Sprout uses the server's gear order within the owned inventory, even when raw fit disagrees", () => {
  const { rows } = inventoryGears(guide, sprout);
  assert.deepEqual(rows.filter(r => r.marked).map(r => r.advice?.name), ["Shield", "Super Charge"]);
  assert.deepEqual(rows.map(r => r.advice?.name), ["Shield", "Super Charge", "Vision", "Speed"]);
});

test("ID wins over a renamed gear, and a conflicting ID is unscored", () => {
  const { rows } = inventoryGears(guide, [gear(62000003, "Shield"), gear(999, "Speed")]);
  assert.equal(rows[0].advice?.name, "Vision");
  assert.equal(rows[1].advice, undefined);
});

test("an old guide still recognizes Gadget Cooldown and falls back to fit", () => {
  const old = [advice(null, "Gadget Charge", .6), advice(null, "Speed", .4), advice(null, "Shield", .8)];
  const { rows } = inventoryGears(old, [sprout[0], sprout[1], gear(62000017, "GADGET COOLDOWN")]);
  assert.deepEqual(rows.filter(r => r.marked).map(r => r.gear.id), [62000004, 62000017]);
});

test("a forced pair, missing guide or unscored option never creates an extra pick", () => {
  const pair = sprout.slice(0, 2);
  assert.equal(inventoryGears(guide, [...pair, pair[0]]).rows.length, 2);
  for (const owned of [pair.slice(0, 1), pair, [...pair, gear(999, "New")]]) {
    assert.equal(inventoryGears(guide, owned).rows.some(r => r.marked), false);
  }
  assert.equal(inventoryGears([], sprout).scored, 0);
  const mixed = inventoryGears(guide, [...sprout, gear(999, "New")]);
  assert.equal(mixed.scored, 4);
  assert.equal(mixed.rows.filter(r => r.marked).length, 2);
  assert.equal(mixed.rows.find(r => r.gear.id === 999)?.marked, false);
});

test("a forced accessory stays distinct from a recommended choice", () => {
  const items = [
    { ...advice(1, "First", .8), kind: "gadget" as const },
    { ...advice(2, "Second", .6), kind: "gadget" as const, recommended: true },
  ];
  const forced = accessoryChoices(items, new Set([1]));
  assert.equal(forced[0].forced, true);
  assert.equal(forced[0].marked, false);
  assert.equal(forced[1].locked, true);
  assert.equal(accessoryChoices(items, new Set()).every(r => r.locked), true);
  for (const ids of [undefined, new Set([1, 2])]) {
    assert.equal(accessoryChoices(items, ids).find(r => r.marked)?.item.id, 2);
  }
});

test("cache keys separate maps in the same mode and preserve the actual enemy lineup", () => {
  const query = (map: number, enemies?: number[]) => loadoutQuery(16000037, "Knockout", map, enemies);
  const first = query(15000368, [1, 2]);
  assert.notEqual(first, query(15000369, [1, 2]));
  assert.notEqual(first, query(15000368, [1]));
  assert.equal(new URLSearchParams(first).get("map_id"), "15000368");
  assert.equal(new URLSearchParams(first).get("enemies"), "1,2");
  assert.equal(new URLSearchParams(query(15000368, [])).has("enemies"), false);
});
