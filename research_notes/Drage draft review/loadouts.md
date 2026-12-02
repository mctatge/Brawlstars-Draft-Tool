# Pro loadouts vs `/api/loadout` (Dec 2, 2026)

## Method

The pre-match "Final Preparation" screen shows the gadget, star power and both gears for all three players on the recorder's team. Frames were read from 7 Drage uploads (Nov 6 – Dec 1): [YitwQlb1ieA](https://www.youtube.com/watch?v=YitwQlb1ieA), [Vx7f0RyG08M](https://www.youtube.com/watch?v=Vx7f0RyG08M), [ZF1_jtbiJyU](https://www.youtube.com/watch?v=ZF1_jtbiJyU), [xeUk5MXdr7s](https://www.youtube.com/watch?v=xeUk5MXdr7s), [zfVedb9S98w](https://www.youtube.com/watch?v=zfVedb9S98w), [05Qn_42iZRQ](https://www.youtube.com/watch?v=05Qn_42iZRQ) and [obVJbstm4RE](https://www.youtube.com/watch?v=obVJbstm4RE). Each icon was matched against Brawlify's `/regular/` icon art. Shade's in-game loadout screen confirmed the icon-to-name mapping.

That gives 52 loadouts across 7 videos: 18 are Drage's (Masters II–Pro), and 34 are his ranked teammates. Each was compared with `loadout_advice(brawler, mode, enemies)`. Enemy picks are included where the draft was known.

- Data: [loadout-observations.jsonl](./loadout-observations.jsonl)
- Comparison: [loadout-comparison.json](./loadout-comparison.json) (before the fixes), [loadout-comparison-after.json](./loadout-comparison-after.json) (after)
- Script: [loadout_compare.py](./loadout_compare.py), run from the repo root with `PYTHONPATH=backend`

Rows marked `*_conf: medium` were hard to read at 1080p. Janet's star power (Stage View vs Vocal Warm Up) could not be told apart.

## Results

| | Agreement |
|---|---|
| Gadget | 25 / 51 |
| Star power | 25 / 51 |
| Gear slots | 58 / 104 |

### Gears are the clearest miss

| Gear | Pros (of 52) | Ours (of 52) |
|---|---:|---:|
| Shield | 51 | 45 |
| Damage | 36 | 15 |
| Health | 2 | **36** |
| Vision | 13 | 0 |
| Speed | 2 | 8 |

- **Shield is on every loadout but one.** Damage is the default second gear in every mode.
- **Health almost never appears.** [gears.json](../../data/reference/gears.json) gives Health +0.20 in Knockout and +0.15 in Gem Grab and Hot Zone. That lifts it over Damage for every non-Damage-Dealer class.
- **Vision is the Gem Grab gear.** 9 of 11 Gem Grab loadouts ran it (Undermine and Gem Fort). The guide's +0.18 for Gem Grab never beats Health's +0.15 plus Health's higher base.

### Tie-breaking decides many gadget picks

11 of 26 gadget mismatches are ties. Both of the brawler's gadgets land in the same effect bucket, so they get the same `fit`, and `max()` returns whichever comes first in the catalog. The same brawler is then wrong every time it appears:

- **Gus:** Knockback Spirit, 5/5. We pick Kooky Popper (both scored "damage").
- **Rico:** Multiball, 4/5. We pick Multiball Launcher.
- **Mandy and Doug** follow the same pattern (both items scored "reload" and "sustain" respectively).

### Classifier misreads behind other misses

- **Amber:** Wild Flames, 6/6. We pick Scorchin Siphon. Wild Flames has no keyword and falls to "utility"; Scorchin Siphon reads as "reload".
- **Ollie:** All Eyez On Me, a hypnotize gadget, is scored "utility". `_CC_KIT_OVERRIDES` already marks Ollie as CC for the enemy-team read, but "hypnotize" is not in `_EFFECT_KEYWORDS`.
- **Gale:** North Wind Wall ("redirects enemy projectiles") is scored "utility". `_PROJECTILE_DEFENSE_RE` only matches "destroy … incoming projectiles".
- **Gray:** Fake Injury (damage *reduction*) is scored "damage". The heuristic still picks it, for the wrong reason.
- **Melodie:** Extended Mix (notes last longer) is scored "range". The SP pick still matched 2/3.
- **Rico:** Robo Retreat ("runs faster") is scored "utility". It is not a mobility keyword.

### Where we agree

These matched on both gadget and star power: Mina, Gigi, Brock, Darryl, Mr. P, and Shade into Edgar. Drage changed Shade's gadget from Jump Scare to Longarms during prep, landing on our pick.

## After the fixes (same day)

Three changes went into `engine/loadout.py` and `gears.json` (summary in [docs/item-winrate.md](../../docs/item-winrate.md)):

| | Before | After |
|---|---|---|
| Gadget | 25 / 51 | 29 / 51 |
| Star power | 25 / 51 | 24 / 51 |
| Gear slots | 58 / 104 | **94 / 104** |

| Gear | Pros | Ours before | Ours after |
|---|---:|---:|---:|
| Shield | 51 | 45 | 52 |
| Damage | 36 | 15 | 41 |
| Vision | 13 | 0 | 11 |
| Health | 2 | 36 | 0 |
| Speed | 2 | 8 | 0 |

- **Gained:** Gus's Knockback Spirit in Gem Grab (3 rows, now read as control), Ollie's All Eyez On Me, Rico's Robo Retreat in Gem Grab, Melodie's Fast Beats in Knockout.
- **Lost:** Kit's Overly Attached. It matched before only because "longer" misread it as range.
- **Coin flips:** Shade (Jump Scare vs Longarms) and Rico's star power in non-Gem-Grab modes split between pros, so the tie-break moves one row each way.
- **Still missed:** Amber's Wild Flames (6/6, no recognizable effect), Rico's Multiball (no keyword), Gus's Knockback Spirit in Bounty (damage outranks control there), Mandy, Doug and Najia.

The gear rebalance is the only change tuned toward this sample, and its test asserts the pattern (Shield always, Vision only in Gem Grab, Health never by default), not the 94.

## Limits

- **Small, selected sample.** One creator's uploads and his random teammates; Heist and Brawl Ball have 3 and 2 rows.
- **Repeated brawlers.** Amber (6), Gus (5) and Rico (5) recur, so each per-item finding rests on a few distinct players.
- **Two kinds of pick.** A pro's loadout is part habit and part preference. The gear result is consistent across modes and players; single-brawler item picks are weaker evidence.
- **Enemy loadouts are not visible.** The pre-match screen hides the red team's loadouts.
