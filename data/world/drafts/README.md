# World-model drafts (unverified)

The first real-source inputs for the spatial world model. Every file is a draft: the strict loader
refuses them until a person reviews the flagged items and relabels them `human_verified`.

| File | What | Source |
| --- | --- | --- |
| `hard_rock_mine.json` | Hard Rock Mine (Gem Grab, map 15000007) as a 23×35 semantic grid with spawns and a 3×3 gem-mine objective region | Brawlify catalog PNG (SHA-256 pinned), decoded by `backend/scripts/decode_mine_map.py` |
| `mechanics_10_brawlers.json` | Power-11 body and base-attack mechanics for Shelly, Colt, Bull, Brock, Rico, Dynamike, El Primo, Piper, 8-Bit, Tara | Brawl Stars fandom wiki, each page pinned by revision id and wikitext SHA-256 |
| `mechanics_all_brawlers.json` | Power-11 body, base attack and a few super numbers for all 109 released brawlers, machine-extracted (no article reading, no review) | Same wiki, via `backend/scripts/extract_wiki_mechanics.py`; every page pinned by revision id and wikitext SHA-256. Infobox values agree with the hand-sourced 10 exactly; attack kind and splash are keyword reads of the attack section (`article_heuristic`), and unpublished fields stay `ASSUMPTION` or `missing` |

**How the map was checked.** The decoded object counts match the wiki map infobox exactly
(138 bush, 10 indestructible, 76 breakable = 28 + 14 blocks + 10 boxes + 24 barrels), and the
grid equals its 180° rotation. The `review` block lists the remaining assumptions (outer margin,
walkable mine) and a reviewer checklist.

**How mechanics were sourced.** Every value carries `source` (`infobox`, `article` or
`ASSUMPTION`) and its evidence. Health and damage are the wiki's level-1 infobox values scaled by
the wiki template's own Power-11 formula. Flagged assumptions, never silently filled:

- 300 game units per tile (converts move and projectile speeds).
- Collision radius 0.4 tiles for every brawler (no published value).
- 3 ammo for every brawler.
- Minimum range 0.
- Attack duration (`unload_seconds`) 0.5 s for Shelly, Bull, Dynamike and Tara; the rest come from
  article text.
- Projectile radius 0 where the wiki gives no attack width (Shelly, Bull, Dynamike, Tara).
- Piper's damage is her max-range value; schema v1 cannot hold distance falloff.

Barley was left out on purpose: his attack is a damage-over-time puddle that the v1
per-projectile schema cannot represent honestly.

**Try it (offline only, nothing is written):**

```bash
PYTHONPATH=backend python backend/scripts/compile_world_draft.py --preview
```

Contracts live in `backend/tests/test_world_drafts.py`.
