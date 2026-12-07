"""Extract one row per player slot from current-era ranked matches -> slots.npz.

Columns: brawler, map, won, own tier, mates' mean tier, enemies' mean tier, solo queue flag,
mates' mean power, own power. Read-only over data/raw/matches.jsonl.
"""
import json
import sys

import numpy as np

SRC = sys.argv[1]
OUT = sys.argv[2]
START = 1794355200  # 2026-11-11 balance era

cols = {k: [] for k in ("b", "map", "won", "t", "mt", "et", "solo", "mp", "p", "match")}
n_match = 0
with open(SRC, "r", encoding="utf-8") as fh:
    for line in fh:
        i = line.find('"ts": ')
        if i < 0:
            continue
        j = line.find(",", i)
        try:
            ts = int(line[i + 6:j])
        except ValueError:
            continue
        if ts < START:
            continue
        r = json.loads(line)
        if r.get("a_won") is None:
            continue
        q = r.get("queue_type") or ""
        a, b = r.get("team_a") or [], r.get("team_b") or []
        if len(a) != 3 or len(b) != 3:
            continue
        tiers = [p.get("trophies") for p in a + b]
        if any(t is None for t in tiers):
            continue
        n_match += 1
        for team, enemy, won in ((a, b, r["a_won"]), (b, a, not r["a_won"])):
            et = sum(p["trophies"] for p in enemy) / 3
            for k, p in enumerate(team):
                mates = [team[x] for x in range(3) if x != k]
                cols["b"].append(p["brawler_id"])
                cols["map"].append(r.get("map_id") or 0)
                cols["won"].append(1 if won else 0)
                cols["t"].append(p["trophies"])
                cols["mt"].append(sum(m["trophies"] for m in mates) / 2)
                cols["et"].append(et)
                cols["solo"].append(1 if q == "soloRanked" else (0 if q else -1))
                cols["mp"].append(sum((m.get("power") or 0) for m in mates) / 2)
                cols["p"].append(p.get("power") or 0)
                cols["match"].append(n_match)

np.savez_compressed(OUT, **{k: np.asarray(v) for k, v in cols.items()})
print("matches", n_match, "slots", len(cols["b"]))
