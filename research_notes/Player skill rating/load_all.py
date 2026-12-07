"""All labeled 3v3 matches -> compact, ts-sorted arrays (matches_compact.npz).

    python load_all.py data/raw/matches.jsonl OUT.npz

Per match: ts, map, a_won, queue (1 solo Ranked, 2 team Ranked, 0 other), and for the six slots
(team A 0-2, team B 3-5): player id, tier (the battle log's "trophies" field), brawler, power.
Read-only over the raw file. Bounded memory: tags become integers arithmetically (the tag alphabet
is base 14), rows are buffered in small chunks, and dense player ids come from one np.unique.
"""
import json
import sys

import numpy as np

SRC, OUT = sys.argv[1], sys.argv[2]
ALPHABET = "0289PYLQGRJCUV"                     # Supercell tag characters, as base-14 digits
TO_B14 = str.maketrans(ALPHABET, "0123456789abcd")
QUEUE = {"soloRanked": 1, "teamRanked": 2}
CHUNK = 100_000


def tag_int(tag: str) -> int:
    t = tag.lstrip("#").upper()
    try:
        return int(t.translate(TO_B14), 14)
    except ValueError:                          # an off-alphabet tag: keep it, but never collide
        return -(hash(t) & ((1 << 62) - 1)) - 1


chunks = {k: [] for k in ("ts", "map", "won", "queue", "tag", "tier", "brawler", "power")}
buf = {k: [] for k in chunks}
skipped = 0


def flush():
    for k, dt in (("ts", np.int64), ("map", np.int64), ("won", bool), ("queue", np.int8),
                  ("tag", np.int64), ("tier", np.int16), ("brawler", np.int32), ("power", np.int16)):
        if buf[k]:
            chunks[k].append(np.asarray(buf[k], dtype=dt))
        buf[k] = []


with open(SRC, encoding="utf-8") as fh:
    for line in fh:
        r = json.loads(line)
        a, b = r.get("team_a") or [], r.get("team_b") or []
        if r.get("a_won") is None or len(a) != 3 or len(b) != 3:
            skipped += 1
            continue
        slots = a + b
        if any(p.get("trophies") is None or not p.get("tag") for p in slots):
            skipped += 1
            continue
        buf["ts"].append(int(r["ts"]))
        buf["map"].append(int(r.get("map_id") or 0))
        buf["won"].append(bool(r["a_won"]))
        buf["queue"].append(QUEUE.get(r.get("queue_type") or "", 0))
        for p in slots:
            buf["tag"].append(tag_int(p["tag"]))
            buf["tier"].append(int(p["trophies"]))
            buf["brawler"].append(int(p["brawler_id"]))
            buf["power"].append(int(p.get("power") or 0))
        if len(buf["ts"]) >= CHUNK:
            flush()
flush()

cat = {k: np.concatenate(v) for k, v in chunks.items()}
n = len(cat["ts"])
order = np.argsort(cat["ts"], kind="stable")
uniq, player = np.unique(cat["tag"], return_inverse=True)
six = lambda x: x.reshape(n, 6)[order]  # noqa: E731
np.savez(OUT, ts=cat["ts"][order], map=cat["map"][order], won=cat["won"][order],
         queue=cat["queue"][order], player=six(player.astype(np.int32)), tier=six(cat["tier"]),
         brawler=six(cat["brawler"]), power=six(cat["power"]), tag_int=uniq)
print(f"matches {n:,}  players {len(uniq):,}  skipped {skipped:,}")
