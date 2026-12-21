"""Freeze the fresh first-pick holdout from a snapshot of the rank-forward cache.

Blocks 29..95 of the rank-forward sample arrived after 2026-12-15 03:44:55 UTC,
the last time covered by the opening-forward cache that the December 13
opening-map study (#77) and its exploratory checks read. Any board whose map
and two team lineups also appear in that older cache is dropped. Labels are
copied but never read here.
"""
from hashlib import sha256
import argparse
import json
from pathlib import Path

RANK_FORWARD_SHA256 = "11bab8199cdbf0fe1e5bd5a38867848fc6358b696581f74f217003e2f805f830"
OPENING_FORWARD_SHA256 = "bb7ce50ce12726f142a3ac9fe3d27e3230b0ee11f284252aa28307bde142d431"
FIRST_BLOCK, LAST_BLOCK = 29, 95
AFTER_UTC = "2026-12-15T03:44:55+00:00"


def lineups(row):
    """Team A holds snake picks 1, 4, 5 (indices 0, 3, 4); `first_won` is A."""
    p = row["picks"]
    a, b = frozenset((p[0], p[3], p[4])), frozenset((p[1], p[2], p[5]))
    return row["mid"], frozenset((a, b))


def load(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected {path.name}")
    raw = json.loads(data)
    if sha256(json.dumps(raw["boards"]).encode()).hexdigest() != raw["boards_sha256"]:
        raise ValueError(f"{path.name} board checksum mismatch")
    return raw


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    rank = load(args.inputs / "rank_forward.json", RANK_FORWARD_SHA256)
    old = load(args.inputs / "opening_forward.json", OPENING_FORWARD_SHA256)
    blocks = rank["sample"]["blocks"]
    assert blocks[FIRST_BLOCK - 1]["through_utc"] == AFTER_UTC
    start = blocks[FIRST_BLOCK - 1]["cumulative_lobbies"]
    end = blocks[LAST_BLOCK]["cumulative_lobbies"]
    seen = {lineups(r) for r in old["boards"]}
    rows, overlap = [], 0
    for r in rank["boards"][start:end]:
        if lineups(r) in seen:
            overlap += 1
            continue
        rows.append(r)
    out = dict(
        source=dict(rank_forward=RANK_FORWARD_SHA256, opening_forward=OPENING_FORWARD_SHA256,
                    blocks=[FIRST_BLOCK, LAST_BLOCK], rows=[start, end], after_utc=AFTER_UTC,
                    through_utc=blocks[LAST_BLOCK]["through_utc"], dropped_overlap=overlap),
        boards_sha256=sha256(json.dumps(rows).encode()).hexdigest(),
        boards=rows,
    )
    args.output.write_text(json.dumps(out))
    print(json.dumps({k: v for k, v in out.items() if k != "boards"} | {"boards": len(rows)}))


if __name__ == "__main__":
    main()
