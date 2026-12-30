"""Build ``data/reference/pro_loadouts.json``: the item most tournament players equipped, per brawler.

One vote per player per brawler, split across their items by appearances, so a team that plays a
brawler all day counts once. A row needs three players and more than half of the vote. Output holds
counts only: no player names.

    PYTHONPATH=backend python backend/scripts/export_pro_loadouts.py worlds.csv followup.csv --as-of 2026-12-08

``worlds.csv`` columns: player, brawler, gadget_equipped, star_power_equipped.
``followup.csv`` columns: player, brawler_id, kind (gadget | starPower), actual_id.
"""
from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from collections import Counter, defaultdict

from bsdraft.constants import REFERENCE_DIR
from bsdraft.data import reference as R

MIN_PLAYERS = 3


def _norm(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text or "").lower() if c.isalnum())


def read_votes(worlds: str, followup: str) -> dict:
    """``{(brawler_id, kind): {player: Counter(item_id)}}``. The two events keep separate player keys."""
    by_name = {_norm(b.name): b for b in R.load_brawlers()}
    votes: dict = defaultdict(lambda: defaultdict(Counter))
    with open(worlds, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            b = by_name.get(_norm(row["brawler"]))
            if b is None:
                continue
            for kind, items, col in (("gadget", b.gadgets, "gadget_equipped"),
                                     ("star_power", b.star_powers, "star_power_equipped")):
                ids = [a.id for a in items if _norm(a.name) == _norm(row[col])]
                if len(ids) == 1:
                    votes[b.id, kind]["w" + row["player"]][ids[0]] += 1
    with open(followup, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            kind = "gadget" if row["kind"] == "gadget" else "star_power"
            votes[int(row["brawler_id"]), kind]["f" + row["player"]][int(row["actual_id"])] += 1
    return votes


def leaders(votes: dict) -> dict:
    out: dict = defaultdict(dict)
    for (bid, kind), players in sorted(votes.items()):
        total: Counter = Counter()
        for items in players.values():
            for item, n in items.items():
                total[item] += n / sum(items.values())
        item, share = total.most_common(1)[0][0], total.most_common(1)[0][1] / len(players)
        if len(players) >= MIN_PLAYERS and share > 0.5 + 1e-9:
            out[str(bid)][kind] = {"id": item, "share": round(share, 3), "players": len(players)}
    return dict(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("worlds")
    ap.add_argument("followup")
    ap.add_argument("--as-of", required=True, help="last match date in the files, YYYY-MM-DD")
    args = ap.parse_args()
    doc = {
        "_comment": "Item most tournament players equipped, one vote per player per brawler. A preference, "
                    "not a win rate. Built by backend/scripts/export_pro_loadouts.py; tested in docs/item-winrate.md.",
        "as_of": args.as_of,
        "events": ["Brawl Stars World Finals 2026", "Battle of Drafts APAC #29"],
        "min_players": MIN_PLAYERS,
        "brawlers": leaders(read_votes(args.worlds, args.followup)),
    }
    path = REFERENCE_DIR / "pro_loadouts.json"
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    rows = doc["brawlers"].values()
    print(f"{path}: {sum('gadget' in r for r in rows)} gadgets, {sum('star_power' in r for r in rows)} star powers")


if __name__ == "__main__":
    main()
