"""Compare observed pro loadouts against bsdraft loadout_advice.
Usage (repo root): PYTHONPATH=backend python3 compare.py observed.jsonl out.json"""
import collections
import json
import sys

from bsdraft.data import reference as R
from bsdraft.engine.loadout import loadout_advice

BS = {b.name: b.id for b in R.load_brawlers()}
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
out = []
tally = collections.Counter()
for r in rows:
    if r["brawler"] not in BS:
        print("UNKNOWN brawler", r["brawler"]); continue
    enemies = [BS[e] for e in r.get("enemies", []) if e in BS]
    adv = loadout_advice(BS[r["brawler"]], r["mode"], enemies=enemies or None)
    g = next(i for i in adv["gadgets"] if i["recommended"])
    s = next(i for i in adv["star_powers"] if i["recommended"])
    gears = [i["name"] for i in adv["gears"] if i["recommended"]]
    fits = {i["name"]: i for i in adv["gadgets"] + adv["star_powers"]}
    res = {
        **r,
        "ours_gadget": g["name"], "ours_sp": s["name"], "ours_gears": gears,
        "gadget_match": None if not r.get("gadget") else g["name"] == r["gadget"],
        "sp_match": None if not r.get("sp") else s["name"] == r["sp"],
        "gear_overlap": len(set(gears) & set(r["gears"])),
        "their_gadget_effect": fits.get(r.get("gadget"), {}).get("effect"),
        "their_gadget_fit": fits.get(r.get("gadget"), {}).get("fit"),
        "ours_gadget_effect": g["effect"], "ours_gadget_fit": g["fit"],
        "their_sp_effect": fits.get(r.get("sp"), {}).get("effect"),
        "their_sp_fit": fits.get(r.get("sp"), {}).get("fit"),
        "ours_sp_effect": s["effect"], "ours_sp_fit": s["fit"],
        "comp_reads": adv["comp_reads"],
    }
    out.append(res)
    for k in ("gadget_match", "sp_match"):
        if res[k] is not None:
            tally[k + "_n"] += 1; tally[k] += res[k]
    tally["gear_slots"] += 2; tally["gear_hits"] += res["gear_overlap"]
    tally["shield_used"] += "Shield" in r["gears"]
    for gname in r["gears"]:
        tally["gear:" + gname] += 1
    for gname in gears:
        tally["ours_gear:" + gname] += 1
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(f"n={len(out)}  gadget {tally['gadget_match']}/{tally['gadget_match_n']}  SP {tally['sp_match']}/{tally['sp_match_n']}  "
      f"gear slots {tally['gear_hits']}/{tally['gear_slots']}")
print("pro gears :", {k[5:]: v for k, v in tally.items() if k.startswith("gear:")})
print("our gears :", {k[10:]: v for k, v in tally.items() if k.startswith("ours_gear:")})
for r in out:
    flag = lambda m: "✓" if m else ("?" if m is None else "✗")
    print(f"{r['map'][:14]:14} {r['brawler']:10} G{flag(r['gadget_match'])} {str(r['gadget'])[:18]:18} vs {r['ours_gadget'][:18]:18} "
          f"SP{flag(r['sp_match'])} {str(r['sp'])[:18]:18} vs {r['ours_sp'][:18]:18} gears {'+'.join(r['gears'])} vs {'+'.join(r['ours_gears'])}")
