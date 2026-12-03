"""Frozen production pick-rank response to a second reviewed diver. No outcome input.

PYTHONPATH=/path/to/Brawl-Draft-game-plan/backend python second_diver_reveals.py
Reads the original 5,000-row archive slice, pin checks and shipped tactics registries.
"""
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import numpy as np

from anti_dive_holdout import OFFSET, ROWS, SLICE_SHA, read_slice
from patch_window_replay import ROOT, read, resolve_map, verified_engine
from bsdraft.constants import MODE_CAMEL_TO_DISPLAY
from bsdraft.data import reference
from bsdraft.engine import tactics
from bsdraft.engine.state import DraftState
from bsdraft.engine.tiers import match_bracket

SNAKE = {"Mythic", "Legendary", "Masters", "Pro"}
CONDITIONS = ("before", "second_diver", "non_diver")
CATALOG = {b.id: b for b in reference.load_brawlers()}
ID = {b.name: b.id for b in CATALOG.values()}
GUARDS = {ID[name] for name in tactics._PEEL}
DIVERS = {ID[name] for name in tactics._DIVE}
BACK = {a["id"] for a in tactics._backline(
    [{"id": b.id, "name": b.name, "cls": b.cls} for b in CATALOG.values()])}
# Sensitivity to control contamination: ranged alternatives without a signature
# mobility-based dive. Limit by kit before looking at this restricted comparison.
RANGED = {ID[n] for n in (
    "8-Bit", "Amber", "Barley", "Bea", "Belle", "Bo", "Brock", "Byron", "Chester",
    "Colt", "Dynamike", "Emz", "Griff", "Grom", "Gus", "Jessie", "Larry & Lawrie",
    "Lumi", "Mandy", "Mr. P", "Nita", "Pearl", "Penny", "Rico", "Ruffs", "Sandy",
    "Spike", "Sprout", "Squeak", "Tick", "Willow")}
OUT = ROOT / "second_diver_reveals.json"


def name(i):
    return CATALOG[i].name


def reveal_views(engine, state, second, *, omit_control=(), control=None, control_pool=None):
    """The change of first-pick side only normalizes whose turn is simulated."""
    assert len(state.their_team) == len(state.our_team) == 2 and state.we_pick_first
    before_rows = engine.recommend_picks(state, top=200)
    uses = lambda i: engine.stats.brawler_rate(i, state.map_id).games
    if control is None:
        choices = [row.brawler_id for row in before_rows
                   if row.brawler_id not in DIVERS | GUARDS | set(omit_control)
                   and (control_pool is None or row.brawler_id in control_pool) and uses(row.brawler_id) > 0]
        # Match on all-bracket map usage, avoiding weak rank-specific frequency estimates.
        control = min(choices, key=lambda i: (abs(uses(i) - uses(second)), i))
    assert control not in state.picked_or_banned() | DIVERS and second not in state.picked_or_banned()
    ranked = [before_rows]
    for arrival in (second, control):
        changed = replace(state, their_team=[*state.their_team, arrival], we_pick_first=False)
        assert changed.next_to_act() == state.next_to_act() == "us"
        ranked.append(engine.recommend_picks(changed, top=200))
    common = set.intersection(*[{row.brawler_id for row in rs} for rs in ranked])
    views = {}
    for label, rs in zip(CONDITIONS, ranked):
        filtered = [row for row in rs if row.brawler_id in common]
        raw_rank = {row.brawler_id: n for n, row in enumerate(rs, 1)}
        views[label] = {
            row.brawler_id: {"rank": raw_rank[row.brawler_id], "n": len(rs),
                             "common_rank": rank, "common_n": len(common),
                             "pct": 100 * (len(common) - rank) / (len(common) - 1),
                             "score": 100 * row.score}
            for rank, row in enumerate(filtered, 1)
        }
    assert not {control, second}.intersection(common)
    return views, control, round(uses(second), 3), round(uses(control), 3)


def metric(v):
    pre, double, alt = [v[k] for k in CONDITIONS]
    return [double["pct"] - pre["pct"], alt["pct"] - pre["pct"],
            double["pct"] - alt["pct"], double["score"] - pre["score"],
            alt["score"] - pre["score"], double["score"] - alt["score"],
            pre["rank"] - double["rank"], pre["common_rank"] - double["common_rank"]]


def cells(rows, with_interval=True):
    """Averages guard/case rows within each six-player/map lobby, then gives lobbies equal weight."""
    if not rows:
        return {"lobbies": 0, "views": 0, "guard_view_comparisons": 0}
    within = defaultdict(list)
    for x in rows:
        within[x["lobby"]].append(x["metrics"])
    matrix = np.array([np.mean(values, axis=0) for values in within.values()])
    labels = ("percentile_second_minus_before", "percentile_control_minus_before",
              "percentile_second_minus_control", "score_second_minus_before",
              "score_control_minus_before", "score_second_minus_control",
              "raw_rank_places_improved_second_minus_before", "common_rank_places_improved_second_minus_before")
    out = {"lobbies": len(matrix), "recorded_matches": len({x["match"] for x in rows}),
           "views": len({x["view"] for x in rows}), "guard_view_comparisons": len(rows),
           "lobby_mean": dict(zip(labels, np.round(matrix.mean(axis=0), 4).tolist())),
           "lobbies_positive_second_minus_control": int(np.sum(matrix[:, 2] > 0)),
           "lobby_median_percentile_second_minus_control": round(float(np.median(matrix[:, 2])), 4)}
    if with_interval and len(matrix) >= 8:
        # Uncertainty in the composition mix, not uncertainty in deterministic scorer outputs.
        idx = np.random.default_rng(307).integers(0, len(matrix), size=(4000, len(matrix)))
        out["lobby_bootstrap_95_percentile_second_minus_control"] = np.round(
            np.quantile(matrix[idx, 2].mean(axis=1), [.025, .975]), 4).tolist()
    return out


def summarize(rows, maps):
    out = {}
    for level in ("exposed", "no_exposed"):
        subset = [r for r in rows if r["exposure"] == level]
        out[level] = {"all_available_guards": cells(subset),
                      "by_guard": {name(g): cells([r for r in subset if r["guard"] == g])
                                   for g in sorted(GUARDS)},
                      "by_map": {}}
        for map_ in sorted(maps):
            on_map = [r for r in subset if r["map"] == map_]
            cell = cells(on_map, with_interval=False)
            if on_map:
                cell["per_guard"] = {}
                for g in sorted(GUARDS):
                    grd = cells([r for r in on_map if r["guard"] == g], with_interval=False)
                    cell["per_guard"][name(g)] = {"lobbies": grd["lobbies"], "guard_views": grd["views"],
                        "percentile_second_minus_control": grd.get("lobby_mean", {}).get("percentile_second_minus_control")}
            out[level]["by_map"][map_] = cell
    # Same-lobby contrast; supports paired mixtures and keeps the two exposure groups explicit.
    lob = {k: defaultdict(list) for k in ("exposed", "no_exposed")}
    for row in rows:
        lob[row["exposure"]][row["lobby"]].append(row["metrics"][2])
    same = sorted(lob["exposed"].keys() & lob["no_exposed"].keys())
    delta = np.array([np.mean(lob["exposed"][l])-np.mean(lob["no_exposed"][l]) for l in same])
    out["paired_lobby_exposure_check"] = {
        "lobbies": len(same), "mean_difference_in_second_minus_control_percentile":
            round(float(delta.mean()), 4) if len(delta) else None,
        "lobbies_positive_difference": int(sum(delta > 0))}
    # Same archive record, side, fixed enemies, order, arrival/control and eligible guard.
    # Only the two chosen allied seats and their exposed-backliner status can change.
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = row["lobby"], row["paired_context"], row["guard"]
        groups[key][row["exposure"]].append(row["metrics"][2])
    paired = defaultdict(list)
    for (lobby, _, _), levels in groups.items():
        if len(levels) == 2:
            paired[lobby].append(np.mean(levels["exposed"])-np.mean(levels["no_exposed"]))
    arr = np.array([np.mean(x) for x in paired.values()])
    contrast = {"lobbies": len(arr), "matched_guard_enemy_contexts": sum(map(len, paired.values())),
                "mean_exposed_minus_no_exposure_percentile_contrast": round(float(arr.mean()), 4) if len(arr) else None,
                "lobbies_positive": int(sum(arr > 0))}
    if len(arr) >= 8:
        ix = np.random.default_rng(837).integers(0, len(arr), size=(4000,len(arr)))
        contrast["lobby_bootstrap_95"] = np.round(np.quantile(arr[ix].mean(axis=1), [.025,.975]), 4).tolist()
    out["matched_guard_and_enemy_context_exposure_check"] = contrast
    return out


def anchor(engine):
    g, = [g for v in read("patch_late")["videos"] for g in v["games"] if g["lock"] == "Gale"]
    m = resolve_map(g, engine.stats)
    state = DraftState(m.id, m.mode, [ID[n] for n in g["our"]], [ID[n] for n in g["their"][:2]],
                       [ID[n] for n in g["bans"]], we_pick_first=True, rank_bracket=g["bracket"])
    out = {"map": g["map"], "bracket": g["bracket"], "allies": g["our"],
           "known_enemies": g["their"][:2], "bans": g["bans"], "second_diver": "Melodie",
           "url": f"https://www.youtube.com/watch?v=HgNDy8lJhbM&t={g['time']}s", "comparisons": {}}
    for label, ctrl in (("filmed_alternative", ID["Gus"]), ("frequency_matched", None)):
        view, c, su, cu = reveal_views(engine, state, ID["Melodie"], control=ctrl)
        ids = GUARDS | {ID[n] for n in ("Bull", "El Primo", "Starr Nova")}
        out["comparisons"][label] = {"control": name(c), "pooled_map_usage_second": su,
                                    "pooled_map_usage_control": cu, "candidates": {
            name(i): {k: {a: round(v, 5) if isinstance(v, float) else v for a, v in view[k][i].items()}
                      for k in CONDITIONS} for i in sorted(ids & view["before"].keys())}}
    assert out["comparisons"]["filmed_alternative"]["candidates"]["Gale"]["second_diver"]["rank"] == 94
    return out


def main():
    engine = verified_engine()
    archive = ROOT.parents[1] / "data/raw/matches.jsonl"
    records = read_slice(archive)
    counts = Counter()
    rows = []
    ranged_rows = []
    manifest = []
    for ix, rec in enumerate(records):
        bracket = match_bracket(rec)
        players = rec["team_a"] + rec["team_b"]
        bans = [p.get("banned_brawler_id") for p in players]
        lobby_key = str(rec["map_id"]) + "|" + "|".join(sorted(p["tag"] for p in players))
        lobby = sha256(lobby_key.encode()).hexdigest()[:16]
        for side, other in (("team_a", "team_b"), ("team_b", "team_a")):
            foes = {p["brawler_id"] for p in rec[other]}
            allies = {p["brawler_id"] for p in rec[side]}
            ds = sorted(foes & DIVERS)
            counts[f"enemy_sides_{len(ds)}_divers"] += 1
            if len(ds) != 2 or bracket not in SNAKE or None in bans or len(allies | foes) != 6:
                continue
            counts["two_diver_sides_eligible_format"] += 1
            non, = foes - DIVERS
            # Keep repeat rounds as views but cluster them before any aggregation.
            for two in combinations(sorted(allies-GUARDS), 2):
                level = "exposed" if set(two) & BACK else "no_exposed"
                for shown, new in (ds, ds[::-1]):
                    state = DraftState(rec["map_id"], MODE_CAMEL_TO_DISPLAY[rec["mode"]], list(two),
                                       [non, shown], list(dict.fromkeys(bans)), True, rank_bracket=bracket)
                    views, c, su, cu = reveal_views(engine, state, new, omit_control=allies)
                    view_id = len(manifest)
                    guards = GUARDS & views["before"].keys()
                    manifest.append({"row_in_slice": ix, "side": side, "lobby": lobby,
                                     "map": rec["map_name"], "bracket": bracket, "exposure": level,
                                     "table": bracket if bracket in engine.bracket_stats else "Pooled",
                                     "allies": [name(i) for i in two], "fixed_non_diver": name(non),
                                     "first_diver": name(shown), "second_diver": name(new),
                                     "matched_non_diver": name(c), "second_map_appearances": su,
                                     "control_map_appearances": cu, "available_guards": len(guards)})
                    if c in RANGED:
                        restricted, rc, ru = views, c, cu
                    else:
                        restricted, rc, _, ru = reveal_views(engine, state, new, omit_control=allies, control_pool=RANGED)
                    manifest[-1].update(ranged_control=name(rc), ranged_control_map_appearances=ru)
                    for bucket, selected, ctrl in [(rows, views, c), (ranged_rows, restricted, rc)]:
                        for g in sorted(GUARDS & selected["before"].keys()):
                            snapshot = {k: v[g] for k, v in selected.items()}
                            bucket.append({"map": rec["map_name"], "match": ix, "lobby": lobby,
                                "exposure": level, "guard": g, "view": view_id, "metrics": metric(snapshot),
                                "paired_context": (ix, side, non, shown, new, ctrl)})
    with archive.open("rb") as stream:
        stream.seek(OFFSET)
        for _ in range(ROWS):
            stream.readline()
        end = stream.tell()
    output = {
        "units": "Rank percentile = 100*(N-rank)/(N-1) on identical eligible candidates across all three views. Higher is better. Score uses 100 times the composite pick score.",
        "design": "All six draft bans and both fixed ally seats come from the recorded match. Both enemy-diver orders and every uncovered ally pair are simulated. The first-pick flag just makes each synthetic seat our turn. Match logs contain final rosters, not pick order. Outcomes are never read. Controls minimize absolute 21-day weighted all-bracket map appearance differences; ties use brawler ID. Controls are legal, data-backed, non-diving, non-guard brawlers with positive map usage, excluding the three actual allies.",
        "weighting": "Every available reviewed guard is scored regardless of who was played. All guard/view observations within a six-player/map lobby are averaged before weighting lobbies equally. Per-guard results apply only where eligible. Same players may occur in multiple lobbies. No-exposure groups can differ in map and hero mix; paired-lobby contrast is descriptive.",
        "archive": {"offset": OFFSET, "lines": ROWS, "sha256": SLICE_SHA, "end": end,
                    "bytes_appended_when_run": archive.stat().st_size-end},
        "scope": "The 9,947-match stats include the appended evaluation records. This is a descriptive response audit of the pinned scorer, not a prospective outcome or calibration test.",
        "artifacts": read("role_rank")["artifact_sha256"], "pinned_stats_matches": engine.stats.n,
        "checkpoint_training_matches": 4968, "tactics_sha256": sha256(Path(tactics.__file__).read_bytes()).hexdigest(),
        "reviewed_guards": sorted(map(name, GUARDS)), "reviewed_divers": sorted(map(name, DIVERS)),
        "exposure_definition": "At least one of two revealed allies is in the shipped backline (Artillery, Marksman, Controller, Support, Rico, Colt); neither can be a named guard. No-exposure seats contain zero backliners and zero named guards.",
        "anchor": anchor(engine), "inventory": dict(counts), "summary": summarize(rows, {r["map_name"] for r in records}),
        "restricted_ranged_control": {
            "reason": "Sensitivity excluding mobile brawlers outside the small reviewed diver registry. Candidate menus, matching rule and ally exposures follow the main analysis.",
            "pool": sorted(map(name, RANGED)), "summary": summarize(ranged_rows, {r["map_name"] for r in records})},
        "views": manifest}
    OUT.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
