"""Count guards against one and two divers in the frozen November outcome holdout.

From the main checkout, use the released backend (providing bsdraft.engine.tactics):
PYTHONPATH="../Brawl Draft-game-plan/backend" .venv/bin/python \
    "research_notes/Drage draft review/second_diver_outcomes.py" \
    --public-gzip data/raw/matches.jsonl.gz
Omit --public-gzip to reproduce the historical slice from the append-only local archive.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from anti_dive_holdout import (
    OFFSET, REPS, SLICE_SHA, TRAINING_RELEASE_NEWEST_TS, WEIGHT_SHA, digest, predict, read_slice,
)
from bsdraft.constants import MODE_CAMEL_TO_DISPLAY
from bsdraft.data.reference import load_brawlers
from bsdraft.engine import tactics
from bsdraft.models.serve import WinProbModel

GZIP_SHA = "92af9f0addf1b80eedad1b99fad9cd76589e6f1621b8f32b9099d7611a5d066d"
END_OFFSET = 3_862_684_134
CELLS = ("one_unguarded", "one_guarded", "two_unguarded", "two_guarded")
CONTRASTS = {"guard_gap_one": [-1, 1, 0, 0], "guard_gap_two": [0, 0, -1, 1],
             "two_minus_one_gap": [1, -1, -1, 1]}
MIN_LOBBIES = 8


def verify_archives(raw, compressed):
    records = read_slice(raw)
    if compressed is None:
        return records
    with compressed.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != GZIP_SHA:
            raise ValueError("Expected the pinned public matches.jsonl.gz")
    with gzip.open(compressed, "rb") as f:
        f.seek(OFFSET)
        tail = f.read()
    if OFFSET + len(tail) != END_OFFSET or hashlib.sha256(tail).hexdigest() != SLICE_SHA:
        raise ValueError("Published compressed archive and local study tail disagree")
    return records


def describe(records, probabilities):
    catalog = {b.id: {"id": b.id, "cls": b.cls, "name": b.name} for b in load_brawlers()}
    rows = []
    for i, (rec, pa) in enumerate(zip(records, probabilities)):
        mode = MODE_CAMEL_TO_DISPLAY[rec["mode"]]
        teams = [[catalog[p["brawler_id"]] for p in rec[k]] for k in ("team_a", "team_b")]
        tags = [p["tag"] for k in ("team_a", "team_b") for p in rec[k]]
        if len(set(tags)) != 6:
            raise ValueError("Lobby has missing or repeated tags")
        lobby = (rec["map_id"], tuple(sorted(tags)))
        for side in (0, 1):
            ally, enemy = teams[side], teams[1-side]
            names = {a["name"] for a in ally}
            opponents = {a["name"] for a in enemy}
            vulnerable = {a["name"] for a in tactics._backline(ally) if a["name"] not in tactics._PEEL}
            diver_names = opponents.intersection(tactics._DIVE)
            decision = tactics.dive_defense(mode, ally, enemy)
            win = rec["a_won"]
            rows.append({"i": i, "lobby": lobby, "map": rec["map_name"], "mode": mode,
                         "future": rec["ts"] > TRAINING_RELEASE_NEWEST_TS,
                         "allies": names, "enemies": opponents, "exposed": bool(vulnerable),
                         "guard": decision["name"] if decision else None,
                         "divers": sorted(diver_names),
                         "win": (win if side == 0 or win is None else not win),
                         "p": float(pa if side == 0 else 1-pa)})
    return rows


def tally(rows):
    labeled = [r for r in rows if r["win"] is not None]
    n = len(labeled)
    wins = sum(int(r["win"]) for r in labeled)
    expected = sum(r["p"] for r in labeled)
    return {"sides": len(rows), "unique_matches": len({r["i"] for r in rows}),
            "lobbies": len({r["lobby"] for r in rows}), "wins": wins, "losses": n-wins,
            "draws": len(rows)-n, "sum_expected_wins": expected,
            "win_rate": wins/n if n else None, "model_rate": expected/n if n else None,
            "residual_pp": 100*(wins-expected)/n if n else None}


def compare(rows):
    # One random weight per six-player lobby, shared across sides, battles, and all four cells.
    rows = [r for r in rows if r["win"] is not None and len(r["divers"]) in (1, 2)]
    ordered = {u: i for i, u in enumerate(sorted({r["lobby"] for r in rows}))}
    by_cell = [[] for _ in CELLS]
    counts = np.zeros((len(ordered), 4))
    residuals = np.zeros_like(counts)
    for r in rows:
        j = 2*(len(r["divers"])-1) + int(r["guard"] is not None)
        by_cell[j].append(r)
        index = ordered[r["lobby"]], j
        counts[index] += 1
        residuals[index] += int(r["win"]) - r["p"]
    counts_per_cell = counts.sum(axis=0)
    point = np.divide(residuals.sum(axis=0), counts_per_cell,
                      out=np.full(4, np.nan), where=counts_per_cell>0)
    samples = np.full((REPS, 4), np.nan)
    rng = np.random.default_rng(6129)
    for block in range(0, REPS, 100):
        weights = rng.poisson(1, size=(min(100, REPS-block), len(ordered))).astype(float)
        denominators = weights @ counts
        np.divide(weights @ residuals, denominators, out=samples[block:block+len(weights)],
                  where=denominators>0)
    scope = {"cells": dict(zip(CELLS, map(tally, by_cell))), "contrasts": {}}
    for name, coefficients in CONTRASTS.items():
        vector = np.array(coefficients)
        used = vector != 0
        observed = float(100*point[used] @ vector[used])
        simulated = 100*samples[:,used] @ vector[used]
        simulated = simulated[np.isfinite(simulated)]
        clusters = (counts[:,used]>0).sum(axis=0)
        supported = bool(np.all(clusters >= MIN_LOBBIES))
        conditional = np.quantile(simulated, [.025, .975]).tolist() if len(simulated) else None
        scope["contrasts"][name] = {
            "estimate_pp": observed if np.isfinite(observed) else None,
            "lobby_bootstrap_95_pp": conditional if supported else None,
            "min_contributing_lobbies": int(clusters.min()),
            "nonempty_bootstrap_draws": len(simulated), "bootstrap_draws": REPS,
        }
        # Expose fragility of tiny observed cells without treating the surviving replicate distribution as a CI.
        if not supported and len(simulated):
            scope["contrasts"][name]["nonempty_draw_percentiles_pp_descriptive_only"] = conditional
    return scope


def footprint(rows):
    out = {}
    for dim in ("map", "guard"):
        groups = sorted({r[dim] for r in rows if r[dim] is not None})
        if dim == "guard":
            groups = [None, *tactics._PEEL]
        name = "by_"+dim
        out[name] = {}
        for key in groups:
            subset = [r for r in rows if r[dim]==key]
            out[name][key or "unguarded"] = {label: tally([r for r in subset if len(r["divers"])==n])
                                             for n, label in ((1, "one_diver"), (2, "two_divers"))}
            if dim == "map":
                out[name][key]["two_guarded"] = tally([r for r in subset
                                                       if len(r["divers"])==2 and r["guard"]])
    return out


def matches_of_interest(rows):
    out = {}
    tests = {
        "Willow_exposed_vs_two": lambda r: "Willow" in r["allies"] and len(r["divers"])==2,
        "Gale_Willow_vs_one": lambda r: {"Gale","Willow"} <= r["allies"] and len(r["divers"])==1,
        "Gale_Willow_vs_two": lambda r: {"Gale","Willow"} <= r["allies"] and len(r["divers"])==2,
        "Gale_vs_any_two_including_without_exposed_backliner": lambda r: "Gale" in r["allies"] and len(r["divers"])==2,
        "Gale_vs_Mortis_Melodie": lambda r: "Gale" in r["allies"] and {"Mortis","Melodie"} <= r["enemies"],
        "Willow_vs_Mortis_Melodie": lambda r: "Willow" in r["allies"] and {"Mortis","Melodie"} <= r["enemies"],
        "Gale_Willow_vs_Mortis_Melodie": lambda r: {"Gale","Willow"} <= r["allies"] and {"Mortis","Melodie"} <= r["enemies"],
        "filmed_first_five": lambda r: {"Willow","Lumi"} <= r["allies"] and r["enemies"]=={"Rico","Mortis","Melodie"},
        "filmed_six": lambda r: r["allies"]=={"Gale","Willow","Lumi"} and r["enemies"]=={"Rico","Mortis","Melodie"},
    }
    for label, points in (("all_modes", rows), ("Brawl Ball", [r for r in rows if r["mode"]=="Brawl Ball"]),
                          ("Triple Dribble", [r for r in rows if r["map"]=="Triple Dribble"])):
        out[label] = {k: tally([r for r in points if predicate(r)]) for k,predicate in tests.items()}
    return out


def utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--archive", type=Path, default=here.parents[1] / "data/raw/matches.jsonl")
    parser.add_argument("--weights", type=Path, default=here / "role_rank_winprob_4968.npz")
    parser.add_argument("--output", type=Path, default=here / "second_diver_outcomes.json")
    parser.add_argument("--public-gzip", type=Path, help="Also verify the study slice against the original gzip release")
    args = parser.parse_args()
    if digest(args.weights) != WEIGHT_SHA:
        raise ValueError("Unexpected model digest")
    records = verify_archives(args.archive, args.public_gzip)
    model = WinProbModel(args.weights)
    rows = describe(records, predict(records, model))
    exposed = [r for r in rows if r["exposed"] and r["win"] is not None]
    double_guard = [r for r in exposed if len(r["divers"])==2 and r["guard"]]
    common_maps = sorted({r["map"] for r in double_guard})
    common_guards = sorted({r["guard"] for r in double_guard})
    common = [r for r in exposed if r["map"] in common_maps]
    restricted = [r for r in common if r["guard"] is None or r["guard"] in common_guards]
    clusters = sorted({r["lobby"] for r in double_guard})
    examples = []
    for cluster in clusters:
        points = [r for r in double_guard if r["lobby"]==cluster]
        # Do not publish player tags in the research result.
        examples.append({"map": points[0]["map"], "guard": points[0]["guard"],
                         "allies": sorted(points[0]["allies"]), "enemies": sorted(points[0]["enemies"]),
                         "divers": points[0]["divers"], "summary": tally(points),
                         "two_diver_gap_pp_without_this_lobby": compare(
                             [r for r in exposed if r["lobby"]!=cluster]
                         )["contrasts"]["guard_gap_two"]["estimate_pp"]})
    scopes = {"all_modes": exposed, "Brawl Ball": [r for r in exposed if r["mode"]=="Brawl Ball"],
              "Triple Dribble": [r for r in exposed if r["map"]=="Triple Dribble"]}
    lobby = {r["lobby"] for r in rows}
    qualifying = Counter(len(r["divers"]) for r in exposed)
    enriched_slots = sum(bool(p.get("stats")) and p.get("banned_brawler_id") is not None
                         for r in records for k in ("team_a", "team_b") for p in r[k])
    data = {
        "archive": {"public_gzip_asset": "https://api.github.com/repos/mctatge/Brawlstars-Draft-Tool/releases/assets/813646347",
                    "release": "https://github.com/mctatge/Brawlstars-Draft-Tool/releases/tag/data-latest",
                    "public_gzip_sha256": GZIP_SHA, "public_last_updated_utc": "2026-11-30T17:13:05Z",
                    "public_gzip_verified_on_this_run": args.public_gzip is not None,
                    "original_public_gzip_bytes": 401739304,
                    "raw_start": OFFSET, "raw_eof": END_OFFSET, "tail_sha256": SLICE_SHA,
                    "tail_rows": len(records), "unique_match_keys": len({r["match_key"] for r in records}),
                    "matches_with_outcome": sum(r["a_won"] is not None for r in records),
                    "lobbies_including_draws": len(lobby), "slots_with_named_ban_id_and_stats": enriched_slots,
                    "battle_span_utc": [utc(min(r["ts"] for r in records)), utc(max(r["ts"] for r in records))]},
        "model": {"training_release_rows": 4968, "sha256": WEIGHT_SHA, "era": model.analysis_era_id,
                  "training_release_newest_battle_utc": utc(TRAINING_RELEASE_NEWEST_TS)},
        "rules": {"defenders_in_credit_order": list(tactics._PEEL), "divers": list(tactics._DIVE),
                  "vulnerable": "At least one non-_PEEL teammate in shipped _backline (Artillery, Marksman, Controller, Support, plus Rico or Colt). Guard presence is credited by shipped dive_defense, which prioritizes the first eligible _PEEL kit.",
                  "tactics_sha256": digest(Path(tactics.__file__)),
                  "catalog_sha256": digest(Path(tactics.__file__).resolve().parents[3]/"data/reference/brawlers.json"),
                  "class_overrides_sha256": digest(Path(tactics.__file__).resolve().parents[1]/"data/class_overrides.json")},
        "estimand": "For completed board orientations with a vulnerable ally, compare guarded minus unguarded mean win minus frozen neural probability. The second-diver contrast subtracts that gap for exactly one opposing listed diver from that for exactly two. Draws are excluded. Post-battle stats and bans do not enter the probabilities, exposure or contrast.",
        "uncertainty": f"Shared Poisson(1) multiplier per map and same six player tags, across repeated battles and both sides, {REPS} bootstrap draws. Landing on different teams in the same six-person lobby is allowed. As in the preceding audit, a nominal 95% interval requires at least {MIN_LOBBIES} contributing lobbies in every required cell. For thinner cells, nonempty-draw percentiles are only descriptive; missing cells make the contrast unestimable. Separate lobbies can share players.",
        "eligible_labeled_sides_by_exact_diver_count": {str(n):qualifying[n] for n in range(4)},
        "all_labeled": {label:compare(part) for label,part in scopes.items()},
        "strict_future_by_battle_time": {"labeled_matches": sum(r["a_won"] is not None and r["ts"]>TRAINING_RELEASE_NEWEST_TS for r in records),
                                         "scopes": {label:compare([r for r in part if r["future"]]) for label,part in scopes.items()}},
        "overlap_sensitivity": {"maps_with_two_guarded_sides": common_maps, "observed_defenders": common_guards,
                                "only_these_maps": compare(common), "only_these_maps_and_guard_identities": compare(restricted),
                                "two_guarded_lobbies": examples},
        "cross_map_and_defender_support": footprint(exposed), "specific_lineup_support_including_draws": matches_of_interest(rows),
        "limitations": "Collection-order holdout overlaps the model training period by battle time. Frozen probabilities condition on both complete teams, map and mode. They do not control skill, rank, roster, choices available when picking, player or lane assignments, or patch-time changes. Exposures reflect kits; there is no dive, displacement, target or protection event. Comparisons are associative. The common-map/guard check is a descriptive support restriction, not randomization; no multiple-comparison adjustment.",
    }
    args.output.write_text(json.dumps(data, ensure_ascii=False, sort_keys=False, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
