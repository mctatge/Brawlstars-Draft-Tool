"""Frozen-checkpoint observational audit. Set PYTHONPATH to the shipped backend.
Run: python anti_dive_holdout.py matches.jsonl winprob.npz result.json
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from bsdraft.constants import MODE_CAMEL_TO_DISPLAY
from bsdraft.data.reference import load_brawlers
from bsdraft.engine import tactics
from bsdraft.models.serve import WinProbModel

OFFSET = 3_852_032_792
ROWS = 5_000
SLICE_SHA = "7d30692ef452940791663dfde660f9eb0e195a6d0ce34b19d75fd302213ceb53"
WEIGHT_SHA = "a0bc5aaf2d3353ee10edcf96cf27bc18e1f0c07ecb09a6999296382120c7d755"
TRAINING_RELEASE_NEWEST_TS = 1_796_055_946  # 2026-11-30 16:25:46 UTC
REPS = 3_000
GROUPS = ("no_dive_no_guard", "no_dive_guard", "dive_no_guard", "dive_guard")
DRAGE_ALLIES = {"Amber", "Squeak", "Cordelius"}
DRAGE_ENEMIES = {"Najia", "Piper", "Edgar"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_slice(path):
    sha = hashlib.sha256()
    records = []
    with path.open("rb") as stream:
        stream.seek(OFFSET)
        for _ in range(ROWS):
            line = stream.readline()
            sha.update(line)
            records.append(json.loads(line))
    if sha.hexdigest() != SLICE_SHA or len({r["match_key"] for r in records}) != ROWS:
        raise ValueError("Archive slice differs from the original 5,000 unique records")
    return records


def predict(records, model):
    batches = defaultdict(list)
    for i, rec in enumerate(records):
        batches[rec["map_id"], MODE_CAMEL_TO_DISPLAY[rec["mode"]]].append(i)
    probabilities = np.zeros(len(records))
    for (map_id, mode), ids in batches.items():
        teams = [[[p["brawler_id"] for p in records[i][key]] for i in ids]
                 for key in ("team_a", "team_b")]
        probabilities[ids] = model.prob_batch(*teams, map_id, mode)
    return probabilities


def describe_teams(records, probabilities):
    cats = {b.id: {"id": b.id, "cls": b.cls, "name": b.name} for b in load_brawlers()}
    out = []
    for i, (rec, p_a) in enumerate(zip(records, probabilities)):
        for focal in ("team_a", "team_b"):
            ally_players = rec[focal]
            enemy_players = rec["team_b" if focal == "team_a" else "team_a"]
            allies = [cats[p["brawler_id"]] for p in ally_players]
            enemies = [cats[p["brawler_id"]] for p in enemy_players]
            ally_names = {a["name"] for a in allies}
            enemy_names = {e["name"] for e in enemies}
            mode = MODE_CAMEL_TO_DISPLAY[rec["mode"]]
            # Ask the shipped rule which guard would be credited if a diver arrived.
            # A fixed fictitious Edgar makes guard qualification independent of the actual opponent.
            guard = tactics.dive_defense(mode, allies, [{"name": "Edgar"}])
            guard = guard["name"] if guard else None
            back = [a for a in tactics._backline(allies) if a["name"] not in tactics._PEEL]
            back_ids = {a["id"] for a in back}
            deaths = [p["stats"]["deaths"] for p in ally_players if p["brawler_id"] in back_ids]
            win = rec["a_won"] if focal == "team_a" else (
                None if rec["a_won"] is None else not rec["a_won"])
            out.append({
                "match": i, "map": rec["map_name"], "mode": mode, "win": win,
                "p": float(p_a if focal == "team_a" else 1 - p_a),
                "strict_exposed": bool(back), "any_backline": bool(tactics._backline(allies)),
                "guard": guard, "dive": bool(enemy_names.intersection(tactics._DIVE)),
                "ally_cordelius": "Cordelius" in ally_names, "enemy_edgar": "Edgar" in enemy_names,
                "ally_pair": {"Amber", "Squeak"} <= ally_names,
                "enemy_trio": enemy_names == DRAGE_ENEMIES, "ally_trio": ally_names == DRAGE_ALLIES,
                "mean_exposed_deaths": float(np.mean(deaths)) if deaths else None,
            })
    return out


def disjoint_matches(records):
    # Choose a random order without access to team outcomes, then allow each tag only once.
    used = set()
    chosen = set()
    for i in np.random.default_rng(4821).permutation(len(records)):
        players = {p["tag"] for k in ("team_a", "team_b") for p in records[i][k]}
        if not used.intersection(players):
            used.update(players)
            chosen.add(int(i))
    return chosen


def contrast_table(points, cordelius_edgar=False, lobby_for_match=None):
    """Cluster either single matches or every meeting of the same six tags on one map."""
    def unit(match):
        return match if lobby_for_match is None else lobby_for_match[match]

    unit_name = "match" if lobby_for_match is None else "lobby"
    units = sorted({unit(r["match"]) for r in points})
    order = {key: pos for pos, key in enumerate(units)}
    n = np.zeros((len(order), 4))
    wins = np.zeros_like(n)
    expected = np.zeros_like(n)
    exposed_deaths = [[] for _ in GROUPS]
    cell_matches = [set() for _ in GROUPS]
    for r in points:
        if cordelius_edgar:
            # Exclude other credited guards and other divers acting without Edgar.
            if r["guard"] not in {None, "Cordelius"} or (r["dive"] and not r["enemy_edgar"]):
                continue
        guard = r["guard"] is not None
        cell = int(r["dive"])*2 + int(guard)
        ix = order[unit(r["match"])], cell
        cell_matches[cell].add(r["match"])
        n[ix] += 1
        wins[ix] += r["win"]
        expected[ix] += r["p"]
        if r["mean_exposed_deaths"] is not None:
            exposed_deaths[cell].append(r["mean_exposed_deaths"])
    keep = n.sum(axis=1) > 0
    n, wins, expected = n[keep], wins[keep], expected[keep]
    totals = n.sum(axis=0)
    unique = (n > 0).sum(axis=0)
    eligible = totals > 0
    residual = wins - expected
    rates = np.divide(residual.sum(axis=0), totals, out=np.full(4, np.nan), where=eligible)
    cells = {}
    for j, name in enumerate(GROUPS):
        sides = int(totals[j])
        cells[name] = {
            "match_count": len(cell_matches[j]), "side_count": sides, "wins": int(wins[:,j].sum()),
            "win_rate": float(wins[:,j].sum()/sides) if sides else None,
            "mean_model_p": float(expected[:,j].sum()/sides) if sides else None,
            "mean_win_minus_model_pp": float(rates[j]*100) if sides else None,
            "mean_deaths_per_exposed_player": (
                float(np.mean(exposed_deaths[j])) if exposed_deaths[j] else None),
        }
        if lobby_for_match is not None:
            cells[name]["lobby_count"] = int(unique[j])
    # One multiplier per independent unit, shared by both sides and every contributing match.
    samples = np.empty((REPS, 4))
    rng = np.random.default_rng(260)
    for start in range(0, REPS, 100):
        weights = rng.poisson(1, size=(min(100, REPS-start), len(n))).astype(float)
        denom = weights @ n
        samples[start:start+len(weights)] = np.divide(
            weights @ residual, denom, out=np.full_like(denom, np.nan), where=denom > 0)
    effects = {}
    for name, coef in {"guard_gap_no_dive": [-1, 1, 0, 0],
                       "guard_gap_vs_dive": [0, 0, -1, 1],
                       "dive_specific_difference": [1, -1, -1, 1]}.items():
        coef = np.array(coef)
        active = coef != 0
        est = rates[active] @ coef[active]
        sim = samples[:,active] @ coef[active]
        ci = (100*np.nanquantile(sim,[.025,.975])).tolist() if np.all(unique[active]>=8) else None
        effects[name] = {"residual_difference_pp": float(est*100) if np.isfinite(est) else None,
                         f"{unit_name}_bootstrap_95_pp": ci}
    result = {"unique_analyzed_matches": len(set().union(*cell_matches)), "cells": cells,
              "contrasts": effects}
    if lobby_for_match is not None:
        result["unique_analyzed_lobbies"] = len(n)
        result["unique_dive_lobbies_with_or_without_guard"] = len({
            unit(m) for m in cell_matches[2] | cell_matches[3]})
    return result


def specificity(rows):
    named = {}
    for scope, scope_filter in (
        ("Flaring Phoenix", lambda r:r["map"] == "Flaring Phoenix"),
        ("Knockout", lambda r:r["mode"] == "Knockout"),
        ("all_modes", lambda r:True),
    ):
        bucket = [r for r in rows if scope_filter(r)]
        predicates = {
            "Cordelius_vs_Edgar": lambda r:r["ally_cordelius"] and r["enemy_edgar"],
            "Cordelius_credited_with_exposed_ally_vs_Edgar": lambda r:(
                r["guard"]=="Cordelius" and r["strict_exposed"] and r["enemy_edgar"]),
            "Amber_Squeak_vs_Edgar": lambda r:r["ally_pair"] and r["enemy_edgar"],
            "exact_first_five_Allies_Amber_Squeak_enemy_Najia_Piper_Edgar": lambda r:(
                r["ally_pair"] and r["enemy_trio"]),
            "exact_six_sided_lineup": lambda r:r["ally_trio"] and r["enemy_trio"],
        }
        named[scope] = {}
        for name, test in predicates.items():
            hit = [r for r in bucket if test(r)]
            labeled = [r for r in hit if r["win"] is not None]
            named[scope][name] = {
                "sides": len(hit), "unique_matches": len({r["match"] for r in hit}),
                "wins": sum(r["win"] for r in labeled), "losses": sum(not r["win"] for r in labeled),
                "draws": len(hit)-len(labeled), "sum_expected_wins": sum(r["p"] for r in labeled),
            }
    return named


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if digest(args.weights) != WEIGHT_SHA:
        raise ValueError("Expected the first November checkpoint")
    records = read_slice(args.archive)
    model = WinProbModel(args.weights)
    rows = describe_teams(records, predict(records, model))
    strict = [r for r in rows if r["win"] is not None and r["strict_exposed"]]
    matched = disjoint_matches(records)
    future = {i for i,rec in enumerate(records) if rec["ts"] > TRAINING_RELEASE_NEWEST_TS}
    scopes = {"all_modes": strict, "Knockout": [r for r in strict if r["mode"]=="Knockout"],
              "Flaring Phoenix": [r for r in strict if r["map"]=="Flaring Phoenix"]}
    lobby = {i: (r["map_id"], tuple(sorted(p["tag"] for k in ("team_a","team_b") for p in r[k])))
             for i,r in enumerate(records)}
    tags = Counter(p["tag"] for r in records for k in ("team_a","team_b") for p in r[k])
    out = {
        "frozen_checkpoint_sha256": WEIGHT_SHA, "checkpoint_training_era": model.analysis_era_id,
        "archive_byte_offset": OFFSET, "archive_slice_sha256": SLICE_SHA, "match_count": ROWS,
        "collection_order": "First 5,000 enriched rows, newly appended after the 4,968-game retrain dataset. A match may predate the training release in battle time.",
        "source_fingerprints": {
            "tactics_sha256": digest(Path(tactics.__file__)),
            "catalog_sha256": digest(Path(tactics.__file__).resolve().parents[3] / "data/reference/brawlers.json"),
            "class_overrides_sha256": digest(Path(tactics.__file__).resolve().parents[1] / "data/class_overrides.json"),
        },
        "training_release_newest_battle_utc": datetime.fromtimestamp(TRAINING_RELEASE_NEWEST_TS,timezone.utc).isoformat(),
        "strict_future_matches": len(future),
        "strict_future_labeled_matches": sum(records[i]["a_won"] is not None for i in future),
        "match_dates_utc": [datetime.fromtimestamp(ts,timezone.utc).isoformat() for ts in
                            (min(r["ts"] for r in records),max(r["ts"] for r in records))],
        "draws_excluded_from_binary_outcomes": sum(r["a_won"] is None for r in records),
        "unique_players": len(tags), "max_matches_for_one_player": max(tags.values()),
        "random_greedy_player_disjoint_matches_including_draws": len(matched),
        "shipped_defender_names": list(tactics._PEEL), "shipped_diver_names": list(tactics._DIVE),
        "shipped_backline_classes": sorted(tactics._BACKLINE), "also_backline": ["Rico", "Colt"],
        "definition": "Strict exposure requires at least one backline ally other than any named guard. Guard credit follows shipped priority. Diver means an enemy with a listed access tool. The generous sensitivity admits every team with any backline. No loadout or observed interruption is inferred.",
        "estimand": "For both orientations of each labeled match, residual = win minus first-November neural P(win | complete teams, map, mode). Guard gap = mean residual with credited guard minus without one. Dive-specific difference subtracts the same guard gap when no enemy is a named diver. Descriptive, conditional on collected teams.",
        "intervals": "Percentile intervals from 3000 Poisson(1) draws. Main intervals use a shared weight per match; lobby intervals use a shared weight for all meetings on the same map by the same six tags regardless of side or time. Intervals are suppressed if any required cell has fewer than eight distinct resampling units. Different lobbies can still share players; a separate seeded greedy sensitivity allows at most one game per player tag. No multiple-testing adjustment.",
        "deaths": "Descriptive mean of each side's mean exposed-player deaths over the ranked battle. Set length, respawns, map, outcome, and match duration can affect totals. Missing lane, target, engagement and interrupt events prevent attributing protection to the credited guard.",
        "focused_overlap": specificity(rows),
        "main": {key:contrast_table(part) for key,part in scopes.items()},
        "unique_lobbies_including_draws": len(set(lobby.values())),
        "lobby_clustered": {key:contrast_table(part, lobby_for_match=lobby)
                            for key,part in scopes.items()},
        "credited_guard_frequency_against_dive_strict_exposed_sides": dict(Counter(
            r["guard"] for r in strict if r["dive"] and r["guard"])),
        "strict_future_primary": {
            key:contrast_table([r for r in part if r["match"] in future])
            for key,part in scopes.items()},
        "Cordelius_only_vs_Edgar_or_no_diver": {
            key:contrast_table(part,cordelius_edgar=True) for key,part in scopes.items()},
        "player_disjoint": {key:contrast_table([r for r in part if r["match"] in matched])
                            for key,part in scopes.items()},
        "all_backline_sensitivity": contrast_table(
            [r for r in rows if r["win"] is not None and r["any_backline"]]),
        "limitations": "Frozen net is opponent/composition/map-adjusted, not player-, bracket-, backline-seat-, or draft-order-adjusted. Guard choice, teammates, map selection, roles, player skill and acquisition may confound differences. Residuals demonstrate model error for the selected group, not a causal counterpick benefit.",
    }
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
