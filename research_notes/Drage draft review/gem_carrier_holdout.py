"""Test Gem Grab carrier guidance on the first 5,000 enriched November archive entries.

Run with PYTHONPATH pointing to backend/ from the released draft-game-plan checkout.
Arguments are the match JSONL, frozen November model, and output JSON (no player identifiers).
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from statistics import median

import numpy as np
from bsdraft.engine.gameplan import game_plan
from bsdraft.engine.state import DraftState
from bsdraft.engine.tactics import CARRIER_TOOLS
from bsdraft.models.serve import WinProbModel

OFFSET = 3_852_032_792
LIMIT = 5000
MODEL_SHA = "a0bc5aaf2d3353ee10edcf96cf27bc18e1f0c07ecb09a6999296382120c7d755"
BATCH_SHA = "7d30692ef452940791663dfde660f9eb0e195a6d0ce34b19d75fd302213ceb53"
RELEASE_COMMIT = "766ddbc23c2d84b0fcf7aaa79220b17f87fe4836"
KITS = frozenset(name.upper() for name in CARRIER_TOOLS["Gem Grab"])
COMPARATORS = ("JANET", "GUS", "MAX")
DRAWS = 4000
SEED = 20261130
# Maximum battleTime of the collection available to the frozen November model.
TRAINING_COLLECTION_MAX_BATTLE_TIME = "20261130T162546.000Z"


@dataclass
class Team:
    board: dict
    index: int
    names: list
    enemies: list
    gems: list
    win: int
    prob: float
    cluster: tuple
    assigned: str | None
    tier: float

    @property
    def profiled(self):
        return KITS.intersection(self.names)


def read_rows(path, model):
    checksum = sha256()
    file_days = Counter()
    modes = Counter()
    unique = set()
    universe = set()
    teams = []
    controls = Counter(draw_or_unlabeled_gem_grab=0, matches_with_fallback_vocab=0)
    highest_error = 0
    with path.open("rb") as f:
        f.seek(OFFSET)
        for raw in islice(f, LIMIT):
            checksum.update(raw)
            row = json.loads(raw)
            unique.add(row["match_key"])
            file_days[row["battle_time"][:8]] += 1
            modes[row["mode"]] += 1
            if row["mode"] != "gemGrab":
                continue
            if row.get("a_won") is None:
                controls["draw_or_unlabeled_gem_grab"] += 1
                continue
            sides = [row["team_a"], row["team_b"]]
            ids = [[p["brawler_id"] for p in side] for side in sides]
            mid = row["map_id"]
            if mid not in model._map_rows or any(b not in model._brawler_rows for side in ids for b in side):
                controls["matches_with_fallback_vocab"] += 1
            probs = [model.prob(ids[i], ids[1-i], mid, "Gem Grab") for i in (0, 1)]
            highest_error = max(highest_error, abs(sum(probs) - 1))
            cluster = (mid, tuple(sorted(p["tag"] for side in sides for p in side)))
            universe.update(cluster[1])
            names = [[p["brawler_name"].upper() for p in side] for side in sides]
            tier = median(p["trophies"] for side in sides for p in side)
            for i, side in enumerate(sides):
                carrier = game_plan(DraftState(map_id=mid, mode="Gem Grab", our_team=ids[i],
                                               their_team=ids[1-i]))["carrier"]
                stats = [p.get("stats", {}).get("mode_stat", {}) for p in side]
                gems = [s.get("value") if s.get("type") == "gemsHeld" else None for s in stats]
                teams.append(Team(row, i, names[i], names[1-i], gems,
                                  int(row["a_won"] if i == 0 else not row["a_won"]), probs[i], cluster,
                                  carrier["name"].upper() if carrier else None, tier))
    assert len(unique) == LIMIT and sum(modes.values()) == LIMIT
    assert checksum.hexdigest() == BATCH_SHA
    return teams, dict(raw_batch_sha256=checksum.hexdigest(), raw_battle_days=file_days, mode_counts=modes,
                       unique_participants_in_labeled_gem_grab=len(universe), model_coverage=controls,
                       max_abs_predicted_team_swap_error=highest_error)


def grouped_means(values, cluster_keys):
    """Ratio of bootstrapped sums to counts, sampling complete six-player/map lobbies."""
    arr = np.array(values, dtype=float)
    group_ids = {key: i for i, key in enumerate(dict.fromkeys(cluster_keys))}
    ix = np.array([group_ids[key] for key in cluster_keys])
    k = len(group_ids)
    counts = np.bincount(ix, minlength=k)
    sums = np.stack([np.bincount(ix, weights=arr[:, c], minlength=k)
                     for c in range(arr.shape[1])], axis=1)
    result = {"n": len(values), "lobby_clusters": k}
    means = np.mean(arr, axis=0)
    if k < 2:
        return result, means, [None] * arr.shape[1]
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(DRAWS//100):
        sample = rng.integers(k, size=(100, k))
        boot.append(sums[sample].sum(axis=1) / counts[sample].sum(axis=1)[:, None])
    ci = np.percentile(np.concatenate(boot), [2.5, 97.5], axis=0).T.tolist()
    return result, means, ci


def win_summary(rows):
    if not rows:
        return {"n": 0, "lobby_clusters": 0}
    values = [[t.win, t.prob, t.win-t.prob] for t in rows]
    result, means, ci = grouped_means(values, [t.cluster for t in rows])
    result.update(wins=sum(t.win for t in rows), win_rate=means[0], expected=means[1],
                  observed_minus_expected_pp=100*means[2],
                  residual_95pct_cluster_ci_pp=[100*x for x in ci[2]] if ci[2] else None)
    per_lobby = defaultdict(list)
    for t in rows:
        per_lobby[t.cluster].append(t.win-t.prob)
    result["equal_lobby_weight_residual_pp"] = float(100*np.mean([np.mean(v) for v in per_lobby.values()]))
    return result


def objective_summary(items):
    """The exposure is pregame. Missing measurements are excluded, recorded zeroes remain."""
    values = []
    groups = []
    team_zero = 0
    held_zero = 0
    share_vals = []
    for t, carrier in items:
        if any(g is None for g in t.gems):
            continue
        index = t.names.index(carrier)
        actual = t.gems[index]
        others = [v for i, v in enumerate(t.gems) if i != index]
        teammate_mean = sum(others)/2
        total = sum(t.gems)
        team_zero += int(total == 0)
        held_zero += int(actual == 0)
        if total:
            share_vals.append(actual/total)
        values.append([actual, teammate_mean, actual-teammate_mean, float(actual>max(others))])
        groups.append(t.cluster)
    if not values:
        return {"n": 0, "lobby_clusters": 0}
    result, means, ci = grouped_means(values, groups)
    return dict(**result, focal_mean=means[0], other_teammate_mean=means[1], paired_difference=means[2],
                difference_95pct_cluster_ci=ci[2], strictly_most_rate=means[3],
                team_zero=team_zero, focal_zero=held_zero, share_n=len(share_vals),
                mean_focal_share_positive_team=np.mean(share_vals) if share_vals else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("matches", "checkpoint", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    assert sha256(args.checkpoint.read_bytes()).hexdigest() == MODEL_SHA
    model = WinProbModel(args.checkpoint)
    assert model.available and model._brawler_rows and model._map_rows and "Gem Grab" in model._mode_rows
    teams, provenance = read_rows(args.matches, model)
    sole = [(t, next(iter(t.profiled))) for t in teams if len(t.profiled) == 1]
    with_role = [(t, t.assigned) for t in teams if t.assigned in t.names]
    discordant = [t for t in teams if t.profiled and KITS.isdisjoint(t.enemies)]
    assert len(discordant) == len(set(t.board["match_key"] for t in discordant))
    allmaps = sorted(set(t.board["map_name"] for t in teams))
    obj = {"sole_vetted_vs_other_two": objective_summary(sole),
           "sole_vetted_winning_teams": objective_summary([(t,n) for t,n in sole if t.win]),
           "sole_vetted_losing_teams": objective_summary([(t,n) for t,n in sole if not t.win]),
           "released_assigned_carrier_all_teams": objective_summary(with_role),
           "released_assigned_a_vetted_kit": objective_summary([(t,n) for t,n in with_role if n in KITS]),
           "released_assigned_another_teammate_despite_vetted_option":
               objective_summary([(t,n) for t,n in with_role if t.profiled and n not in KITS]),
           "released_assigned_when_no_vetted_kit": objective_summary([(t,n) for t,n in with_role if not t.profiled]),
           "sole_vetted_by_map": {m:objective_summary([(t,n) for t,n in sole if t.board["map_name"]==m])
                                  for m in allmaps}}
    # Per-brawler objective read, whether or not another vetted carrier was also fielded.
    obj["each_named_pick_vs_own_teammates"] = {
        name: objective_summary([(t,name) for t in teams if name in t.names])
        for name in sorted(KITS.union(COMPARATORS))}
    win = {"vetted_kit_on_one_side_only": win_summary(discordant),
           "one_vetted_vs_none": win_summary([t for t in discordant if len(t.profiled)==1]),
           "exposed_is_side_a": win_summary([t for t in discordant if t.index==0]),
           "exposed_is_side_b": win_summary([t for t in discordant if t.index==1]),
           "opposite_orientation_check": win_summary([t for t in teams if not t.profiled and
                                                       not KITS.isdisjoint(t.enemies)]),
           "exposed_by_map": {m: win_summary([t for t in discordant if t.board["map_name"]==m]) for m in allmaps},
           "median_masters_or_up": win_summary([t for t in discordant if t.tier>=19]),
           "per_brawler_any_map": {n:win_summary([t for t in teams if n in t.names and n not in t.enemies])
                                   for n in sorted(KITS.union(COMPARATORS))}}
    strictly_later = [t for t in discordant if t.board["battle_time"] > TRAINING_COLLECTION_MAX_BATTLE_TIME]
    win["strictly_after_training_collection_last_battle"] = win_summary(strictly_later)
    obj["sole_vetted_strictly_after_training_collection_last_battle"] = objective_summary(
        [(t, n) for t,n in sole if t.board["battle_time"] > TRAINING_COLLECTION_MAX_BATTLE_TIME])
    # If exactly one side has the named pick, orient to that side before measuring outcome residual.
    # Exact nominal board matches final selections. Pick order is absent in this API.
    contrasts = {}
    for name in COMPARATORS:
        subset = [t for t in teams if name in t.names and name not in t.enemies and t.board["map_name"]=="Undermine"]
        others = set(COMPARATORS)-{name}
        def dedicated(t):
            return others.isdisjoint(t.names)
        fields = {
            "all_undermine": subset,
            "opposing_mortis": [t for t in subset if "MORTIS" in t.enemies],
            "opposing_mortis_masters_or_up":[t for t in subset if "MORTIS" in t.enemies and t.tier>=19],
            "exact_pre_pick_composition_plus_candidate_any_last_enemy":
                [t for t in subset if {"AMBER","MELODIE"} <= set(t.names) and {"GALE","SQUEAK"} <= set(t.enemies)],
            "exact_final_composition":
                [t for t in subset if {"AMBER","MELODIE"} <= set(t.names) and set(t.enemies)=={"GALE","SQUEAK","MORTIS"}],
        }
        for opp in sorted(others):
            fields["head_to_head_"+opp.lower()] = [t for t in subset if dedicated(t) and opp in t.enemies and
                                                   (others-{opp}).isdisjoint(t.enemies)]
        contrasts[name] = {k:win_summary(v) for k,v in fields.items()}
        contrasts[name]["gems_on_undermine"] = objective_summary([(t,name) for t in subset])
    single_lobby_sizes = Counter(t.cluster for t in teams if t.index==0)
    exact_revealed = [t for t in teams if t.board["map_name"]=="Undermine" and
                      {"AMBER","MELODIE"} <= set(t.names) and {"GALE","SQUEAK"} <= set(t.enemies)]
    out = dict(source=dict(**provenance, batch_start_byte=OFFSET, batch_entries=LIMIT,
                           training_collection_latest_battle=TRAINING_COLLECTION_MAX_BATTLE_TIME,
                           strictly_later_gem_grab_matches=sum(t.index==0 and t.board["battle_time"]>TRAINING_COLLECTION_MAX_BATTLE_TIME for t in teams),
                           exact_drage_revealed_four_picks_any_candidates_on_undermine=len(exact_revealed),
                           model_sha256=MODEL_SHA, model_era=model.analysis_era_id,
                           release_backend_commit=RELEASE_COMMIT,
                           gem_grab_labeled_matches=len(teams)//2, gem_grab_teams=len(teams),
                           gem_grab_maps=Counter(t.board["map_name"] for t in teams if t.index==0),
                           distinct_map_and_six_player_lobbies=len(single_lobby_sizes),
                           lobby_group_sizes=Counter(single_lobby_sizes.values()),
                           match_counts_by_vetted_sides=Counter(
                               str(int(bool(t.profiled)) + int(not KITS.isdisjoint(t.enemies)))
                               for t in teams if t.index==0),
                           assigned_complete_teams=len(with_role),
                           teams_with_complete_objective=sum(all(v is not None for v in t.gems) for t in teams),
                           vetted_carriers=sorted(KITS)),
               objective_tests=obj, win_residuals=win, undermine_drage_comparators=contrasts,
               inference={"bootstrap_seed":SEED,"cluster_bootstrap_repetitions":DRAWS,
                          "cluster":"Map and same six participant tags, irrespective of team order/round/date.",
                          "exposure":"Pregame roster only. Primary objective comparison uses one reviewed kit and two other teammates. Primary win comparison uses only boards with reviewed kit(s) on one side.",
                          "unit":"One match per primary win comparison. Per-team objective and named-pick analyses are clustered by lobby.",
                          "scope":"Frozen net on completed boards. Observational, prospective by archive append only; repeated players between lobbies, skill, selection, allied behavior and timing remain potential dependencies. No objective statistic used as a model input. No experiment on assigning players to lanes or following advice.",
                          "caveat":"Pointwise intervals; many exploratory subgroups, some with very few lobbies. API's round-vs-series stat semantics are not independently established."})
    args.output.write_text(json.dumps(out, indent=2, sort_keys=False,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
