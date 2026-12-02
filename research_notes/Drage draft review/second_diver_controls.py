"""Cross the ally and first enemy on Drage's board, then count comparable real lineups.

Use the production PYTHONPATH documented in the accompanying report. Run from any
directory. The earlier collection is shown only as coverage, never as validation.
"""
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
import json
from math import log

from bsdraft.data import reference
from bsdraft.engine import tactics
from bsdraft.engine.state import DraftState

from patch_window_replay import ROOT, read, verified_engine
from role_bonus_holdout import BATCH_DIGESTS, BRAWLERS, read_batches


def brawler_id(name):
    return reference.brawler_by_name(name).id


def crossed_board():
    engine = verified_engine()
    original, = [row for row in read("patch_window_replays")["drage_seats"]
                 if row["lock"] == "Gale" and row["map"] == "Triple Dribble"]
    state = DraftState(**original["pre_pick_state"])
    assert state.our_team == [brawler_id(n) for n in ("Willow", "Lumi")]
    assert state.their_team == [brawler_id(n) for n in ("Rico", "Mortis", "Melodie")]
    candidates = ["Gale", "Bull", "El Primo"]
    cases = []
    for ally, enemy in product(("Willow", "Buster"), ("Mortis", "Griff")):
        rows = {}
        for reveal in (False, True):
            opposing = [brawler_id("Rico"), brawler_id(enemy)]
            if reveal:
                opposing.append(brawler_id("Melodie"))
            board = replace(state, our_team=[brawler_id(ally), brawler_id("Lumi")],
                            their_team=opposing, we_pick_first=not reveal)
            assert board.next_to_act() == "us"
            picks = engine.recommend_picks(board, top=200)
            bonus_applies = ally == "Willow" and enemy == "Mortis" and reveal
            shadow = sorted(picks, key=lambda p: p.score + 0.02 * (bonus_applies and p.name in tactics._PEEL),
                            reverse=True)
            shadow_rank = {p.name: rank for rank, p in enumerate(shadow, 1)}
            rows["revealed" if reveal else "hidden"] = {
                p.name: {"rank": i, "eligible": len(picks), "score_points": 100 * p.score,
                         "rank_with_two_diver_bonus": shadow_rank[p.name],
                         "neural_probability": p.win_prob, "log_odds": log(p.win_prob / (1 - p.win_prob))}
                for i, p in enumerate(picks, 1) if p.name in candidates
            }
        diffs = {}
        for alt in candidates[1:]:
            def gap(phase, key):
                return rows[phase]["Gale"][key] - rows[phase][alt][key]
            diffs[alt] = {key: gap("revealed", key) - gap("hidden", key)
                          for key in ("log_odds", "score_points", "neural_probability")}
        cases.append({"ally_with_lumi": ally, "enemy_with_rico": enemy, "comparisons": diffs, "values": rows})
    # The team-strength term and both within-team class terms cancel in this difference.
    # Only (Gale minus alternate) crossed with (Melodie minus masked slot) survives.
    for alt in candidates[1:]:
        values = [row["comparisons"][alt]["log_odds"] for row in cases]
        assert max(values) - min(values) < 1e-5
    return cases


def coverage(records, guards, include_deaths):
    counts = defaultdict(Counter)
    lobbies = defaultdict(set)
    double_with_guard = defaultdict(list)
    protection_cells = defaultdict(set)
    for row in records:
        if row["a_won"] is None:
            continue
        lobby = (row["map_id"], tuple(sorted(row["player_tags"])))
        for own, other in (("team_a", "team_b"), ("team_b", "team_a")):
            allies = [BRAWLERS[p["brawler_id"]] for p in row[own]]
            threats = sorted(p["brawler_name"].title() for p in row[other]
                             if p["brawler_id"] in DIVER_IDS)
            if len(threats) not in (1, 2):
                continue
            exposed = [p["name"] for p in tactics._backline(allies) if p["name"] not in guards]
            if not exposed:
                continue
            defenders = sorted(p["name"] for p in allies if p["name"] in guards)
            group = len(threats), bool(defenders)
            counts[group]["sides"] += 1
            lobbies[group].add(lobby)
            for name in exposed:
                protection_cells[row["map_name"], name].add(group)
            if len(threats) == 2 and defenders:
                key = (row["map_name"], tuple(defenders), tuple(sorted(exposed)), tuple(threats))
                deaths = []
                if include_deaths:
                    deaths = [p["stats"]["deaths"] for p in row[own] if BRAWLERS[p["brawler_id"]]["name"] in exposed]
                double_with_guard[key].append((lobby, int(row["a_won"] == (own == "team_a")), deaths))
    strata = []
    for (map_name, defenders, allies, threats), rows in sorted(double_with_guard.items()):
        deaths = [n for _, _, values in rows for n in values]
        strata.append({"map": map_name, "defenders": defenders, "exposed": allies, "divers": threats,
                       "games": len(rows), "lobbies": len({lobby for lobby, _, _ in rows}),
                       "wins": sum(win for _, win, _ in rows),
                       "mean_deaths_per_exposed_player": sum(deaths) / len(deaths) if deaths else None})
    # Can protection be compared for the SAME focal brawler on the SAME map with
    # both guarded/unguarded teams under both one/two divers, without extrapolation?
    all_groups = set(product((1, 2), (False, True)))
    return {"side_counts": [{"divers": n, "guarded": guarded, "sides": counts[n, guarded]["sides"],
                             "lobbies": len(lobbies[n, guarded])} for n, guarded in sorted(all_groups)],
            "two_divers_with_guard": strata,
            "same_map_and_exposed_brawler_with_all_four_groups":
                [list(key) for key, found in sorted(protection_cells.items()) if found == all_groups]}


DIVER_IDS = {brawler_id(name) for name in tactics._DIVE}


if __name__ == "__main__":
    old, new = read_batches(ROOT.parents[1] / "data/raw/matches.jsonl")
    guards = set(tactics._PEEL)
    result = {"batch_sha256": BATCH_DIGESTS, "named_defenders": sorted(guards),
              "drage_board": crossed_board(),
              "new_batch": coverage(new, guards, True),
              "new_batch_with_discussed_alternatives": coverage(new, guards | {"Bull", "El Primo"}, True),
              "earlier_batch_coverage_only": coverage(old, guards, False)}
    (ROOT / "second_diver_controls.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
