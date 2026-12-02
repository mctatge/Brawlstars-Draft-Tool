"""Replay Drage's Nov 11–30 upload window with the pinned Nov 30 serving artifacts.

Run with PYTHONPATH pointing to the production backend used by role_rank.py.
"""
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from anti_dive_holdout import SLICE_SHA, read_slice
from bsdraft.constants import PICK_ORDER, REPO_ROOT
from bsdraft.data import reference
from bsdraft.engine.engine import DraftEngine
from bsdraft.engine.state import DraftState
from bsdraft.engine.stats_store import load_stats
from bsdraft.models.serve import WinProbModel


ROOT = Path(__file__).resolve().parent
INPUTS = ("patch_boundary", "patch_early", "patch_middle", "patch_late", "patch_backfill")


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def normalized(name):
    return "".join(char for char in name.lower() if char.isalnum())


def resolve_map(game, stats):
    maps = [m for m in reference.load_ranked_maps()
            if normalized(m.name) == normalized(game["map"]) and normalized(m.mode) == normalized(game["mode"])]
    if len(maps) != 1:
        maps = [m for m in maps if stats.map_games.get(m.id, 0) > 0]
    if len(maps) != 1:
        raise ValueError(f"Ambiguous or missing map for {game['map']} ({game['mode']})")
    return maps[0]


def verified_engine():
    pins = read("role_rank")
    paths = {"stats": ROOT / "role_rank_stats_9947.json.gz", "model": ROOT / "role_rank_winprob_4968.npz"}
    for key, path in paths.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == pins["artifact_sha256"][key]
    for name, digest in pins["source_sha256"].items():
        assert hashlib.sha256((REPO_ROOT / name).read_bytes()).hexdigest() == digest, name
    stats, brackets = load_stats(paths["stats"])
    model = WinProbModel(paths["model"])
    assert stats.n == 9947 and model.available and model.supports_partial
    return DraftEngine(stats, model, brackets)


def score(engine, state, chosen, missing_bans=0):
    seat = len(state.our_team) + len(state.their_team)
    sides = PICK_ORDER[:seat]
    side = 0 if state.we_pick_first else 1
    assert state.next_to_act() == "us" and sides.count(side) == len(state.our_team)
    picks = state.our_team + state.their_team + [chosen]
    assert len(picks) == len(set(picks)) and not set(picks).intersection(state.bans)
    candidates = engine.recommend_picks(state, top=200)
    table = engine._stats_for(state)
    best = candidates[0]
    result = {"slot": seat + 1, "missing_ban_slots": missing_bans,
              "table": state.rank_bracket if state.rank_bracket in engine.bracket_stats else "Pooled",
              "pre_pick_state": {k: getattr(state, k) for k in
                                 ("map_id", "mode", "our_team", "their_team", "bans", "we_pick_first", "rank_bracket")},
              "eligible_with_known_bans": len(candidates),
              "top_with_known_bans": [p.name for p in candidates[:3]],
              "map_in_checkpoint_vocabulary": state.map_id in engine.model._map_rows,
              "top_pick_map_effective_games_in_table": round(table.brawler_rate(best.brawler_id, state.map_id).games, 3),
              "top_pick_map_effective_games_pooled": round(engine.stats.brawler_rate(best.brawler_id, state.map_id).games, 3)}
    for pos, pick in enumerate(candidates, 1):
        if pick.brawler_id == chosen:
            # This checkpoint scores partial teams directly. An unobserved ban can
            # remove one higher candidate, but cannot change the remaining scores.
            result.update(rank_range=[max(1, pos - missing_bans), pos],
                          score=round(100 * pick.score, 4), signals=pick.breakdown,
                          pick_map_effective_games_in_table=round(table.brawler_rate(chosen, state.map_id).games, 3),
                          pick_map_effective_games_pooled=round(engine.stats.brawler_rate(chosen, state.map_id).games, 3))
            break
    else:
        result["rank_range"] = None
        result["reason"] = "Outside the serving recommendation pool"
    return result


def from_footage(engine, game):
    by_name = {normalized(b.name): b.id for b in reference.load_brawlers()}
    bid = lambda name: by_name[normalized(name)]
    m = resolve_map(game, engine.stats)
    if not isinstance(game.get("first"), bool) or not game.get("bracket"):
        raise ValueError("Set replayable=false if board order or bracket is unresolved")
    bracket = game["bracket"].split()[0]
    assert bracket in {"Pro", "Masters", "Legendary", "Mythic", "Diamond"}
    seen = [b for b in game["bans"] if b]
    assert len(seen) <= 6
    if game["bans_complete"]:
        assert len(seen) == 6
    state = DraftState(map_id=m.id, mode=m.mode, our_team=list(map(bid, game["our"])),
                       their_team=list(map(bid, game["their"])), bans=list(dict.fromkeys(map(bid, seen))),
                       we_pick_first=game["first"], rank_bracket=bracket)
    missing = 0 if game["bans_complete"] else 6 - len(seen)
    return score(engine, state, bid(game["lock"]), missing)


def matchup_counts():
    records = read_slice(ROOT.parents[1] / "data/raw/matches.jsonl")
    questions = [
        ("Undermine", "Janet", ["Melodie"]), ("Undermine", "Gus", ["Melodie"]),
        ("Sneaky Fields", "Cordelius", ["Bull"]), ("Sneaky Fields", "Cordelius", ["Bull", "Lou", "Sirius"]),
        ("Triple Dribble", "Gale", ["Mortis"]), ("Triple Dribble", "Gale", ["Melodie"]),
        ("Triple Dribble", "Gale", ["Melodie", "Mortis"]),
        ("Out in the Open", "Bolt", ["Charlie"]),
    ]
    cells = []
    for map_name, pick, enemies in questions:
        lobbies = set()
        maps = [rec for rec in records if normalized(rec["map_name"]) == normalized(map_name)]
        wins = draws = games = 0
        for rec in maps:
            for side, other in (("team_a", "team_b"), ("team_b", "team_a")):
                own = {p["brawler_name"].upper() for p in rec[side]}
                opposing = {p["brawler_name"].upper() for p in rec[other]}
                if pick.upper() not in own or not all(e.upper() in opposing for e in enemies):
                    continue
                games += 1
                if rec["a_won"] is None:
                    draws += 1
                elif rec["a_won"] == (side == "team_a"):
                    wins += 1
                lobbies.add(tuple(sorted(p["tag"] for team in (side, other) for p in rec[team])))
        cells.append({"map": map_name, "map_games": len(maps), "pick": pick, "enemies_required": enemies,
                      "games": games, "six_player_lobbies": len(lobbies), "wins": wins,
                      "losses": games - wins - draws, "draw_or_unlabeled": draws})
    return {"archive_slice_sha256": SLICE_SHA, "enriched_games": len(records), "cells": cells}


def named_replies(engine, board, candidates, replies):
    # In the reply condition, withhold our fifth-pick choice and compare all legal
    # candidates against the same completed enemy side. The scorer uses team
    # membership, map and bracket. The changed turn flag just makes this a legal sixth seat.
    result = {}
    for reply in [None, *replies]:
        state = dict(board)
        if reply:
            state.update(their=[*board["their"], reply], first=False)
        result[reply or "before_reply"] = {
            name: from_footage(engine, dict(state, lock=name)) for name in candidates
        }
    return result


def main():
    engine = verified_engine()
    rows = []
    new_boards = {}
    for name in INPUTS:
        for video in read(name)["videos"]:
            for game in video["games"]:
                row = {"video": video["id"], "date": video["date"], "source": name,
                       "map": game.get("map"), "lock": game.get("lock"), "time": game["time"],
                       "url": f"https://www.youtube.com/watch?v={video['id']}&t={game['time']}s",
                       "outcome": game.get("outcome")}
                if game.get("replayable", True):
                    row.update(from_footage(engine, game))
                    new_boards[video["id"], game["map"], game["lock"]] = game
                else:
                    row["skip"] = game.get("replay_note", "See source for unresolved inputs")
                rows.append(row)

    # Earlier outcome and swap annotations come from the ranked, competitive
    # and Janet video notes in this directory. They do not enter the recommender.
    earlier_outcomes = {
        ("2026-11-19", "Melodie"): "win", ("2026-11-19", "Shade"): "win",
        ("2026-11-23", "Shade"): "loss", ("2026-11-23", "Gale"): "win",
        ("2026-11-25", "Darryl"): "win", ("2026-11-25", "Gray"): "win", ("2026-11-25", "Janet"): "win",
        ("2026-11-29", "Kit"): "win", ("2026-11-29", "Sprout"): "loss", ("2026-11-29", "Rico"): "win",
    }
    for case in read("draft-replays")["cases"]:
        if not "2026-11-11" <= case["upload_date"] <= "2026-11-30":
            continue
        decision, = [d for d in case["decisions"] if d["selector"] == "Drage"]
        query = parse_qs(urlparse(case["video"]).query)
        state = DraftState(**{k: v for k, v in decision["request"].items() if k in DraftState.__dataclass_fields__})
        name = decision["selection"]
        rows.append({"video": query["v"][0], "date": case["upload_date"], "source": "draft-replays",
                     "map": case["map"], "lock": name, "url": case["video"],
                     "time": int(query["t"][0].rstrip("s")),
                     "outcome": earlier_outcomes[case["upload_date"], name],
                     **score(engine, state, reference.brawler_by_name(name).id)})
    rows.sort(key=lambda r: (r["date"], r["time"]))
    assert len({(r["video"], r["time"]) for r in rows}) == len(rows)
    assert len({r["video"] for r in rows}) == 20
    def board_key(row):
        state = row["pre_pick_state"]
        return (state["map_id"], tuple(sorted(state["bans"])), tuple(sorted(state["our_team"])),
                tuple(sorted(state["their_team"])), row["lock"])
    assert len({board_key(r) for r in rows if "pre_pick_state" in r}) == sum("pre_pick_state" in r for r in rows)
    assert next(r for r in rows if r["date"] == "2026-11-25" and r["lock"] == "Janet")["rank_range"] == [24, 24]

    # Separate the Nov 11 teammate decision from the creator's own lock count.
    amber = new_boards["pvSyTXnkgNU", "Undermine", "Amber"]
    advice = amber["coaching_decision"]
    suggestion = {k: amber[k] for k in ("map", "mode", "bans", "bans_complete", "first", "bracket")}
    suggestion.update(our=advice["our"], their=advice["their"])
    coached = named_replies(engine, suggestion, [advice["pick"], advice["explicit_alternative"]], ["Doug", "Edgar"])
    bolt = new_boards["lY_FNDwO7a0", "Out in the Open", "Bolt"]
    undermine = new_boards["xeUk5MXdr7s", "Undermine", "Amber"]
    gale = new_boards["HgNDy8lJhbM", "Triple Dribble", "Gale"]
    assert gale["their"] == ["Rico", "Mortis", "Melodie"]
    before_melodie = dict(gale, first=True, their=gale["their"][:2])
    summary = {}
    for label, subset in (("all", rows), ("new", [r for r in rows if r["source"] != "draft-replays"])):
        ranked = [r["rank_range"] for r in subset if r.get("rank_range")]
        summary[label] = {"decisions": len(subset), "ranked": len(ranked),
                          "exact": sum(lo == hi for lo, hi in ranked),
                          "definitely_top_12": sum(hi <= 12 for lo, hi in ranked),
                          "possibly_top_12": sum(lo <= 12 for lo, hi in ranked)}
    payload = {"artifact_sha256": read("role_rank")["artifact_sha256"], "stats_n": engine.stats.n,
               "checkpoint_training_matches": 4968, "summary": summary, "drage_seats": rows,
               "observed_matchups": matchup_counts(),
               "separate_teammate_comparison": {"url": advice["url"], "board": suggestion, "candidate_by_reply": coached},
               "named_replies": {"Bolt_on_Out_in_the_Open": named_replies(engine, bolt, ["Bolt"], ["Charlie"]),
                                 "Amber_on_Undermine": named_replies(engine, undermine, ["Amber"], ["Spike", "Alli"]),
                                 "Gale_on_Triple_Dribble": named_replies(engine, before_melodie,
                                                                        ["Gale", "Bull", "El Primo", "Starr Nova"],
                                                                        ["Melodie"])}}
    (ROOT / "patch_window_replays.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
