"""Attribute two saved November pick rankings without changing production or retraining.

Run with PYTHONPATH pointing to the backend at 89f6e09 (the Nov 30 production merge):
    PYTHONPATH=/path/to/checkout/backend python role_rank.py
Uses the sibling frozen stats/model and saved API replay, and writes role_rank.json.
"""
import hashlib
import json
import math
from pathlib import Path

from bsdraft.constants import REPO_ROOT
from bsdraft.data import reference
from bsdraft.engine.engine import DraftEngine, MIN_RECO_GAMES, MIN_TABLE_MATCHES
from bsdraft.engine.scoring import DEFAULT_WEIGHTS
from bsdraft.engine.state import DraftState
from bsdraft.engine.stats import PRIOR
from bsdraft.engine.stats_store import load_stats
from bsdraft.models.serve import WinProbModel

ROOT = Path(__file__).resolve().parent
STATS = ROOT / "role_rank_stats_9947.json.gz"
MODEL = ROOT / "role_rank_winprob_4968.npz"
SNAPSHOT = ROOT / "november-second-collection-replays.json"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measured_cell(rate, pooled):
    # A bracket uses the already-shrunk global cell as its prior. For an unobserved
    # local cell, the accessor's raw_winrate is the prior; a true raw observation is absent.
    return {
        "effective_games": rate.games,
        "raw_rate": rate.raw_winrate if rate.games else None,
        "smoothed_rate": rate.winrate,
        "data_fraction": rate.confidence,
        "shrinkage_prior_rate": pooled.winrate if pooled else 0.5,
        "pooled_effective_games": pooled.games if pooled else None,
    }


def neural_logits(state, bid):
    # Read new in-memory copies and isolate the three additive terms of the shipped
    # forward pass before sigmoid. Mutating these disposable copies cannot change the file.
    parts = {}
    for key in ("map_mode_team_strength", "learned_opponent_pairs", "within_team_class_pairs"):
        model = WinProbModel(MODEL)
        if key != "map_mode_team_strength":
            model._w["strength.3.weight"].fill(0)
        if key != "learned_opponent_pairs":
            model._w["counter_p.weight"].fill(0)
        if key != "within_team_class_pairs":
            model._w["class_syn"].fill(0)
        prob = model.prob([*state.our_team,bid],state.their_team,state.map_id,state.mode)
        parts[key] = math.log(prob / (1-prob))
    return parts


def analyze(case, engine, display_names):
    req = case["request"]
    state = DraftState(**{k: v for k, v in req.items() if k in DraftState.__dataclass_fields__})
    assert state.next_to_act() == "us" and not req["personalize"]
    table = engine._stats_for(state)
    global_stats = engine.stats
    prior_table = table.fallback
    all_picks = engine.recommend_picks(state, top=req["top"])
    assert len(all_picks) == case["eligible"]
    assert all(p.readiness == p.history_edge == p.item_edge == 0 for p in all_picks)
    rows = {}
    exact = {}
    for rank, p in enumerate(all_picks, 1):
        # PickRec.breakdown is rounded to three decimals for display. The scorer
        # uses the unrounded Rate, neural probability, means and effective class prior.
        signal = {
            "map": p.map_winrate,
            "model": p.win_prob,
            "counter": p.counter,
            "synergy": p.synergy,
            "role": .5 + (1. - p.confidence) * (p.role_fit - .5),
        }
        active = {k: DEFAULT_WEIGHTS[k] for k, v in signal.items() if v is not None}
        assert active == DEFAULT_WEIGHTS  # Both saved states reveal allies and enemies.
        total = sum(active.values())
        weights = {k: w / total for k, w in active.items()}
        values = {k: signal[k] for k in active}
        contribution = {k: 100 * w * signal[k] for k, w in weights.items()}
        assert abs(sum(contribution.values()) - 100*p.score) < 1e-10
        assert {k: round(v,3) for k,v in values.items()} == p.breakdown
        rows[p.name] = {
            "name": p.name, "rank": rank, "id": p.brawler_id, "class": p.cls,
            "score_points": 100*p.score,
            "signals": values, "weighted_points": contribution, "raw_role_fit": p.role_fit,
            "map_data_confidence": p.confidence,
        }
        exact[p.name] = p

    chosen_name = case["drage_lock"]
    chosen = rows[chosen_name]
    leaders = [all_picks[0].name, all_picks[11].name]
    focus = set(leaders) | {c["name"] for c in case["compared_choices"]}
    if chosen_name == "Cordelius":
        focus.add("Berry")  # Drage mentioned Berry before Edgar appeared, not his final head-to-head.
    for item in case["compared_choices"]:
        row = rows[item["name"]]
        assert (row["rank"],round(row["score_points"],5)) == (item["rank"],item["score"])

    comparisons = {}
    for name in sorted(focus, key=lambda n:rows[n]["rank"]):
        p = exact[name]
        bid = p.brawler_id
        if name != chosen_name:
            comparisons[name] = {
                "alternative_minus_chosen_score_points": rows[name]["score_points"]-chosen["score_points"],
                "alternative_minus_chosen_by_signal_points": {
                    k:rows[name]["weighted_points"][k]-v for k,v in chosen["weighted_points"].items()
                },
            }
        def cell(method, *ids):
            local = getattr(table,method)(*ids)
            pooled = getattr(prior_table,method)(*ids) if prior_table is not None else None
            return measured_cell(local,pooled)
        rows[name]["support"] = {
            "global_eligibility_effective_games":global_stats.brawler_rate(bid).games,
            "map":cell("brawler_rate",bid,state.map_id),
            "versus":{display_names[e]:cell("counter",bid,e) for e in state.their_team},
            "alongside":{display_names[a]:cell("synergy",bid,a) for a in state.our_team},
            "brawler_has_checkpoint_vocab_row":bid in engine.model._brawler_rows,
        }
        parts = neural_logits(state,bid)
        assert abs(1/(1+math.exp(-sum(parts.values()))) - p.win_prob) < 1e-6
        rows[name]["neural_logit_terms"] = parts
    # Sorting begins in catalog-id order, matching the stable production tie-breaking
    # for both a neutral role-only tie and an unrounded original fused score.
    ordered = sorted(rows,key=lambda n:rows[n]["id"])
    alternatives = {**{f"without_{k}":[s for s in weights if s!=k] for k in weights},
                    **{f"{k}_only":[k] for k in weights}}
    ablations = {}
    def ranking(scores):
        order = sorted(ordered,key=lambda n:scores[n],reverse=True)
        out = {}
        for n in order:
            if n in focus:
                positions = [i for i,m in enumerate(order,1) if scores[m] == scores[n]]
                out[n] = {"rank":order.index(n)+1,"tie_range":[positions[0],positions[-1]],"score_points":scores[n]}
        return out
    for label, use in alternatives.items():
        denom = sum(weights[k] for k in use)
        scores = {n:sum(rows[n]["weighted_points"][k] for k in use)/denom for n in ordered}
        ablations[label] = ranking(scores)

    # Does the generic counter average hide an Edgar-specific difference? Keep the
    # neural board, eligibility and other four terms fixed; replace just this one mean.
    focus_enemy = None
    if chosen_name == "Cordelius":
        edgar = next(e for e in state.their_team if display_names[e]=="Edgar")
        scores = {}
        for n in ordered:
            p = exact[n]
            single = table.counter(p.brawler_id,edgar).winrate
            scores[n] = 100*(p.score+weights["counter"]*(single-p.counter))
        focus_enemy = ranking(scores)
    pre_gate = engine.candidates(state)
    release_count = len(reference.pickable_brawlers())
    kept = {p.brawler_id for p in all_picks}
    assert kept == set(engine._data_backed(pre_gate))
    return {
        "map":case["map"],"chosen":chosen_name,"pick_number":case["slot"],
        "replay_request":req,"selected_population":case["rank_population"],
        "stats_games":table.n,"map_total_effective_games":table.map_games[state.map_id],
        "candidate_filter":{"catalog_count":len(reference.load_brawlers()),"released":release_count,
                            "available_after_picks_and_bans":len(pre_gate),"data_backed":len(kept),
                            "removed_by_effective_games_floor":{
                                display_names[i]:global_stats.brawler_rate(i).games for i in pre_gate if i not in kept}},
        "map_has_checkpoint_vocab_row":state.map_id in engine.model._map_rows,
        "active_normalized_weights":weights,"top_12": [r.name for r in all_picks[:12]],
        "focus":sorted(focus,key=lambda n:rows[n]["rank"]),"alternatives_vs_chosen":comparisons,
        "fixed_candidate_ablations":ablations,
        "edgar_only_empirical_counter_other_terms_fixed":focus_enemy,
        "candidates":list(rows.values()),
    }


def main():
    evidence = json.loads(SNAPSHOT.read_text())
    digests = {"stats":sha256(STATS),"model":sha256(MODEL)}
    for key, metadata in (("stats","stats_artifact"),("model","released_weights")):
        assert digests[key] == evidence[metadata]["digest"].removeprefix("sha256:")
    stats, brackets = load_stats(STATS)
    model = WinProbModel(MODEL)
    assert stats.n == 9947 and model.available and model.supports_partial
    engine = DraftEngine(stats,model,brackets)
    names = {b.id:b.name for b in reference.load_brawlers()}
    sources = ["backend/bsdraft/engine/engine.py","backend/bsdraft/engine/scoring.py",
               "backend/bsdraft/engine/stats.py","backend/bsdraft/engine/stats_store.py",
               "backend/bsdraft/models/serve.py","backend/bsdraft/data/reference.py",
               "data/reference/brawlers.json","backend/bsdraft/data/class_overrides.json"]
    out = {
        "api_snapshot":SNAPSHOT.name, "production_merge":"89f6e09",
        "artifact_sha256":digests, "source_sha256":{s:sha256(REPO_ROOT/s) for s in sources},
        "score_units":"100 times the unrounded no-roster fused pick score; score is not calibrated win probability.",
        "support_units":"21-day time-weighted appearances. Pairs pool all maps/modes within the selected table. A zero local count inherits the prior completely.",
        "neural_units":"Additive log-odds before sigmoid. Terms are isolated on disposable checkpoint copies with the other two terms zeroed, and their sum is checked against the original probability. These are separate from the five fused-score contributions.",
        "rate_prior_pseudogames":PRIOR,"eligible_floor_global_games":MIN_RECO_GAMES,
        "eligibility_gate_table_threshold":MIN_TABLE_MATCHES,
        "ablation_method":"Same legal, data-backed candidate set throughout; remove one signal and renormalize surviving weights, or use one signal alone. Stable ties follow catalog ID. No retraining.",
        "boards":[analyze(case,engine,names) for case in evidence["pre_pick_cases"]],
    }
    (ROOT/"role_rank.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
