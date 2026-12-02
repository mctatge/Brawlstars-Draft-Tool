"""Compare two frozen NumPy models on identical, later Ranked boards.

Run from repository root with PYTHONPATH=backend. Holdout files contain one labeled
observation per line: match_key, lobby_id (the same six players), ts, map_id, mode,
team_a and team_b (Supercell IDs), and a_won.
"""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from bsdraft.constants import MODE_CAMEL_TO_DISPLAY
from bsdraft.models.serve import WinProbModel


DATA = Path("data/processed/post-fix-comparison")
SEED = 48972
METRICS = ("auc", "log_loss", "accuracy", "ece10", "brier")


def read_rows(path):
    with path.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or len(rows) != len({row["match_key"] for row in rows}):
        raise ValueError(f"Empty or duplicated outcomes in {path}")
    for row in rows:
        if (type(row["a_won"]) is not bool or not row["lobby_id"]
                or not all(len(row[k]) == 3 for k in ("team_a", "team_b"))):
            raise ValueError(f"Invalid labeled draft {row['match_key']}")
    return rows


def masked_team(team, lobby):
    # Stable under changes to source array order and exchanging teams. Nest the
    # masks so a 1v1 is a subset of the corresponding 2v2. Exclude outcomes/times.
    def priority(brawler):
        key = f"postfix-mask-v1/{lobby}/{brawler}"
        return hashlib.sha256(key.encode()).digest()

    return sorted(team, key=priority)


def predict(model, rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["map_id"], row["mode"]].append(i)
    results = {}
    for picks in (3, 2, 1):
        p = np.empty(len(rows))
        max_swap_error = 0.0
        max_reorder_error = 0.0
        for (map_id, mode), members in groups.items():
            for start in range(0, len(members), 1024):
                indices = members[start:start + 1024]
                def teams(side):
                    return [masked_team(rows[i][side], rows[i]["lobby_id"])[:picks] for i in indices]

                a, b = teams("team_a"), teams("team_b")
                p[indices] = model.prob_batch(a, b, map_id, mode)
                count = min(3, len(indices))
                swapped = model.prob_batch(b[:count], a[:count], map_id, mode)
                reversed_slots = model.prob_batch([t[::-1] for t in a[:count]],
                                                  [t[::-1] for t in b[:count]], map_id, mode)
                original = p[indices[:count]]
                max_swap_error = max(max_swap_error, np.max(np.abs(original + swapped - 1)))
                max_reorder_error = max(max_reorder_error, np.max(np.abs(original - reversed_slots)))
        if not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
            raise ValueError("Invalid predicted probability")
        if max(max_swap_error, max_reorder_error) > 1e-5:
            raise ValueError("Predictions fail team-swap or slot-order invariance")
        results[picks] = (p, {"max_swap_error_sample": float(max_swap_error),
                              "max_slot_reversal_error_sample": float(max_reorder_error)})
    return results


class Metrics:
    """Point/weighted bootstrap metrics, with each observation scored from both sides."""

    def __init__(self, y, p):
        self.y = np.r_[y, ~y]
        self.p = np.r_[p, 1.0 - p]
        signed = np.where(self.y, self.p, 1.0 - self.p)
        self.point_losses = np.stack((
            -np.log(np.clip(signed, 1e-15, 1)),
            (signed > .5).astype(float) + .5 * (signed == .5),
            (self.p - self.y) ** 2,
        ))
        self.bins = np.minimum(9, (10 * self.p).astype(int))
        unique, ranks = np.unique(self.p, return_inverse=True)
        self.n_ranks = len(unique)
        self.pos = ranks[self.y]
        self.neg = ranks[~self.y]

    def calculate(self, weights):
        w = np.tile(weights, 2)
        total = w.sum()
        pos = np.bincount(self.pos, weights=w[self.y], minlength=self.n_ranks)
        neg = np.bincount(self.neg, weights=w[~self.y], minlength=self.n_ranks)
        auc = (pos * (np.cumsum(neg) - .5 * neg)).sum() / (pos.sum() * neg.sum())
        ll, accuracy, brier = (self.point_losses * w).sum(axis=1) / total
        bin_error = np.bincount(self.bins, weights=w * (self.p - self.y), minlength=10)
        ece = np.abs(bin_error).sum() / total
        return np.array([auc, ll, accuracy, ece, brier])

    def reliability(self):
        result = []
        for i in np.unique(self.bins):
            mask = self.bins == i
            result.append({"lower": float(i / 10), "upper": float((i + 1) / 10),
                           "side_views": int(mask.sum()), "mean_probability": float(self.p[mask].mean()),
                           "observed_win_rate": float(self.y[mask].mean())})
        return result


def as_metrics(values):
    return {key: float(v) for key, v in zip(METRICS, values)}


def compare(y, p_live, p_new, group_ids, repetitions):
    units, group = np.unique(group_ids, return_inverse=True)
    ones = np.ones(len(y), dtype=int)
    live, new = Metrics(y, p_live), Metrics(y, p_new)
    x, z = live.calculate(ones), new.calculate(ones)
    result = {"n": len(y), "lobbies": len(units),
              "incumbent": as_metrics(x), "challenger": as_metrics(z),
              "challenger_minus_incumbent": as_metrics(z - x)}
    if repetitions:
        rng = np.random.default_rng(SEED)
        delta = np.empty((repetitions, len(METRICS)))
        for i in range(repetitions):
            sampled = rng.integers(len(units), size=len(units))
            weights = np.bincount(sampled, minlength=len(units))[group]
            delta[i] = new.calculate(weights) - live.calculate(weights)
        bounds = np.percentile(delta, [2.5, 97.5], axis=0)
        result["paired_difference_95pct_interval"] = {
            metric: [float(v) for v in bounds[:, j]] for j, metric in enumerate(METRICS)}
        result["reliability_bins"] = {"incumbent": live.reliability(), "challenger": new.reliability()}
    return result


def bo3(p):
    return p * p * (3 - 2 * p)


def model_info(path, model, rows):
    with np.load(path, allow_pickle=False) as weights:
        analysis = json.loads(weights["_analysis"].item())
    if analysis.get("end_ts") is not None and min(r.get("start_ts", r["ts"]) for r in rows) <= analysis["end_ts"]:
        raise ValueError(f"{path} training window overlaps the holdout")
    modes = {row["mode"] for row in rows}
    maps = {row["map_id"] for row in rows}
    brawlers = {bid for row in rows for side in ("team_a", "team_b") for bid in row[side]}
    missing_maps = sorted(m for m in maps if m not in model._map_rows)
    missing_ids = sorted(i for i in brawlers if i not in model._brawler_rows)
    missing_modes = sorted(m for m in modes if MODE_CAMEL_TO_DISPLAY.get(m, m) not in model._mode_rows)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "analysis": analysis,
            "pinned_brawlers": len(model._brawler_rows), "pinned_maps": len(model._map_rows),
            "pinned_modes": len(model._mode_rows), "unseen_brawler_ids": missing_ids,
            "unseen_map_ids": missing_maps, "unseen_modes": missing_modes,
            "observations_with_fallback": sum(row["mode"] in missing_modes or row["map_id"] in missing_maps
                                              or any(b in missing_ids for s in ("team_a", "team_b") for b in row[s])
                                              for row in rows)}


def evaluate(rows, model_paths, models, n_boot, unit, confirmed_rounds):
    y = np.array([row["a_won"] for row in rows])
    groups = np.array([row["lobby_id"] for row in rows])
    modes = np.array([row["mode"] for row in rows])
    times = [row["ts"] for row in rows]
    iso = lambda ts: datetime.fromtimestamp(ts, timezone.utc).isoformat()
    result = {"n": len(rows), "lobbies": len(set(groups)), "start": iso(min(times)), "end": iso(max(times)),
              "models": {label: model_info(path, model, rows)
                         for label, path, model in zip(("incumbent", "challenger"), model_paths, models)},
              "boards": {}}
    live, challenger = [predict(model, rows) for model in models]
    for picks in (3, 2, 1):
        p_live, live_check = live[picks]
        p_new, new_check = challenger[picks]
        report = compare(y, p_live, p_new, groups, n_boot)
        report["sanity"] = {"incumbent": live_check, "challenger": new_check}
        if picks == 3:
            report["by_mode"] = {}
            for mode in sorted(set(modes)):
                select = modes == mode
                report["by_mode"][mode] = compare(y[select], p_live[select], p_new[select], groups[select], 0)
            if unit == "sets":
                report["iid_incumbent_round_to_set_sensitivity"] = compare(y, bo3(p_live), p_new, groups, n_boot)
            else:
                # These rounds are positively identified as part of the complete
                # first-to-two cohorts, where the IID assumption is meaningful.
                use = np.array([r["match_key"] in confirmed_rounds for r in rows])
                q = p_new[use]
                round_p = .5 + np.sin(np.arcsin(2 * q - 1) / 3)
                if not np.allclose(bo3(round_p), q, atol=1e-12, rtol=0):
                    raise ValueError("Invalid inverse best-of-three probabilities")
                report["iid_challenger_set_to_round_sensitivity"] = compare(
                    y[use], p_live[use], round_p, groups[use], n_boot)
        result["boards"][f"{picks}v{picks}"] = report
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("incumbent", "challenger"):
        parser.add_argument(f"--{name}", type=Path, default=DATA / f"{name}.npz")
    for unit in ("battles", "sets"):
        parser.add_argument(f"--{unit}", type=Path, default=DATA / f"holdout_{unit}.jsonl")
    parser.add_argument("--output", type=Path, default=DATA / "comparison.json")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    paths = [args.incumbent, args.challenger]
    models = [WinProbModel(path) for path in paths]
    if not all(model.available and model.supports_partial and model._brawler_rows and model._map_rows
               and model._mode_rows for model in models):
        raise ValueError("Requires two available, masked, vocabulary-pinned models")
    result = {
        "method": "One observation per labeled battle or reconstructed set. Equal-weighted side views. "
                  "Direct scores from the official NumPy serving model. Team pools sorted by a fixed hash "
                  "of lobby and brawler ID, revealing nested subsets for 2v2 and 1v1. Unknown pick order.",
        "bootstrap": {"unit": "same six-player lobby", "type": "paired percentile", "seed": SEED,
                      "replicates": args.bootstrap},
        "metrics": "Higher AUC/accuracy and lower log loss/Brier/ECE are favorable. "
                   "Accuracy counts tied predictions as half a correct call. ECE uses ten equal-width bins.",
        "set_sensitivity": "For inferred sets, convert incumbent per-round probabilities to best-of-three set "
                           "probabilities. For their constituent rounds, invert the same function on the "
                           "challenger set probabilities. Both conversions assume independent identical rounds.",
    }
    inputs = {unit: read_rows(getattr(args, unit)) for unit in ("battles", "sets")}
    round_keys = [key for row in inputs["sets"] for key in row["round_keys"]]
    confirmed_rounds = set(round_keys)
    if len(confirmed_rounds) != len(round_keys) or confirmed_rounds - {r["match_key"] for r in inputs["battles"]}:
        raise ValueError("Invalid constituent rounds in reconstructed sets")
    for unit in ("battles", "sets"):
        path = getattr(args, unit)
        result[unit] = evaluate(inputs[unit], paths, models, args.bootstrap, unit, confirmed_rounds)
        result[unit]["input_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for unit in ("battles", "sets"):
        for board, value in result[unit]["boards"].items():
            print(unit, board, value["challenger_minus_incumbent"],
                  value.get("paired_difference_95pct_interval", {}))


if __name__ == "__main__":
    main()
