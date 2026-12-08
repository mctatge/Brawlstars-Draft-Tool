"""Cold-start test: can wiki mechanics stand in for a brawler the model has never seen? (offline only)

For every brawler X the served model knows, X's three learned rows (``brawler.weight``,
``counter_p.weight``, ``counter_q.weight``) are replaced and X's games are re-scored. Five arms:

* ``oracle``     — X's real trained rows (the ceiling; X was in training).
* ``global``     — the mean of every other brawler's rows (what serving does today for a new id).
* ``class``      — the mean of the other brawlers of X's class (a class is known on release day).
* ``mech``       — ridge regression from X's wiki mechanics to the rows, fit on every other brawler.
* ``mech+class`` — the same with class one-hots added to the features.

Games come from *after* the model's training window (``_analysis.end_ts``), on maps it pinned, so
no scored game was trained on.  The rest of the network (strength MLP, map/mode rows, the other
brawlers) was trained with X present — a real new brawler would also shift those — so the gaps
here are an optimistic, single-model proxy, not a retrain-per-brawler result.  X keeps its class
in the class-synergy term in every arm, so the arms differ only in X's rows.

Reported per arm: log loss over all (X, game) pairs, the share of the global→oracle gap closed,
and a brawler-level paired bootstrap of ``mech* − class`` so a difference is not mistaken for noise.

    PYTHONPATH=backend python backend/scripts/world_mechanics_coldstart.py \
      --out research_notes/world-model/coldstart_results.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from bsdraft.constants import BRAWLER_CLASSES, PROCESSED_DIR, RAW_DIR, REPO_ROOT
from bsdraft.models.serve import WinProbModel

MECHANICS = REPO_ROOT / "data" / "world" / "drafts" / "mechanics_all_brawlers.json"
CACHE = PROCESSED_DIR / "world-coldstart" / "eval_games.npz"
MATRICES = ("brawler.weight", "counter_p.weight", "counter_q.weight")
TS_RE = re.compile(r'"ts":\s*(\d+)')
ALPHAS = np.logspace(-2, 4, 25)


# ---------------------------------------------------------------- data

def load_games(model: WinProbModel, matches: Path, cache: Path, min_ts: int) -> Dict[str, np.ndarray]:
    """Post-training games on pinned maps, as model rows. Cached; the cache key is ``min_ts``."""
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if int(z["min_ts"]) == min_ts:
            return {k: z[k] for k in z.files}
    a, b, mp, mo, y, ts = [], [], [], [], [], []
    with open(matches, "r", encoding="utf-8") as fh:
        for line in fh:
            m = TS_RE.search(line, 0, 200)
            if not m or int(m.group(1)) <= min_ts:
                continue
            r = json.loads(line)
            if r.get("a_won") is None or int(r.get("map_id") or 0) not in model._map_rows:
                continue
            ta = [p["brawler_id"] for p in r["team_a"]]
            tb = [p["brawler_id"] for p in r["team_b"]]
            if len(ta) != 3 or len(tb) != 3:
                continue
            if any(int(x) not in model._brawler_rows for x in ta + tb):
                continue
            a.append([model._brawler_rows[int(x)] for x in ta])
            b.append([model._brawler_rows[int(x)] for x in tb])
            mp.append(model._map_rows[int(r["map_id"])])
            mo.append(model._mode_row(r.get("mode", "")))
            y.append(1.0 if r["a_won"] else 0.0)
            ts.append(int(r["ts"]))
    out = {"a": np.array(a, np.int64), "b": np.array(b, np.int64), "map": np.array(mp, np.int64),
           "mode": np.array(mo, np.int64), "y": np.array(y, np.float64), "ts": np.array(ts, np.int64),
           "min_ts": np.array(min_ts)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def mechanics_features(path: Path, ids: List[int]) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """(n_ids, k) standardized mechanics matrix, its column names, and a has-mechanics mask."""
    rows = {b["brawler_id"]: b for b in json.loads(path.read_text())["brawlers"]}

    def v(rec, *path):
        node = rec["fields"] if path[0] != "extra" else rec["extra"]
        for p in (path if path[0] != "extra" else path[1:]):
            node = node[p]
        return node["value"]

    raw, names = [], ["log_health", "move_speed", "log_burst", "log_dps", "range", "projectile_speed",
                      "projectiles", "lob", "splash", "projectile_radius", "super_charge_pct",
                      "log_super_damage", "spread_deg", "reload"]
    has = np.zeros(len(ids), bool)
    for i, bid in enumerate(ids):
        rec = rows.get(bid)
        if rec is None:
            raw.append([np.nan] * len(names)); continue
        has[i] = True
        hp, dmg = v(rec, "max_health"), v(rec, "attack", "damage")
        n = v(rec, "attack", "projectiles") or 1
        rl = v(rec, "attack", "reload_seconds")
        burst = dmg * n if dmg else None
        sup = v(rec, "extra", "super_damage")
        raw.append([
            math.log(hp) if hp else np.nan,
            v(rec, "move_speed_world_per_second") or np.nan,
            math.log(burst) if burst else np.nan,
            math.log(burst / rl) if burst and rl else np.nan,
            v(rec, "attack", "range_world") or np.nan,
            v(rec, "attack", "projectile_speed_world_per_second") or np.nan,
            math.log(n),
            1.0 if v(rec, "attack", "kind") == "lob" else 0.0,
            v(rec, "attack", "splash_radius_world") or 0.0,
            v(rec, "attack", "projectile_radius_world") or 0.0,
            v(rec, "extra", "attack_super_charge_pct") or np.nan,
            math.log(sup) if sup else np.nan,
            v(rec, "extra", "attack_spread_deg") or 0.0,
            rl or np.nan,
        ])
    X = np.array(raw, float)
    # Missing values: median fill plus one indicator per column that has any gap.
    extra_cols, extra_names = [], []
    for j, name in enumerate(names):
        miss = np.isnan(X[:, j]) & has
        if miss.any():
            extra_cols.append(miss.astype(float)); extra_names.append(f"{name}_missing")
        med = np.nanmedian(X[has, j])
        X[np.isnan(X[:, j]), j] = med
    if extra_cols:
        X = np.column_stack([X] + extra_cols)
        names = names + extra_names
    return X, names, has


# ---------------------------------------------------------------- model

class Scorer:
    """Vectorized replica of ``WinProbModel._forward`` with swappable brawler matrices."""

    def __init__(self, model: WinProbModel, games: Dict[str, np.ndarray]):
        w = model._w
        self.w = {k: np.asarray(v, np.float64) for k, v in w.items()}
        self.g = games
        self.ctx = np.concatenate([self.w["map_emb.weight"][games["map"]],
                                   self.w["mode_emb.weight"][games["mode"]]], axis=1)
        self.class_rows = model._class_rows
        M = self.w.get("class_syn")
        self.syn = None
        if M is not None and self.class_rows is not None:
            M = M + M.T
            self.syn = self._synergy(games["a"], M) - self._synergy(games["b"], M)

    def _synergy(self, team: np.ndarray, M: np.ndarray) -> np.ndarray:
        n = M.shape[0]
        c = self.class_rows[team]
        real = c < n
        cc = np.minimum(c, n - 1)
        tot = np.zeros(team.shape[0])
        for i, j in ((0, 1), (0, 2), (1, 2)):
            tot += (real[:, i] & real[:, j]) * M[cc[:, i], cc[:, j]]
        return tot

    def logits(self, idx: np.ndarray, mats: Dict[str, np.ndarray]) -> np.ndarray:
        a, b, ctx = self.g["a"][idx], self.g["b"][idx], self.ctx[idx]
        E, P, Q = mats["brawler.weight"], mats["counter_p.weight"], mats["counter_q.weight"]
        w = self.w

        def strength(team):
            h = np.concatenate([E[team].mean(axis=1), ctx], axis=1)
            h = np.maximum(h @ w["strength.0.weight"].T + w["strength.0.bias"], 0.0)
            return (h @ w["strength.3.weight"].T + w["strength.3.bias"])[:, 0]

        s = strength(a) - strength(b)
        pa, qa, pb, qb = P[a].sum(1), Q[a].sum(1), P[b].sum(1), Q[b].sum(1)
        out = s + (pa * qb).sum(1) - (pb * qa).sum(1)
        if self.syn is not None:
            out = out + self.syn[idx]
        return out


def nll(logit: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-game binary cross-entropy from logits (numerically stable)."""
    return np.logaddexp(0.0, logit) - y * logit


def ridge_loo(X: np.ndarray, Y: np.ndarray, x_new: np.ndarray) -> Tuple[np.ndarray, float]:
    """Ridge prediction for ``x_new`` with alpha picked by leave-one-out (hat-matrix) error on X."""
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Xs, xs = (X - mu) / sd, (x_new - mu) / sd
    ym = Y.mean(0)
    Yc = Y - ym
    U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
    best, best_a = np.inf, ALPHAS[0]
    for alpha in ALPHAS:
        d = s / (s ** 2 + alpha)
        H = (U * (s * d)) @ U.T
        resid = (Yc - H @ Yc) / (1 - np.diag(H))[:, None]
        err = float((resid ** 2).sum())
        if err < best:
            best, best_a = err, alpha
    d = s / (s ** 2 + best_a)
    coef = Vt.T @ (d[:, None] * (U.T @ Yc))
    return ym + xs @ coef, float(best_a)


# ---------------------------------------------------------------- experiment

def run(model_path: Path, matches: Path, mechanics: Path, cache: Path, n_boot: int, seed: int) -> dict:
    model = WinProbModel(model_path)
    if not model.available:
        raise SystemExit(f"no model at {model_path}")
    end_ts = int(json.loads(str(np.load(model_path)["_analysis"]))["end_ts"])
    games = load_games(model, matches, cache, end_ts)
    n_games = len(games["y"])
    if n_games == 0:
        raise SystemExit("no post-training games on pinned maps")
    scorer = Scorer(model, games)

    # Replica check against the served model on a sample.
    rng = np.random.default_rng(seed)
    sample = rng.choice(n_games, size=min(300, n_games), replace=False)
    inv = {r: b for b, r in model._brawler_rows.items()}
    mode_names = {r: m for m, r in model._mode_rows.items()}
    map_ids = {r: m for m, r in model._map_rows.items()}
    served = np.array([model.prob([inv[x] for x in games["a"][i]], [inv[x] for x in games["b"][i]],
                                  map_ids[int(games["map"][i])], mode_names[int(games["mode"][i])])
                       for i in sample])
    mine = 1 / (1 + np.exp(-scorer.logits(sample, {k: scorer.w[k] for k in MATRICES})))
    replica_err = float(np.abs(served - mine).max())
    if replica_err > 1e-5:
        raise SystemExit(f"scorer does not replicate the served model (max |dp| = {replica_err:.2e})")

    n_real = int(model.cfg["mask_row"])                      # real brawler rows: 0..n_real-1
    row_ids = [inv[r] for r in range(n_real)]
    from bsdraft.data import reference as R
    cls_by_id = {b.id: b.cls for b in R.load_brawlers()}
    classes = np.array([cls_by_id.get(i, "Unknown") for i in row_ids])
    feats, feat_names, has = mechanics_features(mechanics, row_ids)
    cls_onehot = np.array([[c == k for k in BRAWLER_CLASSES] for c in classes], float)
    Y = np.concatenate([scorer.w[k][:n_real] for k in MATRICES], axis=1)
    widths = [scorer.w[k].shape[1] for k in MATRICES]

    def split(vec):
        out, o = {}, 0
        for k, wdt in zip(MATRICES, widths):
            out[k] = vec[o:o + wdt]; o += wdt
        return out

    # games per row (a game where X appears twice — mirror picks are impossible in Ranked — counts once)
    contains = {}
    allteams = np.concatenate([games["a"], games["b"]], axis=1)
    for r in range(n_real):
        idx = np.nonzero((allteams == r).any(axis=1))[0]
        if len(idx):
            contains[r] = idx

    arms = ("oracle", "global", "class", "mech", "mech+class")
    per = []
    eligible = [r for r in range(n_real) if has[r] and r in contains]
    for r in eligible:
        others = np.array([o for o in range(n_real) if o != r and has[o]])
        same = np.array([o for o in others if classes[o] == classes[r]])
        rows = {
            "oracle": Y[r],
            "global": Y[[o for o in range(n_real) if o != r]].mean(0),
            "class": Y[same].mean(0) if len(same) else Y[others].mean(0),
        }
        rows["mech"], a1 = ridge_loo(feats[others], Y[others], feats[r])
        Xc = np.column_stack([feats, cls_onehot])
        rows["mech+class"], a2 = ridge_loo(Xc[others], Y[others], Xc[r])
        idx = contains[r]
        rec = {"row": r, "brawler_id": int(row_ids[r]), "brawler_class": str(classes[r]), "games": int(len(idx)),
               "alpha_mech": a1, "alpha_mech_class": a2}
        for arm in arms:
            mats = {k: scorer.w[k].copy() for k in MATRICES}
            for k, vec in split(rows[arm]).items():
                mats[k][r] = vec
            rec[arm] = float(nll(scorer.logits(idx, mats), games["y"][idx]).sum())
        per.append(rec)

    names = {b.id: b.name for b in R.load_brawlers()}
    for rec in per:
        rec["name"] = names.get(rec["brawler_id"], str(rec["brawler_id"]))
    tot_games = sum(p["games"] for p in per)
    summary = {arm: sum(p[arm] for p in per) / tot_games for arm in arms}
    gap = summary["global"] - summary["oracle"]
    closed = {arm: (summary["global"] - summary[arm]) / gap if gap > 0 else float("nan") for arm in arms}

    # Paired brawler-level bootstrap of per-game log-loss differences (resample brawlers).
    brng = np.random.default_rng(seed)
    g = np.array([p["games"] for p in per], float)

    def boot(a1, a2):
        d = np.array([p[a1] - p[a2] for p in per])
        stats = []
        for _ in range(n_boot):
            s = brng.integers(0, len(per), len(per))
            stats.append(d[s].sum() / g[s].sum())
        lo, hi = np.percentile(stats, [2.5, 97.5])
        return {"delta": float(d.sum() / g.sum()), "ci95": [float(lo), float(hi)]}

    comparisons = {f"{a}-minus-{b}": boot(a, b) for a, b in
                   (("mech", "class"), ("mech+class", "class"), ("mech", "global"),
                    ("class", "global"), ("mech+class", "mech"))}
    # Win/loss count per brawler for the headline comparison.
    better = sum(1 for p in per if p["mech+class"] < p["class"])

    return {
        "model": {"path": str(model_path.name), "analysis": json.loads(str(np.load(model_path)["_analysis"]))},
        "eval_games": n_games,
        "eval_window": [int(games["ts"].min()), int(games["ts"].max())],
        "replica_max_abs_dprob": replica_err,
        "brawlers_scored": len(per),
        "brawler_game_pairs": tot_games,
        "features": feat_names,
        "logloss": summary,
        "gap_closed_vs_global": closed,
        "paired_bootstrap": comparisons,
        "mech_class_beats_class_brawlers": f"{better}/{len(per)}",
        "per_brawler": sorted(per, key=lambda p: p["mech+class"] - p["class"]),
    }


RESIDUAL_FEATURES = ("range", "log_health", "log_dps", "move_speed", "lob", "splash")


def fit_offset_logistic(X: np.ndarray, off: np.ndarray, y: np.ndarray, lam: float,
                        iters: int = 25) -> np.ndarray:
    """L2-penalized logistic regression with a fixed per-row offset (Newton; no intercept)."""
    beta = np.zeros(X.shape[1])
    n = len(y)
    for _ in range(iters):
        z = off + X @ beta
        p = 1 / (1 + np.exp(-z))
        g = X.T @ (p - y) / n + lam * beta
        H = (X * (p * (1 - p))[:, None]).T @ X / n + lam * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def residual_test(model_path: Path, matches: Path, mechanics: Path, cache: Path, seed: int,
                  placebos: int, fit_frac: float = 0.6) -> dict:
    """Does a team-mechanics difference, per map or per mode, fix the model's own errors?

    The served model's logit is a fixed offset; on top of it a small logistic term is fit on the
    earlier ``fit_frac`` of post-training games and scored on the later rest (a temporal holdout).
    Feature: ``d = sum(mechanics of team A) - sum(mechanics of team B)`` over a few interpretable
    mechanics, interacted with map (or mode).  Controls: the same structure with class one-hots,
    and placebos where the brawler -> mechanics assignment is shuffled.
    """
    model = WinProbModel(model_path)
    end_ts = int(json.loads(str(np.load(model_path)["_analysis"]))["end_ts"])
    games = load_games(model, matches, cache, end_ts)
    scorer = Scorer(model, games)
    order = np.argsort(games["ts"], kind="stable")
    n = len(order)
    base = np.empty(n)
    for s in range(0, n, 200_000):
        idx = order[s:s + 200_000]
        base[s:s + len(idx)] = scorer.logits(idx, {k: scorer.w[k] for k in MATRICES})
    a, b, y = games["a"][order], games["b"][order], games["y"][order]
    maps, modes = games["map"][order], games["mode"][order]
    cut = int(n * fit_frac)
    inner = int(cut * 0.75)

    n_real = int(model.cfg["mask_row"])
    inv = {r: bid for bid, r in model._brawler_rows.items()}
    row_ids = [inv[r] for r in range(n_real)]
    feats, names, has = mechanics_features(mechanics, row_ids)
    cols = [names.index(f) for f in RESIDUAL_FEATURES]
    M = feats[:, cols]
    M = (M - M[has].mean(0)) / M[has].std(0)
    M[~has] = 0.0
    from bsdraft.data import reference as R
    cls_by_id = {br.id: br.cls for br in R.load_brawlers()}
    K = np.array([[cls_by_id.get(i) == c for c in BRAWLER_CLASSES] for i in row_ids], float)

    def design(per_brawler: np.ndarray, group: np.ndarray) -> np.ndarray:
        d = per_brawler[a].sum(1) - per_brawler[b].sum(1)              # (n, k)
        if group is None:
            return d
        levels = np.unique(group)
        out = np.zeros((n, len(levels) * d.shape[1]))
        for i, lv in enumerate(levels):
            m = group == lv
            out[m, i * d.shape[1]:(i + 1) * d.shape[1]] = d[m]
        return out

    base_test = float(nll(base[cut:], y[cut:]).mean())

    def evaluate(X: np.ndarray) -> Tuple[float, float, np.ndarray]:
        best, best_lam = np.inf, None
        for lam in (1e-5, 1e-4, 1e-3, 1e-2):
            beta = fit_offset_logistic(X[:inner], base[:inner], y[:inner], lam)
            ll = float(nll(base[inner:cut] + X[inner:cut] @ beta, y[inner:cut]).mean())
            if ll < best:
                best, best_lam = ll, lam
        beta = fit_offset_logistic(X[:cut], base[:cut], y[:cut], best_lam)
        per_game = nll(base[cut:] + X[cut:] @ beta, y[cut:]) - nll(base[cut:], y[cut:])
        return float(per_game.mean()), best_lam, per_game

    rng = np.random.default_rng(seed)
    out = {"games": n, "fit_games": cut, "test_games": n - cut, "base_test_logloss": base_test,
           "features": list(RESIDUAL_FEATURES), "arms": {}}
    for label, group in (("global", None), ("per_mode", modes), ("per_map", maps)):
        per_game_by_kind = {}
        for kind, per_b in (("mechanics", M), ("class", K), ("class+mechanics", np.hstack([K, M]))):
            delta, lam, per_game = evaluate(design(per_b, group))
            per_game_by_kind[kind] = per_game
            boots = [per_game[rng.integers(0, len(per_game), len(per_game))].mean() for _ in range(500)]
            out["arms"][f"{kind}:{label}"] = {
                "delta_test_logloss": delta, "lambda": lam,
                "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
        # The question that matters: do mechanics add anything once class is in? (paired, same games)
        diff = per_game_by_kind["class+mechanics"] - per_game_by_kind["class"]
        boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(500)]
        out["arms"][f"class+mechanics-minus-class:{label}"] = {
            "delta_test_logloss": float(diff.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
        if placebos:
            null = []
            for _ in range(placebos):
                perm = M.copy()
                perm[has] = M[has][rng.permutation(int(has.sum()))]
                null.append(evaluate(design(perm, group))[0])
            real = out["arms"][f"mechanics:{label}"]["delta_test_logloss"]
            out["arms"][f"mechanics:{label}"]["placebo"] = {
                "deltas": [float(x) for x in null],
                "share_at_least_as_good": float(np.mean([x <= real for x in null]))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", type=Path, default=PROCESSED_DIR / "winprob.npz")
    ap.add_argument("--matches", type=Path, default=RAW_DIR / "matches.jsonl")
    ap.add_argument("--mechanics", type=Path, default=MECHANICS)
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--residual", action="store_true",
                    help="run the per-map residual test instead of the cold-start test")
    ap.add_argument("--placebos", type=int, default=10)
    args = ap.parse_args(argv)
    if args.residual:
        res = residual_test(args.model, args.matches, args.mechanics, args.cache, args.seed, args.placebos)
        print(json.dumps({k: v for k, v in res.items()}, indent=1))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(res, indent=1) + "\n")
        return 0
    res = run(args.model, args.matches, args.mechanics, args.cache, args.boot, args.seed)
    brief = {k: v for k, v in res.items() if k != "per_brawler"}
    print(json.dumps(brief, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
