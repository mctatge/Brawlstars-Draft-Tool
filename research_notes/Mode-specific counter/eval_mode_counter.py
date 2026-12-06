"""Does a mode-specific matchup (counter) table beat the pooled one inside the production blend?

Pre-registered in DESIGN.md (same folder). Tables come from the pinned Ranked archive up to the
archive model's training cutoff; scoring is on home-crawler games after it, which neither the
tables nor that model saw.

    PYTHONPATH=backend .venv/bin/python "research_notes/Mode-specific counter/eval_mode_counter.py"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from bsdraft.constants import MODE_CAMEL_TO_DISPLAY, PROCESSED_DIR, RANKED_MODES, RAW_DIR, REPO_ROOT
from bsdraft.data import archive
from bsdraft.data import reference as R
from bsdraft.engine.scoring import DEFAULT_WEIGHTS, _dense_brawler, _dense_counter, _logit
from bsdraft.engine.stats_tables import build_tables
from bsdraft.models.serve import WinProbModel

ERA_START = 1794355200
CUTOFF = 1795668913                      # archive model's training end (inclusive)
MODEL_SHA = "f746d4e97e5b0a81f3102fc8549101a72db5640cdd0aebd1bd6e8fed403e498d"
OUT_DIR = PROCESSED_DIR / "mode-counter"


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def map_modes() -> dict:
    return {m.id: m.mode for m in R.load_ranked_maps() if m.mode in RANKED_MODES}


def load_eval(index: dict, mmode: dict):
    """Crawler games after CUTOFF on a Ranked map, all six brawlers in the table vocabulary."""
    rows = []
    with open(RAW_DIR / "matches.jsonl") as f:
        for line in f:
            i = line.find('"ts": ')
            if int(line[i + 6:line.index(",", i)]) <= CUTOFF:
                continue
            r = json.loads(line)
            if r.get("a_won") is None:
                continue
            mode = MODE_CAMEL_TO_DISPLAY.get(r.get("mode"))
            if mode not in RANKED_MODES or mmode.get(r.get("map_id")) != mode:
                continue
            a = [p["brawler_id"] for p in r["team_a"]]
            b = [p["brawler_id"] for p in r["team_b"]]
            if len(a) != 3 or len(b) != 3 or any(x not in index for x in a + b):
                continue
            tags = r.get("player_tags") or [p.get("tag") for p in r["team_a"] + r["team_b"]]
            rows.append((a, b, r["map_id"], mode, bool(r["a_won"]), "|".join(sorted(map(str, tags)))))
    return rows


def dense_synergy(stats, ids):
    n = len(ids)
    S = np.full((n, n), 0.5)
    for i, j in combinations(range(n), 2):
        S[i, j] = S[j, i] = stats.synergy(ids[i], ids[j]).winrate
    return S


def lift_rate(rate, brate):
    """The cell minus what the two brawlers' base rates predict (log-odds), back to a rate."""
    base = _logit(brate)
    return sigmoid(_logit(rate) - (base[:, None] - base[None, :]))


def clustered_auc_boot(y, scores: dict, groups, pairs, reps, seed):
    """Paired ΔAUC with a lobby-clustered bootstrap: each rep reweights rows by their cluster's
    multinomial draw count (identical to resampling whole clusters)."""
    uniq, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    out = {f"{a}-{b}": [] for a, b in pairs}
    for _ in range(reps):
        w = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)))[inv].astype(float)
        keep = w > 0
        auc = {k: roc_auc_score(y[keep], s[keep], sample_weight=w[keep]) for k, s in scores.items()
               if any(k in p for p in pairs)}
        for a, b in pairs:
            out[f"{a}-{b}"].append(auc[a] - auc[b])
    return {k: {"delta": float(np.mean(v)), "lo": float(np.percentile(v, 2.5)),
                "hi": float(np.percentile(v, 97.5))} for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=str(PROCESSED_DIR / "winprob.npz"))
    args = ap.parse_args()
    t0 = time.time()

    sha = hashlib.sha256(Path(args.model).read_bytes()).hexdigest()
    if sha != MODEL_SHA:
        raise SystemExit(f"model sha {sha[:8]}… is not the archive model {MODEL_SHA[:8]}…")
    model = WinProbModel(Path(args.model))
    mmode = map_modes()

    print("loading archive …", flush=True)
    g = archive.load_games(RAW_DIR / "ranked-balance-2026-12-01", min_ts=ERA_START, max_ts=CUTOFF)
    arch_mode = np.array([mmode.get(int(m), "") for m in g.map_id])
    print(f"  {len(g):,} archive games, ts max {int(g.ts.max())}", flush=True)

    pooled, _ = build_tables(g.team_a, g.team_b, g.map_id, g.ts, g.a_won)
    ids = sorted({int(x) for x in np.unique(np.concatenate([g.team_a.ravel(), g.team_b.ravel()]))})
    index = {b: i for i, b in enumerate(ids)}
    by_mode = {}
    for mode in RANKED_MODES:
        k = arch_mode == mode
        t, _ = build_tables(g.team_a[k], g.team_b[k], g.map_id[k], g.ts[k], g.a_won[k])
        t.fallback = pooled            # back off to the pooled cell, like a bracket table
        by_mode[mode] = t
        print(f"  {mode:<11} {int(k.sum()):>10,} archive games", flush=True)

    # dense tables over the archive vocabulary
    cnt_pool, games_pool = _dense_counter(pooled, index)
    b_pool = _dense_brawler(pooled, ids)
    tables = {"V0_pooled": {m: cnt_pool for m in RANKED_MODES},
              "V2_pooled_lift": {m: lift_rate(cnt_pool, b_pool) for m in RANKED_MODES},
              "V1_mode": {}, "V3_mode_lift": {}}
    share_in_mode = {}
    for mode, t in by_mode.items():
        c, gm = _dense_counter(t, index)
        tables["V1_mode"][mode] = c
        tables["V3_mode_lift"][mode] = lift_rate(c, _dense_brawler(t, ids))
        share_in_mode[mode] = float(gm.sum() / games_pool.sum())
    syn = dense_synergy(pooled, ids)

    print("loading evaluation games …", flush=True)
    rows = load_eval(index, mmode)
    n = len(rows)
    A = np.array([[index[x] for x in r[0]] for r in rows])
    B = np.array([[index[x] for x in r[1]] for r in rows])
    maps = np.array([r[2] for r in rows]); modes = np.array([r[3] for r in rows])
    y = np.array([r[4] for r in rows], dtype=int); groups = np.array([r[5] for r in rows])
    print(f"  {n:,} games, {len(np.unique(groups)):,} lobbies, team-A win rate {y.mean():.3f}", flush=True)

    # map term
    mcache = {}
    def map_wr(bi, mid):
        key = (bi, mid)
        if key not in mcache:
            mcache[key] = pooled.brawler_rate(ids[bi], mid).winrate
        return mcache[key]
    f_map = np.array([np.mean([map_wr(x, m) for x in a]) - np.mean([map_wr(x, m) for x in b])
                      for a, b, m in zip(A, B, maps)])
    pair = [(0, 1), (0, 2), (1, 2)]
    f_syn = (np.mean([syn[A[:, i], A[:, j]] for i, j in pair], axis=0)
             - np.mean([syn[B[:, i], B[:, j]] for i, j in pair], axis=0))
    f_cnt = {}
    for arm, per_mode in tables.items():
        v = np.zeros(n)
        for mode in RANKED_MODES:
            k = modes == mode
            C = per_mode[mode]
            v[k] = C[A[k][:, :, None], B[k][:, None, :]].mean(axis=(1, 2)) - 0.5
        f_cnt[arm] = v

    # model term, batched per (map, mode)
    p = np.zeros(n)
    groups_mm = defaultdict(list)
    for i, (m, mode) in enumerate(zip(maps, modes)):
        groups_mm[(int(m), str(mode))].append(i)
    for (m, mode), idx in groups_mm.items():
        p[idx] = model.prob_batch([[ids[x] for x in A[i]] for i in idx],
                                  [[ids[x] for x in B[i]] for i in idx], m, mode)
    f_model = p - 0.5
    w = DEFAULT_WEIGHTS
    blend = {arm: w["model"] * f_model + w["map"] * f_map + w["synergy"] * f_syn + w["counter"] * c
             for arm, c in f_cnt.items()}
    blend["no_counter"] = w["model"] * f_model + w["map"] * f_map + w["synergy"] * f_syn

    res = {"n_games": n, "n_lobbies": int(len(np.unique(groups))), "archive_games": len(g),
           "mode_share_of_counter_games": share_in_mode, "model_sha": sha}
    res["auc_standalone"] = {arm: float(roc_auc_score(y, c)) for arm, c in f_cnt.items()}
    res["auc_standalone"].update(model=float(roc_auc_score(y, f_model)), map=float(roc_auc_score(y, f_map)))
    res["auc_blend"] = {arm: float(roc_auc_score(y, s)) for arm, s in blend.items()}

    print("bootstrap …", flush=True)
    pairs = [("V1_mode", "V0_pooled"), ("V3_mode_lift", "V0_pooled"), ("V2_pooled_lift", "V0_pooled"),
             ("V0_pooled", "no_counter"), ("V1_mode", "no_counter")]
    res["delta_blend"] = clustered_auc_boot(y, blend, groups, pairs, args.reps, args.seed)

    # conditional value: CV logistic on [model logit, map, syn, counter], lobby-grouped folds
    lg = np.log(np.clip(p, 1e-9, 1 - 1e-9) / np.clip(1 - p, 1e-9, 1))
    cv = GroupKFold(n_splits=5)
    def cv_auc(X):
        Xs = (X - X.mean(0)) / (X.std(0) + 1e-12)
        pr = cross_val_predict(LogisticRegression(max_iter=2000), Xs, y, cv=cv, groups=groups,
                               method="predict_proba")[:, 1]
        coef = LogisticRegression(max_iter=2000).fit(Xs, y).coef_[0]
        return float(roc_auc_score(y, pr)), [float(c) for c in coef]
    res["stacked"] = {"base(model,map,syn)": cv_auc(np.column_stack([lg, f_map, f_syn]))}
    for arm in ("V0_pooled", "V1_mode", "V3_mode_lift"):
        res["stacked"][f"+{arm}"] = cv_auc(np.column_stack([lg, f_map, f_syn, f_cnt[arm]]))

    res["per_mode"] = {}
    for mode in RANKED_MODES:
        k = modes == mode
        if k.sum() < 500:
            continue
        res["per_mode"][mode] = {
            "n": int(k.sum()),
            "blend_V0": float(roc_auc_score(y[k], blend["V0_pooled"][k])),
            "blend_V1": float(roc_auc_score(y[k], blend["V1_mode"][k])),
            "cnt_V0": float(roc_auc_score(y[k], f_cnt["V0_pooled"][k])),
            "cnt_V1": float(roc_auc_score(y[k], f_cnt["V1_mode"][k])),
            "model": float(roc_auc_score(y[k], f_model[k])),
        }
        res["per_mode"][mode]["delta_V1_V0"] = clustered_auc_boot(
            y[k], {"V1_mode": blend["V1_mode"][k], "V0_pooled": blend["V0_pooled"][k]},
            groups[k], [("V1_mode", "V0_pooled")], max(200, args.reps // 5), args.seed)["V1_mode-V0_pooled"]
    res["seconds"] = round(time.time() - t0, 1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
