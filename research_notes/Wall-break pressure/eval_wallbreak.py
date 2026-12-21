"""Does a wall-break pressure x tank term improve the production blend on held-out games?

Pre-registered in DESIGN.md (same folder). beta is fit on the pinned Ranked archive with the
archive model's logit as a fixed offset; scoring is on home-crawler games after that model's
training cutoff (E1), and later on games after the pre-registration (E2).

    PYTHONPATH=backend .venv/bin/python "research_notes/Wall-break pressure/eval_wallbreak.py" [--set E1|E2]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from bsdraft.constants import MODE_CAMEL_TO_DISPLAY, PROCESSED_DIR, RANKED_MODES, RAW_DIR
from bsdraft.data import archive
from bsdraft.data import reference as R
from bsdraft.engine.stats_tables import build_tables
from bsdraft.models.serve import WinProbModel

ERA_START = 1794355200
CUTOFF = 1795668913                      # archive model's training end (inclusive)
T_PREREG = 1797814800                    # 2026-12-21 01:00 UTC: E1 / E2 boundary
MODEL_SHA = "f746d4e97e5b0a81f3102fc8549101a72db5640cdd0aebd1bd6e8fed403e498d"
OUT_DIR = PROCESSED_DIR / "wall-break"
W = {"model": 0.40, "map": 0.25, "synergy": 0.05}   # DEFAULT_WEIGHTS as live (counter 0)

CORE = ["Bo", "Brock", "Bull", "Colt", "Dynamike", "El Primo", "Frank", "Grom", "Nani", "Pearl",
        "Piper", "Shelly", "Tara", "Tick"]
BROAD_EXTRA = ["Bolt", "Chester", "Gene", "Gray", "Griff", "Moe", "Ruffs", "Stu"]
CLASSES = ["Tank", "Assassin", "Controller", "Damage Dealer", "Marksman", "Artillery", "Support"]
SNEAKY_FIELDS = 15000050


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def fit_offset(X, y, off, ridge=1e-6, iters=25):
    """Logistic regression with a fixed offset and no intercept (Newton / IRLS)."""
    X = np.atleast_2d(X.T).T if X.ndim == 1 else X
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = sigmoid(off + X @ b)
        g = X.T @ (y - p) - ridge * b
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        b += step
        if np.max(np.abs(step)) < 1e-9:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return b, se


def map_modes() -> dict:
    return {m.id: m.mode for m in R.load_ranked_maps() if m.mode in RANKED_MODES}


def load_crawler(index, mmode, lo, hi):
    """Crawler games with lo < ts <= hi on a Ranked map, all six brawlers in the vocabulary."""
    rows = []
    with open(RAW_DIR / "matches.jsonl") as f:
        for line in f:
            i = line.find('"ts": ')
            ts = int(line[i + 6:line.index(",", i)])
            if ts <= lo or ts > hi:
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
            tier = min((p.get("trophies") or 0) for p in r["team_a"] + r["team_b"])
            rows.append((a, b, r["map_id"], mode, bool(r["a_won"]), "|".join(sorted(map(str, tags))), tier))
    return rows


def model_probs(model, ids, A, B, maps, modes, chunk=200_000):
    p = np.zeros(len(A))
    groups = defaultdict(list)
    for i, (m, mode) in enumerate(zip(maps.tolist(), modes.tolist())):
        groups[(m, mode)].append(i)
    idv = np.array(ids)
    for (m, mode), idx in groups.items():
        idx = np.array(idx)
        for s in range(0, len(idx), chunk):
            k = idx[s:s + chunk]
            p[k] = model.prob_batch(idv[A[k]].tolist(), idv[B[k]].tolist(), int(m), str(mode))
    return p


def wb_features(A, B, cls_idx, wb_mask):
    """K (lobby count of listed breakers), per-player k_i = K - self, and per-class team diffs."""
    inA, inB = wb_mask[A], wb_mask[B]
    K = inA.sum(1) + inB.sum(1)
    kA = K[:, None] - inA
    kB = K[:, None] - inB
    cA, cB = cls_idx[A], cls_idx[B]
    X = np.zeros((len(A), len(CLASSES)))
    for c in range(len(CLASSES)):
        X[:, c] = (kA * (cA == c)).sum(1) - (kB * (cB == c)).sum(1)
    return K, X


def clustered_boot(y, scores: dict, groups, pairs, reps, seed):
    uniq, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    out = {f"{a}-{b}": [] for a, b in pairs}
    need = {k for p in pairs for k in p}
    for _ in range(reps):
        w = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)))[inv].astype(float)
        keep = w > 0
        auc = {k: roc_auc_score(y[keep], scores[k][keep], sample_weight=w[keep]) for k in need}
        for a, b in pairs:
            out[f"{a}-{b}"].append(auc[a] - auc[b])
    return {k: {"delta": float(np.mean(v)), "lo": float(np.percentile(v, 2.5)),
                "hi": float(np.percentile(v, 97.5))} for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["E1", "E2"], default="E1")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--placebo", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=str(PROCESSED_DIR / "winprob.npz"))
    args = ap.parse_args()
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sha = hashlib.sha256(Path(args.model).read_bytes()).hexdigest()
    if sha != MODEL_SHA:
        raise SystemExit(f"model sha {sha[:8]}… is not the archive model {MODEL_SHA[:8]}…")
    model = WinProbModel(Path(args.model))
    mmode = map_modes()
    brawlers = {b.id: b for b in R.load_brawlers()}
    by_name = {b.name: b.id for b in brawlers.values()}

    print("loading archive …", flush=True)
    g = archive.load_games(RAW_DIR / "ranked-balance-2026-12-01", min_ts=ERA_START, max_ts=CUTOFF)
    keep = np.array([mmode.get(int(m)) is not None for m in g.map_id])
    print(f"  {len(g):,} archive games, {int(keep.sum()):,} on a Ranked map of the six modes", flush=True)
    pooled, _ = build_tables(g.team_a, g.team_b, g.map_id, g.ts, g.a_won)
    ids = sorted({int(x) for x in np.unique(np.concatenate([g.team_a.ravel(), g.team_b.ravel()]))})
    index = {b: i for i, b in enumerate(ids)}
    cls_idx = np.array([CLASSES.index(brawlers[b].cls) if b in brawlers and brawlers[b].cls in CLASSES
                        else -1 for b in ids])
    tank = cls_idx == 0

    def mask(names, nontank_only=True):
        m = np.zeros(len(ids), bool)
        for n in names:
            if by_name[n] in index:
                m[index[by_name[n]]] = True
        return m & ~tank if nontank_only else m
    wb_core = mask(CORE)
    wb_broad = mask(CORE + BROAD_EXTRA)

    # archive arrays (fit set)
    idarr = np.array(ids)
    gA = np.searchsorted(idarr, g.team_a[keep]); gB = np.searchsorted(idarr, g.team_b[keep])
    gmaps = g.map_id[keep]; gmodes = np.array([mmode[int(m)] for m in gmaps])
    gy = g.a_won[keep].astype(float)
    cache = OUT_DIR / f"archive_logit_{sha[:8]}.npy"
    if cache.exists():
        goff = np.load(cache)
    else:
        print("  archive model logits …", flush=True)
        goff = logit(model_probs(model, ids, gA, gB, gmaps, gmodes))
        np.save(cache, goff)
    print(f"  ready ({time.time() - t0:.0f}s)", flush=True)

    # ---- fits on the archive (all pre-registered) ----
    fits = {}
    gK, gX = wb_features(gA, gB, cls_idx, wb_core)
    b, se = fit_offset(gX[:, 0], gy, goff)
    fits["primary"] = {"beta": float(b[0]), "se": float(se[0])}
    b7, se7 = fit_offset(gX, gy, goff)
    fits["per_class"] = {c: {"beta": float(x), "se": float(s)} for c, x, s in zip(CLASSES, b7, se7)}
    _, gXb = wb_features(gA, gB, cls_idx, wb_broad)
    bb, seb = fit_offset(gXb[:, 0], gy, goff)
    fits["broad"] = {"beta": float(bb[0]), "se": float(seb[0])}
    gm = np.stack([(gmodes == m) * gX[:, 0] for m in RANKED_MODES], 1)
    bm, sem = fit_offset(gm, gy, goff)
    fits["per_mode"] = {m: {"beta": float(x), "se": float(s)} for m, x, s in zip(RANKED_MODES, bm, sem)}
    fits["archive_K_share"] = {str(k): float(np.mean(gK == k)) for k in range(5)}
    print(json.dumps(fits, indent=2), flush=True)

    # ---- evaluation rows ----
    lo, hi = (CUTOFF, T_PREREG) if args.set == "E1" else (T_PREREG, 2**62)
    print(f"loading {args.set} …", flush=True)
    rows = load_crawler(index, mmode, lo, hi)
    n = len(rows)
    A = np.array([[index[x] for x in r[0]] for r in rows]); B = np.array([[index[x] for x in r[1]] for r in rows])
    maps = np.array([r[2] for r in rows]); modes = np.array([r[3] for r in rows])
    y = np.array([r[4] for r in rows], dtype=int); groups = np.array([r[5] for r in rows])
    tiers = np.array([r[6] for r in rows])
    print(f"  {n:,} games, {len(np.unique(groups)):,} lobbies", flush=True)

    mcache = {}
    def map_wr(bi, mid):
        if (bi, mid) not in mcache:
            mcache[(bi, mid)] = pooled.brawler_rate(ids[bi], mid).winrate
        return mcache[(bi, mid)]
    f_map = np.array([np.mean([map_wr(x, m) for x in a]) - np.mean([map_wr(x, m) for x in b_])
                      for a, b_, m in zip(A, B, maps)])
    S = np.full((len(ids), len(ids)), 0.5)
    for i, j in combinations(range(len(ids)), 2):
        S[i, j] = S[j, i] = pooled.synergy(ids[i], ids[j]).winrate
    pr = [(0, 1), (0, 2), (1, 2)]
    f_syn = (np.mean([S[A[:, i], A[:, j]] for i, j in pr], 0) - np.mean([S[B[:, i], B[:, j]] for i, j in pr], 0))
    p = model_probs(model, ids, A, B, maps, modes)
    off = logit(p)

    K, X = wb_features(A, B, cls_idx, wb_core)
    _, Xb = wb_features(A, B, cls_idx, wb_broad)
    Xm = np.stack([(modes == m) * X[:, 0] for m in RANKED_MODES], 1)
    probs = {
        "base": p,
        "primary": sigmoid(off + fits["primary"]["beta"] * X[:, 0]),
        "per_class": sigmoid(off + X @ np.array([fits["per_class"][c]["beta"] for c in CLASSES])),
        "broad": sigmoid(off + fits["broad"]["beta"] * Xb[:, 0]),
        "per_mode": sigmoid(off + Xm @ np.array([fits["per_mode"][m]["beta"] for m in RANKED_MODES])),
    }
    blend = {k: W["model"] * (q - 0.5) + W["map"] * f_map + W["synergy"] * f_syn for k, q in probs.items()}

    res = {"set": args.set, "n_games": n, "n_lobbies": int(len(np.unique(groups))), "model_sha": sha,
           "fits": fits, "eval_K_share": {str(k): float(np.mean(K == k)) for k in range(5)},
           "share_f_nonzero": float(np.mean(X[:, 0] != 0))}
    res["auc_blend"] = {k: float(roc_auc_score(y, s)) for k, s in blend.items()}
    res["model_alone"] = {k: {"auc": float(roc_auc_score(y, q)), "logloss": float(log_loss(y, q))}
                          for k, q in probs.items()}

    print("bootstrap …", flush=True)
    res["primary_delta"] = clustered_boot(y, blend, groups, [("primary", "base")], args.reps, args.seed)
    res["variant_delta"] = clustered_boot(y, blend, groups, [("per_class", "base"), ("broad", "base"),
                                                             ("per_mode", "base")], max(200, args.reps // 5), args.seed)

    def sub(mask_, reps=200):
        if mask_.sum() < 2000:
            return {"n": int(mask_.sum())}
        d = clustered_boot(y[mask_], {k: v[mask_] for k, v in blend.items()}, groups[mask_],
                           [("primary", "base")], reps, args.seed)["primary-base"]
        return {"n": int(mask_.sum()), **d}
    res["subsets"] = {m: sub(modes == m) for m in RANKED_MODES}
    res["subsets"]["non-Brawl-Ball"] = sub(modes != "Brawl Ball")
    res["subsets"]["Mythic+"] = sub(tiers >= 13)
    res["subsets"]["Sneaky Fields (in discovery data)"] = sub(maps == SNEAKY_FIELDS)

    # placebo: swap each non-tank core breaker for a same-class non-breaker of similar pick rate
    picks = np.bincount(np.concatenate([gA.ravel(), gB.ravel()]), minlength=len(ids))
    any_wb = mask(CORE + BROAD_EXTRA, nontank_only=False)
    pools = {}
    for i in np.flatnonzero(wb_core):
        same = [j for j in range(len(ids)) if cls_idx[j] == cls_idx[i] and not any_wb[j] and picks[j] > 0]
        close = [j for j in same if 0.5 * picks[i] <= picks[j] <= 2 * picks[i]]
        pools[ids[i]] = close or sorted(same, key=lambda j: abs(np.log(picks[j] / picks[i])))[:3]
    rng = random.Random(args.seed)
    real = res["auc_blend"]["primary"] - res["auc_blend"]["base"]
    draws = []
    for _ in range(args.placebo):
        pm = np.zeros(len(ids), bool)
        for i in np.flatnonzero(wb_core):
            pm[rng.choice(pools[ids[i]])] = True
        _, gXp = wb_features(gA, gB, cls_idx, pm)
        bp, _ = fit_offset(gXp[:, 0], gy, goff)
        _, Xp = wb_features(A, B, cls_idx, pm)
        sp = W["model"] * (sigmoid(off + bp[0] * Xp[:, 0]) - 0.5) + W["map"] * f_map + W["synergy"] * f_syn
        draws.append((float(bp[0]), float(roc_auc_score(y, sp) - res["auc_blend"]["base"])))
    res["placebo"] = {"draws": len(draws), "pool_sizes": {str(k): len(v) for k, v in pools.items()},
                      "beta_mean": float(np.mean([d[0] for d in draws])),
                      "delta_auc_mean": float(np.mean([d[1] for d in draws])),
                      "delta_auc_sd": float(np.std([d[1] for d in draws])),
                      "p_one_sided": (1 + sum(d[1] >= real for d in draws)) / (1 + len(draws))}
    res["seconds"] = round(time.time() - t0, 1)
    (OUT_DIR / f"results_{args.set}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "fits"}, indent=2))


if __name__ == "__main__":
    main()
