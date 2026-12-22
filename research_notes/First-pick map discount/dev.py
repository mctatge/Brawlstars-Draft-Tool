"""Development only (rank-forward blocks 1-29, through Dec 15 03:44 UTC).

1. How much of an above-even map record is realised later, by sample size.
2. Which half-credit constant K in r1 = r - max(r-.5, 0)*K/(n+K) fits the played picks best.
3. Opener pair order of the production blend for each K.
Nothing here reads a holdout block.
"""
import json
import sys

import numpy as np
from scipy.optimize import minimize_scalar

TEAM_A = np.array([True, False, False, True, True, False])
KS = (0, 100, 200, 400, 800, 1600, 3200, 6400, 12800)

d = np.load(sys.argv[1])
rows = d["rows"]
keep = np.isfinite(rows).all(axis=(1, 2))
rows, won, rank = rows[keep], (d["won"][:, None] == TEAM_A)[keep], d["rank"][keep]
p, r, n = np.moveaxis(rows, -1, 0)
y = won.astype(float)


def credit(K):
    return r - np.maximum(r - .5, 0) * K / (n + K)


def pair_order(K, mask=slice(None)):
    s = (.05 + .40 * credit(K) + .25 * p) / .75
    s, w = s[mask], won[mask]
    a, b = s[w].reshape(len(s), 3, 1), s[~w].reshape(len(s), 1, 3)
    return float(((a > b) + .5 * (a == b)).mean())


out = dict(lobbies=int(keep.sum()), unsupported=int((~keep).sum()))
up = r > .5
bins = [(0, 100), (100, 200), (200, 400), (400, 800), (800, 1600), (1600, 3200), (3200, 1e9)]
table = []
for lo, hi in bins:
    m = up & (n >= lo) & (n < hi)
    if not m.any():
        continue
    excess = r[m] - .5
    # Least-squares share of the recorded excess that the later result realises.
    realised = float(((y[m] - .5) * excess).sum() / (excess ** 2).sum())
    table.append(dict(games=[lo, hi], picks=int(m.sum()), mean_rate=float(r[m].mean()),
                      won=float(y[m].mean()), realised_share=realised,
                      credited_share_K400=float(np.mean(n[m] / (n[m] + 400)))))
out["above_even_by_sample"] = table


def loss(K, m=up):
    q = np.clip(credit(K)[m], 1e-6, 1 - 1e-6)
    return float(-(y[m] * np.log(q) + (1 - y[m]) * np.log(1 - q)).mean())


out["log_loss_above_even"] = {str(K): loss(K) for K in KS}
best = minimize_scalar(lambda x: loss(np.exp(x)), bounds=(np.log(1), np.log(1e5)), method="bounded")
out["best_K_log_loss"] = float(np.exp(best.x))
out["pair_order"] = {str(K): pair_order(K) for K in KS}
out["pair_order_by_rank"] = {x: {str(K): pair_order(K, rank == x) for K in KS} for x in np.unique(rank).tolist()}
thin = (n < 400).any(1)
out["pair_order_lobbies_with_thin_pick"] = dict(lobbies=int(thin.sum()),
                                                **{str(K): pair_order(K, thin) for K in KS})
print(json.dumps(out, indent=1))
