"""Holdout opener pair order for the frozen discount arms; applies the DESIGN.md gate."""
import json
import sys
from pathlib import Path

import numpy as np

ARMS = dict(P=400, S=1600, W=100, N=0)
BOOT, SEED = 10_000, 43807
TEAM_A = np.array([True, False, False, True, True, False])
BINS = [(0, 100), (100, 200), (200, 400), (400, 800), (800, 1600), (1600, 3200), (3200, 1e9)]


def main(scored, forecasts):
    d, f = np.load(scored), np.load(forecasts)
    assert tuple(f["scales"]) == (1.0, 0.5, 0.0)
    rows, p = d["rows"], f["p"][..., 1]
    keep = np.isfinite(rows[..., :5]).all(axis=(1, 2))
    assert (np.isfinite(p).all(1) == keep).all()
    r, n, p = rows[keep][..., 1], rows[keep][..., 2], p[keep]
    won = (d["won"][:, None] == TEAM_A)[keep]
    rank = d["rank"][keep]
    y = won.astype(float)
    credit = {a: r - np.maximum(r - .5, 0) * K / (n + K) if K else r for a, K in ARMS.items()}
    s = np.stack([(.05 + .40 * credit[a] + .25 * p) / .75 for a in ARMS], -1)
    a, b = s[won].reshape(len(s), 3, 1, -1), s[~won].reshape(len(s), 1, 3, -1)
    order = ((a > b) + .5 * (a == b)).mean((1, 2))
    rng = np.random.default_rng(SEED)

    def summarize(o):
        diffs = o - o[:, :1]
        reps = np.empty((BOOT, len(ARMS)))
        for j in range(0, BOOT, 200):
            sel = rng.integers(0, len(o), size=(200, len(o)))
            reps[j:j + 200] = diffs[sel].mean(1)
        lo, hi = np.percentile(reps, [2.5, 97.5], axis=0)
        return {k: dict(value=float(m), delta_vs_P=float(dd), ci95=[float(x), float(h)])
                for k, m, dd, x, h in zip(ARMS, o.mean(0), diffs.mean(0), lo, hi)}

    up = r > .5
    table = []
    for lo, hi in BINS:
        m = up & (n >= lo) & (n < hi)
        e = r[m] - .5
        table.append(dict(games=[lo, hi], picks=int(m.sum()), mean_rate=float(r[m].mean()),
                          won=float(y[m].mean()),
                          realised_share=float(((y[m] - .5) * e).sum() / (e ** 2).sum()),
                          credited_share_K400=float(np.mean(n[m] / (n[m] + 400)))))
    like = up & (r >= .55) & (r < .58) & (n < 400)

    def loss(q):
        q = np.clip(q[up], 1e-6, 1 - 1e-6)
        return float(-(y[up] * np.log(q) + (1 - y[up]) * np.log(1 - q)).mean())

    thin = (n < 400).any(1)
    out = dict(scored=int(keep.sum()), all=summarize(order),
               by_rank={x: dict(lobbies=int((rank == x).sum()), **summarize(order[rank == x]))
                        for x in np.unique(rank).tolist()},
               lobbies_with_thin_pick=dict(lobbies=int(thin.sum()), **summarize(order[thin])),
               above_even_by_sample=table,
               thin_55_to_58=dict(picks=int(like.sum()), mean_rate=float(r[like].mean()),
                                  won=float(y[like].mean()),
                                  se=float(y[like].std() / np.sqrt(like.sum())),
                                  credited_K400=float(credit["P"][like].mean())),
               log_loss_above_even={k: loss(v) for k, v in credit.items()})
    c = out["all"]["S"]
    out["gate"] = dict(rule="ship S only if S - P 95% lower bound > 0", lower_bound=c["ci95"][0],
                       passed=bool(c["ci95"][0] > 0))
    return out


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:3])), indent=1, allow_nan=False))
