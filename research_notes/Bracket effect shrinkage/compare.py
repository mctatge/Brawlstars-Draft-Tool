"""Opener pair order for the frozen arms (DESIGN.md, metric 2).

Map rate, map games, results and ranks come from the earlier study's scored holdout rows; only the
forecast p changes with the arm. Scale 1 must reproduce that study's production forecast exactly.
"""
import json
import sys
from pathlib import Path

import numpy as np

ARMS = ("P", "H", "Z")
BOOT, SEED = 10_000, 43807
TEAM_A = np.array([True, False, False, True, True, False])


def main(scored, forecasts):
    d, f = np.load(scored), np.load(forecasts)
    rows, p = d["rows"], f["p"]
    assert tuple(f["scales"]) == (1.0, 0.5, 0.0) and len(p) == len(rows)
    keep = np.isfinite(rows[..., :5]).all(axis=(1, 2))
    assert (np.isfinite(p).all(axis=(1, 2)) == keep).all()
    np.testing.assert_array_equal(p[keep][..., 0], rows[keep][..., 0])
    r, n = rows[keep][..., 1], rows[keep][..., 2]
    r1 = r - np.maximum(r - .5, 0) * 400 / (n + 400)
    s = (.05 + .40 * r1[..., None] + .25 * p[keep]) / .75          # lobbies x 6 x arms
    won = (d["won"][:, None] == TEAM_A)[keep]
    a = s[won].reshape(len(s), 3, 1, -1)
    b = s[~won].reshape(len(s), 1, 3, -1)
    order = ((a > b) + .5 * (a == b)).mean((1, 2))
    rank = d["rank"][keep]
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

    out = dict(scored=int(keep.sum()), unsupported=int((~keep).sum()), all=summarize(order),
               by_rank={x: dict(lobbies=int((rank == x).sum()), **summarize(order[rank == x]))
                        for x in np.unique(rank).tolist()},
               mean_abs_forecast_change_H=float(np.abs(p[keep][..., 1] - p[keep][..., 0]).mean()))
    h = out["all"]["H"]
    out["gate_opener"] = dict(rule="H - P 95% upper bound >= 0", upper_bound=h["ci95"][1],
                              passed=bool(h["ci95"][1] >= 0))
    return out


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:3])), indent=1, allow_nan=False))
