"""Within-lobby opener ordering for the frozen arms; applies the DESIGN.md gate.

Score of a played brawler as an opener, per arm (role term neutral at .5):
  P  production   (.05 + .40 r1 + .25 p) / .75
  C  forecast-led (.05 + .25 r1 + .40 p) / .75        <- primary challenger
  F  forecast only  p
  M  map only       r1
  X  production + exposure (.05 + .40 r1 + .25 p + .10 x) / .85, = P where x is inactive
r1 = r - max(r - .5, 0) * 400 / (n + 400), the production small-sample discount.
"""
import json
import sys
from pathlib import Path

import numpy as np

ARMS = ("P", "C", "F", "M", "X")
PRIMARY = "C"
BOOT, SEED = 10_000, 43807
TEAM_A = np.array([True, False, False, True, True, False])


def scores(rows):
    p, r, n, _, _, x = np.moveaxis(rows, -1, 0)
    r1 = r - np.maximum(r - .5, 0) * 400 / (n + 400)
    prod = (.05 + .40*r1 + .25*p) / .75
    # Production skips an inactive (NaN) signal, so X equals P where exposure is unavailable
    # (a bracket counter table below the median-games floor).
    with_x = np.where(np.isnan(x), prod, (.05 + .40*r1 + .25*p + .10*x) / .85)
    return np.stack([
        prod,
        (.05 + .25*r1 + .40*p) / .75,
        p,
        r1,
        with_x,
    ], axis=-1)


def pair_order(rows, won):
    s = scores(rows)
    a = s[won].reshape(len(s), 3, 1, -1)
    b = s[~won].reshape(len(s), 1, 3, -1)
    return ((a > b) + .5*(a == b)).mean((1, 2))          # lobbies x arms


def summarize(order, rng=None):
    mean = order.mean(0)
    out = {k: dict(value=float(m)) for k, m in zip(ARMS, mean)}
    if rng is not None:
        diffs = order - order[:, :1]
        # Lobby bootstrap of paired differences vs production, chunked to bound memory.
        reps = np.empty((BOOT, len(ARMS)))
        for j0 in range(0, BOOT, 200):
            sel = rng.integers(0, len(order), size=(min(200, BOOT - j0), len(order)))
            reps[j0:j0+len(sel)] = diffs[sel].mean(1)
        lo, hi = np.percentile(reps, [2.5, 97.5], axis=0)
        for k, d, l, h in zip(ARMS, diffs.mean(0), lo, hi):
            out[k].update(delta_vs_P=float(d), ci95=[float(l), float(h)])
    return out


def main(path):
    d = np.load(path)
    rows, rank, mid = d["rows"], d["rank"], d["mid"]
    keep = np.isfinite(rows[..., :5]).all(axis=(1, 2))
    won = d["won"][:, None] == TEAM_A
    rows, won, rank, mid = rows[keep], won[keep], rank[keep], mid[keep]
    order = pair_order(rows, won)
    rng = np.random.default_rng(SEED)
    result = dict(
        info=json.loads(d["info"].item()),
        boards=int(len(keep)), scored=int(keep.sum()), unsupported=int((~keep).sum()),
        exposure_inactive_lobbies=int(np.isnan(rows[..., 5]).any(1).sum()),
        all=summarize(order, rng),
        by_rank={r: dict(lobbies=int((rank == r).sum()), **summarize(order[rank == r], rng))
                 for r in np.unique(rank).tolist()},
        flaring_phoenix=dict(lobbies=int((mid == 15000440).sum()),
                             **summarize(order[mid == 15000440])),
    )
    c = result["all"][PRIMARY]
    result["gate"] = dict(rule="ship C only if C - P 95% lobby-bootstrap lower bound > 0",
                          lower_bound=c["ci95"][0], passed=bool(c["ci95"][0] > 0))
    return result


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2, allow_nan=False))
