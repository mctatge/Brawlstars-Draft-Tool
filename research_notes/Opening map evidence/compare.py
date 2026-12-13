"""Evaluate potential openers in pairs within the same lobby."""
import json
import sys
from pathlib import Path

import numpy as np

ARMS = {
    "control": (.25, 0),
    "discount_only": (.25, 400),
    "weights_only": (.50, 0),
    "candidate": (.50, 400),
    "smaller_swap": (.40, 400),
    "smaller_weights_only": (.40, 0),
}
DEV = 7500


def scores(rows):
    p, m, n = np.moveaxis(rows[..., :3], -1, 0)
    out = []
    for w, k in ARMS.values():
        rate = m - np.maximum(m - .5, 0) * k / (n + k) if k else m
        out.append((.05 + w*rate + (.65-w)*p) / .75)
    return np.stack(out, axis=-1)


def estimate(x, den=None):
    """Paired lobby means or ratios. Intervals apply to differences from control."""
    if den is None:
        den = np.ones(len(x))
    mean = x.sum(0) / den.sum()
    delta = mean - mean[0]
    influence = (x - x[:, :1] - den[:, None] * delta) / den.mean()
    half = 1.96 * influence.std(axis=0, ddof=1) / np.sqrt(len(x))
    return {k: dict(value=m, delta=d, ci95=[d-h, d+h])
            for k, m, d, h in zip(ARMS, mean, delta, half)}


def metrics(rows, won):
    s = scores(rows)
    a = s[won].reshape(len(s), 3, 1, -1)
    b = s[~won].reshape(len(s), 1, 3, -1)
    order = ((a > b) + .5*(a == b)).mean((1, 2))
    err = (s - won[..., None]) ** 2
    small = rows[:, :, 2] < 400
    return dict(lobbies=len(rows), pair_order=estimate(order), mse=estimate(err.mean(1)),
                small_picks=int(small.sum()),
                small_mse=estimate((err*small[..., None]).sum(1), small.sum(1)))


def leaders(path, rows, won):
    pools = np.load(path)
    samples = np.split(pools["pools"], pools["sizes"].cumsum()[:-1])
    leaders, gaps, thin = [], [], []
    for i, pool in zip(pools["idx"], samples, strict=True):
        played = np.argsort(pool[:, 4])[-6:]
        np.testing.assert_allclose(rows[i, :, :3], pool[played, :3], atol=1e-14, rtol=0)
        s = scores(pool)
        ix = np.argmax(s, axis=0)
        leaders.append(pool[ix, 3])
        thin.append(pool[ix, 2] < 400)
        diff = s[played, None, :] - s[None, :, :]
        pct = 100 * ((diff > 0).sum(1) + .5 * ((diff == 0).sum(1)-1)) / (len(s)-1)
        gaps.append(pct[won[i]].mean(0) - pct[~won[i]].mean(0))
    changed = np.array(leaders) != np.array(leaders)[:, :1]
    return dict(lobbies=len(samples), changed=dict(zip(ARMS, changed.sum(0).tolist())),
                small_leaders=dict(zip(ARMS, np.sum(thin, 0).tolist())),
                percentile_gap=estimate(np.array(gaps)))


def report(source, pools=None):
    d = np.load(source)
    rows, rank = d["rows"], d["rank"]
    won = d["won"][:, None] == np.array([True, False, False, True, True, False])
    assert len(rows) == 22637 and np.isfinite(rows).all()
    later = np.arange(len(rows)) >= DEV
    groups = {"development": ~later, "later": later, "Dry Season": later & (d["mid"] == 15000083)}
    groups.update({r: later & (rank == r) for r in np.unique(rank).tolist()})
    result = dict(sample=json.loads(d["info"].item()),
                  groups={k: metrics(rows[ix], won[ix]) for k, ix in groups.items()})
    if pools:
        result["full_pool"] = leaders(pools, rows, won)
    return result


if __name__ == "__main__":
    print(json.dumps(report(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
