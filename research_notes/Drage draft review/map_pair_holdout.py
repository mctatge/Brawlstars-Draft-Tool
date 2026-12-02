"""Chronological map-matchup diagnostic on six ranked 3v3 modes. Requires NumPy, SciPy, sklearn."""

import argparse
from array import array
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

MODES = ["gemGrab", "brawlBall", "knockout", "hotZone", "heist", "bounty"]
UTC = timezone.utc


def timestamp(date):
    return int(datetime.fromisoformat(date).replace(tzinfo=UTC).timestamp())


START, CAL, TEST, END = map(
    timestamp, ["2026-09-16", "2026-10-03", "2026-10-12", "2026-10-20"]
)
PAIR_PRIOR = 100
RATE_PRIOR = 20
DAY = 86400


def read_rows(path):
    packed = array("i")
    assert packed.itemsize == 4
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rb") as f:
        for line in f:
            d = json.loads(line)
            if (
                not START <= d["ts"] < END
                or d["mode"] not in MODES
                or d.get("a_won") is None
            ):
                continue
            team = d["team_a"] + d["team_b"]
            if len(d["team_a"]) != 3 or len(d["team_b"]) != 3 or d["map_id"] is None:
                continue
            ranks = sorted(
                p["trophies"]
                for p in team
                if isinstance(p.get("trophies"), int) and 1 <= p["trophies"] <= 22
            )
            median = (
                ((ranks[(len(ranks) - 1) // 2] + ranks[len(ranks) // 2]) // 2)
                if ranks
                else 0
            )
            packed.extend(
                [d["ts"], d["map_id"], MODES.index(d["mode"]), median, int(d["a_won"])]
                + [p["brawler_id"] for p in team]
            )
    return np.frombuffer(packed, dtype=np.int32).reshape(-1, 11)


def sum_by(index, weights, size):
    return np.bincount(index, weights=weights, minlength=size)


def train_tables(rows, n_maps, n_ids):
    b_games = np.zeros(n_ids)
    b_wins = np.zeros(n_ids)
    m_games = np.zeros((n_maps, n_ids))
    m_wins = np.zeros_like(m_games)
    pair_games = np.zeros((n_maps, n_ids, n_ids))
    pair_wins = np.zeros_like(pair_games)
    for start in range(0, len(rows), 16384):
        r = rows[start : start + 16384]
        w = 2.0 ** (-(CAL - r[:, 0]) / (21 * DAY))
        m, outcome = r[:, 1], r[:, 4]
        a, b = r[:, 5:8], r[:, 8:11]
        for us, them, win in [(a, b, outcome), (b, a, 1 - outcome)]:
            ids = us.ravel()
            wm = w * win
            b_games += sum_by(ids, w.repeat(3), n_ids)
            b_wins += sum_by(ids, wm.repeat(3), n_ids)
            mi = ((m * n_ids)[:, None] + us).ravel()
            m_games += sum_by(mi, w.repeat(3), m_games.size).reshape(m_games.shape)
            m_wins += sum_by(mi, wm.repeat(3), m_wins.size).reshape(m_wins.shape)
            pi = (
                (m * n_ids * n_ids)[:, None, None]
                + us[:, :, None] * n_ids
                + them[:, None, :]
            ).ravel()
            pair_games += sum_by(pi, w.repeat(9), pair_games.size).reshape(
                pair_games.shape
            )
            pair_wins += sum_by(pi, wm.repeat(9), pair_wins.size).reshape(
                pair_wins.shape
            )
    br = (b_wins + 0.5 * RATE_PRIOR) / (b_games + RATE_PRIOR)
    mr = (m_wins + RATE_PRIOR * br) / (m_games + RATE_PRIOR)
    global_pair = (pair_wins.sum(axis=0) + 0.5 * RATE_PRIOR) / (
        pair_games.sum(axis=0) + RATE_PRIOR
    )
    map_pair = (pair_wins + PAIR_PRIOR * global_pair) / (pair_games + PAIR_PRIOR)
    return mr, global_pair, map_pair - global_pair


def features(rows, tables):
    out = np.empty((len(rows), 3))
    mr, gp, residual = tables
    for start in range(0, len(rows), 16384):
        r = rows[start : start + 16384]
        m, a, b = r[:, 1], r[:, 5:8], r[:, 8:11]
        x = out[start : start + len(r)]
        x[:, 0] = mr[m[:, None], a].mean(axis=1) - mr[m[:, None], b].mean(axis=1)
        x[:, 1] = gp[a[:, :, None], b[:, None, :]].mean(axis=(1, 2)) - 0.5
        x[:, 2] = residual[m[:, None, None], a[:, :, None], b[:, None, :]].mean(
            axis=(1, 2)
        )
    return out


def calibrate(x, y):
    def f(beta):
        z = x @ beta
        loss = (np.logaddexp(0, z) - y * z).mean()
        gradient = x.T @ (expit(z) - y) / len(y)
        return loss, gradient

    result = minimize(
        f, np.zeros(x.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-9}
    )
    if np.max(abs(result.jac)) > 1e-7:
        raise RuntimeError(result.message)
    return result.x


def evaluate(days, y, preds):
    losses = [np.logaddexp(0, z) - y * z for z in preds]
    results = {}
    for name, z, loss in zip(["baseline", "map_pair_residual"], preds, losses):
        results[name] = {
            "log_loss": float(loss.mean()),
            "brier": float(np.mean((expit(z) - y) ** 2)),
            "auc": float(roc_auc_score(y, z)),
        }
    delta = losses[1] - losses[0]
    unique, bins = np.unique(days, return_inverse=True)
    counts = np.bincount(bins)
    sums = np.bincount(bins, weights=delta)
    indices = np.random.default_rng(1403).integers(
        0, len(unique), size=(5000, len(unique))
    )
    dist = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    results.update(
        n=len(y),
        dates=len(unique),
        delta_LL=float(delta.mean()),
        daily_block_interval_95=np.quantile(dist, [0.025, 0.975]).tolist(),
        daily_delta=(sums / counts).tolist(),
    )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matches", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    r = read_rows(args.matches)
    mid, indices = np.unique(r[:, 1], return_inverse=True)
    r[:, 1] = indices
    ids, indices = np.unique(r[:, 5:11], return_inverse=True)
    r[:, 5:11] = indices.reshape((-1, 6))
    train = r[r[:, 0] < CAL]
    calibration = r[(r[:, 0] >= CAL) & (r[:, 0] < TEST)]
    test = r[r[:, 0] >= TEST]
    tables = train_tables(train, len(mid), len(ids))
    x = features(calibration, tables)
    y = calibration[:, 4]
    beta = [calibrate(x[:, :k], y) for k in (2, 3)]
    h = features(test, tables)
    preds = [h[:, : len(b)] @ b for b in beta]
    out = {
        "UTC_windows": [
            "2026-09-16 through 2026-10-02",
            "2026-10-03 through 2026-10-11",
            "2026-10-12 through 2026-10-19",
        ],
        "n_table": len(train),
        "n_calibration": len(calibration),
        "n_test": len(test),
        "last_match_utc": datetime.fromtimestamp(
            int(r[:, 0].max()), tz=UTC
        ).isoformat(),
        "lookup_halflife_days": 21,
        "brawler_and_global_pair_prior": RATE_PRIOR,
        "map_pair_prior": PAIR_PRIOR,
        "calibration_beta": [b.tolist() for b in beta],
        "slices": {},
    }
    tests = {
        "all": np.ones(len(test), bool),
        "gem_grab": test[:, 2] == 0,
        "legendary_and_up": test[:, 3] >= 16,
        "masters_and_up": test[:, 3] >= 19,
    }
    for name, mask in tests.items():
        out["slices"][name] = evaluate(
            test[mask, 0] // DAY, test[mask, 4], [z[mask] for z in preds]
        )
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: {
                    "n": v["n"],
                    "delta_LL": v["delta_LL"],
                    "interval": v["daily_block_interval_95"],
                }
                for k, v in out["slices"].items()
            }
        )
    )


if __name__ == "__main__":
    main()
