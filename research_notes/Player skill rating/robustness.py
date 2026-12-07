"""Robustness checks added AFTER the first scoring (not pre-registered; see RESULTS.md).

    python robustness.py matches_compact.npz brawlers.json rating_chosen.npz

1. Ranked sets. Consecutive games with the same six players are one Ranked set, and the rating
   learns game 1's result before game 2. That is real information, but it is about this set
   rather than skill. Re-score tier vs rating on the FIRST game of each set only, calibrating by
   cross-fit on the two time-halves of the test window (validation is nearly empty).
2. Season timing. The 2026-11-11..25 crawl gap hides whether a reset happened on 11-11, so redo
   the days-since-reset buckets on 2026-09-17..11-10, between two well-observed resets.
3. Teammate dependence with rating gaps, first games of sets only.
"""
import json
import sys

import numpy as np
from scipy import stats as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

DAY = 86400
VAL_START = 1794355200
TEST_START = VAL_START + 14 * DAY
SET_GAP = 15 * 60
RESETS = [np.datetime64(x).astype("datetime64[s]").astype(np.int64) for x in ("2026-09-17", "2026-10-14")]
WINDOW = (RESETS[0], VAL_START)               # 2026-09-17 .. 2026-11-10
RNG = np.random.default_rng(20261206)

d = np.load(sys.argv[1])
raw = json.load(open(sys.argv[2]))
names = {x["id"]: x["name"] for x in (raw if isinstance(raw, list) else raw["list"])}
R = np.load(sys.argv[3])
ts, won, tier, pl = d["ts"], d["won"].astype(float), d["tier"], d["player"]
p = np.clip(R["p"].astype(float), 1e-6, 1 - 1e-6)
rl = np.log(p / (1 - p))
tier_gap = tier[:, :3].mean(1) - tier[:, 3:].mean(1)
ranked = (d["queue"] > 0) & np.all((tier >= 1) & (tier <= 22), axis=1)

# --- set structure: same six players, consecutive, <= 15 min apart ---------------------------
s = np.sort(pl, axis=1)
o = np.lexsort((ts,) + tuple(s.T[::-1]))
s_o, t_o = s[o], ts[o]
cont = np.zeros(len(ts), dtype=bool)          # True = not the first game of its set
cont[o[1:]] = np.all(s_o[1:] == s_o[:-1], axis=1) & (t_o[1:] - t_o[:-1] <= SET_GAP)
first = ~cont
print(f"matches {len(ts):,}; first games of a set {first.sum():,} ({first.mean():.1%})")


def fit(X, y):
    return LogisticRegression(C=1e6, max_iter=1000).fit(X, y)


def score(mask, label):
    """Calibrate on one time-half of the test window, score the other, then swap. The
    pre-registered validation window holds too few games to calibrate on (crawl gap)."""
    idx = np.nonzero(mask)[0]
    mid = np.median(ts[idx])
    halves = (idx[ts[idx] < mid], idx[ts[idx] >= mid])
    feats = {"A tier": tier_gap[:, None], "B rating": rl[:, None], "C both": np.column_stack([tier_gap, rl])}
    out = {}
    for k, X in feats.items():
        ll, ys, qs = [], [], []
        for tr, te in ((halves[0], halves[1]), (halves[1], halves[0])):
            m = fit(X[tr], won[tr])
            q = np.clip(m.predict_proba(X[te])[:, 1], 1e-12, 1 - 1e-12)
            y = won[te]
            ll.append(-(y * np.log(q) + (1 - y) * np.log(1 - q)))
            ys.append(y)
            qs.append(q)
        out[k] = (np.concatenate(ll), roc_auc_score(np.concatenate(ys), np.concatenate(qs)))
    print(f"\n[{label}] n={len(idx):,} (cross-fit on test halves)")
    for k, (ll, auc) in out.items():
        print(f"  {k:<9} log-loss {ll.mean():.5f}   AUC {auc:.4f}")
    for k in ("B rating", "C both"):
        delta = out[k][0] - out["A tier"][0]
        n = len(delta)
        bs = np.array([delta[RNG.integers(0, n, n)].mean() for _ in range(1000)])
        print(f"  dLL({k[0]} - A) {delta.mean():+.5f}  95% [{np.percentile(bs, 2.5):+.5f}, {np.percentile(bs, 97.5):+.5f}]")


test = ranked & (ts >= TEST_START)
known = np.all(R["nprior"] >= 5, axis=1)
score(test, "all test games")
score(test & first, "first game of each set")
score(test & first & known, "first game of each set, all six players >= 5 prior games")

# --- season timing on a window bounded by two observed resets ---------------------------------
since = (ts - np.where(ts >= RESETS[1], RESETS[1], RESETS[0])) // DAY
win = ranked & first & (ts >= WINDOW[0]) & (ts < WINDOW[1])
print("\nAUC by days since reset, first games, 2026-09-17..11-10 (raw features, no fit):")
for lo, hi in ((0, 7), (7, 14), (14, 21), (21, 28)):
    m = win & (since >= lo) & (since < hi)
    if m.sum() < 2000:
        print(f"  days {lo:>2}-{hi - 1:<2} n={m.sum():>8,}  (too few)")
        continue
    a_t, a_r = roc_auc_score(won[m], tier_gap[m]), roc_auc_score(won[m], rl[m])
    print(f"  days {lo:>2}-{hi - 1:<2} n={m.sum():>8,}  tier {a_t:.4f}  rating {a_r:.4f}  gap {a_r - a_t:+.4f}")

# --- teammate dependence, first games, current era ---------------------------------------------
cur = np.nonzero(ranked & first & (ts >= VAL_START))[0]
MU, BR, W_ = R["mu"][cur].astype(float), d["brawler"][cur], won[cur]
sd = MU.std()
bid, ys, xs = [], [], []
for sl, en, w in ((slice(0, 3), slice(3, 6), W_), (slice(3, 6), slice(0, 3), 1 - W_)):
    team, enemy = MU[:, sl], MU[:, en].mean(1)
    for j in range(3):
        mates = (team.sum(1) - team[:, j]) / 2
        bid.append(BR[:, sl][:, j])
        ys.append(w)
        xs.append(np.column_stack([(team[:, j] - enemy) / sd, (mates - enemy) / sd]))
bid, ys, X = np.concatenate(bid), np.concatenate(ys), np.vstack(xs)
pooled = fit(X, ys)
print(f"\nteammate dependence, first games, current era ({len(ys):,} slots; per SD of player rating):")
print(f"  pooled beta_self {pooled.coef_[0][0]:.3f}  beta_mate {pooled.coef_[0][1]:.3f}")
rows = []
for b in np.unique(bid):
    m = bid == b
    if m.sum() < 2000:
        continue
    mdl = fit(X[m], ys[m])
    Xd = np.column_stack([np.ones(m.sum()), X[m]])
    q = mdl.predict_proba(X[m])[:, 1]
    se = np.sqrt(np.diag(np.linalg.inv(Xd.T @ (Xd * (q * (1 - q))[:, None]))))
    rows.append(dict(name=names.get(int(b), str(b)), n=int(m.sum()), beta=mdl.coef_[0][1], se=se[2]))
beta, se = np.array([r["beta"] for r in rows]), np.array([r["se"] for r in rows])
w = 1 / se ** 2
mean = (w * beta).sum() / w.sum()
Q = (w * (beta - mean) ** 2).sum()
dfree = len(rows) - 1
tau2 = max(0.0, (Q - dfree) / (w.sum() - (w ** 2).sum() / w.sum()))
for r in rows:
    k = tau2 / (tau2 + r["se"] ** 2) if tau2 > 0 else 0.0
    r["shrunk"] = mean + k * (r["beta"] - mean)
rows.sort(key=lambda r: r["shrunk"])
print(f"  {len(rows)} brawlers; Cochran Q {Q:.1f} on {dfree} df, p={st.chi2.sf(Q, dfree):.3g}; tau {np.sqrt(tau2):.3f}")
fmt = "    {name:<14} n={n:>6} beta={beta:.3f}±{se:.3f} shrunk={shrunk:.3f}"
print("  least dependent:")
for r in rows[:6]:
    print(fmt.format(**r))
print("  most dependent:")
for r in rows[-6:]:
    print(fmt.format(**r))
for f in ("Bibi", "Melodie", "Nori", "Edgar"):
    for i, r in enumerate(rows):
        if r["name"] == f:
            print(f"  {f}: rank {i + 1}/{len(rows)} (1 = least dependent)  " + fmt.format(**r).strip())
