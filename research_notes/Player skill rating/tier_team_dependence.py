"""Per-brawler dependence on teammate strength, from slots.npz.

Per brawler b: logistic win ~ 1 + self_gap + mate_gap, where
  self_gap = own tier - enemies' mean tier, mate_gap = mates' mean tier - enemies' mean tier.
beta_mate is how much the brawler's win chance moves per tier of teammate advantage.
Heterogeneity: Cochran's Q of the per-brawler beta_mate against the precision-weighted mean.
Also per-brawler win rate in solo vs team queue.
"""
import json
import sys

import numpy as np
from scipy import stats as st

d = np.load(sys.argv[1])
_raw = json.load(open(sys.argv[2])); _L = _raw if isinstance(_raw, list) else _raw["list"]; names = {x["id"]: x["name"] for x in _L}
FOCUS = sys.argv[3:] or ["Bibi"]

b, won = d["b"], d["won"].astype(float)
self_gap = d["t"] - d["et"]
mate_gap = d["mt"] - d["et"]
solo = d["solo"]
print("queue mix:", {int(k): int(v) for k, v in zip(*np.unique(solo, return_counts=True))})
print("mate_gap sd %.2f, self_gap sd %.2f, tier range %d-%d" % (mate_gap.std(), self_gap.std(), d["t"].min(), d["t"].max()))
print("share of slots with |mate_gap|>=1: %.3f" % (np.abs(mate_gap) >= 1).mean())


def logit(X, y, iters=30):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-9 * np.eye(X.shape[1])
        g = X.T @ (y - p)
        step = np.linalg.solve(H, g)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    cov = np.linalg.inv(H)
    return w, np.sqrt(np.diag(cov))


X_all = np.column_stack([np.ones_like(won), self_gap, mate_gap])
w, se = logit(X_all, won)
print("pooled: beta_self %.3f (se %.3f)  beta_mate %.3f (se %.3f)" % (w[1], se[1], w[2], se[2]))
# what a 1-tier mate advantage means in win-rate points at 50%
print("pooled: +1 tier mates -> %+.1f pts" % (100 * (1 / (1 + np.exp(-w[2])) - 0.5)))

rows = []
for bid in np.unique(b):
    m = b == bid
    if m.sum() < 3000:
        continue
    wb, sb = logit(X_all[m], won[m])
    s_m = m & (solo == 1)
    t_m = m & (solo == 0)
    rows.append(dict(name=names.get(int(bid), str(bid)), n=int(m.sum()), beta=wb[2], se=sb[2],
                     wr=won[m].mean(), solo_wr=won[s_m].mean() if s_m.sum() else np.nan,
                     team_wr=won[t_m].mean() if t_m.sum() else np.nan,
                     n_team=int(t_m.sum())))

beta = np.array([r["beta"] for r in rows])
se_b = np.array([r["se"] for r in rows])
wts = 1 / se_b ** 2
mean = (wts * beta).sum() / wts.sum()
Q = (wts * (beta - mean) ** 2).sum()
dfree = len(rows) - 1
tau2 = max(0.0, (Q - dfree) / (wts.sum() - (wts ** 2).sum() / wts.sum()))
print(f"\n{len(rows)} brawlers with >=3000 slots. beta_mate mean {mean:.3f}; Cochran Q {Q:.1f} on {dfree} df, p={st.chi2.sf(Q, dfree):.3g}; tau={np.sqrt(tau2):.3f}")
# empirical-Bayes shrink each beta toward the mean
for r in rows:
    k = tau2 / (tau2 + r["se"] ** 2) if tau2 > 0 else 0.0
    r["shrunk"] = mean + k * (r["beta"] - mean)

rows.sort(key=lambda r: r["shrunk"])
fmt = "  {name:<12} n={n:>6} beta={beta:.3f}±{se:.3f} shrunk={shrunk:.3f}  wr={wr:.3f}"
print("\nLEAST teammate-dependent (shrunk):")
for r in rows[:8]:
    print(fmt.format(**r))
print("MOST teammate-dependent (shrunk):")
for r in rows[-8:]:
    print(fmt.format(**r))
for f in FOCUS:
    for i, r in enumerate(rows):
        if r["name"] == f:
            print(f"\n{f}: rank {i + 1}/{len(rows)} (1 = least dependent)  " + fmt.format(**r).strip())
            print(f"  solo-queue wr {r['solo_wr']:.3f}  team-queue wr {r['team_wr']:.3f} (n_team={r['n_team']})")

# solo vs team queue gap, relative to the pooled gap
sw, tw = won[solo == 1].mean(), won[solo == 0].mean()
print(f"\npooled solo wr {sw:.3f}, team wr {tw:.3f}")
