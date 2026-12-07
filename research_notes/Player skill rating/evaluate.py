"""Score the skill rating against Ranked tier, per DESIGN.md.

    python evaluate.py matches_compact.npz brawlers.json rating_cfg1.npz [rating_cfg2.npz ...]

1. Pick the rating config with the lowest validation log-loss (arm B).
2. Fit arms A (tier), B (rating), C (both) on validation; score once on test (all matches, and
   the subset where all six players have >= 5 prior rated games). Bootstrap the deltas.
3. Exploratory: season resets from players' own tier drops; AUC of tier vs rating by days since
   reset. Teammate dependence per brawler with rating gaps in place of tier gaps.
"""
import json
import sys

import numpy as np
from scipy import stats as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

DAY = 86400
VAL_START = 1794355200            # 2026-11-11 00:00 UTC (current balance era)
TEST_START = VAL_START + 14 * DAY  # 2026-11-25 00:00 UTC
RNG = np.random.default_rng(20261206)

d = np.load(sys.argv[1])
raw = json.load(open(sys.argv[2]))
names = {x["id"]: x["name"] for x in (raw if isinstance(raw, list) else raw["list"])}
cfg_paths = sys.argv[3:]

ts, won, tier, queue = d["ts"], d["won"].astype(float), d["tier"], d["queue"]
ranked = (queue > 0) & np.all((tier >= 1) & (tier <= 22), axis=1)
tier_gap = tier[:, :3].mean(1) - tier[:, 3:].mean(1)
val = ranked & (ts >= VAL_START) & (ts < TEST_START)
test = ranked & (ts >= TEST_START)
print(f"ranked matches {ranked.sum():,}; validation {val.sum():,}; test {test.sum():,}")


def logit(p):
    p = np.clip(p.astype(float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit(X, y):
    return LogisticRegression(C=1e6, max_iter=1000).fit(X, y)


def ll_each(m, X, y):
    p = np.clip(m.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)), p


def boot_ci(delta):
    n = len(delta)
    means = np.array([delta[RNG.integers(0, n, n)].mean() for _ in range(1000)])
    return delta.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


# --- 1. config selection on validation -----------------------------------------------------
best = None
for path in cfg_paths:
    r = np.load(path)
    x = logit(r["p"])[:, None]
    m = fit(x[val], won[val])
    ll, _ = ll_each(m, x[val], won[val])
    print(f"  {path.rsplit('/', 1)[-1]}: beta={float(r['beta']):.3f} tau_day={float(r['tau_day'])} "
          f"validation LL {ll.mean():.5f}")
    if best is None or ll.mean() < best[0]:
        best = (ll.mean(), path)
print("chosen:", best[1].rsplit('/', 1)[-1])
R = np.load(best[1])
rl = logit(R["p"])
nprior = R["nprior"]
known = np.all(nprior >= 5, axis=1)


# --- 2. arms on test -----------------------------------------------------------------------
def arms(vmask, tmask, label):
    feats = {"A tier": tier_gap[:, None], "B rating": rl[:, None],
             "C both": np.column_stack([tier_gap, rl])}
    out = {}
    for k, X in feats.items():
        m = fit(X[vmask], won[vmask])
        ll, p = ll_each(m, X[tmask], won[tmask])
        out[k] = (ll, roc_auc_score(won[tmask], p))
    print(f"\n[{label}] test n={tmask.sum():,}")
    for k, (ll, auc) in out.items():
        print(f"  {k:<9} log-loss {ll.mean():.5f}   AUC {auc:.4f}")
    for k in ("B rating", "C both"):
        mu, lo, hi = boot_ci(out[k][0] - out["A tier"][0])
        verdict = "PASS" if hi < 0 else "fail"
        print(f"  dLL({k[0]} - A) {mu:+.5f}  95% [{lo:+.5f}, {hi:+.5f}]  {verdict}")
    return out


arms(val, test, "all test matches")
arms(val & known, test & known, "all six players with >=5 prior rated games")

# --- 3a. season resets from players' own tier drops -------------------------------------------
idx = np.nonzero(ranked)[0]
P = d["player"][idx].ravel()
Tt = np.repeat(ts[idx].astype(np.int32), 6)
Tr = tier[idx].ravel()
o = np.argsort(P, kind="stable")          # rows are already in time order; stable keeps it per player
P, Tt, Tr = P[o], Tt[o], Tr[o]
del o
same = (P[1:] == P[:-1]) & (Tt[1:] - Tt[:-1] <= 3 * DAY)
drop = same & (Tr[:-1] - Tr[1:] >= 3)
day = Tt[1:] // DAY
days, inv = np.unique(day[same], return_inverse=True)
share = np.bincount(inv, weights=drop[same]) / np.bincount(inv)
pairs = np.bincount(inv)
base = np.median(share[pairs >= 500])
cand = [(dd, s, n) for dd, s, n in zip(days, share, pairs) if n >= 500 and s >= 8 * base]
print(f"\nseason-reset candidates (share of returning players dropping >=3 tiers; median day {base:.4f}):")
for dd, s, n in cand:
    print(f"  {np.datetime64(int(dd) * DAY, 's').astype('datetime64[D]')}  share {s:.3f}  pairs {n:,}")
resets = []
for dd, s, n in cand:                      # merge consecutive flagged days into one reset
    if not resets or dd - resets[-1] > 3:
        resets.append(dd)
print("resets:", [str(np.datetime64(int(x) * DAY, 's').astype('datetime64[D]')) for x in resets])

if resets:
    mday = ts // DAY
    rs = np.asarray(resets)
    k = np.searchsorted(rs, mday, side="right") - 1
    since = np.where(k >= 0, mday - rs[np.clip(k, 0, None)], -1)
    warm = ranked & (ts >= VAL_START - 60 * DAY)    # give ratings two months of history first
    print("\nAUC by days since last reset (ranked matches from 2026-09-12; raw features, no fit):")
    for lo, hi in ((0, 7), (7, 14), (14, 28), (28, 10_000)):
        m = warm & (since >= lo) & (since < hi)
        if m.sum() < 2000:
            continue
        a_t = roc_auc_score(won[m], tier_gap[m])
        a_r = roc_auc_score(won[m], rl[m])
        print(f"  days {lo:>2}-{hi - 1 if hi < 10_000 else '+':<3} n={m.sum():>8,}  tier {a_t:.4f}  "
              f"rating {a_r:.4f}  gap {a_r - a_t:+.4f}")

# --- 3b. teammate dependence with rating gaps -------------------------------------------------
mu = R["mu"].astype(float)
cur = ranked & (ts >= VAL_START)
rows = []
cur_idx = np.nonzero(cur)[0]
B_ = d["brawler"][cur_idx]
MU = mu[cur_idx]
W_ = won[cur_idx]
sd_pop = MU.std()
bid, wins, self_g, mate_g = [], [], [], []
for side, sl, en in ((0, slice(0, 3), slice(3, 6)), (1, slice(3, 6), slice(0, 3))):
    team, enemy = MU[:, sl], MU[:, en].mean(1)
    w = W_ if side == 0 else 1 - W_
    for j in range(3):
        mates = (team.sum(1) - team[:, j]) / 2
        bid.append(B_[:, sl][:, j])
        wins.append(w)
        self_g.append((team[:, j] - enemy) / sd_pop)
        mate_g.append((mates - enemy) / sd_pop)
bid, wins = np.concatenate(bid), np.concatenate(wins)
X = np.column_stack([np.concatenate(self_g), np.concatenate(mate_g)])
pooled = fit(X, wins)
print(f"\nteammate dependence (current era, {len(wins):,} slots; gaps in player-skill SDs, sd={sd_pop:.2f}):")
print(f"  pooled: beta_self {pooled.coef_[0][0]:.3f}  beta_mate {pooled.coef_[0][1]:.3f}")


def logit_se(Xb, yb):
    m = fit(Xb, yb)
    Xd = np.column_stack([np.ones(len(Xb)), Xb])
    p = m.predict_proba(Xb)[:, 1]
    H = Xd.T @ (Xd * (p * (1 - p))[:, None])
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return m.coef_[0], se[1:]


for b in np.unique(bid):
    msk = bid == b
    if msk.sum() < 3000:
        continue
    coef, se = logit_se(X[msk], wins[msk])
    rows.append(dict(name=names.get(int(b), str(b)), n=int(msk.sum()), beta=coef[1], se=se[1]))
beta = np.array([r["beta"] for r in rows])
se = np.array([r["se"] for r in rows])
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
for r in rows[:8]:
    print(fmt.format(**r))
print("  most dependent:")
for r in rows[-8:]:
    print(fmt.format(**r))
for f in ("Bibi", "Melodie", "Nori", "Edgar"):
    for i, r in enumerate(rows):
        if r["name"] == f:
            print(f"  {f}: rank {i + 1}/{len(rows)} (1 = least dependent)  shrunk {r['shrunk']:.3f}")
