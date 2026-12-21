import json, numpy as np
from sklearn.linear_model import LogisticRegression
S = '/private/tmp/claude-501/s/131193269431/scratchpad/bp/'
R = np.load(S + 'eval_rows.npy')
era, day, hour, y, E, lm, la, ch = R.T
grp = era * 10 + day
def stack(F):
    p = np.empty(len(y))
    for gval in np.unique(grp):
        te = grp == gval
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(F[~te], y[~te])
        p[te] = lr.predict_proba(F[te])[:, 1]
    return np.clip(p, 1e-9, 1 - 1e-9)
ll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
sig = lambda z: 1 / (1 + np.exp(-z))
pE, p0, p1 = stack(E[:, None]), stack(np.c_[E, lm]), stack(np.c_[E, la])
lE, l0, l1 = ll(pE), ll(p0), ll(p1)
rawM, rawA = ll(np.clip(sig(lm), 1e-9, 1 - 1e-9)), ll(np.clip(sig(la), 1e-9, 1 - 1e-9))
hours = np.unique(hour); hidx = np.searchsorted(hours, hour)
def boot(d, n=2000, seed=20261221):
    """one-sided p that mean(d) <= 0 (d = baseline loss - treatment loss; >0 = treatment better)."""
    s = np.bincount(hidx, weights=d); c = np.bincount(hidx)
    rng = np.random.default_rng(seed); H = len(s); obs = s.sum() / c.sum()
    bs = np.array([(s[i].sum() / c[i].sum()) for i in (rng.integers(0, H, H) for _ in range(n))])
    return obs, float((bs <= 0).mean())
out = {}
for name, base, treat in (('P1 S_1 vs S_E', lE, l1), ('P2 S_1 vs S_0', l0, l1), ('S_0 vs S_E', lE, l0),
                          ('raw adj vs raw model', rawM, rawA)):
    d, p = boot(base - treat); out[name] = dict(gain=d, p=p); print(f"{name:<22} logloss gain {d:+.5f}  one-sided p={p:.4f}")
print(f"mean logloss  S_E {lE.mean():.5f}  S_0 {l0.mean():.5f}  S_1 {l1.mean():.5f}  raw M {rawM.mean():.5f}  raw adj {rawA.mean():.5f}  n={len(y)}")
for lab, m in (('Nov 3 era', era == 0), ('Nov 11 era', era == 1), ('changed-brawler games', ch == 1), ('no changed brawler', ch == 0)):
    print(f"  {lab:<22} n={m.sum():>8}  S_E {lE[m].mean():.5f}  S_0 {l0[m].mean():.5f}  S_1 {l1[m].mean():.5f} | raw M {rawM[m].mean():.5f} raw adj {rawA[m].mean():.5f}")
P1, P2 = out['P1 S_1 vs S_E'], out['P2 S_1 vs S_0']
v = 'SHIP' if (P1['gain'] > 0 and P1['p'] < 0.05 and P2['gain'] > 0 and P2['p'] < 0.05) else 'NO SHIP'
print('VERDICT:', v); out['verdict'] = v
json.dump(out, open(S + 'eval_results.json', 'w'), indent=1)
