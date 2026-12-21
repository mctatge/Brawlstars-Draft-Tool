import json, numpy as np
S = '/private/tmp/claude-501/s/131193269431/scratchpad/bp/'
rows = [r for r in json.load(open(S + 'rows.json'))]
drop = [r for r in rows if r['n_pre'] < 200 or r['n_post'] < 200]
rows = [r for r in rows if r not in drop]
print('units', len(rows), 'dropped', [(r['patch'], r['brawler'], r['n_pre'], r['n_post']) for r in drop])
y = np.array([r['dwr'] for r in rows]); se = np.array([r['se'] for r in rows]); w = 1 / se**2
xs = np.array([r['x_smooth'] for r in rows]); xb = np.array([r['x_bp'] for r in rows])
pat = np.array([r['patch'] for r in rows])

def wls(X, y, w):
    W = np.sqrt(w)[:, None]; beta, *_ = np.linalg.lstsq(X * W, y * W[:, 0], rcond=None)
    r = y - X @ beta
    XtWX = np.linalg.inv((X * w[:, None]).T @ X)
    meat = (X * (w * r)[:, None]).T @ (X * (w * r)[:, None])
    cov = XtWX @ meat @ XtWX                                   # HC0 robust
    return beta, np.sqrt(np.diag(cov))

one = np.ones_like(y)
rng = np.random.default_rng(20261221)
# H1
b1, s1 = wls(np.c_[one, xs], y, w)
perm1 = np.array([wls(np.c_[one, rng.permutation(xs)], y, w)[0][1] for _ in range(10000)])
p1 = (1 + (perm1 >= b1[1]).sum()) / 10001
print(f"H1 slope on x_smooth = {b1[1]:+.2f} pp per unit log-change (robust SE {s1[1]:.2f}); perm p = {p1:.4f}")
print(f"   i.e. a +10% stat change -> {b1[1]*np.log(1.1):+.2f} pp")
# H2
X = np.c_[one, xs, xb]; b2, s2 = wls(X, y, w)
g = np.polyfit(xs, xb, 1); res = xb - np.polyval(g, xs); fit = np.polyval(g, xs)
perm2 = np.array([wls(np.c_[one, xs, fit + rng.permutation(res)], y, w)[0][2] for _ in range(10000)])
p2 = (1 + (perm2 >= b2[2]).sum()) / 10001
print(f"H2 c (x_bp | x_smooth) = {b2[2]:+.2f} (robust SE {s2[2]:.2f}); b = {b2[1]:+.2f}; perm p = {p2:.4f}")
print(f"   corr(x_smooth, x_bp) = {np.corrcoef(xs, xb)[0,1]:.3f}")
# robustness
signs = []
for p in sorted(set(pat)):
    m = pat != p
    signs.append((p, wls(X[m], y[m], w[m])[0][2]))
print('LOPO c:', ', '.join(f"{p[5:]}:{c:+.1f}" for p, c in signs))
def wcorr(a, b, w):
    a = a - np.average(a, weights=w); b = b - np.average(b, weights=w)
    return np.sum(w * a * b) / np.sqrt(np.sum(w * a * a) * np.sum(w * b * b))
print(f"horse race: wcorr(dWR, x_smooth) = {wcorr(y, xs, w):+.3f}   wcorr(dWR, x_bp) = {wcorr(y, xb, w):+.3f}")
json.dump(dict(n=len(rows), h1=dict(slope=b1[1], se=s1[1], p=p1), h2=dict(c=b2[2], se=s2[2], b=b2[1], p=p2),
               lopo=signs, corr_xs=wcorr(y, xs, w), corr_xb=wcorr(y, xb, w)), open(S + 'results.json', 'w'), indent=1, default=float)
