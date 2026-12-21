"""Implements PREREG-power-index.md exactly."""
import json, re, math, datetime as dt, numpy as np
S = '/private/tmp/claude-501/s/131193269431/scratchpad/bp/'
ROOT = '/Users/mitchelltatge/Projects/Brawl Draft/'
norm = lambda s: re.sub('[^A-Z0-9]', '', s.upper())
ID = {norm(x['name']): x['id'] for x in json.load(open(ROOT + 'data/reference/brawlers.json'))['list']}
L = math.log
A_units = [  # (patch, brawler, x_power, x_smooth)
    ('2026-11-03', 'Hank', L(6000/5500), L(6000/5500)), ('2026-11-03', 'Shelly', L(340/300), L(340/300)),
    ('2026-11-03', 'Ziggy', L(1050/950), L(1050/950)), ('2026-11-03', 'Chuck', L(2000/1800), 0.0),
    ('2026-11-03', 'Melodie', L(500/460), L(500/460)), ('2026-11-03', 'Shade', L(3400/3700), L(3400/3700)),
    ('2026-11-03', 'Maisie', L(1360/1500), L(1360/1500)), ('2026-11-03', 'Cosmo', L(3600/3400), L(3600/3400)),
    ('2026-11-03', 'Squeak', L(1280/1160), L(1280/1160)), ('2026-11-11', 'Wendy', L(800/1000), L(800/1000)),
    ('2026-11-11', 'Amber', L(1800/2100), L(1800/2100))]
B_units = [('2026-06-30', 'Tara', L(2000/1800), 0.0), ('2026-06-30', 'Dynamike', L(1600/1400), 0.0),
           ('2026-09-01', 'Clancy', L(2000/1800), 0.0)]
patches = ["2026-06-30", "2026-07-08", "2026-08-04", "2026-09-01", "2026-09-16", "2026-11-03", "2026-11-11"]
DAY = 86400
day0 = lambda d: int(dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp())
def windows(p):
    i = patches.index(p); t = day0(p); lo = t - 7 * DAY
    if i > 0: lo = max(lo, day0(patches[i - 1]) + DAY)
    hi = t + 8 * DAY
    if i + 1 < len(patches): hi = min(hi, day0(patches[i + 1]))
    return (lo, t), (t + DAY, hi)
ag = np.load(S + 'archive_games.npy')                                  # ts, 6 ids, t1_won
z = np.load(S + 'matches.npz')['arr']
crawl = np.c_[z[:, 0], z[:, 4:10], z[:, 10]]                            # same layout
def wr(src, bid, lo, hi):
    m = (src[:, 0] >= lo) & (src[:, 0] < hi); a = (src[m, 1:4] == bid).any(1); b = (src[m, 4:7] == bid).any(1)
    k = a ^ b; won = np.where(a, src[m, 7] == 1, src[m, 7] == 0)[k]
    return (won.mean() if len(won) else float('nan')), int(len(won))
rows = []
for grp, units, src in (('A', A_units, ag), ('B', B_units, crawl)):
    for p, name, xp, xs in units:
        (a0, a1), (b0, b1) = windows(p); bid = ID[norm(name)]
        w0, n0 = wr(src, bid, a0, a1); w1, n1 = wr(src, bid, b0, b1)
        se = math.sqrt(w0 * (1 - w0) / max(n0, 1) + w1 * (1 - w1) / max(n1, 1)) * 100
        rows.append(dict(group=grp, patch=p, brawler=name, n_pre=n0, n_post=n1, wr_pre=w0 * 100, wr_post=w1 * 100,
                         dwr=(w1 - w0) * 100, se=se, x_power=xp, x_smooth=xs,
                         pred_power=0.383 + 17.451 * xp, pred_smooth=0.116 + 11.702 * xs))
drop = [r for r in rows if r['n_pre'] < 200 or r['n_post'] < 200]; rows = [r for r in rows if r not in drop]
print('dropped', [(r['brawler'], r['n_pre'], r['n_post']) for r in drop])
for r in rows:
    print(f"{r['group']} {r['patch'][5:]} {r['brawler']:<9} n={r['n_pre']:>6}/{r['n_post']:<6} {r['wr_pre']:5.1f}->{r['wr_post']:5.1f} "
          f"d={r['dwr']:+5.2f}±{r['se']:.2f}  pred_power={r['pred_power']:+5.2f} pred_smooth={r['pred_smooth']:+5.2f}")
y = np.array([r['dwr'] for r in rows]); w = 1 / np.array([r['se'] for r in rows])**2
pp = np.array([r['pred_power'] for r in rows]); ps = np.array([r['pred_smooth'] for r in rows]); xp = np.array([r['x_power'] for r in rows])
rng = np.random.default_rng(20261221)
# P1
dl = w * (y**2 - (y - pp)**2)                  # >0 = power model beats zero
flips = np.array([(dl * rng.choice([-1, 1], len(dl))).sum() for _ in range(10000)])
p1 = (1 + (flips >= dl.sum()).sum()) / 10001
mse = lambda pred, ww: float(np.sum(ww * (y - pred)**2) / np.sum(ww))
print(f"P1 weighted MSE: zero={mse(0*y, w):.2f} power={mse(pp, w):.2f} smooth={mse(ps, w):.2f}  sign-flip p={p1:.4f}")
print(f"   unweighted MSE: zero={mse(0*y, 1+0*w):.2f} power={mse(pp, 1+0*w):.2f} smooth={mse(ps, 1+0*w):.2f}")
# P2
def slope(x):
    X = np.c_[np.ones_like(x), x]; W = np.sqrt(w)[:, None]; return np.linalg.lstsq(X * W, y * W[:, 0], rcond=None)[0][1]
b = slope(xp); perm = np.array([slope(rng.permutation(xp)) for _ in range(10000)])
p2 = (1 + (perm >= b).sum()) / 10001
print(f"P2 fresh slope = {b:+.1f} pp per log-unit (frozen 17.5); perm p={p2:.4f}")
print('VERDICT:', 'PASS' if (dl.sum() > 0 and p1 < 0.05 and b > 0 and p2 < 0.05) else 'FAIL')
rel = [r for r in rows if r['x_smooth'] == 0.0]
print('reload-only units:', [(r['brawler'], round(r['dwr'], 2), round(r['pred_power'], 2), round(r['pred_smooth'], 2)) for r in rel])
rw = np.array([1 / r['se']**2 for r in rel]); ry = np.array([r['dwr'] for r in rel])
print(f"   weighted MSE power={np.sum(rw*(ry-np.array([r['pred_power'] for r in rel]))**2)/rw.sum():.2f} smooth={np.sum(rw*(ry-np.array([r['pred_smooth'] for r in rel]))**2)/rw.sum():.2f}")
print('sign agreement (x_power vs dWR):', int(sum(np.sign(y) == np.sign(xp))), '/', len(y))
json.dump(dict(rows=rows, dropped=drop, p1=p1, p2=p2, slope=b, mse_zero=mse(0*y, w), mse_power=mse(pp, w), mse_smooth=mse(ps, w)),
          open(S + 'power_results.json', 'w'), indent=1, default=float)
