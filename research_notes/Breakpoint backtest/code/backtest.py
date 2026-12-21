"""Breakpoint backtest — implements research_notes/Breakpoint backtest/PREREG.md exactly."""
import json, re, sys, math, datetime as dt
import numpy as np

S = '/private/tmp/claude-501/s/131193269431/scratchpad/bp/'
ROOT = '/Users/mitchelltatge/Projects/Brawl Draft/'
NOTE = ROOT + 'research_notes/Breakpoint backtest/'
norm = lambda s: re.sub('[^A-Z0-9]', '', s.upper())

cat = json.load(open(ROOT + 'data/reference/brawlers.json'))['list']
ID = {norm(x['name']): x['id'] for x in cat}
NAME = {x['id']: x['name'] for x in cat}
ch = json.load(open(NOTE + 'changes.json'))
patches = ch['patches']; units = ch['units']
ib = json.load(open(S + 'infobox.json'))

def first_num(v):
    if not v: return None
    m = re.search(r'\d[\d,]*\.?\d*', v)
    return float(m.group(0).replace(',', '')) if m else None

# ---- current (2026-12-08) kit numbers
H0, D0 = {}, {}
for t, f in ib.items():
    bid = ID.get(norm(t))
    if bid is None: continue
    h = first_num(f.get('Health'))
    if h: H0[bid] = h
    lab, lab2 = (f.get('AttackLabel') or '').lower(), (f.get('AttackLabel2') or '').lower()
    a = first_num(f.get('Attack'))
    if 'max' in lab2 and first_num(f.get('Attack2')): a = first_num(f.get('Attack2'))
    nb = first_num(f.get('AttackBullets')) or 1
    if a is None or 'per second' in lab or nb >= 20: continue   # continuous / unparsable
    D0[bid] = (a, nb)

def state_before(day):
    """Kit numbers just before patch `day`: undo every listed change dated >= day."""
    H = dict(H0); D = {k: list(v) for k, v in D0.items()}
    for u in sorted(units, key=lambda u: u['patch'], reverse=True):
        if u['patch'] < day: continue
        bid = ID[norm(u['brawler'])]
        for stat, a, b in u['changes']:
            if stat == 'hp' and bid in H: H[bid] = H[bid] * a / b
            if stat == 'dmg' and bid in D: D[bid][0] = D[bid][0] * a / b
    return H, {k: v[0] * v[1] for k, v in D.items()}

# ---- matches
z = np.load(S + 'matches.npz'); arr = z['arr']; queues = json.loads(str(z['queues']))
solo = queues['soloRanked']; arr = arr[arr[:, 1] == solo]
ts = arr[:, 0]; A = arr[:, 4:7]; B = arr[:, 7:10]; awon = arr[:, 10]
day0 = lambda d: int(dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp())
DAY = 86400

def windows(p):
    i = patches.index(p); t = day0(p)
    lo = t - 7 * DAY
    if i > 0: lo = max(lo, day0(patches[i - 1]) + DAY)
    hi = t + 8 * DAY
    if i + 1 < len(patches): hi = min(hi, day0(patches[i + 1]))
    return (lo, t), (t + DAY, hi)

def wr(bid, lo, hi):
    m = (ts >= lo) & (ts < hi)
    a = (A[m] == bid).any(1); b = (B[m] == bid).any(1)
    keep = a ^ b                                   # drop mirrors
    w = np.where(a, awon[m] == 1, awon[m] == 0)[keep]
    return w.mean() if len(w) else float('nan'), int(len(w))

def pickshare(lo, hi):
    m = (ts >= lo) & (ts < hi)
    ids, c = np.unique(np.concatenate([A[m].ravel(), B[m].ravel()]), return_counts=True)
    return dict(zip(ids.tolist(), (c / c.sum()).tolist()))

rows = []
for u in units:
    p = u['patch']; bid = ID[norm(u['brawler'])]
    (plo, phi), (qlo, qhi) = windows(p)
    w_pre, n_pre = wr(bid, plo, phi); w_post, n_post = wr(bid, qlo, qhi)
    H, D = state_before(p); ps = pickshare(plo, phi)
    xs = 0.0; xbp = 0.0
    for stat, a, b in u['changes']:
        xs += math.log(b / a)
        if stat == 'dmg':
            Dold = D.get(bid)
            if Dold is None: continue
            Dnew = Dold * b / a
            pool = {j: ps.get(j, 0) for j in H if j != bid}
            tot = sum(pool.values()) or float('nan')
            xbp += sum(w / tot * math.log(math.ceil(H[j] / Dold) / math.ceil(H[j] / Dnew)) for j, w in pool.items())
        else:
            Hold = H[bid]; Hnew = Hold * b / a
            pool = {j: ps.get(j, 0) for j in D if j != bid}
            tot = sum(pool.values()) or float('nan')
            xbp += sum(w / tot * math.log(math.ceil(Hnew / D[j]) / math.ceil(Hold / D[j])) for j, w in pool.items())
    se = math.sqrt(w_pre * (1 - w_pre) / max(n_pre, 1) + w_post * (1 - w_post) / max(n_post, 1)) * 100
    rows.append(dict(patch=p, brawler=u['brawler'], n_pre=n_pre, n_post=n_post, wr_pre=w_pre * 100,
                     wr_post=w_post * 100, dwr=(w_post - w_pre) * 100, se=se, x_smooth=xs, x_bp=xbp))

json.dump(rows, open(S + 'rows.json', 'w'), indent=1)
for r in rows:
    print(f"{r['patch']} {r['brawler']:<11} n={r['n_pre']:>6}/{r['n_post']:<6} xs={r['x_smooth']:+.3f} xbp={r['x_bp']:+.3f}")
