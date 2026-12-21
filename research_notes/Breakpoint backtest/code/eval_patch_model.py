"""Implements PREREG-patch-adjusted-model.md (empirical signal from post-bump games incl. the patch day)."""
import sys, json, math, re, datetime as dt, numpy as np
sys.path.insert(0, '/Users/mitchelltatge/Projects/Brawl Draft/.claude/worktrees/prev-era-train/backend')
from bsdraft.models.serve import WinProbModel
S = '/private/tmp/claude-501/s/131193269431/scratchpad/bp/'
ROOT = '/Users/mitchelltatge/Projects/Brawl Draft/'
norm = lambda s: re.sub('[^A-Z0-9]', '', s.upper())
ID = {norm(x['name']): x['id'] for x in json.load(open(ROOT + 'data/reference/brawlers.json'))['list']}
MODES = ['gemGrab', 'hotZone', 'knockout', 'brawlBall', 'heist', 'bounty']
L = math.log
X = {'2026-11-03': {'Hank': L(6000/5500), 'Shelly': L(340/300), 'Ziggy': L(1050/950), 'Chuck': L(2000/1800),
                    'Melodie': L(500/460), 'Shade': L(3400/3700), 'Maisie': L(1360/1500), 'Cosmo': L(3600/3400),
                    'Squeak': L(1280/1160)},
     '2026-11-11': {'Wendy': L(800/1000), 'Amber': L(1800/2100)}}
def offsets(era):
    xs = dict(X['2026-11-03'])
    if era == '2026-11-11': xs.update(X['2026-11-11'])
    o = {}
    for n, x in xs.items():
        d = max(-0.05, min(0.05, 0.17451 * x)); o[ID[norm(n)]] = math.log((0.5 + d) / (0.5 - d))
    return o
day0 = lambda d: int(dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp())
DAY = 86400
g = np.load(S + 'archive_games2.npy')            # ts, a0..a2, b0..b2, a_won, map_id, mode
ts, A, B, y, MAP, MODE = g[:, 0], g[:, 1:4], g[:, 4:7], g[:, 7].astype(float), g[:, 8], g[:, 9]
bids = np.unique(g[:, 1:7]); bix = {b: i for i, b in enumerate(bids)}; NB = len(bids)
mids = np.unique(MAP); mix = {m: i for i, m in enumerate(mids)}; NM = len(mids)
Ai = np.vectorize(bix.get)(A); Bi = np.vectorize(bix.get)(B); Mi = np.vectorize(mix.get)(MAP)
model = WinProbModel(S + 'stale_winprob.npz')
assert model.available

def emp_adv(lo, hi, sel):
    """Team map-rate advantage for games `sel`, stats from games in [lo, hi)."""
    m = (ts >= lo) & (ts < hi)
    gw = np.zeros(NB); gg = np.zeros(NB); mw = np.zeros((NB, NM)); mg = np.zeros((NB, NM))
    for T, won in ((Ai[m], y[m]), (Bi[m], 1 - y[m])):
        for j in range(3):
            np.add.at(gg, T[:, j], 1); np.add.at(gw, T[:, j], won)
            np.add.at(mg, (T[:, j], Mi[m]), 1); np.add.at(mw, (T[:, j], Mi[m]), won)
    rb = (gw + 20 * 0.5) / (gg + 20)
    rm = (mw + 20 * rb[:, None]) / (mg + 20)
    ra = rm[Ai[sel], Mi[sel][:, None]].mean(1); rbb = rm[Bi[sel], Mi[sel][:, None]].mean(1)
    return ra - rbb

rows = []   # per eval game: era, day, hour, y, E, logitM, logitAdj, has_changed
for era, days in (('2026-11-03', 7), ('2026-11-11', 2)):
    t = day0(era); off = offsets(era)
    offv = np.zeros(NB)
    for b, o in off.items():
        if b in bix: offv[bix[b]] = o
    for k in range(1, days + 1):
        lo, hi = t + k * DAY, t + (k + 1) * DAY
        sel = np.where((ts >= lo) & (ts < hi))[0]
        if len(sel) == 0: continue
        E = emp_adv(t, lo, sel)
        pm = np.empty(len(sel))
        for (mp, md) in set(zip(MAP[sel].tolist(), MODE[sel].tolist())):
            w = np.where((MAP[sel] == mp) & (MODE[sel] == md))[0]
            pm[w] = model.prob_batch(A[sel][w].tolist(), B[sel][w].tolist(), int(mp), MODES[md])
        pm = np.clip(pm, 1e-6, 1 - 1e-6); lm = np.log(pm / (1 - pm))
        la = lm + offv[Ai[sel]].sum(1) - offv[Bi[sel]].sum(1)
        ch = (offv[Ai[sel]] != 0).any(1) | (offv[Bi[sel]] != 0).any(1)
        rows.append(np.c_[np.full(len(sel), 0 if era == '2026-11-03' else 1), np.full(len(sel), k),
                          ts[sel] // 3600, y[sel], E, lm, la, ch])
        print(era, 'day', k, len(sel), 'games', f'changed-brawler share {ch.mean():.2f}', flush=True)
R = np.concatenate(rows); np.save(S + 'eval_rows.npy', R)
print('rows', R.shape)
