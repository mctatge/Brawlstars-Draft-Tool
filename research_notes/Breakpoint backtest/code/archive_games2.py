"""Archive sets -> per-game rows WITH map id + mode, Oct 27 .. Nov 13 (rules as archive_games.py)."""
import re, json, datetime as dt, numpy as np, pyarrow.dataset as ds
D = '/private/tmp/claude-501/s/131193269431/scratchpad/'
ROOT = '/Users/mitchelltatge/Projects/Brawl Draft/'
norm = lambda s: re.sub('[^A-Z0-9]', '', (s or '').upper())
ID = {norm(x['name']): x['id'] for x in json.load(open(ROOT + 'data/reference/brawlers.json'))['list']}
# map name (+mode) -> official id: latest id the crawler saw under that name and mode
pat = re.compile(rb'"mode": "([^"]+)", "map_id": (\d+), "map_name": "([^"]*)"')
seen = {}
with open(ROOT + 'data/raw/matches.jsonl', 'rb') as f:
    for line in f:
        m = pat.search(line)
        if m: seen[(m.group(3).decode(), m.group(1).decode())] = int(m.group(2))
MODES = {'gemGrab': 0, 'hotZone': 1, 'knockout': 2, 'brawlBall': 3, 'heist': 4, 'bounty': 5}
slots = [f't{t}_b{b}' for t in (1, 2) for b in range(3)]
cols = ['battle_time', 'record', 'mode', 'map'] + [f'{s}_{k}' for s in slots for k in ('name', 'tag', 'elo')]
t = ds.dataset(D + 'hf-archive/season55.parquet').to_table(
    columns=cols, filter=(ds.field('battle_time') >= '20261027T000000.000Z') & (ds.field('battle_time') < '20261120T000000.000Z'))
d = t.to_pydict(); rows = []; keys = set(); miss = {}
for i in range(t.num_rows):
    toks = d['record'][i].split('-'); dec = [x for x in toks if x in ('T1', 'T2')]
    elos = [d[f'{s}_elo'][i] for s in slots]
    if len(toks) == 1 and dec:
        if not all(e is not None and 1 <= e <= 12 for e in elos): continue
    elif not dec or toks[-1] not in ('T1', 'T2') or dec.count(toks[-1]) != 2 or dec.count('T1' if toks[-1] == 'T2' else 'T2') > 1:
        continue
    k = (d['battle_time'][i], frozenset(d[f'{s}_tag'][i] for s in slots))
    if k in keys: continue
    keys.add(k)
    ids = [ID.get(norm(d[f'{s}_name'][i])) for s in slots]
    if None in ids: continue
    mid = seen.get((d['map'][i], d['mode'][i]))
    if mid is None: miss[(d['map'][i], d['mode'][i])] = miss.get((d['map'][i], d['mode'][i]), 0) + 1; mid = 0
    ts = int(dt.datetime.strptime(d['battle_time'][i], '%Y%m%dT%H%M%S.%fZ').replace(tzinfo=dt.timezone.utc).timestamp())
    for x in dec: rows.append((ts, *ids, int(x == 'T1'), mid, MODES[d['mode'][i]]))
arr = np.array(rows, dtype=np.int64)
np.save(D + 'bp/archive_games2.npy', arr)
print('games', len(arr), 'unmapped (map,mode)->games', miss)
