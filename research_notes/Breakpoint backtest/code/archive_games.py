"""Expand archive sets to per-game rows (rules per bsdraft/data/archive.py) for 2026-10-27..11-19."""
import sys, re, json, datetime as dt, numpy as np, pyarrow.parquet as pq, pyarrow.dataset as ds
D = '/private/tmp/claude-501/s/131193269431/scratchpad/'
cat = json.load(open('/Users/mitchelltatge/Projects/Brawl Draft/data/reference/brawlers.json'))['list']
norm = lambda s: re.sub('[^A-Z0-9]', '', s.upper())
ID = {norm(x['name']): x['id'] for x in cat}
slots = [f't{t}_b{b}' for t in (1, 2) for b in range(3)]
cols = ['battle_time', 'record'] + [f'{s}_{k}' for s in slots for k in ('name', 'tag', 'elo')]
print(pq.ParquetFile(D + 'hf-archive/season54.parquet').schema_arrow.names[:12])
rows, seen, unknown, stats = [], set(), set(), dict(sets=0, kept=0, dup=0, bad=0)
for s in (54, 55):
    t = ds.dataset(D + f'hf-archive/season{s}.parquet').to_table(
        columns=cols, filter=(ds.field('battle_time') >= '20261027T000000.000Z') & (ds.field('battle_time') < '20261120T000000.000Z'))
    d = t.to_pydict(); n = t.num_rows; print('season', s, n, min(d['battle_time']) if n else None, max(d['battle_time']) if n else None)
    for i in range(n):
        stats['sets'] += 1
        toks = d['record'][i].split('-')
        dec = [x for x in toks if x in ('T1', 'T2')]
        elos = [d[f'{sl}_elo'][i] for sl in slots]
        # first-to-two: a side reaches its 2nd win on the last token
        if len(toks) == 1 and dec:
            if not all(e is not None and 1 <= e <= 12 for e in elos): stats['bad'] += 1; continue
        else:
            if not dec or toks[-1] not in ('T1', 'T2') or dec.count(toks[-1]) != 2 or dec.count('T1' if toks[-1] == 'T2' else 'T2') > 1:
                stats['bad'] += 1; continue
        key = (d['battle_time'][i], frozenset(d[f'{sl}_tag'][i] for sl in slots))
        if key in seen: stats['dup'] += 1; continue
        seen.add(key)
        ids = []
        for sl in slots:
            bid = ID.get(norm(d[f'{sl}_name'][i] or ''))
            if bid is None: unknown.add(d[f'{sl}_name'][i]); break
            ids.append(bid)
        if len(ids) != 6: stats['bad'] += 1; continue
        ts = int(dt.datetime.strptime(d['battle_time'][i], '%Y%m%dT%H%M%S.%fZ').replace(tzinfo=dt.timezone.utc).timestamp())
        for x in dec:
            rows.append((ts, *ids, int(x == 'T1'))); 
        stats['kept'] += 1
arr = np.array(rows, dtype=np.int64)
np.save(D + 'bp/archive_games.npy', arr)
print(stats, 'games', len(arr), 'unknown names', unknown)
day = arr[:, 0] // 86400
u, c = np.unique(day, return_counts=True)
print(' '.join(f"{dt.datetime.utcfromtimestamp(k*86400):%m-%d}:{v//1000}k" for k, v in zip(u, c)))
