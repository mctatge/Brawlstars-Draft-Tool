import json, sys, numpy as np
src = sys.argv[1]; out = sys.argv[2]
seen = set(); rows = []; q = {}; modes = {}
with open(src, 'rb') as f:
    for line in f:
        try: m = json.loads(line)
        except Exception: continue
        k = m.get('match_key')
        if k in seen: continue
        seen.add(k)
        a, b = m.get('team_a') or [], m.get('team_b') or []
        if len(a) != 3 or len(b) != 3 or m.get('a_won') is None: continue
        tr = [p.get('trophies') or 0 for p in a + b]
        rows.append((m.get('ts') or 0, q.setdefault(m.get('queue_type'), len(q)), modes.setdefault(m.get('mode'), len(modes)),
                     m.get('map_id') or 0, *[p['brawler_id'] for p in a], *[p['brawler_id'] for p in b],
                     int(bool(m['a_won'])), int(round(sum(tr) / 6))))
arr = np.array(rows, dtype=np.int64)
np.savez_compressed(out, arr=arr, queues=json.dumps(q), modes=json.dumps(modes))
print(arr.shape, q, modes)
