"""Encode the pinned post-Wendy solo Ranked archive for offline WinProbNet training."""
import gzip
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from bsdraft.constants import PROCESSED_DIR, RAW_DIR, MODE_CAMEL_TO_DISPLAY
from bsdraft.data import encoders as E, reference as R

SOURCE = RAW_DIR / 'ranked-balance-2026-12-01' / 'since-wendy-fix'
OUTPUT = PROCESSED_DIR / 'post-fix-comparison'
VALIDATION_START = int(datetime(2026, 11, 26, tzinfo=timezone.utc).timestamp())
SLOTS = [f't{side}_b{slot}' for side in (1, 2) for slot in range(3)]


def canonical(value):
    return re.sub('[^A-Z0-9]', '', value.upper())


def map_lookup():
    """The catalog can reuse a map name. Official logs inside the source period identify its ID."""
    ranked = {m.id: m for m in R.load_ranked_maps()}
    by_name = defaultdict(set)
    with gzip.open(SOURCE / 'ranked-battles.jsonl.gz', 'rt') as f:
        for line in f:
            row = json.loads(line)
            if row['battle_time'] >= '20261126T045514.000Z':
                continue
            game_map = ranked[row['map_id']]
            assert canonical(game_map.name) == canonical(row['map_name'])
            assert game_map.mode == MODE_CAMEL_TO_DISPLAY[row['mode']]
            by_name[row['map_name']].add(game_map.id)
    if any(len(v) != 1 for v in by_name.values()):
        raise ValueError('Ambiguous ranked map name in the official logs')
    return {name: ids.pop() for name, ids in by_name.items()}


def encode(arr, function, dtype):
    d = arr.dictionary_encode()
    lut = np.array([function(x) for x in d.dictionary.to_pylist()], dtype=dtype)
    return lut[d.indices.to_numpy(zero_copy_only=False)]


def record_label(record):
    """Return the decided first-to-two winner, a possible BO1 winner, or -1 for unresolved."""
    tokens = record.split('-')
    if len(tokens) == 1 and record in ('T1', 'T2'):
        return 3 if record == 'T1' else 2
    wins = Counter()
    for i, token in enumerate(tokens):
        if token not in ('T1', 'T2', 'D'):
            return -1
        if token != 'D':
            wins[token] += 1
        if wins[token] == 2:
            return int(token == 'T1') if i == len(tokens) - 1 else -1
    return -1


def build():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    map_ids = map_lookup()
    names = {canonical(b.name): E.encode_brawler(b.id) for b in R.load_brawlers()}
    chunks = defaultdict(list)
    audit = Counter()
    classes = Counter()
    latest_ts, seen = -1, set()
    for path in sorted((SOURCE / 'ranked-sets').glob('*.parquet')):
        print(f'Reading {path.name}', flush=True)
        columns = ['battle_time', 'map', 'mode', 'record'] + [f'{s}_{k}' for k in ('name','elo','tag') for s in SLOTS]
        for batch in pq.ParquetFile(path).iter_batches(columns=columns,batch_size=32768):
            audit['input_sets'] += len(batch)
            if any(batch[c].null_count for c in columns):
                raise ValueError('Unexpected null field in the pinned public archive')
            ts = pc.strptime(pc.utf8_slice_codeunits(batch['battle_time'],0,15),
                             format='%Y%m%dT%H%M%S',unit='s').cast(pa.int64()).to_numpy()
            if np.any(ts[1:] < ts[:-1]) or ts[0] < latest_ts:
                raise ValueError('Input must be sorted by battle time')
            map_idx = encode(batch['map'], lambda n: E.encode_map(map_ids[n]), np.int16)
            mode_idx = encode(batch['mode'], E.encode_mode, np.int8)
            ta = np.column_stack([encode(batch[s+'_name'],lambda n:names[canonical(n)],np.int16) for s in SLOTS])
            if np.any(map_idx == 0) or np.any(mode_idx == 0):
                raise ValueError('Unknown map or mode')
            y = encode(batch['record'], record_label, np.int8)
            low = np.logical_and.reduce([(batch[s+'_elo'].to_numpy() >= 1) & (batch[s+'_elo'].to_numpy() <= 12) for s in SLOTS])
            single = y >= 2
            audit['single_records_wrong_or_mixed_tier'] += int(np.sum(single & ~low))
            audit['no_decisive_record'] += int(np.sum(y < 0))
            valid = (y >= 0) & (~single | low)
            y = np.where(single,y-2,y)

            # The provider deduplicates by time/map/star player. Also verify unique game
            # identities across all perspectives using final time and the six unordered tags.
            tags = []
            for s in SLOTS:
                col = batch[s+'_tag']
                if pc.max(pc.binary_length(col)).as_py() > 20:
                    raise ValueError('Cannot safely encode player tag in 20 bytes')
                tags.append(np.asarray(col.to_numpy(zero_copy_only=False),dtype='S20'))
            tags = np.sort(np.column_stack(tags), axis=1)
            identities = tags.view('S120').ravel()
            for i, (timestamp,key) in enumerate(zip(ts,identities)):
                if timestamp != latest_ts:
                    latest_ts = timestamp
                    seen.clear()
                if not valid[i]:
                    continue
                if key in seen:
                    valid[i]=False
                    audit['duplicate_final_time_and_lobby']+=1
                else:
                    seen.add(key)
            audit['single_decided_all_low_tier'] += int(np.sum(valid & single))
            audit['decided_first_to_two'] += int(np.sum(valid & ~single))
            classes.update(y[valid].tolist())
            for k,arr in [('team_a',ta[:,:3]),('team_b',ta[:,3:]),('map_idx',map_idx),
                          ('mode_idx',mode_idx),('ts',ts),('y',y)]:
                chunks[k].append(arr[valid])
    arrays={k:np.concatenate(parts) for k,parts in chunks.items()}
    chunks.clear()
    late=arrays['ts']>=VALIDATION_START
    for fname,mask in [('train',~late),('validation',late)]:
        np.savez(OUTPUT / (fname+'.npz'),**{k:v[mask] for k,v in arrays.items()})
        audit[fname] = int(mask.sum())
    summary={'counts':audit,'labels':classes,'map_name_to_official_id':map_ids,
             'validation_start_utc':'2026-11-26T00:00:00Z','sources':json.loads((SOURCE/'coverage.json').read_text())['sha256']}
    (OUTPUT/'encoding.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(audit),flush=True)


if __name__=='__main__':
    build()
