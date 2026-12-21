"""Snapshot the current-era dataset into an npz (run once; every other script reads it).

    PYTHONPATH=backend python "research_notes/Retrain gate leakage/cache_dataset.py" \
        data/raw/matches.jsonl /tmp/gate/ds.npz
"""
import sys, numpy as np
from pathlib import Path
from bsdraft.data import dataset as D
from bsdraft.data.balance_eras import current_balance_era
era = current_balance_era()
src = Path(sys.argv[1])
ds = D.build_dataset(path=src, min_ts=era.start_ts)
out = Path(sys.argv[2])
np.savez(out, team_a=ds.team_a, team_b=ds.team_b, map_idx=ds.map_idx, mode_idx=ds.mode_idx,
         y=ds.y, ts=ds.ts, queue_type=ds.queue_type.astype(str))
ts = np.sort(ds.ts)
print("era", era.id, era.start_ts, "n", len(ds), "max_ts", ts[-1])
for k in (1797744646, 1797813109):
    print(f"ts>{k}: {(ds.ts > k).sum()}")
for q in (0.80, 0.85, 0.90, 0.93, 0.95, 0.97):
    print(q, int(ts[int(q*len(ts))]))
