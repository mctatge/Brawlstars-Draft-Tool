"""Run backend/scripts/train.py unchanged on the cached current-era snapshot cut at ts <= CUT.

usage: train_cut.py DS.npz CUT_TS OUTDIR -- <train.py args>
Artifacts (winprob.pt, metrics.json, charts) go to OUTDIR, never into the repo.
"""
import sys, runpy, numpy as np
from pathlib import Path
ds_path, cut, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
rest = sys.argv[sys.argv.index("--") + 1:]
out.mkdir(parents=True, exist_ok=True)
# The reproduction ran the PRE-FIX trainer (random-permutation split, in-period gate):
#   git show 3656e0a:backend/scripts/train.py > /tmp/old_trainer/train.py
#   TRAINER_DIR=/tmp/old_trainer ...
import os  # noqa: E402
sys.path.insert(0, os.environ.get("TRAINER_DIR", "backend/scripts"))
import train  # noqa: E402
from bsdraft.data import dataset as D  # noqa: E402

z = np.load(ds_path, allow_pickle=False)
keep = z["ts"] <= cut
def build_dataset(path=None, ranked_maps_only=True, min_ts=0):
    k = keep & (z["ts"] >= min_ts)
    return D.Dataset(team_a=z["team_a"][k], team_b=z["team_b"][k], map_idx=z["map_idx"][k],
                     mode_idx=z["mode_idx"][k], y=z["y"][k], ts=z["ts"][k],
                     queue_type=z["queue_type"][k].astype(object))
train.D.build_dataset = build_dataset
train.PROCESSED_DIR = out
train.DOCS = out
sys.argv = ["train.py", *rest]
train.main()
