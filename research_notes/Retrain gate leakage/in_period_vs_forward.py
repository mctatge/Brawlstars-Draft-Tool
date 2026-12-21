"""One crawler model vs the archive model f746: on its own (random, in-period) val rows, and on
the games played after its training cutoff.

    TRAINER_DIR=/tmp/old_trainer PYTHONPATH=backend python in_period_vs_forward.py \
        DS.npz MODEL_DIR/winprob.pt F746.npz CUT_TS
"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.environ.get("TRAINER_DIR", "backend/scripts"))
import train
from bsdraft.models.winprob import ModelConfig, WinProbNet
z=np.load(sys.argv[1]); ta,tb,mp,mo,y,ts=(z[k] for k in ("team_a","team_b","map_idx","mode_idx","y","ts"))
TC=int(sys.argv[4]); F746_END=1795668913
g=np.flatnonzero(ts<=TC); np.random.seed(0); perm=np.random.permutation(len(g)); va=g[perm[:int(len(g)*0.15)]]
va=va[ts[va]>F746_END]
ck=torch.load(sys.argv[2],map_location="cpu",weights_only=True)
m=WinProbNet(ModelConfig(**{k:v for k,v in ck["config"].items() if k in ModelConfig.__dataclass_fields__})); m.load_state_dict(ck["state_dict"]); m.eval()
idx=np.concatenate([va, np.flatnonzero(ts>TC)])
with torch.no_grad(): pc=torch.sigmoid(m(*(torch.tensor(a[idx]) for a in (ta,tb,mp,mo)))).numpy().astype(float)
pf=train._served_probs(sys.argv[3],ta[idx],tb[idx],mp[idx],mo[idx])
ll=lambda p,yy: -(yy*np.log(p)+(1-yy)*np.log(1-p))
d=ll(pc,y[idx])-ll(pf,y[idx]); tt=ts[idx]
def rep(name,sel):
    x=d[sel]; rng=np.random.default_rng(1); bs=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(1000)]
    print(f"{name:<44} n={sel.sum():>7,}  C - f746 logloss {x.mean():+.4f} [{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}]")
inval=np.arange(len(idx))<len(va)
rep("C's own val rows after f746 cutoff (in-period)", inval)
for lo,hi in ((F746_END,TC-14*86400),(TC-14*86400,TC-7*86400),(TC-7*86400,TC-2*86400),(TC-2*86400,TC)):
    rep(f"  in-period val, ts in ({lo},{hi}]", inval&(tt>lo)&(tt<=hi))
rep("forward: ts > TC", ~inval)
rep("  forward, first 24h", (~inval)&(tt<=TC+86400))
rep("  forward, after 24h", (~inval)&(tt>TC+86400))
