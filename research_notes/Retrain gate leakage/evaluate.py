"""Score the reproduced chain (A->B->C), the archive model f746 and the live model on common holdouts.

usage: evaluate.py DS.npz EXPDIR F746.npz LIVE.npz TA TB TC
"""
import sys, json, numpy as np, torch
from pathlib import Path
from sklearn.metrics import log_loss, roc_auc_score
# The reproduction ran the PRE-FIX trainer (random-permutation split, in-period gate):
#   git show 3656e0a:backend/scripts/train.py > /tmp/old_trainer/train.py
#   TRAINER_DIR=/tmp/old_trainer ...
import os  # noqa: E402
sys.path.insert(0, os.environ.get("TRAINER_DIR", "backend/scripts"))
import train
from bsdraft.models.winprob import ModelConfig, WinProbNet

ds_path, exp, f746, live = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
TA, TB, TC = (int(x) for x in sys.argv[5:8])
LIVE_END, PREV_END = 1797813109, 1797744646
z = np.load(ds_path, allow_pickle=False)
ta, tb, mp, mo, y, ts = (z[k] for k in ("team_a", "team_b", "map_idx", "mode_idx", "y", "ts"))
N = len(y)

def pt_probs(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**{k: v for k, v in ck["config"].items() if k in ModelConfig.__dataclass_fields__})
    m = WinProbNet(cfg); m.load_state_dict(ck["state_dict"]); m.eval()
    with torch.no_grad():
        out = []
        for s in range(0, N, 200_000):
            sl = slice(s, s + 200_000)
            out.append(torch.sigmoid(m(torch.tensor(ta[sl]), torch.tensor(tb[sl]),
                                       torch.tensor(mp[sl]), torch.tensor(mo[sl]))).numpy())
    return np.concatenate(out).astype(np.float64)

P = {name: pt_probs(exp / name / "winprob.pt") for name in ("A", "B", "C")}
P["f746"] = train._served_probs(f746, ta, tb, mp, mo)
P["live"] = train._served_probs(live, ta, tb, mp, mo)
eps = 1e-12
def row_ll(p): p = np.clip(p, eps, 1 - eps); return -(y * np.log(p) + (1 - y) * np.log(1 - p))
LL = {k: row_ll(v) for k, v in P.items()}

def split(cut, seed=0, val_frac=0.15):
    g = np.flatnonzero(ts <= cut)
    np.random.seed(seed)
    perm = np.random.permutation(len(g))
    nv = int(len(g) * val_frac)
    return g[perm[nv:]], g[perm[:nv]]        # train, val (global row indices)

def boot_ci(d, B=2000, seed=1):
    rng = np.random.default_rng(seed); n = len(d)
    m = np.array([d[rng.integers(0, n, n)].mean() for _ in range(B)])
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

res = {}
def report(tag, sel, models, ref=None):
    out = {"n": int(sel.sum()) if sel.dtype == bool else int(len(sel))}
    for k in models:
        out[k] = {"logloss": float(LL[k][sel].mean()), "auc": float(roc_auc_score(y[sel], P[k][sel]))}
    if ref:
        for k in models:
            if k != ref:
                out[k]["delta_vs_" + ref] = boot_ci(LL[k][sel] - LL[ref][sel])
    res[tag] = out
    print(f"\n== {tag} (n={out['n']:,})")
    for k in models:
        d = out[k].get("delta_vs_" + ref) if ref else None
        ds_ = f"  d vs {ref} {d[0]:+.4f} [{d[1]:+.4f},{d[2]:+.4f}]" if d else ""
        print(f"  {k:<5} logloss {out[k]['logloss']:.4f}  AUC {out[k]['auc']:.4f}{ds_}")

# 1. Gate view, reproduced: each successor's own val split, incumbent scored on the same rows.
for inc, cand, cut_inc, cut_cand in (("A", "B", TA, TB), ("B", "C", TB, TC)):
    inc_tr, inc_va = split(cut_inc)
    _, cand_va = split(cut_cand)
    in_tr = np.isin(cand_va, inc_tr)
    report(f"gate view {inc}->{cand}: {cand}'s val split", cand_va, [inc, cand], ref=inc)
    res[f"gate view {inc}->{cand}: {cand}'s val split"]["incumbent_in_sample_frac"] = float(in_tr.mean())
    print(f"  share of {cand}'s val rows that {inc} trained on: {in_tr.mean():.3f}")
    report(f"  ...rows {inc} trained on", cand_va[in_tr], [inc, cand], ref=inc)
    report(f"  ...rows {inc} never trained on", cand_va[~in_tr], [inc, cand], ref=inc)

# 2. Common fresh holdout: games after C's cutoff — no chain model and not f746 trained on them.
H = ts > TC
report(f"fresh holdout ts > {TC}", H, ["A", "B", "C", "f746"], ref="f746")
report(f"fresh holdout ts > {TC}, chain only", H, ["A", "B", "C"], ref="A")
# 3. Games after the replaced 72d3ad00's end_ts, and after the current live model's end_ts.
report(f"ts > {PREV_END}", ts > PREV_END, ["C", "f746"], ref="f746")
report(f"ts > {LIVE_END} (fresh for live)", ts > LIVE_END, ["live", "C", "f746"], ref="f746")
json.dump(res, open(exp / "results.json", "w"), indent=1)
