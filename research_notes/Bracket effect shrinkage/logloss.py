"""Holdout full-lineup log loss for the frozen arms (DESIGN.md, metric 1)."""
import json
import sys
from pathlib import Path

import numpy as np

from bsdraft.engine import late_strength as late
from common import effects, lobby_terms, support

ARMS = ("P", "H", "Z", "U")
BOOT, SEED = 10_000, 43807
COUNTS = {"Mythic": 30584, "Legendary": 37395, "Masters": 7111}


def main(boards_path, rank_path):
    raw = json.loads(Path(boards_path).read_bytes())
    bundle = late._load(late._PATH, late._SHA256)
    e = effects(Path(rank_path))
    n = support(bundle, COUNTS)
    z, k, a, o, won = lobby_terms(bundle, raw["boards"], e)
    y = won.astype(float)
    tables = (e, .5 * e, 0 * e, e * n / (n + 3000))
    logits = np.stack([z + t[k[:, None], a].sum(1) - t[k[:, None], o].sum(1) for t in tables], 1)
    loss = np.logaddexp(0, logits) - y[:, None] * logits            # lobbies x arms
    rng = np.random.default_rng(SEED)

    def summarize(l):
        d = l - l[:, :1]
        reps = np.empty((BOOT, len(ARMS)))
        for j in range(0, BOOT, 200):
            sel = rng.integers(0, len(l), size=(200, len(l)))
            reps[j:j + 200] = d[sel].mean(1)
        lo, hi = np.percentile(reps, [2.5, 97.5], axis=0)
        return {arm: dict(log_loss=float(m), delta_vs_P=float(dd), ci95=[float(x), float(h)])
                for arm, m, dd, x, h in zip(ARMS, l.mean(0), d.mean(0), lo, hi)}

    out = dict(boards=len(raw["boards"]), scored=len(y), boards_sha256=raw["boards_sha256"],
               all=summarize(loss),
               by_rank={late._BRACKETS[i]: dict(lobbies=int((k == i).sum()), **summarize(loss[k == i]))
                        for i in range(3)})
    h = out["all"]["H"]
    out["gate_log_loss"] = dict(rule="H - P 95% upper bound < 0", upper_bound=h["ci95"][1],
                                passed=bool(h["ci95"][1] < 0))
    return out


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:3]), indent=1, allow_nan=False))
