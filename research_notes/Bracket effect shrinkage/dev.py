"""Development only (blocks 1-28, Dec 11-15): do the bracket effects replicate, and does
shrinking them by support improve log loss? Nothing here reads a holdout block."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar, minimize

from bsdraft.engine import late_strength as late
from common import DEV_BLOCKS, effects, lobby_terms, rank_forward, support

inputs, rank_path = Path(sys.argv[1]), Path(sys.argv[2])
raw = rank_forward(inputs / "rank_forward.json")
dev = raw["boards"][:raw["sample"]["blocks"][DEV_BLOCKS]["cumulative_lobbies"]]
bundle = late._load(late._PATH, late._SHA256)
e = effects(rank_path)
counts = {"Mythic": 30584, "Legendary": 37395, "Masters": 7111}   # rank_strength training lobbies
n = support(bundle, counts)
z, k, a, o, won = lobby_terms(bundle, dev, e)
y = won.astype(float)


def ll(logit):
    return float(np.mean(np.logaddexp(0, logit) - y * logit))


def delta(table):
    return table[k[:, None], a].sum(1) - table[k[:, None], o].sum(1)


out = dict(lobbies=len(y), log_loss=dict(no_effect=ll(z), full_effect=ll(z + delta(e))))
# Calibration slope of the whole effect, then separately for low- and high-support brawlers.
slope = minimize_scalar(lambda s: ll(z + s * delta(e)), bounds=(-2, 3), method="bounded")
out["slope_all"] = dict(slope=slope.x, log_loss=slope.fun)
for cut in (300, 1000, 3000):
    lo, hi = delta(np.where(n < cut, e, 0)), delta(np.where(n >= cut, e, 0))
    fit = minimize(lambda s: ll(z + s[0] * lo + s[1] * hi), [1, 1])
    out[f"slopes_cut_{cut}"] = dict(low=fit.x[0], high=fit.x[1], log_loss=fit.fun,
                                    low_cells=int((n < cut).sum()))
out["scale"] = {str(s): ll(z + s * delta(e)) for s in (0, .25, .5, .75, 1)}
out["usage_shrink"] = {str(K): ll(z + delta(e * n / (n + K))) for K in (0, 100, 300, 1000, 3000, 10000)}
for name, mask in (("Mythic", k == 0), ("Legendary", k == 1), ("Masters", k == 2)):
    yy, zz, dd = y[mask], z[mask], delta(e)[mask]
    f = lambda s: float(np.mean(np.logaddexp(0, zz + s * dd) - yy * (zz + s * dd)))
    out[f"slope_{name}"] = dict(lobbies=int(mask.sum()), slope=minimize_scalar(f, bounds=(-2, 3), method="bounded").x)
print(json.dumps(out, indent=1))
