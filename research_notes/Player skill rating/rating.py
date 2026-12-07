"""Online two-team skill rating (Weng & Lin 2011 Bradley-Terry full pairing), strictly time-ordered.

    python rating.py matches_compact.npz OUT.npz --beta 4.1667 --tau-day 0.0

Input is the ts-sorted compact array file from load_all.py (one row per match, six slots: team A
0-2, team B 3-5). For every match the PRE-game state is recorded before the result updates anyone:

  p        P(team A wins) from the rating                        (n,)    float32
  mu       each slot's mean before the match                     (n, 6)  float32
  sigma    each slot's sd before the match                       (n, 6)  float32
  nprior   each slot's count of earlier rated matches            (n, 6)  int32

See DESIGN.md for the model, the windows and the gate.
"""
import argparse
import math
from array import array

import numpy as np

MU0, SIGMA0 = 25.0, 25.0 / 3.0
TAU_GAME = 25.0 / 300.0      # per-match uncertainty floor growth (OpenSkill default)
KAPPA = 1e-4
DAY = 86400
CHUNK = 200_000


def run(path: str, out: str, beta: float, tau_day: float) -> None:
    d = np.load(path)
    ts, won, player = d["ts"], d["won"], d["player"]
    n = len(ts)
    n_players = int(player.max()) + 1
    mu = array("d", [MU0]) * n_players
    s2 = array("d", [SIGMA0 ** 2]) * n_players
    last = array("q", [-1]) * n_players
    cnt = array("l", [0]) * n_players

    p_out = np.empty(n, dtype=np.float32)
    mu_out = np.empty((n, 6), dtype=np.float32)
    sd_out = np.empty((n, 6), dtype=np.float32)
    np_out = np.empty((n, 6), dtype=np.int32)

    s2_cap = SIGMA0 ** 2
    two_b2 = 2.0 * beta * beta
    tg2 = TAU_GAME ** 2
    td2 = tau_day ** 2
    for start in range(0, n, CHUNK):
        stop = min(n, start + CHUNK)
        P = player[start:stop].tolist()
        T = ts[start:stop].tolist()
        Wn = won[start:stop].tolist()
        pc = np.empty(stop - start)
        mc = np.empty((stop - start, 6))
        sc = np.empty((stop - start, 6))
        nc = np.empty((stop - start, 6), dtype=np.int64)
        for k in range(stop - start):
            ids = P[k]
            t = T[k]
            # 1) dynamics: inactivity + per-game drift, capped at the prior variance
            for j in range(6):
                i = ids[j]
                v = s2[i] + tg2
                if td2 and last[i] >= 0:
                    v += td2 * ((t - last[i]) / DAY)
                s2[i] = v if v < s2_cap else s2_cap
            # 2) pre-game state
            m = [mu[i] for i in ids]
            v = [s2[i] for i in ids]
            ma, mb = m[0] + m[1] + m[2], m[3] + m[4] + m[5]
            va, vb = v[0] + v[1] + v[2], v[3] + v[4] + v[5]
            c = math.sqrt(va + vb + two_b2)
            pa = 1.0 / (1.0 + math.exp((mb - ma) / c))
            pc[k] = pa
            mc[k] = m
            sc[k] = v
            nc[k] = [cnt[i] for i in ids]
            # 3) update
            sa = 1.0 if Wn[k] else 0.0
            pb = 1.0 - pa
            om_a = va / c * (sa - pa)
            om_b = vb / c * ((1.0 - sa) - pb)
            de_a = (math.sqrt(va) / c) * va / (c * c) * pa * pb
            de_b = (math.sqrt(vb) / c) * vb / (c * c) * pa * pb
            for j in range(6):
                i = ids[j]
                if j < 3:
                    vt, om, de = va, om_a, de_a
                else:
                    vt, om, de = vb, om_b, de_b
                share = v[j] / vt
                mu[i] = m[j] + share * om
                f = 1.0 - share * de
                s2[i] = v[j] * (f if f > KAPPA else KAPPA)
                last[i] = t
                cnt[i] += 1
        p_out[start:stop] = pc
        mu_out[start:stop] = mc
        sd_out[start:stop] = np.sqrt(sc)
        np_out[start:stop] = nc
    np.savez(out, p=p_out, mu=mu_out, sigma=sd_out, nprior=np_out,
             beta=beta, tau_day=tau_day, tau_game=TAU_GAME)
    print(f"done beta={beta} tau_day={tau_day}: {n:,} matches, {n_players:,} players")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--beta", type=float, default=25.0 / 6.0)
    ap.add_argument("--tau-day", type=float, default=0.0)
    a = ap.parse_args()
    run(a.src, a.out, a.beta, a.tau_day)
