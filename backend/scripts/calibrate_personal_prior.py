"""Fit `PERSONAL_PRIOR` — how hard a player's own record on a brawler is shrunk toward the meta.

The personal history edge (`engine/scoring.py`, capped by `readiness.HISTORY_CAP`) is the player's
shrunk win rate on a brawler minus the population rate. Its prior strength used to be the
population tables' `stats.PRIOR` (20 pseudo-games), which is a guess about *cells of the meta*, not
about how much one player differs from it. This script measures that instead.

Design — split-half by alternate calendar days, current balance era only:

* Every (player, brawler) record is split into even-day and odd-day halves. One Ranked set's games
  share a matchup (consecutive-game outcomes agree ~60%, not 50%), so a game-level split would leak
  that correlation into both halves; a day split keeps a set together.
* For each candidate prior K, shrink one half's deviation from the population (brawler, map) rate
  by n/(n+K) and score it against the other half's outcomes (squared error, games-weighted,
  symmetrised). The other half's noise is independent, so the minimiser is an unbiased fit.
* The same loss also scores a per-map personal split (the record on this map shrunk toward the
  all-maps record, with its own K_map) to test whether the map level earns its place.
* A bootstrap over players gives the uncertainty on K*.

Losses print relative to "no personal signal" (K = infinity): negative = personal history helps.

    PYTHONPATH=backend python backend/scripts/calibrate_personal_prior.py
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict

from bsdraft.data.balance_eras import current_balance_era
from bsdraft.data.dataset import iter_matches
from bsdraft.engine.personal import PERSONAL_PRIOR

INF = 1e12
K_GRID = (10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 500)
K_MAP_GRID = (20, 50, 100, 300, INF)
DAY = 86400


def load(start_ts: int):
    """(tag, brawler, map, half, won) per player-game, de-duplicated by match_key."""
    seen, obs = set(), []
    for r in iter_matches():
        ts = int(r.get("ts") or 0)
        if ts < start_ts or r.get("a_won") is None:
            continue
        key = r.get("match_key")
        if key in seen:
            continue
        seen.add(key)
        half = (ts // DAY) % 2
        for team, won in ((r["team_a"], r["a_won"]), (r["team_b"], not r["a_won"])):
            for p in team:
                obs.append((p["tag"], p["brawler_id"], r.get("map_id"), half, int(won)))
    return len(seen), obs


def tables(obs):
    pop = defaultdict(lambda: [0, 0])
    for _, b, m, _, w in obs:
        pop[(b, m)][0] += 1
        pop[(b, m)][1] += w
    rate = {k: w / n for k, (n, w) in pop.items()}
    # Per half: [games, sum of (outcome - population rate)] — the deviation the edge estimates.
    allmaps = defaultdict(lambda: [[0, 0.0], [0, 0.0]])
    permap = defaultdict(lambda: [[0, 0.0], [0, 0.0]])
    for t, b, m, h, w in obs:
        x = w - rate[(b, m)]
        a, c = allmaps[(t, b)][h], permap[(t, b, m)][h]
        a[0] += 1
        a[1] += x
        c[0] += 1
        c[1] += x
    return allmaps, permap


def loss(allmaps, permap, k: float, k_map: float = INF, keys=None) -> float:
    """Squared error predicting each map-cell in one half from the other half, both directions."""
    total = 0.0
    for key in (keys if keys is not None else permap):
        t, b, _ = key
        halves = permap[key]
        for src, tgt in ((0, 1), (1, 0)):
            n_t, x_t = halves[tgt]
            if not n_t:
                continue
            n_a, s_a = allmaps[(t, b)][src]
            n_m, s_m = halves[src]
            a_hat = s_a / (n_a + k) if n_a else 0.0
            resid = (s_m - n_m * a_hat) / (n_m + k_map) if n_m else 0.0
            total += n_t * (x_t / n_t - (a_hat + resid)) ** 2
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bootstrap", type=int, default=40, help="player resamples for K* (0 = skip)")
    args = ap.parse_args()

    era = current_balance_era()
    start = era.start_ts if era else 0
    n_matches, obs = load(start)
    allmaps, permap = tables(obs)
    in_both = sum(1 for a, b in allmaps.values() if a[0] and b[0])
    print(f"era {era.id if era else 'all'}: {n_matches:,} matches, {len(allmaps):,} player-brawler "
          f"records, {in_both:,} with games in both halves")

    base = loss(allmaps, permap, INF)
    print("\nall-maps record only (current design)   loss vs no personal signal")
    for k in K_GRID:
        mark = "  <- PERSONAL_PRIOR" if k == PERSONAL_PRIOR else ""
        print(f"  K={k:>4}   {loss(allmaps, permap, k) - base:+9.2f}{mark}")

    print("\nadding a per-map split (K_map = map-level prior; inf = no split)")
    print("  " + " " * 8 + "".join(f"{'inf' if km >= INF else int(km):>10}" for km in K_MAP_GRID))
    for k in (20, 40, 60):
        row = "".join(f"{loss(allmaps, permap, k, km) - base:+10.2f}" for km in K_MAP_GRID)
        print(f"  K={k:>4} {row}")

    if args.bootstrap:
        # Only records with games in both halves depend on K; the rest add a constant to every K.
        by_tag = defaultdict(list)
        for key in permap:
            a = allmaps[key[:2]]
            if a[0][0] and a[1][0]:
                by_tag[key[0]].append(key)
        tags = list(by_tag)
        rng = random.Random(0)
        picks = []
        for _ in range(args.bootstrap):
            keys = [key for t in rng.choices(tags, k=len(tags)) for key in by_tag[t]]
            picks.append(min(K_GRID, key=lambda k: loss(allmaps, permap, k, keys=keys)))
        picks.sort()
        q = lambda f: picks[min(len(picks) - 1, int(f * len(picks)))]
        print(f"\nbootstrap K* over players (5/50/95%): {q(0.05)} / {q(0.5)} / {q(0.95)}")


if __name__ == "__main__":
    main()
