"""Recompute the first-pick forecast p for each played brawler under scaled bracket effects.

Same pool, seed, draws and integration as `First-pick forecast weight/score.py`. Scale 1 is
checked against that study's stored production forecast on every board. Output: boards x 6 x
scales forecast array, NaN rows where production has no supported forecast.
"""
from dataclasses import replace
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Sixth pick"))
from replay import load_engine  # noqa: E402
from bsdraft.engine import late_strength as late, scoring  # noqa: E402
from bsdraft.engine.state import DraftState  # noqa: E402
from bsdraft.constants import PICK_ORDER  # noqa: E402
from common import effects  # noqa: E402

SCALES = (1.0, 0.5, 0.0)


def init(control, cutoff, rank_path):
    global engine, e
    engine = load_engine(control, cutoff)
    e = effects(rank_path)


def sample(b):
    picks = tuple(b["picks"])
    state = DraftState(b["mid"], b["mode"], bans=list(b["bans"]), rank_bracket=b["bracket"],
                       counterpick_risk=True)
    pool = sorted(scoring.enemy_pool_for(state, engine.stats))
    stats = engine.bracket_stats.get(b["bracket"])
    nan = np.full((6, len(SCALES)), np.nan)
    if stats is None or not all(k in pool for k in picks):
        return nan
    bundle = late._current_bundle()
    key = (b["mid"], b["mode"])
    if key not in bundle.maps or b["bracket"] not in late._BRACKETS \
            or not all(k in bundle.ids for k in (*pool, *b["bans"])) \
            or not late._supported(state, pool, stats):
        return nan
    k = late._BRACKETS.index(b["bracket"])
    base = late._model(bundle, bundle.maps[key], k)
    ids = np.array([bundle.ids[x] for x in pool])
    own = base.base[ids]
    turns = list(PICK_ORDER[1:-1])
    rng = np.random.default_rng(43807)
    draws = np.stack([(rng.permutation(late._DRAWS) + rng.random(late._DRAWS)) / late._DRAWS
                      for _ in turns])
    cand = np.array([pool.index(x) for x in picks])
    ally, enemy = base.ally[np.ix_(ids, ids)], base.enemy[np.ix_(ids, ids)]
    first = np.asarray(PICK_ORDER[:-1]) == 0
    out = np.empty((6, len(SCALES)))
    for j, s in enumerate(SCALES):
        model = replace(base, strength=base.strength - (1 - s) * e[k])
        # The reply policy does not depend on strength, but _finish tilts the weights in place.
        paths, weights = late._prefixes(cand, turns, draws, own, own, ally, enemy)
        teams = ids[paths]
        win = late._finish(model, ids, teams[:, first], teams[:, ~first], weights)
        out[:, j] = win.reshape(len(cand), -1).mean(axis=1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("boards", type=Path)
    ap.add_argument("control", type=Path)
    ap.add_argument("rank", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--cutoff-utc", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    boards = json.loads(args.boards.read_bytes())["boards"][:args.limit]
    cutoff = datetime.fromisoformat(args.cutoff_utc).timestamp()
    rows = []
    with get_context("spawn").Pool(args.workers, init, (args.control, cutoff, args.rank)) as pool:
        for i, row in enumerate(pool.imap(sample, boards, chunksize=32), 1):
            rows.append(row)
            if i % 10000 == 0 or i == len(boards):
                print(i, flush=True)
    np.savez_compressed(args.output, p=np.array(rows), scales=SCALES)


if __name__ == "__main__":
    main()
