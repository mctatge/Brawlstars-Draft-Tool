"""Replay the production opener for every played brawler under recorded bans."""
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
import argparse
import sys
import json

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Sixth pick"))
from load_boards import load_boards
from replay import load_engine, BUNDLE, CONTROL
from bsdraft.engine import late_strength as late, scoring
from bsdraft.engine.state import DraftState
from bsdraft.constants import PICK_ORDER


def init(control, cutoff):
    global engine
    engine = load_engine(control, cutoff)


def sample(pair):
    i, b = pair
    state = DraftState(b.mid, b.mode, bans=list(b.bans), rank_bracket=b.bracket,
                       counterpick_risk=True)
    pool = sorted(scoring.enemy_pool_for(state, engine.stats))
    stats = engine.bracket_stats[b.bracket]
    bundle = late._current_bundle()
    model = late._model(bundle, bundle.maps[(b.mid, b.mode)], late._BRACKETS.index(b.bracket))
    assert late._supported(state, pool, stats)
    ids = np.array([bundle.ids[k] for k in pool])
    own = model.base[ids]
    turns = list(PICK_ORDER[1:-1])
    rng = np.random.default_rng(43807)
    draws = np.stack([(rng.permutation(late._DRAWS) + rng.random(late._DRAWS)) / late._DRAWS
                      for _ in turns])
    # Same pool, seed, draws and sixth-pick integration as late._early.
    # Only allocate the six candidate rows needed by this study.
    cand = np.array([pool.index(k) for k in b.picks])
    paths, weights = late._prefixes(cand, turns, draws, own, own,
                                    model.ally[np.ix_(ids, ids)], model.enemy[np.ix_(ids, ids)])
    teams = ids[paths]
    first = np.asarray(PICK_ORDER[:-1]) == 0
    win = late._finish(model, ids, teams[:, first], teams[:, ~first], weights)
    p = win.reshape(len(cand), -1).mean(axis=1)
    if i % 500 == 0:
        np.testing.assert_allclose(p, late.project(state, pool, stats)[cand], atol=1e-14, rtol=0)
    local = [stats.brawler_rate(k, b.mid) for k in b.picks]
    return np.column_stack((p, [r.winrate for r in local], [r.games for r in local],
                            [engine.stats.brawler_rate(k, b.mid).winrate for k in b.picks],
                            [engine.stats.brawler_rate(k, b.mid).games for k in b.picks]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("boards", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    boards, info = load_boards(args.boards)
    info.update(controls=CONTROL, bundle=BUNDLE)
    cutoff = datetime.fromisoformat(info["after_utc"]).timestamp()
    rows = []
    with get_context("spawn").Pool(args.workers, init, (args.control, cutoff)) as workers:
        for i, row in enumerate(workers.imap(sample, enumerate(boards), chunksize=48), 1):
            rows.append(row)
            if i % 2500 == 0 or i == len(boards):
                print(i, flush=True)
            if i in (7500, len(boards)):
                np.savez_compressed(args.output, rows=rows, info=json.dumps(info),
                                    won=[b.first_won for b in boards[:i]],
                                    mid=[b.mid for b in boards[:i]],
                                    rank=[b.bracket for b in boards[:i]])


if __name__ == "__main__":
    main()
