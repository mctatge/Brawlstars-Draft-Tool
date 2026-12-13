"""Replay all legal picks in a systematic subsample of the later lobbies."""
from multiprocessing import get_context
from datetime import datetime
from pathlib import Path
import argparse

import numpy as np

import sample
from sample import load_boards, scoring, DraftState


def pool(b):
    state = DraftState(b.mid, b.mode, bans=list(b.bans), rank_bracket=b.bracket,
                       counterpick_risk=True)
    engine = sample.engine
    ids = scoring.enemy_pool_for(state, engine.stats)
    stats = engine.bracket_stats[b.bracket]
    comp = scoring.compute_components(state, ids, stats, engine.model, signals=())
    rows = np.zeros((len(ids), 5))
    rows[:, 0] = comp.model
    rows[:, 1] = comp.map
    rows[:, 2] = [stats.brawler_rate(i, b.mid).games for i in ids]
    rows[:, 3] = ids
    rows[:, 4] = [b.picks.index(i) + 1 if i in b.picks else 0 for i in ids]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("boards", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    boards, info = load_boards(args.boards)
    cutoff = datetime.fromisoformat(info["after_utc"]).timestamp()
    idx = np.arange(7500, len(boards), 20)
    with get_context("spawn").Pool(args.workers, sample.init, (args.control, cutoff)) as workers:
        pools = workers.map(pool, [boards[i] for i in idx], chunksize=4)
    np.savez_compressed(args.output, idx=idx, pools=np.concatenate(pools), sizes=list(map(len, pools)))


if __name__ == "__main__":
    main()
