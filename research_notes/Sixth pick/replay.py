"""Offline sixth-pick comparison. See plan.md for assumptions and limitations."""
import argparse
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from bsdraft.engine import late_strength, scoring, stats_store
from bsdraft.engine.engine import DraftEngine
from bsdraft.engine.state import DraftState
from bsdraft.models.serve import WinProbModel
from load_boards import load_boards

CONTROL = {
    "stats.json.gz": "857c6ecb3df81b4ccfdbed78f9102330a989240e32d3712e114d6ded35fadd0c",
    "stats_archive.json.gz": "8cb1b56b183ffefb2884756102aacaf3f2fe3a1684e4c86cf7f6654372170870",
    "winprob.npz": "b964226bd40be2a4d26bbcbc7564496a390caa54968359d2b9c0b02b2ba877b1",
}
BUNDLE = "67d4aa7ba8f2526c02b6a524c1404d3e914a8167af9fab3e6a52c8719ba0bed8"


def load_engine(control, cutoff):
    for name, digest in CONTROL.items():
        if sha256((control / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Expected frozen {name}")
    stats, brackets = stats_store.merge_stats(
        stats_store.load_stats(control / "stats.json.gz"),
        stats_store.load_stats(control / "stats_archive.json.gz"),
    )
    model = WinProbModel(control / "winprob.npz", validate_current_era=True)
    with np.load(model.path, allow_pickle=False) as f:
        end = json.loads(f["_analysis"].item())["end_ts"]
    if not model.available or not model.supports_partial or max(end, stats.ts_max) > cutoff:
        raise ValueError("Missing or overlapping control")
    if not late_strength.bundle_ready() or late_strength._SHA256 != BUNDLE:
        raise ValueError("Expected the December forecast bundle")
    return DraftEngine(stats, model, brackets)


def replay(engine, board):
    state = DraftState(board.mid, board.mode, list(board.allies), list(board.enemies),
                       list(board.bans), we_pick_first=False, rank_bracket=board.bracket)
    stats = engine.bracket_stats[board.bracket]
    pool = scoring.enemy_pool_for(state, engine.stats)
    inputs = scoring.compute_components(state, pool, stats, engine.model, signals=())
    forecast = late_strength.complete(state, pool, stats)
    supported = forecast is not None
    if not supported:
        forecast = inputs.model
    records = []
    i = pool.index(board.pick)
    for model in (inputs.model, forecast, (inputs.model + forecast) / 2):
        scores = scoring.blend(replace(inputs, model=model), scoring.weights_for(state))
        below = np.count_nonzero(scores < scores[i])
        ties = np.count_nonzero(scores == scores[i]) - 1
        pct = 100 * (below + .5 * ties) / (len(pool) - 1)
        records.append((scores[i], pct, model[i], pool[scores.argmax()]))
    return records, supported, len(pool)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("boards", type=Path)
    p.add_argument("control", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    boards, info = load_boards(args.boards)
    engine = load_engine(args.control, datetime.fromisoformat(info["after_utc"]).timestamp())
    rows, supported, sizes = zip(*(replay(engine, board) for board in boards))
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite score")
    info.update(inputs=CONTROL, bundle=BUNDLE, candidates=sum(sizes), supported=sum(supported))
    np.savez_compressed(args.output, rows=rows, info=json.dumps(info), won=[b.won for b in boards],
                        bracket=[b.bracket for b in boards], mid=[b.mid for b in boards],
                        mode=[b.mode for b in boards])


if __name__ == "__main__":
    main()
