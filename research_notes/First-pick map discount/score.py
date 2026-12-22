"""Score each played brawler as a hypothetical first pick under the shipped (halved-offset) pack.

Columns per played brawler: forecast p, bracket map rate r, bracket weighted map games n.
Same pool, seed, draws and integration as production (`late_strength.project`), checked against
it every 500th board. Unsupported boards are all-NaN rows. Works on any slice of the rank-forward
boards; which slice is development and which is holdout is decided by the caller.
"""
from datetime import datetime
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
import argparse
import json

import numpy as np

from bsdraft.constants import PICK_ORDER
from bsdraft.engine import late_strength as late, scoring, stats_store
from bsdraft.engine.engine import DraftEngine
from bsdraft.engine.state import DraftState
from bsdraft.models.serve import WinProbModel

CONTROL = {
    "stats.json.gz": "857c6ecb3df81b4ccfdbed78f9102330a989240e32d3712e114d6ded35fadd0c",
    "stats_archive.json.gz": "8cb1b56b183ffefb2884756102aacaf3f2fe3a1684e4c86cf7f6654372170870",
    "winprob.npz": "b964226bd40be2a4d26bbcbc7564496a390caa54968359d2b9c0b02b2ba877b1",
}
BUNDLE = "939c28e8935d3c3564033bfedd423ea0faf196da73173f82eecfa81a0c85d7f7"   # shipped in #103
RANK_FORWARD_SHA256 = "11bab8199cdbf0fe1e5bd5a38867848fc6358b696581f74f217003e2f805f830"


def init(control, cutoff):
    global engine
    for name, digest in CONTROL.items():
        if sha256((control / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Expected frozen {name}")
    stats, brackets = stats_store.merge_stats(
        stats_store.load_stats(control / "stats.json.gz"),
        stats_store.load_stats(control / "stats_archive.json.gz"))
    model = WinProbModel(control / "winprob.npz", validate_current_era=True)
    if stats.ts_max > cutoff or not late.bundle_ready() or late._SHA256 != BUNDLE:
        raise ValueError("Overlapping control or unexpected forecast pack")
    engine = DraftEngine(stats, model, brackets)


def sample(pair):
    i, b = pair
    picks = tuple(b["picks"])
    state = DraftState(b["mid"], b["mode"], bans=list(b["bans"]), rank_bracket=b["bracket"],
                       counterpick_risk=True)
    pool = sorted(scoring.enemy_pool_for(state, engine.stats))
    stats = engine.bracket_stats.get(b["bracket"])
    nan = np.full((6, 3), np.nan)
    if stats is None or not all(k in pool for k in picks):
        return nan
    bundle = late._current_bundle()
    key = (b["mid"], b["mode"])
    if key not in bundle.maps or b["bracket"] not in late._BRACKETS \
            or not all(k in bundle.ids for k in (*pool, *b["bans"])) \
            or not late._supported(state, pool, stats):
        return nan
    model = late._model(bundle, bundle.maps[key], late._BRACKETS.index(b["bracket"]))
    ids = np.array([bundle.ids[k] for k in pool])
    own = model.base[ids]
    turns = list(PICK_ORDER[1:-1])
    rng = np.random.default_rng(43807)
    draws = np.stack([(rng.permutation(late._DRAWS) + rng.random(late._DRAWS)) / late._DRAWS
                      for _ in turns])
    cand = np.array([pool.index(k) for k in picks])
    paths, weights = late._prefixes(cand, turns, draws, own, own,
                                    model.ally[np.ix_(ids, ids)], model.enemy[np.ix_(ids, ids)])
    teams = ids[paths]
    first = np.asarray(PICK_ORDER[:-1]) == 0
    win = late._finish(model, ids, teams[:, first], teams[:, ~first], weights)
    p = win.reshape(len(cand), -1).mean(axis=1)
    if i % 500 == 0:
        np.testing.assert_allclose(p, late.project(state, pool, stats)[cand], atol=1e-14, rtol=0)
    local = [stats.brawler_rate(k, b["mid"]) for k in picks]
    return np.column_stack((p, [r.winrate for r in local], [r.games for r in local]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rank_forward", type=Path)
    ap.add_argument("control", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--blocks", nargs=2, type=int, required=True, metavar=("FIRST", "LAST"))
    ap.add_argument("--cutoff-utc", required=True)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    data = args.rank_forward.read_bytes()
    if sha256(data).hexdigest() != RANK_FORWARD_SHA256:
        raise ValueError("unexpected rank_forward.json")
    raw = json.loads(data)
    blocks = raw["sample"]["blocks"]
    first, last = args.blocks
    start = blocks[first - 2]["cumulative_lobbies"] if first > 1 else 0
    boards = raw["boards"][start:blocks[last - 1]["cumulative_lobbies"]]
    cutoff = datetime.fromisoformat(args.cutoff_utc).timestamp()
    rows = []
    with get_context("spawn").Pool(args.workers, init, (args.control, cutoff)) as workers:
        for i, row in enumerate(workers.imap(sample, enumerate(boards), chunksize=32), 1):
            rows.append(row)
            if i % 10000 == 0 or i == len(boards):
                print(i, flush=True)
    np.savez_compressed(args.output, rows=np.array(rows), won=[b["first_won"] for b in boards],
                        mid=[b["mid"] for b in boards], rank=[b["bracket"] for b in boards],
                        blocks=[first, last], through_utc=blocks[last - 1]["through_utc"])


if __name__ == "__main__":
    main()
