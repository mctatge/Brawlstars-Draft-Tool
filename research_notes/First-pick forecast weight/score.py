"""Score each played brawler as a hypothetical first pick under recorded bans.

Same engine, pool, seed, draws and forecast integration as
`research_notes/Opening map evidence/sample.py`, plus the dormant stats
`exposure` signal for the six played brawlers. Boards whose forecast is
unsupported are kept as all-NaN rows and excluded later: production falls
back to its previous scorer there, so they are outside the tested population.

Columns per played brawler: forecast p, bracket map rate, bracket map games,
global map rate, global map games, exposure.
"""
from datetime import datetime
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Sixth pick"))
from replay import load_engine, BUNDLE, CONTROL  # noqa: E402
from bsdraft.engine import late_strength as late, scoring  # noqa: E402
from bsdraft.engine.state import DraftState  # noqa: E402
from bsdraft.constants import PICK_ORDER  # noqa: E402

COLS = 6


def init(control, cutoff):
    global engine
    engine = load_engine(control, cutoff)


def sample(pair):
    i, b = pair
    picks = tuple(b["picks"])
    state = DraftState(b["mid"], b["mode"], bans=list(b["bans"]), rank_bracket=b["bracket"],
                       counterpick_risk=True)
    pool = sorted(scoring.enemy_pool_for(state, engine.stats))
    stats = engine.bracket_stats.get(b["bracket"])
    if stats is None or not all(k in pool for k in picks):
        return np.full((6, COLS), np.nan)
    bundle = late._current_bundle()
    key = (b["mid"], b["mode"])
    if key not in bundle.maps or b["bracket"] not in late._BRACKETS \
            or not all(k in bundle.ids for k in (*pool, *b["bans"])) \
            or not late._supported(state, pool, stats):
        return np.full((6, COLS), np.nan)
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
    # Dormant stats exposure, exactly as compute_components would compute it in the open group.
    cands = list(picks)
    pi = scoring._pick_likelihood(state, pool, stats, engine.model)
    valid = np.asarray(cands)[:, None] != np.asarray(pool)[None, :]
    x = scoring._exposure(stats, cands, pool, pi, valid)
    local = [stats.brawler_rate(k, b["mid"]) for k in picks]
    glob = [engine.stats.brawler_rate(k, b["mid"]) for k in picks]
    return np.column_stack((p, [r.winrate for r in local], [r.games for r in local],
                            [r.winrate for r in glob], [r.games for r in glob], x))


def read_boards(path, limit=None):
    raw = json.loads(path.read_bytes())
    if sha256(json.dumps(raw["boards"]).encode()).hexdigest() != raw["boards_sha256"]:
        raise ValueError("board checksum mismatch")
    return raw["boards"][:limit], raw.get("source", raw.get("sample"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("boards", type=Path)
    ap.add_argument("control", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--cutoff-utc", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    boards, source = read_boards(args.boards, args.limit)
    cutoff = datetime.fromisoformat(args.cutoff_utc).timestamp()
    rows = []
    with get_context("spawn").Pool(args.workers, init, (args.control, cutoff)) as workers:
        for i, row in enumerate(workers.imap(sample, enumerate(boards), chunksize=32), 1):
            rows.append(row)
            if i % 5000 == 0 or i == len(boards):
                print(i, flush=True)
    info = dict(source=source, controls=CONTROL, bundle=BUNDLE, cutoff_utc=args.cutoff_utc,
                boards_file_sha256=sha256(args.boards.read_bytes()).hexdigest())
    np.savez_compressed(args.output, rows=np.array(rows), info=json.dumps(info),
                        won=[b["first_won"] for b in boards],
                        mid=[b["mid"] for b in boards], rank=[b["bracket"] for b in boards])


if __name__ == "__main__":
    main()
