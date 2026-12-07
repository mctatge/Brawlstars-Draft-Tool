"""Fresh-holdout re-test of the reply-aware open-seat weights (PR #63, reverted in #64).

Reuses the 2026-12-02 board-level harness in ``research_notes/Archive-fed signals/`` unchanged
(``dq_boards`` boards and stats arms, ``dq_states.evaluate_board`` scoring, the Post-fix
``evaluate.compare`` paired lobby bootstrap). Only the data window and the arms differ; see
DESIGN.md for the pre-registered gate.

    PYTHONPATH=backend python "research_notes/Reply-aware retest/retest.py" build
    PYTHONPATH=backend python "research_notes/Reply-aware retest/retest.py" score --workers 4

``build`` writes the sampled boards and the stats payload; ``score`` scores them once and
refuses if results already exist.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[1]
HARNESS = WORKTREE / "research_notes" / "Archive-fed signals"
sys.path.insert(0, str(HARNESS))
sys.path.insert(0, str(WORKTREE / "backend"))

import dq_boards as B            # noqa: E402
import dq_states as Q            # noqa: E402
import eval_draft_quality as E   # noqa: E402
from bsdraft.engine import scoring as S   # noqa: E402

MAIN = B.MAIN
DATA = MAIN / "data" / "processed" / "reply-aware-retest"
ERA_RAW = DATA / "inputs" / "era_raw.jsonl"           # grep of data/raw/matches.jsonl, ts >= 11-11
ARCHIVE_STATS = MAIN / "data" / "processed" / "archive-signals" / "inputs" / "stats_archive_full.json.gz"
MODEL_PATH = MAIN / "data" / "processed" / "winprob.npz"

T0 = 1796169600                  # 2026-12-02 00:00Z: after every 12-02 holdout game (last 12-01 22:31Z)
T1 = 1796601600                  # 2026-12-07 00:00Z: fixed end of the fresh window
SAMPLE_N = 12_000                # snake boards scored (pre-registered v2; DESIGN.md)
SAMPLE_SALT = "reply-aware-retest-2026-12-06"
BOOT_REPS = 1000

# PR #63's engine/stage_weights.json "open" group, verbatim. "last" absent -> DEFAULT_WEIGHTS.
W63 = {"open": {"map": 0.052, "model": 0.435, "counter": 0.0, "synergy": 0.173, "role": 0.113,
                "exposure": 0.092, "response": 0.135}}

B.MODEL_PATH = MODEL_PATH
B.ARCHIVE_STATS = ARCHIVE_STATS
B.Arms.__init__.__defaults__ = (ARCHIVE_STATS,)


def _recentring_compute_components():
    """PR #63 re-centred exposure/response per board (median candidate = 0.5) before blending.
    Patch compute_components so arm c scores exactly as #63 served. Arms b/d/e never read the
    stage signals, so the patch cannot touch them."""
    orig = S.compute_components

    def patched(*args, **kwargs):
        comps = orig(*args, **kwargs)
        if kwargs.get("signals"):
            for name in S.STAGE_SIGNALS:
                arr = getattr(comps, name)
                live = ~np.isnan(arr)
                if live.any():
                    setattr(comps, name, arr - float(np.median(arr[live])) + 0.5)
        return comps

    S.compute_components = patched


def _init_worker(payload_path, model_path, weights_c):
    B.MODEL_PATH = Path(model_path)
    B.ARCHIVE_STATS = ARCHIVE_STATS
    B.Arms.__init__.__defaults__ = (ARCHIVE_STATS,)
    _recentring_compute_components()
    E._init_worker(payload_path, model_path, weights_c, None, None)


def sha256_file(p: Path) -> str:
    return B.sha256_file(p)


# --- build -----------------------------------------------------------------------------------

def read_era():
    rows, keys = [], set()
    with open(ERA_RAW) as f:
        for line in f:
            r = json.loads(line)
            if r["ts"] < B.ERA_START or r["ts"] > T1:
                continue
            if r["match_key"] in keys:
                raise ValueError(f"duplicate match_key {r['match_key']}")
            keys.add(r["match_key"])
            rows.append(B._slim(r))
    return rows


def phase_build(args):
    out = DATA / "build"
    if (out / "boards.jsonl").exists():
        raise SystemExit(f"REFUSED: {out}/boards.jsonl exists")
    out.mkdir(parents=True, exist_ok=True)
    bh = B.load_module("build_holdout", B.BUILD_HOLDOUT)
    era = read_era()
    audit = Counter(era_rows=len(era))

    # lobbies already used by the 12-02 fit or test (any game in (FIT0, T0]) never enter the test
    seen = {B.lobby_of(r, bh) for r in era
            if B.FIT0 < r["ts"] <= T0 and len({p["tag"] for p in r["team_a"] + r["team_b"]}) == 6}
    rows, raw_by_key = [], {}
    for raw in era:
        if not (T0 < raw["ts"] <= T1):
            continue
        audit["fresh_window_rows"] += 1
        if raw["a_won"] is None:
            audit["fresh_rows_undecided"] += 1
            continue
        if len({p["tag"] for p in raw["team_a"] + raw["team_b"]}) != 6:
            audit["fresh_rows_not_six_tags"] += 1
            continue
        row, _b, _m = bh.prepare(raw)
        if row["lobby_id"] in seen:
            audit["fresh_rows_lobby_seen_before_T0"] += 1
            continue
        rows.append(row)
        raw_by_key[raw["match_key"]] = raw
    audit["fresh_rows_used"] = len(rows)
    boards = B._group_boards("fresh", rows, raw_by_key, audit)
    embargo = {b.lobby_id for b in boards} | {r["lobby_id"] for r in rows}
    fresh_keys = {r["match_key"] for r in rows}

    # v2 (DESIGN.md amendment): sample snake boards only; blind boards score b == c by construction
    order = sorted((b for b in boards if not b.blind),
                   key=lambda b: hashlib.sha256(f"{SAMPLE_SALT}|{b.board_id}".encode()).hexdigest())
    sample = sorted(order[:SAMPLE_N], key=lambda b: (b.ts_first, b.board_id))

    # stats: era rows up to T0, minus every fresh lobby, + the 11.5M archive (production's merge)
    srows = B.stats_rows(era, T0, embargo, bh, audit, "stats")
    leaked = {r["match_key"] for r in srows} & fresh_keys
    assert not leaked and max(r["ts"] for r in srows) <= T0
    payload = B.live_payload(srows, {"source": f"data/raw/matches.jsonl ts in [{B.ERA_START}, {T0}]"
                                               f" minus {len(embargo)} fresh-test lobbies",
                                     "cutoff_ts": T0})
    data = json.dumps(payload, separators=(",", ":")).encode()
    with gzip.open(out / "stats_live.json.gz", "wb", compresslevel=6) as fh:
        fh.write(data)
    arms = B.Arms(payload)
    desc = arms.describe()
    decisive = sum(r["a_won"] is not None for r in srows)
    assert desc["live"]["n"] == decisive
    assert desc["archive"]["n"] == B.ARCHIVE_GAMES and desc["archive"]["ts_max"] == B.FIT0

    with open(out / "boards.jsonl", "w") as f:
        for b in sample:
            f.write(json.dumps(b.to_json()) + "\n")
    summary = lambda bs: {"boards": len(bs), "snake": sum(not b.blind for b in bs),   # noqa: E731
                          "blind": sum(b.blind for b in bs),
                          "brackets": dict(Counter(b.bracket for b in bs))}
    meta = {"T0": T0, "T1": T1, "sample_n": SAMPLE_N, "salt": SAMPLE_SALT,
            "all_boards": summary(boards), "sample": summary(sample), "audit": dict(audit),
            "stats": desc, "stats_payload_sha256": hashlib.sha256(data).hexdigest(),
            "era_raw_sha256": sha256_file(ERA_RAW)}
    (out / "build.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print(json.dumps({k: meta[k] for k in ("all_boards", "sample")}, indent=1))


# --- score -----------------------------------------------------------------------------------

def score(boards, payload_path, workers, chunk=6):
    tasks = [(i, [b.to_json() for b in boards[s:s + chunk]])
             for i, s in enumerate(range(0, len(boards), chunk))]
    t0 = time.perf_counter()
    results = {}
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker,
                                      initargs=(str(payload_path), str(MODEL_PATH), W63)) as pool:
        for _cid, out, _p, _s in pool.imap_unordered(E._run_chunk, tasks):
            for r in out:
                results[r["board_id"]] = r
            if len(results) % 600 < chunk or len(results) == len(boards):
                print(f"{len(results)}/{len(boards)} boards, {time.perf_counter() - t0:.0f}s",
                      flush=True)
    return results, time.perf_counter() - t0


def metrics(ev, boards, results):
    y = np.array([b.a_won for b in boards], dtype=bool)
    groups = np.array([b.lobby_id for b in boards])
    D = {arm: np.array([results[b.board_id]["D"][arm] for b in boards]) for arm in "abcde"}
    out = {"n_boards": len(boards), "lobbies": len(set(groups.tolist())),
           "auc": {arm: E.metrics_point(ev, y, v) for arm, v in D.items()}, "paired": {}}
    for new, base in (("c", "b"), ("c", "d"), ("b", "d"), ("b", "a")):
        out["paired"][f"{new}-{base}"] = E.compare(ev, y, D[base], D[new], groups, BOOT_REPS)
    return out


def phase_score(args):
    build = DATA / "build"
    res_path = DATA / "results.json"
    if res_path.exists():
        raise SystemExit(f"REFUSED: {res_path} exists; the fresh holdout is scored once")
    meta = json.loads((build / "build.json").read_text())
    assert B.sha256_file(MODEL_PATH) == B.MODEL_SHA256, "model is not f746d4e9"
    payload_path = build / "stats_live.json.gz"
    assert hashlib.sha256(gzip.decompress(payload_path.read_bytes())).hexdigest() == \
        meta["stats_payload_sha256"]
    boards = [B.Board.from_json(json.loads(x)) for x in open(build / "boards.jsonl")]
    ev = B.load_module("evaluate_postfix", B.EVALUATE)
    results, wall = score(boards, payload_path, args.workers)
    snake = [b for b in boards if not b.blind]
    assert len(snake) == len(boards), "v2 scores snake boards only"
    out = {"design_sha256": sha256_file(HERE / "DESIGN.md"),
           "git_head": subprocess.run(["git", "-C", str(WORKTREE), "rev-parse", "HEAD"],
                                      capture_output=True, text=True).stdout.strip(),
           "scoring_py_sha256": sha256_file(WORKTREE / "backend" / "bsdraft" / "engine" / "scoring.py"),
           "model_sha256": B.MODEL_SHA256, "weights_c": W63, "default_weights": S.DEFAULT_WEIGHTS,
           "build": {k: meta[k] for k in ("T0", "T1", "sample_n", "all_boards", "sample")},
           "snake": metrics(ev, snake, results),
           "stage_active": dict(sum((Counter(r["stage_active"]) for r in results.values()),
                                    Counter())),
           "wall_seconds": wall}
    P = out["snake"]["paired"]
    out["gate"] = {
        "primary_snake_c_minus_b_lower_bound_gt_0": P["c-b"]["delta_auc_95ci"][0] > 0,
        "guard_snake_c_minus_d_ge_-0.005": P["c-d"]["delta_auc"] >= -0.005,
    }
    out["gate"]["ship"] = all(out["gate"].values())
    res_path.write_text(json.dumps(out, indent=2, default=float) + "\n")
    with open(DATA / "board_D.jsonl", "w") as f:
        for b in boards:
            f.write(json.dumps({"board_id": b.board_id, "blind": b.blind, "a_won": b.a_won,
                                "D": results[b.board_id]["D"]}) + "\n")
    print(json.dumps({"gate": out["gate"], "snake": out["snake"]}, indent=1,
                     default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("build", "score"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    {"build": phase_build, "score": phase_score}[args.phase](args)


if __name__ == "__main__":
    main()
