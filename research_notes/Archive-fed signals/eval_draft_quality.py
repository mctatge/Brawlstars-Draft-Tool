"""Board-level draft-quality evaluation of the stage-aware pick blend (DESIGN.md, v2 amendments).

Two phases, one script:

``--phase fit``  Builds fit boards (crawler, Nov 26 04:55Z .. Nov 30 16:33Z) and their leak-free
                 stats, scores every pick state through the serving API for every arm, fits the
                 stage weights (antisymmetric board features, L2 logistic without intercept, C by
                 lobby-grouped 5-fold CV, w_k proportional to max(beta_k, 0) / sd_k, role 0.10,
                 groups OPEN and LAST), reports fit-window CV AUCs of D, and freezes the weights
                 to ``stage_weights.frozen.json`` (the serving loader's schema) with its sha256.
``--phase test`` Refuses to run unless the frozen file's sha256 matches the one recorded by the
                 fit. Scores the primary and supplemental holdout boards once with the frozen
                 weights and evaluates the v2 gate. ``--dry-run-fit-boards N`` runs the same
                 code path on N FIT boards only (never a test board) and checks it reproduces the
                 fit phase's numbers exactly.

    PYTHONPATH="<worktree>/backend" "<repo>/.venv/bin/python" \
        "<worktree>/research_notes/Archive-fed signals/eval_draft_quality.py" --phase fit

Unit: one row per lobby-board (label = majority winner of its decisive rounds, 1-1 dropped).
Score: D = E_orders[sum_A pct - sum_B pct] over all 72 snake orders; pct = the actual pick's
percentile among legal candidates (pickable - known picks - recovered bans, each arm's production
data-backed filter, actual pick always kept), ties counting half.
"""
from __future__ import annotations

import os

# Thread caps before numpy loads anywhere; spawned workers inherit them.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import shutil
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[1] / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import bsdraft  # noqa: E402

if not Path(bsdraft.__file__).resolve().is_relative_to(BACKEND):
    raise SystemExit(f"bsdraft resolves to {bsdraft.__file__}, not the worktree backend {BACKEND}")

import dq_boards as B  # noqa: E402
import dq_fit as F  # noqa: E402
import dq_states as Q  # noqa: E402
from bsdraft.engine import scoring as S  # noqa: E402

FROZEN_NAME = "stage_weights.frozen.json"
FIT_RESULTS_NAME = "fit_results.json"
TEST_RESULTS_NAME = "test_results.json"
BOOT_REPS = 1000

# v3 pre-registration (DESIGN.md "v3 amendments"), committed before any test board was scored.
# The test phase refuses to run unless the frozen weights hash to FROZEN_SHA256 and every file in
# test_pins.json (inputs, holdouts, model, harness, the whole backend package, reference data)
# hashes to its pinned value; the pins file itself must hash to PINS_SHA256.
FROZEN_SHA256 = "3f11ec71139f61be53935a6f441e5c5e8a66832e00f6e2a11788c572353a35fa"
PINS_PATH = HERE / "test_pins.json"
PINS_SHA256 = "8910cfe8ab964d8add2369d9aadcc072ed4c9d9b8c41092a24416453b1ac1e47"
PIN_ROOTS = {"MAIN": B.MAIN, "WORKTREE": B.WORKTREE, "SCRATCH": B.SCRATCH}
Z_975, Z_80 = 1.959963984540054, 0.8416212335729143


# --- workers -------------------------------------------------------------------------------------

_W: dict = {}


def _init_worker(payload_path: str, model_path: str, weights_c, weights_f, store_dir):
    from bsdraft.models.serve import WinProbModel
    payload = json.loads(gzip.decompress(Path(payload_path).read_bytes()))
    model = WinProbModel(Path(model_path))
    assert model.available and model.supports_partial
    _W["ctx"] = Q.Context(model, B.Arms(payload))
    _W["wc"], _W["wf"] = weights_c, weights_f
    _W["store"] = Path(store_dir) if store_dir else None


def _run_chunk(task):
    chunk_id, board_dicts = task
    t0 = time.perf_counter()
    out, replay = [], {}
    for bd in board_dicts:
        b = B.Board.from_json(bd)
        r = Q.evaluate_board(b, _W["ctx"], weights_c=_W["wc"], weights_f=_W["wf"],
                             store=_W["store"] is not None)
        rep = r.pop("replay", None)
        if rep is not None:
            for k, v in rep.items():
                replay[f"{b.board_id}__{k}"] = v
        out.append(r)
    path = None
    if replay:
        path = _W["store"] / f"chunk_{chunk_id:05d}.npz"
        np.savez(path, **replay)
    return chunk_id, out, (str(path) if path else None), time.perf_counter() - t0


def _replay_chunk(task):
    path, requests = task        # requests: {board_id: [weight-groups dicts]}
    data = np.load(path)
    out = {}
    for bid, (wlist, want_pct) in requests.items():
        rep = {k: data[f"{bid}__{k}"] for k in ("vals", "cands", "meta", "lens", "recs")}
        out[bid] = Q.replay_D(rep, wlist, return_pct=want_pct)
    return out


def score_boards(boards, payload_path: Path, workers: int, weights_c=None, weights_f=None,
                 store_dir: Path = None, chunk: int = 6, label: str = ""):
    """Score boards in a process pool. Returns ({board_id: result}, {board_id: replay chunk path},
    timing dict)."""
    tasks = [(i, [b.to_json() for b in boards[s:s + chunk]])
             for i, s in enumerate(range(0, len(boards), chunk))]
    t0 = time.perf_counter()
    results, where, busy = {}, {}, 0.0
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker,
                  initargs=(str(payload_path), str(B.MODEL_PATH), weights_c, weights_f,
                            str(store_dir) if store_dir else None)) as pool:
        done = 0
        for chunk_id, out, path, secs in pool.imap_unordered(_run_chunk, tasks):
            busy += secs
            for r in out:
                results[r["board_id"]] = r
                if path:
                    where[r["board_id"]] = path
            done += len(out)
            if done % 300 < chunk or done == len(boards):
                el = time.perf_counter() - t0
                print(f"[{label}] {done}/{len(boards)} boards, {el:.0f}s wall", flush=True)
    wall = time.perf_counter() - t0
    n_states = sum(r["n_states"] for r in results.values())
    board_secs = sum(r["seconds"] for r in results.values())
    timing = {"boards": len(boards), "states": n_states, "workers": workers,
              "wall_seconds": wall, "worker_busy_seconds": busy,
              "board_compute_seconds": board_secs,
              "per_state_ms": 1000.0 * board_secs / max(n_states, 1),
              "wall_per_state_ms": 1000.0 * wall / max(n_states, 1)}
    return results, where, timing


def replay_boards(requests: dict, where: dict, workers: int) -> dict:
    """requests: {board_id: ([weight-groups dicts], want_pct)} -> {board_id: replay output}."""
    by_file = {}
    for bid, req in requests.items():
        by_file.setdefault(where[bid], {})[bid] = req
    out = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for part in pool.imap_unordered(_replay_chunk, sorted(by_file.items())):
            out.update(part)
    return out


# --- shared setup --------------------------------------------------------------------------------

def check_model():
    sha = B.sha256_file(B.MODEL_PATH)
    if sha != B.MODEL_SHA256:
        raise SystemExit(f"model sha {sha} is not the published {B.MODEL_SHA256}")
    from bsdraft.models.serve import WinProbModel
    m = WinProbModel(B.MODEL_PATH)
    with np.load(B.MODEL_PATH, allow_pickle=False) as w:
        analysis = json.loads(w["_analysis"].item())
    assert m.available and m.supports_partial, "model must support partial drafts"
    assert int(analysis["end_ts"]) <= B.FIT0, analysis
    return {"path": str(B.MODEL_PATH), "sha256": sha, "analysis": analysis}


def load_inputs():
    bh = B.load_module("build_holdout", B.BUILD_HOLDOUT)
    crawler = B.read_crawler(B.CRAWLER_ERA)
    embargo, test_keys, holdout_info = B.holdout_lobbies_and_keys()
    return bh, crawler, embargo, test_keys, holdout_info


def build_all_boards(bh, crawler, embargo):
    audits = {name: Counter() for name in ("fit", "primary", "supplemental")}
    fit = B.fit_boards(crawler, embargo, bh, audits["fit"])
    by_key = {r["match_key"]: r for r in crawler}
    tests = {name: B.test_boards(name, by_key, audits[name]) for name in ("primary", "supplemental")}
    fit_lobbies = {b.lobby_id for b in fit}
    test_lobbies = {b.lobby_id for bs in tests.values() for b in bs}
    assert not fit_lobbies & test_lobbies, "fit and test lobby sets overlap"
    assert not fit_lobbies & embargo, "an embargoed lobby reached the fit boards"
    return fit, tests, audits


def stats_payload_for(crawler, cutoff, embargo, bh, forbidden_keys, label, out_dir: Path,
                      audit: Counter):
    rows = B.stats_rows(crawler, cutoff, embargo, bh, audit, label)
    keys = {r["match_key"] for r in rows}
    leaked = keys & forbidden_keys
    assert not leaked, f"{len(leaked)} forbidden match keys in the {label} stats input"
    assert max(r["ts"] for r in rows) <= cutoff
    payload = B.live_payload(rows, {"source": f"crawler_era.jsonl ts in [{B.ERA_START}, {cutoff}] "
                                              f"minus {len(embargo)} embargoed holdout lobbies",
                                    "cutoff_ts": cutoff})
    path = out_dir / "cache" / f"{label}_live_stats.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, separators=(",", ":")).encode()
    with gzip.open(path, "wb", compresslevel=6) as fh:
        fh.write(data)
    decisive = sum(r["a_won"] is not None for r in rows)
    arms = B.Arms(payload)
    desc = arms.describe()
    # n assertions: live = decisive rows used; merged = live + archive; archive as published
    assert desc["live"]["n"] == decisive, (desc["live"]["n"], decisive)
    assert desc["archive"]["n"] == B.ARCHIVE_GAMES
    assert desc["merged"]["n"] == decisive + B.ARCHIVE_GAMES
    assert desc["archive"]["ts_max"] == B.FIT0
    assert desc["live"]["ts_max"] <= cutoff
    expect = 0.5 ** ((max(desc["live"]["ts_max"], B.FIT0) - B.FIT0) / (21 * 86400.0))
    assert abs(desc["merged"]["merge_info"]["archive_factor"] - expect) < 1e-15
    desc["payload_path"] = str(path)
    desc["payload_sha256"] = hashlib.sha256(data).hexdigest()
    desc["rows_in_window"] = audit[f"{label}_rows_in_window"]
    desc["rows_embargoed"] = audit[f"{label}_rows_embargoed"]
    desc["rows_decisive_used"] = decisive
    return path, desc, keys


def board_summary(boards):
    c = Counter()
    for b in boards:
        c["boards"] += 1
        c["snake" if not b.blind else "blind"] += 1
        c[("snake" if not b.blind else "blind") + ("_bans" if b.bans_recovered else "_nobans")] += 1
    c["lobbies"] = len({b.lobby_id for b in boards})
    c["a_won"] = sum(b.a_won for b in boards)
    c["inconsistent_bans"] = sum(not b.bans_consistent for b in boards)
    brackets = Counter(b.bracket or "unknown" for b in boards)
    return {**dict(c), "brackets": dict(brackets)}


def state_counts(boards) -> dict:
    """Unique DraftStates and (state, pick) records per weight group, from board structure only."""
    c = Counter()
    for b in boards:
        recs = Q.BLIND_RECORDS if b.blind else Q.SNAKE_RECORDS
        ids = tuple(b.team_a) + tuple(b.team_b)
        seen = set()
        for side, ours, theirs, pick, count in recs:
            g = S.GROUP_DEFAULT if b.blind else (S.GROUP_LAST if len(ours) == 2 and len(theirs) == 3
                                                  else S.GROUP_OPEN)
            key = (tuple(sorted(ids[i] for i in ours)), tuple(sorted(ids[i] for i in theirs)),
                   True if b.blind else Q.SEAT_BY_COUNTS[(len(ours), len(theirs))] == 0)
            c[f"records_{g}"] += 1
            c[f"order_picks_{g}"] += count
            if key not in seen:
                seen.add(key)
                c[f"states_{g}"] += 1
                c["states"] += 1
    return dict(c)


def auc_p(D):
    return (np.asarray(D, dtype=float) + 3.0) / 6.0


def metrics_point(ev, y, D) -> float:
    return float(ev.Metrics(y, auc_p(D)).calculate(np.ones(len(y), dtype=int))[0])


def compare(ev, y, D_live, D_new, groups, reps=BOOT_REPS) -> dict:
    r = ev.compare(y, auc_p(D_live), auc_p(D_new), groups, reps)
    out = {"n": r["n"], "lobbies": r["lobbies"],
           "auc_base": r["incumbent"]["auc"], "auc_new": r["challenger"]["auc"],
           "delta_auc": r["challenger_minus_incumbent"]["auc"],
           "accuracy_base": r["incumbent"]["accuracy"], "accuracy_new": r["challenger"]["accuracy"]}
    if reps:
        lo, hi = r["paired_difference_95pct_interval"]["auc"]
        out["delta_auc_95ci"] = [lo, hi]
    return out


def hanley_mcneil_var(auc: float, n_pos: int, n_neg: int) -> float:
    q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
    return (auc * (1 - auc) + (n_pos - 1) * (q1 - auc * auc) + (n_neg - 1) * (q2 - auc * auc)) / (
        n_pos * n_neg)


def sha256_text(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- fit phase -----------------------------------------------------------------------------------

def phase_fit(args):
    out_dir = Path(args.out)
    if args.limit_boards and out_dir.resolve() == Path(B.OUT_DIR).resolve():
        raise SystemExit("REFUSED: --limit-boards is a debug run; give it its own --out")
    for name in (FROZEN_NAME, TEST_RESULTS_NAME):
        if (out_dir / name).exists():
            raise SystemExit(f"REFUSED: {out_dir / name} exists; the fit is frozen. "
                             "Use a new --out for any refit.")
    out_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    model_info = check_model()
    ev = B.load_module("evaluate_postfix", B.EVALUATE)
    bh, crawler, embargo, test_keys, holdout_info = load_inputs()
    fit, tests, audits = build_all_boards(bh, crawler, embargo)
    if args.limit_boards:     # debug only: an evenly spread subset
        fit = fit[::max(1, len(fit) // args.limit_boards)][:args.limit_boards]
    print(f"fit boards {len(fit)}; test boards (structure only) "
          f"{ {k: len(v) for k, v in tests.items()} }", flush=True)

    fit_keys = {k for b in fit for k in b.match_keys}
    stats_audit = Counter()
    payload_path, stats_desc, stats_keys = stats_payload_for(
        crawler, B.FIT0, embargo, bh, test_keys | fit_keys, "fit", out_dir, stats_audit)
    assert stats_desc["archive"]["ts_max"] < min(i["min_ts"] for i in holdout_info.values())
    print("fit stats:", json.dumps({k: stats_desc[k] for k in ("live", "merged")})[:600], flush=True)

    store = out_dir / "cache" / "fit_replay"
    if store.exists():
        shutil.rmtree(store)
    store.mkdir(parents=True)
    results, where, timing = score_boards(fit, payload_path, args.workers, store_dir=store,
                                          label="fit")
    print(f"fit pass: {timing['states']} states, {timing['per_state_ms']:.2f} ms/state/worker, "
          f"{timing['wall_seconds']:.0f}s wall", flush=True)

    res = [results[b.board_id] for b in fit]
    y = np.array([b.a_won for b in fit], dtype=bool)
    lobbies = np.array([b.lobby_id for b in fit])
    folds = np.array([F.fold_of(l) for l in lobbies])
    snake = np.array([not b.blind for b in fit])
    with_bans = np.array([b.bans_recovered for b in fit])
    D = {arm: np.array([r["D"][arm] for r in res]) for arm in ("a", "b", "d", "e")}

    def fit_set(mask):
        idx = np.flatnonzero(mask & snake)
        sub = [res[i] for i in idx]
        return idx, F.fit_arm(sub, y[idx], folds[idx], Q.FIT_COMPONENTS), \
            F.fit_arm(sub, y[idx], folds[idx], Q.NO_STAGE_COMPONENTS)

    def nested(mask):
        """Out-of-fold weights per outer lobby fold; inner C by CV over the other four folds."""
        per_fold = {}
        for o in range(F.N_FOLDS):
            tr = np.flatnonzero(mask & snake & (folds != o))
            sub = [res[i] for i in tr]
            per_fold[o] = {
                "c": F.fit_arm(sub, y[tr], folds[tr], Q.FIT_COMPONENTS),
                "f": F.fit_arm(sub, y[tr], folds[tr], Q.NO_STAGE_COMPONENTS)}
        return per_fold

    fits = {}
    for name, mask in (("primary", with_bans), ("all", np.ones(len(fit), dtype=bool))):
        idx, arm_c, arm_f = fit_set(mask)
        fits[name] = {"idx": idx, "c": arm_c, "f": arm_f, "nested": nested(mask), "mask": mask}
        print(f"fit[{name}]: n={len(idx)} C_c={arm_c['C']:.4g} C_f={arm_f['C']:.4g}", flush=True)

    # one replay pass: per snake board, final weights (both fits) and its out-of-fold weights
    final_c = F.groups_for_blend(fits["primary"]["c"]["weights"])
    final_f = F.groups_for_blend(fits["primary"]["f"]["weights"])
    plan = {}
    for i, b in enumerate(fit):
        if b.blind:
            continue
        o = folds[i]
        wl = [final_c, final_f,
              F.groups_for_blend(fits["all"]["c"]["weights"]),
              F.groups_for_blend(fits["all"]["f"]["weights"]),
              F.groups_for_blend(fits["all"]["nested"][o]["c"]["weights"]),
              F.groups_for_blend(fits["all"]["nested"][o]["f"]["weights"]),
              F.groups_for_blend(fits["primary"]["nested"][o]["c"]["weights"]),
              F.groups_for_blend(fits["primary"]["nested"][o]["f"]["weights"])]
        plan[b.board_id] = (wl, True)
    t_rep = time.perf_counter()
    rep = replay_boards(plan, where, args.workers)
    t_rep = time.perf_counter() - t_rep
    slots = ("c", "f", "c_all", "f_all", "c_oof_all", "f_oof_all", "c_oof", "f_oof")
    for slot_i, slot in enumerate(slots):
        D[slot] = np.array([rep[b.board_id][0][slot_i] if not b.blind else D["b"][i]
                            for i, b in enumerate(fit)])
    # Out-of-fold D only exists for boards of the matching fit set; outside it, NaN.
    D["c_oof"] = np.where(with_bans, D["c_oof"], np.nan)
    D["f_oof"] = np.where(with_bans, D["f_oof"], np.nan)

    # --- CV AUCs, comparisons, rho, MDE -----------------------------------------------------------
    def window_report(mask, oof_c, oof_f, label):
        m = mask
        yy, gg = y[m], lobbies[m]
        arms = {"a": D["a"][m], "b": D["b"][m], "c": D[oof_c][m], "d": D["d"][m],
                "e": D["e"][m], "f": D[oof_f][m]}
        rep_ = {"n_boards": int(m.sum()), "n_snake": int((m & snake).sum()),
                "auc": {k: metrics_point(ev, yy, v) for k, v in arms.items()},
                "auc_note": "c and f are out-of-fold (nested lobby-grouped 5-fold CV); "
                            "a, b, d, e have no fitted parameters",
                "paired": {}}
        for new, base in (("c", "a"), ("b", "a"), ("c", "b"), ("c", "f"), ("c", "d"), ("f", "b"),
                          ("d", "a"), ("e", "a")):
            rep_["paired"][f"{new}-{base}"] = compare(ev, yy, arms[base], arms[new], gg)
        snake_m = m & snake
        rep_["auc_snake_only"] = {k: metrics_point(ev, y[snake_m], v[snake[m]])
                                  for k, v in arms.items()}
        return rep_

    reports = {"primary": window_report(with_bans, "c_oof", "f_oof", "primary"),
               "all": window_report(np.ones(len(fit), dtype=bool), "c_oof_all", "f_oof_all", "all")}
    reports["primary"]["auc_in_sample_final_weights"] = {
        "c": metrics_point(ev, y[with_bans], D["c"][with_bans]),
        "f": metrics_point(ev, y[with_bans], D["f"][with_bans])}

    # rho: live vs new, board D (out-of-fold c) and pick-level percentiles (final c)
    pm = with_bans
    da, dc = D["a"][pm], D["c_oof"][pm]
    yy = y[pm]
    rho_all = float(np.corrcoef(da, dc)[0, 1])
    rho_within = float(np.mean([np.corrcoef(da[yy == v], dc[yy == v])[0, 1] for v in (True, False)]))
    rank = lambda v: np.argsort(np.argsort(v))   # noqa: E731
    rho_s = float(np.corrcoef(rank(da), rank(dc))[0, 1])
    # pick-level: records of primary boards, order-weighted (count) Pearson of pct_a vs pct_c
    rec_cols = {c: i for i, c in enumerate(Q.RECORD_COLUMNS)}
    pa_l, pc_l, w_l = [], [], []
    for i, b in enumerate(fit):
        if not pm[i]:
            continue
        recs = res[i]["records"]
        pa_l.append(recs[:, rec_cols["pct_a"]])
        if b.blind:
            pc_l.append(recs[:, rec_cols["pct_b"]])
        else:
            pc_l.append(rep[b.board_id][1][:, 0])
        w_l.append(recs[:, rec_cols["count"]])
    pa_v, pc_v, w_v = np.concatenate(pa_l), np.concatenate(pc_l), np.concatenate(w_l)
    mw = lambda v: np.average(v, weights=w_v)   # noqa: E731
    cov = mw((pa_v - mw(pa_v)) * (pc_v - mw(pc_v)))
    rho_pick = float(cov / math.sqrt(mw((pa_v - mw(pa_v)) ** 2) * mw((pc_v - mw(pc_v)) ** 2)))

    n_test_primary = len(tests["primary"])
    auc_a = reports["primary"]["auc"]["a"]
    auc_c = reports["primary"]["auc"]["c"]
    half = n_test_primary / 2.0
    va = hanley_mcneil_var(auc_a, int(half), int(half))
    vc = hanley_mcneil_var(auc_c, int(half), int(half))
    se_an = math.sqrt(max(va + vc - 2 * rho_within * math.sqrt(va * vc), 0.0))
    ci = reports["primary"]["paired"]["c-a"]["delta_auc_95ci"]
    se_boot_fit = (ci[1] - ci[0]) / (2 * Z_975)
    n_fit_primary = int(pm.sum())
    se_boot_test = se_boot_fit * math.sqrt(n_fit_primary / n_test_primary)
    mde = {
        "primary_test_boards": n_test_primary,
        "primary_test_boards_with_bans": sum(b.bans_recovered for b in tests["primary"]),
        "rho_D_live_vs_new_pearson": rho_all,
        "rho_D_live_vs_new_within_class_mean": rho_within,
        "rho_D_live_vs_new_spearman": rho_s,
        "rho_pick_percentile_live_vs_new_order_weighted": rho_pick,
        "analytic": {"method": "Hanley-McNeil variance per arm at n_pos = n_neg = boards/2, "
                               "paired with the within-class D correlation; "
                               "MDE = (z_0.975 + z_0.80) * SE (two-sided 5%, 80% power)",
                     "auc_a": auc_a, "auc_c": auc_c, "se_delta": se_an,
                     "mde_delta_auc": (Z_975 + Z_80) * se_an},
        "bootstrap_scaled": {"method": "fit-window paired lobby bootstrap SE of (c)-(a), "
                                       "scaled by sqrt(n_fit_boards / n_primary_test_boards)",
                             "se_delta_fit": se_boot_fit, "n_fit_boards": n_fit_primary,
                             "se_delta_test": se_boot_test,
                             "mde_delta_auc": (Z_975 + Z_80) * se_boot_test},
    }

    # --- freeze ----------------------------------------------------------------------------------
    pf = fits["primary"]
    wc, wf = pf["c"]["weights"], pf["f"]["weights"]
    frozen = {
        "_provenance": {
            "fit": "archive-signals stage-weight fit, DESIGN.md v2 (board-level, 72-order D)",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "model_sha256": model_info["sha256"],
            "fit_window_ts": [B.FIT0, B.FIT1],
            "fit_set": "crawler snake boards with recovered bans",
            "n_boards": int(len(pf["idx"])),
            "C": pf["c"]["C"],
            "beta": {f"{g}.{k}": float(v) for (g, k), v in zip(pf["c"]["names"], pf["c"]["beta"])},
            "pooled_sd": {f"{g}.{k}": float(pf["c"]["sd"][(g, k)]) for g, k in pf["c"]["names"]},
            "fit_stats_payload_sha256": stats_desc["payload_sha256"],
            "archive_stats_sha256": B.sha256_file(B.ARCHIVE_STATS),
        },
    }
    for g in (S.GROUP_OPEN, S.GROUP_LAST):
        if wc[g] is not None:
            frozen[g] = wc[g]
    frozen["_arm_f"] = {
        "note": "Arm (f) for the evaluation only: refit without exposure/response. Ignored by "
                "the serving loader (underscore key).",
        "C": pf["f"]["C"],
        "beta": {f"{g}.{k}": float(v) for (g, k), v in zip(pf["f"]["names"], pf["f"]["beta"])},
        **{g: wf[g] for g in (S.GROUP_OPEN, S.GROUP_LAST) if wf[g] is not None}}
    frozen_path = out_dir / FROZEN_NAME
    frozen_bytes = (json.dumps(frozen, indent=2) + "\n").encode()
    frozen_path.write_bytes(frozen_bytes)
    frozen_sha = sha256_text(frozen_bytes)
    loaded = S.load_stage_weights(frozen_path)            # the serving loader must accept it
    for g in (S.GROUP_OPEN, S.GROUP_LAST):
        if wc[g] is not None:
            assert loaded[g] == wc[g], (g, loaded[g], wc[g])
    for g in (S.GROUP_OPEN, S.GROUP_LAST):
        if wf[g] is not None:
            assert S._validate_weights(frozen["_arm_f"][g], "_arm_f", g) == wf[g]
    print(f"FROZEN {frozen_path} sha256 {frozen_sha}", flush=True)

    # --- outputs ---------------------------------------------------------------------------------
    # Per (state, pick) record: every arm's percentile (c and f under the frozen weights) and the
    # within-state z-score of the pick per fit component (deviation / the primary fit's pooled sd).
    sd_primary = pf["c"]["sd"]
    dev_cols = [(g, k) for g in Q.GROUPS for k in Q.FIT_COMPONENTS[g]]
    rec_all, filled = [], {}
    for i, b in enumerate(fit):
        recs = res[i]["records"].copy()
        if not b.blind:
            _, pcts, ranks = rep[b.board_id]
            recs[:, rec_cols["pct_c"]] = pcts[:, 0]
            recs[:, rec_cols["pct_f"]] = pcts[:, 1]
            recs[:, rec_cols["rank_c"]] = ranks[:, 0]
            recs[:, rec_cols["rank_f"]] = ranks[:, 1]
        else:
            for arm in ("c", "f"):
                recs[:, rec_cols[f"pct_{arm}"]] = recs[:, rec_cols["pct_b"]]
                recs[:, rec_cols[f"rank_{arm}"]] = recs[:, rec_cols["rank_b"]]
        filled[b.board_id] = recs
        z = np.column_stack([recs[:, rec_cols[f"dev_{g}_{k}"]] / sd_primary[(g, k)]
                             for g, k in dev_cols])
        rec_all.append(np.column_stack([np.full(len(recs), i), recs, z]))
    np.savez_compressed(out_dir / "fit_states.npz", records=np.concatenate(rec_all),
                        columns=np.array(["board_index"] + list(Q.RECORD_COLUMNS)
                                         + [f"z_{g}_{k}" for g, k in dev_cols]),
                        board_ids=np.array([b.board_id for b in fit]))
    activity = {}
    for i, b in enumerate(fit):
        a = activity.setdefault(b.bracket or "unknown", Counter())
        a.update(res[i]["stage_active"])
    activity = {k: {**dict(v), "exposure_share": v["exposure"] / v["open_states"] if v["open_states"] else None,
                    "response_share": v["response"] / v["open_states"] if v["open_states"] else None}
                for k, v in sorted(activity.items())}
    with open(out_dir / "fit_boards.jsonl", "w") as f:
        for i, b in enumerate(fit):
            row = b.to_json()
            row.update({"fold": int(folds[i]), "n_states": res[i]["n_states"],
                        "D": {k: (None if np.isnan(v[i]) else float(v[i])) for k, v in D.items()},
                        "feat": res[i]["feat"], "forced": res[i]["forced"]})
            f.write(json.dumps(row) + "\n")

    def arm_out(a):
        return {"C": a["C"], "cv_curve": a["cv_curve"],
                "coefficients_standardized": {f"{g}.{k}": float(v)
                                              for (g, k), v in zip(a["names"], a["beta"])},
                "pooled_sd": {f"{g}.{k}": float(a["sd"][(g, k)]) for g, k in a["names"]},
                "raw_scale_coefficients": {f"{g}.{k}": float(v / a["sd"][(g, k)])
                                           for (g, k), v in zip(a["names"], a["beta"])},
                "weights": a["weights"]}

    def nested_out(nd):
        return {str(o): {arm: {"C": v[arm]["C"], "weights": v[arm]["weights"]}
                         for arm in ("c", "f")} for o, v in nd.items()}

    group_counts = {"fit_all": state_counts(fit), "fit_primary": state_counts(
        [b for i, b in enumerate(fit) if with_bans[i]]),
        "test_primary": state_counts(tests["primary"]),
        "test_supplemental": state_counts(tests["supplemental"])}
    test_states = group_counts["test_primary"]["states"] + group_counts["test_supplemental"]["states"]
    par_eff = timing["board_compute_seconds"] / (timing["wall_seconds"] * args.workers)
    projection = {
        "fit_measured": timing,
        "test_states": test_states,
        "projected_test_wall_minutes_at_fit_rate": test_states * timing["wall_per_state_ms"] / 60000.0,
        "parallel_efficiency": par_eff,
        "replay_seconds": t_rep,
    }
    fit_results = {
        "created_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "design": "research_notes/Archive-fed signals/DESIGN.md (v2 amendments)",
        "script": {"path": str(Path(__file__).resolve()),
                   "sha256": {p.name: B.sha256_file(p) for p in sorted(HERE.glob("*.py"))}},
        "frozen_weights": {"path": str(frozen_path), "sha256": frozen_sha},
        "model": model_info,
        "inputs": {"crawler_era": str(B.CRAWLER_ERA), "crawler_era_sha256": B.sha256_file(B.CRAWLER_ERA),
                   "archive_stats": str(B.ARCHIVE_STATS),
                   "archive_stats_sha256": B.sha256_file(B.ARCHIVE_STATS),
                   "holdouts": holdout_info},
        "windows": {"era_start": B.ERA_START, "fit": [B.FIT0, B.FIT1]},
        "embargo": {"holdout_lobbies": len(embargo), "fit_test_lobby_overlap": 0,
                    "test_match_keys_in_fit_stats": 0},
        "boards": {"fit": board_summary(fit), "fit_primary_with_bans": board_summary(
                       [b for i, b in enumerate(fit) if with_bans[i]]),
                   "test_primary": board_summary(tests["primary"]),
                   "test_supplemental": board_summary(tests["supplemental"]),
                   "audit": {k: dict(v) for k, v in audits.items()}},
        "group_counts": group_counts,
        "stats": {"fit": stats_desc, "audit": dict(stats_audit)},
        "forced_picks": {k: sum(r["forced"].get(k, 0) for r in res) for k in ("live", "merged")},
        "stage_signal_activity_open_states_by_bracket": activity,
        "fit": {name: {"n_boards": int(len(v["idx"])),
                       "c": arm_out(v["c"]), "f": arm_out(v["f"]),
                       "nested": nested_out(v["nested"])} for name, v in fits.items()},
        "cv_auc": reports,
        "descriptives_primary_in_sample": descriptives(
            [b for i, b in enumerate(fit) if with_bans[i]], lambda b: filled[b.board_id]),
        "power": mde,
        "performance": projection,
    }
    (out_dir / FIT_RESULTS_NAME).write_text(json.dumps(fit_results, indent=2, default=float) + "\n")
    print(json.dumps({"frozen_sha256": frozen_sha, "weights_c": wc, "weights_f": wf,
                      "cv_auc_primary": reports["primary"]["auc"],
                      "c-a": reports["primary"]["paired"]["c-a"], "power": mde,
                      "per_state_ms": timing["per_state_ms"]}, indent=1, default=float))


# --- test phase ----------------------------------------------------------------------------------

def verify_frozen(frozen_path: Path, fit_results_path: Path, expect_sha=None) -> str:
    """The frozen weights must hash to the hard-coded FROZEN_SHA256 (v3), which must also be the
    sha the fit recorded. Anything else refuses the run. Returns the sha."""
    _, sha = read_frozen(frozen_path, fit_results_path)
    return sha


def read_frozen(frozen_path: Path, fit_results_path: Path):
    """(bytes, sha) of the frozen weights, read once; refuses unless the sha is FROZEN_SHA256."""
    if not frozen_path.exists() or not fit_results_path.exists():
        raise SystemExit(f"REFUSED: missing {frozen_path.name} or {fit_results_path.name}")
    data = frozen_path.read_bytes()
    actual = sha256_text(data)
    recorded = json.loads(fit_results_path.read_text())["frozen_weights"]["sha256"]
    if actual != FROZEN_SHA256 or recorded != FROZEN_SHA256:
        raise SystemExit(f"REFUSED: {frozen_path} sha256 {actual} (fit recorded {recorded}) is not "
                         f"the pre-registered {FROZEN_SHA256}")
    return data, actual


def verify_pins() -> dict:
    """Every pinned file must hash to its pre-registered value (v3). Refuses otherwise."""
    data = PINS_PATH.read_bytes()
    if sha256_text(data) != PINS_SHA256:
        raise SystemExit(f"REFUSED: {PINS_PATH.name} is not the pre-registered pins file")
    files = json.loads(data)["files"]
    bad = []
    for key, want in files.items():
        rel, root = key.rsplit("@", 1)
        path = PIN_ROOTS[root] / rel
        got = B.sha256_file(path) if path.exists() else "missing"
        if got != want:
            bad.append(f"{key}: {got[:12]} != {want[:12]}")
    pinned_backend = {k.rsplit("@", 1)[0] for k in files if k.startswith("backend/bsdraft/")}
    present = {str(q.relative_to(B.WORKTREE)) for q in (B.WORKTREE / "backend" / "bsdraft").rglob("*")
               if q.suffix in (".py", ".json") and "__pycache__" not in q.parts}
    bad += [f"{x}: not pinned (added after the fit)" for x in sorted(present - pinned_backend)]
    if bad:
        raise SystemExit("REFUSED: pinned inputs changed since the fit:\n  " + "\n  ".join(bad))
    return {"pins_sha256": PINS_SHA256, "files_verified": len(files)}


def frozen_weights_from_bytes(data: bytes):
    """Arm (c) weights through the serving validator, and arm (f) weights, from the same bytes
    that were hashed."""
    raw = json.loads(data)
    loaded = {}
    for key, value in raw.items():
        if key.startswith("_"):
            continue
        if key not in (S.GROUP_OPEN, S.GROUP_LAST):
            raise SystemExit(f"REFUSED: unknown weight group {key!r} in the frozen file")
        loaded[key] = S._validate_weights(value, FROZEN_NAME, key)
    wf = {g: S._validate_weights(raw["_arm_f"][g], "_arm_f", g)
          for g in (S.GROUP_OPEN, S.GROUP_LAST) if g in raw.get("_arm_f", {})}
    return loaded, wf


def frozen_weights(frozen_path: Path):
    data, _ = read_frozen(frozen_path, frozen_path.parent / FIT_RESULTS_NAME)
    loaded, wf = frozen_weights_from_bytes(data)
    assert loaded == S.load_stage_weights(frozen_path)    # exactly what serving would load
    return loaded, wf


def test_metrics(ev, boards, results, reps=BOOT_REPS) -> dict:
    y = np.array([b.a_won for b in boards], dtype=bool)
    groups = np.array([b.lobby_id for b in boards])
    D = {arm: np.array([results[b.board_id]["D"][arm] for b in boards]) for arm in Q.ARMS}
    out = {"n_boards": len(boards), "lobbies": len(set(groups.tolist())),
           "auc": {arm: metrics_point(ev, y, v) for arm, v in D.items()}, "paired": {}}
    for new, base in (("c", "a"), ("c", "d"), ("e", "a"), ("b", "a"), ("c", "b"), ("c", "f")):
        out["paired"][f"{new}-{base}"] = compare(ev, y, D[base], D[new], groups, reps)
    snake = np.array([not b.blind for b in boards])
    if snake.any() and (~snake).any():
        out["auc_snake_only"] = {arm: metrics_point(ev, y[snake], v[snake]) for arm, v in D.items()}
        out["paired_snake_only"] = {
            f"{new}-{base}": compare(ev, y[snake], D[base][snake], D[new][snake], groups[snake], reps)
            for new, base in (("c", "a"), ("b", "a"), ("c", "b"), ("c", "f"))}
    out["group_descriptives"] = descriptives(boards, lambda b: results[b.board_id]["records"])
    return out


def descriptives(boards, records_of, ks=(1, 3, 5)) -> dict:
    """Reported, never gating. Per weight group, order-weighted over the 72 orders: each arm's
    mean percentile of the actual pick when the picking team won vs lost, and top-k lift
    P(win | expected rank <= k) - P(win | rank > k) with the share of picks in the top k."""
    cols = {c: i for i, c in enumerate(Q.RECORD_COLUMNS)}
    desc = {}
    for gname, code in Q.GROUP_CODE.items():
        rows = []
        for b in boards:
            r = records_of(b)
            r = r[r[:, cols["group"]] == code]
            if len(r):
                won = np.where(r[:, cols["side"]] == 0, b.a_won, not b.a_won)
                rows.append(np.column_stack([r, won]))
        if not rows:
            continue
        r = np.concatenate(rows)
        w, won = r[:, cols["count"]], r[:, -1].astype(bool)
        g = {"records": int(len(r)), "order_weighted_picks": float(w.sum()) / 72.0}
        for arm in Q.ARMS:
            pct, rank = r[:, cols[f"pct_{arm}"]], r[:, cols[f"rank_{arm}"]]
            a = {"mean_pct_winners": float(np.average(pct[won], weights=w[won])),
                 "mean_pct_losers": float(np.average(pct[~won], weights=w[~won])),
                 "top_k": {}}
            for k in ks:
                top = rank <= k
                a["top_k"][str(k)] = {
                    "share_of_picks": float(np.average(top, weights=w)),
                    "lift": (float(np.average(won[top], weights=w[top])
                                   - np.average(won[~top], weights=w[~top]))
                             if top.any() and (~top).any() else None)}
            g[arm] = a
        desc[gname] = g
    return desc


def evaluate_gate(prim: dict, supp: dict) -> dict:
    """v3 (DESIGN.md "v3 amendments"): two decisions instead of one. The archive merge ships on
    (b) vs (a); the fitted stage weights with exposure/response ship only if they also beat
    DEFAULT_WEIGHTS on the same merged stats, (c) vs (b). The v2 gate is reported unchanged."""
    P, Sp = prim["paired"], supp["paired"]
    lo = lambda r: r["delta_auc_95ci"][0]                 # noqa: E731
    v2 = {
        "primary_c_minus_a_lower_bound_gt_0": lo(P["c-a"]) > 0,
        "primary_c_minus_d_ge_-0.005": P["c-d"]["delta_auc"] >= -0.005,
        "supplemental_c_minus_a_lower_bound_gt_-0.01": lo(Sp["c-a"]) > -0.01,
        "popularity_e_minus_a_does_not_pass": not (lo(P["e-a"]) > 0),
    }
    merge = {
        "primary_b_minus_a_lower_bound_gt_0": lo(P["b-a"]) > 0,
        "supplemental_b_minus_a_lower_bound_gt_-0.01": lo(Sp["b-a"]) > -0.01,
        "popularity_e_minus_a_does_not_pass": not (lo(P["e-a"]) > 0),
    }
    stage = {
        "primary_c_minus_b_lower_bound_gt_0": lo(P["c-b"]) > 0,
        "primary_c_minus_d_ge_-0.005": P["c-d"]["delta_auc"] >= -0.005,
        "supplemental_c_minus_b_lower_bound_gt_-0.01": lo(Sp["c-b"]) > -0.01,
    }
    ship_merge = all(merge.values())
    ship_stage = ship_merge and all(stage.values())
    decision = ("ship merged stats + frozen stage weights" if ship_stage else
                "ship merged stats with DEFAULT_WEIGHTS; stage weights stay off" if ship_merge else
                "ship nothing")
    return {"v2_as_designed": {"checks": v2, "pass": all(v2.values())},
            "v3": {"merge": {"checks": merge, "pass": ship_merge},
                   "stage_weights": {"checks": stage, "pass": ship_stage}},
            "decision": decision}


def phase_test(args):
    out_dir = Path(args.out)
    if out_dir.resolve() != Path(B.OUT_DIR).resolve() or args.frozen:
        raise SystemExit("REFUSED: the test phase runs only on the default --out and frozen file")
    frozen_path = out_dir / FROZEN_NAME
    fit_results_path = out_dir / FIT_RESULTS_NAME
    pins = verify_pins()
    frozen_bytes, sha = read_frozen(frozen_path, fit_results_path)
    weights_c, weights_f = frozen_weights_from_bytes(frozen_bytes)
    print(f"frozen weights verified: sha256 {sha}; {pins['files_verified']} pinned files verified",
          flush=True)
    model_info = check_model()
    ev = B.load_module("evaluate_postfix", B.EVALUATE)
    bh, crawler, embargo, test_keys, holdout_info = load_inputs()
    fit, tests, audits = build_all_boards(bh, crawler, embargo)
    if args.dry_run_fit_boards:
        return dry_run(args, out_dir, sha, weights_c, weights_f, ev, bh, crawler, embargo,
                       test_keys, holdout_info, fit, tests, frozen_path, fit_results_path)

    results_path = out_dir / TEST_RESULTS_NAME
    if results_path.exists():
        raise SystemExit(f"REFUSED: {results_path} exists; the holdout is scored once")
    stats_audit = Counter()
    payload_path, stats_desc, _ = stats_payload_for(
        crawler, B.FIT1, embargo, bh, test_keys, "test", out_dir, stats_audit)
    assert stats_desc["archive"]["ts_max"] < min(i["min_ts"] for i in holdout_info.values())
    boards = tests["primary"] + tests["supplemental"]
    results, _, timing = score_boards(boards, payload_path, args.workers, weights_c=weights_c,
                                      weights_f=weights_f, label="test")
    prim = test_metrics(ev, tests["primary"], results)
    supp = test_metrics(ev, tests["supplemental"], results)
    out = {"frozen_sha256": sha, "pins": pins, "model": model_info, "stats": stats_desc,
           "boards": {k: board_summary(v) for k, v in tests.items()},
           "primary": prim, "supplemental": supp, "gate": evaluate_gate(prim, supp),
           "performance": timing,
           "wording": "ranks winning drafts higher (board-level), not 'top suggestion wins'"}
    results_path.write_text(json.dumps(out, indent=2, default=float) + "\n")
    with open(out_dir / "test_boards.jsonl", "w") as f:
        for b in boards:
            f.write(json.dumps({**b.to_json(), "D": results[b.board_id]["D"]}) + "\n")
    print(json.dumps(out["gate"], indent=1))


def dry_run(args, out_dir, sha, weights_c, weights_f, ev, bh, crawler, embargo, test_keys,
            holdout_info, fit, tests, frozen_path, fit_results_path):
    """The test command on FIT boards only. Checks: (1) a tampered frozen file is refused;
    (2) with the fit window's stats, the test scoring path reproduces the fit phase's D for every
    arm exactly (c and f from the replay of stored components); (3) the test-window stats build
    and pass their assertions; (4) the per-state cost under test-window stats, for the runtime
    projection. No test board is scored."""
    report = {"frozen_sha256": sha, "note": "DRY RUN on fit boards only. No test board scored."}
    # (1) tamper refusal
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / FROZEN_NAME
        data = bytearray(frozen_path.read_bytes())
        data[-2:-1] = b" " if data[-2:-1] != b" " else b"\t"
        bad.write_bytes(bytes(data))
        try:
            verify_frozen(bad, fit_results_path)
            refused = False
        except SystemExit as e:
            refused = str(e).startswith("REFUSED")
    assert refused, "a tampered frozen file was not refused"
    report["tampered_file_refused"] = refused

    fit_rows = {json.loads(l)["board_id"]: json.loads(l)
                for l in open(out_dir / "fit_boards.jsonl")}
    pool = [b for b in fit if b.bans_recovered and b.board_id in fit_rows]
    n_blind = min(3, args.dry_run_fit_boards // 4)
    pick = [b for b in pool if not b.blind][:args.dry_run_fit_boards - n_blind] + \
        [b for b in pool if b.blind][:n_blind]
    pick = pick[:args.dry_run_fit_boards]
    assert pick and all(b.board_id in fit_rows and b.source == "fit" for b in pick)
    test_lobbies = {b.lobby_id for bs in tests.values() for b in bs}
    assert not {b.lobby_id for b in pick} & test_lobbies
    report["boards"] = {"n": len(pick), "snake": sum(not b.blind for b in pick),
                        "blind": sum(b.blind for b in pick), "ids": [b.board_id for b in pick]}

    # (2) fit-window stats: must reproduce the fit phase exactly
    fit_payload = out_dir / "cache" / "fit_live_stats.json.gz"
    fit_sha = json.loads(fit_results_path.read_text())["stats"]["fit"]["payload_sha256"]
    assert sha256_text(gzip.decompress(fit_payload.read_bytes())) == fit_sha
    res_fit, _, t_fit = score_boards(pick, fit_payload, min(args.workers, 4), weights_c=weights_c,
                                     weights_f=weights_f, label="dry-run fit stats")
    diffs = {}
    for arm in Q.ARMS:
        got = np.array([res_fit[b.board_id]["D"][arm] for b in pick])
        want = np.array([fit_rows[b.board_id]["D"][arm] for b in pick])
        diffs[arm] = float(np.max(np.abs(got - want)))
    report["max_abs_diff_vs_fit_phase"] = diffs
    report["reproduces_fit_phase_exactly"] = all(v == 0.0 for v in diffs.values())
    m = test_metrics(ev, pick, res_fit, reps=50)
    report["dry_run_metrics_fit_stats"] = {"auc": m["auc"], "paired_c-a": m["paired"]["c-a"],
                                           "gate_logic_smoke": evaluate_gate(m, m)}
    report["timing_fit_stats"] = t_fit

    # (3)+(4) test-window stats: build + assertions, then score the same FIT boards (smoke test:
    # these stats contain the fit window, so the numbers are not evidence of anything)
    stats_audit = Counter()
    payload_path, stats_desc, _ = stats_payload_for(
        crawler, B.FIT1, embargo, bh, test_keys, "test", out_dir, stats_audit)
    report["test_window_stats"] = {k: stats_desc[k] for k in ("live", "archive", "merged",
                                                              "payload_sha256", "rows_in_window",
                                                              "rows_embargoed", "rows_decisive_used")}
    res_t, _, t_test = score_boards(pick, payload_path, min(args.workers, 4), weights_c=weights_c,
                                    weights_f=weights_f, label="dry-run test stats")
    report["timing_test_stats"] = t_test
    report["smoke_D_test_stats_board0"] = res_t[pick[0].board_id]["D"]
    counts = {k: state_counts(v) for k, v in tests.items()}
    test_states = sum(c["states"] for c in counts.values())
    fit_perf = json.loads(fit_results_path.read_text())["performance"]
    eff = fit_perf["parallel_efficiency"]
    report["projection"] = {
        "test_boards": {k: len(v) for k, v in tests.items()},
        "test_states": test_states,
        "per_state_ms_test_stats": t_test["per_state_ms"],
        "per_state_ms_fit_stats": t_fit["per_state_ms"],
        "workers": args.workers, "parallel_efficiency_from_fit_pass": eff,
        "projected_test_wall_minutes": test_states * t_test["per_state_ms"]
        / (args.workers * eff) / 60000.0,
    }
    (out_dir / "dry_run.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    print(json.dumps(report, indent=1, default=float))
    if not report["reproduces_fit_phase_exactly"]:
        raise SystemExit("DRY RUN FAILED: the test path does not reproduce the fit phase")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=("fit", "test"), required=True)
    p.add_argument("--out", default=str(B.OUT_DIR))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit-boards", type=int, default=0, help="fit phase: first N fit boards (debug)")
    p.add_argument("--frozen", default=None, help="test phase: frozen weights (default in --out)")
    p.add_argument("--dry-run-fit-boards", type=int, default=0,
                   help="test phase: run the test path on N fit boards only (no test board)")
    args = p.parse_args()
    if args.phase == "fit":
        phase_fit(args)
    else:
        phase_test(args)


if __name__ == "__main__":
    main()
