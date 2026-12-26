"""Train and evaluate the win-probability model.

    PYTHONPATH=backend python backend/scripts/train.py --epochs 40

Trains on masked drafts: each epoch every match is re-masked — kept as the full 3v3 with
probability --p-full, otherwise cut down to a random partial draft state (k_a, k_b known
picks per side), unknown slots set to the trained mask row. The model therefore scores
unfinished drafts directly, marginalizing over how real drafts continued.

Compares against baselines (always-0.5 and logistic regression on brawler presence),
reports log-loss / accuracy / AUC / ECE on a held-out split — both on full comps
(comparable across retrains) and per partial draft state — saves the model + config to
data/processed/winprob.pt, and writes calibration + training-curve charts to docs/.

With --candidates N > 1 it trains N models (seeds seed..seed+N-1) on the SAME split and
keeps the one with the lowest full-comp val logloss (best-of-N). The no-regression gate is
applied to the winner only.

The gate is forward-looking. The newest --gate-frac of games (by battle time) are held out of
training altogether, and the incumbent and the winner are scored on those of them played after
the incumbent's own data ended: games neither model has seen, from after both training windows,
which is the job the live model does. Until 2026-12-20 the gate scored a random in-period val
split instead. The incumbent had trained on most of those rows (a ~0.004 in-sample edge, misread
as seed noise in 2026-08 and turned into the 0.0035 allowance), and against an outside model such
as the 11.5M-game archive model the candidate had the opposite edge: it scored level in-period
but 0.0018 worse on later games. See research_notes/Retrain gate leakage/RESULTS.md.

The allowance is a budget, not a per-step pass: ``gate_drift`` in each model's provenance carries
the loss accepted since the last model that was no worse than its predecessor, and the next
retrain may spend only what is left. A string of small accepted losses cannot add up past one
allowance. If the incumbent records a larger training set than this run, or records none, the
allowance is 0. On 2026-12-03 a crawler-only retrain (~130k games) scored +0.0030 against the
11.5M-game archive model and replaced it on the live site.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bsdraft.constants import PROCESSED_DIR, REPO_ROOT  # noqa: E402
from bsdraft.collect.retrain_inputs import catalog_digest, newly_released  # noqa: E402
from bsdraft.data.reference import pickable_brawlers  # noqa: E402
from bsdraft.data.balance_eras import current_balance_era  # noqa: E402
from bsdraft.data import dataset as D  # noqa: E402
from bsdraft.data import encoders as E  # noqa: E402
from bsdraft.models.winprob import ModelConfig, WinProbNet  # noqa: E402

DOCS = REPO_ROOT / "docs"


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs > lo) & (probs <= hi) if i else (probs >= lo) & (probs <= hi)
        if mask.sum() == 0:
            continue
        total += mask.mean() * abs(probs[mask].mean() - labels[mask].mean())
    return float(total)


# Draft states (known picks per side) sampled during training, besides the full (3, 3).
# (0, 0) is excluded: antisymmetry makes its logit identically 0 with zero gradient, so
# training on it is pure wasted compute — it still predicts exactly 0.5 at inference.
PARTIAL_STATES = np.array([(a, b) for a in range(4) for b in range(4)
                           if (a, b) not in ((3, 3), (0, 0))], dtype=np.int64)


def mask_to_known(team: np.ndarray, k, mask_row: int, rng: np.random.Generator) -> np.ndarray:
    """Keep a uniformly random subset of ``k`` picks per row of a (N, 3) team array and
    replace the rest with ``mask_row``. ``k`` is a scalar or an (N,) array."""
    known = np.argsort(rng.random(team.shape), axis=1) < np.asarray(k).reshape(-1, 1)
    return np.where(known, team, mask_row)


def mask_teams(team_a: np.ndarray, team_b: np.ndarray, mask_row: int, p_full: float,
               rng: np.random.Generator) -> tuple:
    """Masked copies of (N, 3) team arrays. Each row keeps the full comp with probability
    ``p_full``; otherwise a draft state (k_a, k_b) is drawn uniformly from PARTIAL_STATES
    and a uniformly random subset of each team beyond k known picks is replaced by
    ``mask_row``. Fresh masks per call = free augmentation across epochs."""
    n = team_a.shape[0]
    ka = np.full(n, 3, dtype=np.int64)
    kb = np.full(n, 3, dtype=np.int64)
    partial = rng.random(n) >= p_full
    if partial.any():
        states = PARTIAL_STATES[rng.integers(len(PARTIAL_STATES), size=int(partial.sum()))]
        ka[partial], kb[partial] = states[:, 0], states[:, 1]
    return mask_to_known(team_a, ka, mask_row, rng), mask_to_known(team_b, kb, mask_row, rng)


def brawler_diff_features(team_a: np.ndarray, team_b: np.ndarray, n_brawlers: int) -> np.ndarray:
    """+1 per team_a brawler, -1 per team_b brawler — an antisymmetric linear baseline."""
    x = np.zeros((len(team_a), n_brawlers), dtype=np.float32)
    rows = np.arange(len(team_a))[:, None]
    np.add.at(x, (rows, team_a), 1.0)
    np.add.at(x, (rows, team_b), -1.0)
    return x


# Fewest held-out games the gate will judge on. A paired logloss delta between two crawler models
# has a per-game SD near 0.09 (measured 2026-12-20), so 10,000 games give a standard error near
# 0.0009, about the allowance; fewer and the gate is a coin flip.
MIN_GATE_ROWS = 10_000


def stable_val_mask(ts: np.ndarray, val_frac: float) -> np.ndarray:
    """True for validation rows: a splitmix64 hash of each game's battle time, under ``val_frac``.

    The in-window val split (early stopping, best-of-N, the reported metrics). A game keeps its
    side across retrains, so these metrics are never scored on a previous model's training rows.
    Games in the same second share a side, which costs nothing.
    """
    x = np.asarray(ts).astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53) < val_frac


def forward_cutoff(ts: np.ndarray, gate_frac: float, min_rows: int = MIN_GATE_ROWS) -> int:
    """Battle time after which games are held out for the gate. Training uses games at or before it.

    Holds out the newest ``gate_frac`` of games, or ``min_rows`` if that is more (early in a
    balance era, so the first model of the era can be gated after ~2x``min_rows`` games instead
    of 10x), but never more than half. With ``gate_frac`` <= 0 nothing is held out."""
    ts = np.sort(np.asarray(ts))
    n = len(ts)
    if n == 0:
        return 0
    if gate_frac <= 0:
        return int(ts[-1])
    k = min(max(int(np.ceil(gate_frac * n)), min_rows), n // 2)
    return int(ts[n - k - 1]) if k > 0 else int(ts[-1])


def provenance_training_rows(analysis: object) -> int | None:
    """Training-set size an artifact recorded in its ``analysis`` provenance, or None."""
    if not isinstance(analysis, dict):
        return None
    rows = analysis.get("training_rows")
    if isinstance(rows, bool) or not isinstance(rows, (int, float)) or rows <= 0:
        return None
    return int(rows)


def provenance_drift(analysis: object) -> float | None:
    """Gate budget an artifact recorded as spent (``gate_drift``), or None if it records none."""
    if not isinstance(analysis, dict):
        return None
    d = analysis.get("gate_drift")
    if isinstance(d, bool) or not isinstance(d, (int, float)) or not np.isfinite(d) or d < 0:
        return None
    return float(d)


def gate_rows(held_out_ts: np.ndarray, incumbent_analysis: object) -> tuple[np.ndarray, str]:
    """Which held-out games the gate scores, and why it narrowed them ("" when it didn't).

    The candidate never trained on any held-out game. The incumbent may have, if its data runs
    later than this run's cutoff (a model published before 2026-12-20, or a manual run), so only
    games after its recorded ``end_ts`` count. With no ``end_ts`` on record every held-out game is
    scored, which may favour the incumbent.
    """
    held_out_ts = np.asarray(held_out_ts)
    a = incumbent_analysis if isinstance(incumbent_analysis, dict) else {}
    end = a.get("end_ts")
    if isinstance(end, bool) or not isinstance(end, (int, float)) or end <= 0:
        return np.ones(len(held_out_ts), dtype=bool), (
            "the incumbent records no data end; every held-out game is scored, which may "
            "favour it")
    mask = held_out_ts > end
    if mask.all():
        return mask, ""
    return mask, (f"the incumbent trained on games up to ts {int(end)}, so only held-out games "
                  "after that are scored")


def effective_full_delta(max_full_delta: float, train_rows: int,
                         incumbent_rows: int | None,
                         incumbent_drift: float | None = 0.0) -> tuple[float, str]:
    """The gate's allowance for this run, and why it was tightened ("" when it wasn't).

    ``--max-full-delta`` is a budget for loss between models trained on comparable data, shared
    by a whole run of retrains: ``incumbent_drift`` is the part earlier retrains already spent
    (see ``next_gate_drift``). It does not apply when the incumbent learned from more data,
    because then any loss is a real step down. An incumbent that records no training-set size
    is treated as larger. One that records no drift predates drift tracking; its budget is
    treated as spent.
    """
    if max_full_delta <= 0:
        return max_full_delta, ""
    if incumbent_rows is None:
        return 0.0, "the incumbent records no training-set size"
    if incumbent_rows > train_rows:
        return 0.0, (f"the incumbent was trained on {incumbent_rows:,} rows, "
                     f"more than this run's {train_rows:,}")
    if incumbent_drift is None:
        return 0.0, "the incumbent records no gate drift, so its budget is treated as spent"
    if incumbent_drift > 0:
        left = max(0.0, max_full_delta - incumbent_drift)
        return left, (f"earlier retrains already accepted {incumbent_drift:.4f} of the "
                      f"{max_full_delta} budget since the last model that was no worse")
    return max_full_delta, ""


def next_gate_drift(incumbent_drift: float | None, delta: float) -> float:
    """Budget spent once this candidate replaces the incumbent: a running sum of accepted losses,
    floored at 0, so a model that scores no worse than its predecessor restores the budget."""
    return max(0.0, (incumbent_drift or 0.0) + delta)


def _fmt_drift(d: float | None) -> str:
    return "none recorded" if d is None else f"{d:.4f}"


def _npz_analysis(path: Path) -> dict:
    """The ``_analysis`` provenance stored in a served .npz ({} if absent or malformed)."""
    try:
        with np.load(path, allow_pickle=False) as z:
            if "_analysis" not in z.files:
                return {}
            out = json.loads(z["_analysis"].item())
    except (OSError, ValueError):
        return {}
    return out if isinstance(out, dict) else {}


def _train_candidate(seed: int, cfg: ModelConfig, args, shared: dict) -> dict:
    """Train one masked model at ``seed`` and score it on the SHARED held-out split.

    Returns the fitted (best-epoch) model plus its full-comp val metrics and training curves.
    Deliberately does no artifact writing, no gate check, and no partial-state eval — the caller
    keeps only the winning candidate and does those once. Every candidate reads the same
    seed-independent tensors from ``shared`` (including the val split), so candidates differ
    purely in weight init and per-epoch mask draws and are directly comparable on identical rows.
    """
    ta, tb, mp, mo = shared["ta"], shared["tb"], shared["mp"], shared["mo"]
    tr_i, vai, yv = shared["tr_i"], shared["vai"], shared["yv"]
    ta_tr, tb_tr = shared["ta_tr"], shared["tb_tr"]
    y_tr, wt_tr, mp_tr, mo_tr = shared["y_tr"], shared["wt_tr"], shared["mp_tr"], shared["mo_tr"]

    torch.manual_seed(seed)
    model = WinProbNet(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    rng = np.random.default_rng(seed)

    # Fixed masked copy of the val split (same p-full mixture as training): early stopping
    # runs on this — it contains full comps, so full-comp regressions still move it — while
    # the headline metrics below stay unmasked and comparable across retrains.
    va_m, vb_m = mask_teams(shared["ta_val_np"], shared["tb_val_np"], cfg.mask_row, args.p_full,
                            np.random.default_rng(seed + 1))
    tam_v, tbm_v = torch.from_numpy(va_m), torch.from_numpy(vb_m)

    def batches(n_rows, bs):
        order = torch.randperm(n_rows)
        for k in range(0, n_rows, bs):
            yield order[k:k + bs]

    # Early stopping tracks the mixed (masked) loss — the model's actual job — while the
    # full-comp loss is recorded alongside so a full-comp regression is visible per epoch.
    history_mix, history_full = [], []
    best_ll, best_state, bad, patience = float("inf"), None, 0, 6
    # Only unmasked training slots through the selected epoch count as evidence.
    # Neither early-stopping examples nor the forward holdout can unlock a row.
    observed = np.zeros(cfg.num_brawlers + 1, dtype=bool)
    for _ in range(args.epochs):
        ta_m, tb_m = mask_teams(ta_tr, tb_tr, cfg.mask_row, args.p_full, rng)
        observed[ta_m] = observed[tb_m] = True
        tam, tbm = torch.from_numpy(ta_m), torch.from_numpy(tb_m)
        model.train()
        for bi in batches(len(tr_i), args.batch):
            opt.zero_grad()
            logit = model(tam[bi], tbm[bi], mp_tr[bi], mo_tr[bi])
            loss = (bce(logit, y_tr[bi]) * wt_tr[bi]).mean()
            loss.backward()
            opt.step()
        trained_ids = sorted(b for b, row in E.brawler_encoder().items() if observed[row])
        validation = model.eval().with_untrained_fallbacks(trained_ids)
        with torch.no_grad():
            pv_mix = torch.sigmoid(validation(tam_v, tbm_v, mp[vai], mo[vai])).numpy()
            pv_full = torch.sigmoid(validation(ta[vai], tb[vai], mp[vai], mo[vai])).numpy()
        vll = log_loss(yv, pv_mix, labels=[0, 1])
        history_mix.append(vll)
        history_full.append(float(log_loss(yv, pv_full, labels=[0, 1])))
        if vll < best_ll - 1e-4:
            best_ll, bad = vll, 0
            best_state = {k: v.clone() for k, v in validation.state_dict().items()}
            best_trained_ids = trained_ids
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pv = torch.sigmoid(model(ta[vai], tb[vai], mp[vai], mo[vai])).numpy()
        pv_mix = torch.sigmoid(model(tam_v, tbm_v, mp[vai], mo[vai])).numpy()
    return {
        "seed": seed, "model": model, "pv": pv, "trained_brawler_ids": best_trained_ids,
        "m_ll": float(log_loss(yv, pv, labels=[0, 1])),
        "m_auc": float(roc_auc_score(yv, pv)),
        "m_acc": float(((pv > 0.5) == yv.astype(bool)).mean()),
        "m_ece": float(expected_calibration_error(pv, yv)),
        "mix_ll": float(log_loss(yv, pv_mix, labels=[0, 1])),
        "history_mix": history_mix, "history_full": history_full,
    }


def _served_probs(path: Path, team_a: np.ndarray, team_b: np.ndarray,
                  map_idx: np.ndarray, mode_idx: np.ndarray) -> np.ndarray:
    """Score encoded full comps with a served ``.npz`` exactly as the API does.

    The artifact carries its own pinned vocabulary, so it may come from a different trainer or
    catalog snapshot than this run (the published model is not always this script's output).
    Rows are decoded back to brawler/map ids and mode names and scored through
    ``WinProbModel``; ids the artifact never pinned get its fallback rows, as in production."""
    from bsdraft.models.serve import WinProbModel
    served = WinProbModel(path)
    if not served.available:
        raise SystemExit(f"baseline {path} could not be loaded as a served model")
    brawler_ids = {i: b for b, i in E.brawler_encoder().items()}
    map_ids = {i: m for m, i in E.map_encoder().items()}
    modes = {i: name for name, i in E.mode_encoder().items()}
    probs = np.empty(len(team_a), dtype=np.float64)
    for mi, oi in np.unique(np.stack([map_idx, mode_idx], axis=1), axis=0):
        sel = np.flatnonzero((map_idx == mi) & (mode_idx == oi))
        a = [[brawler_ids[int(x)] for x in row] for row in team_a[sel]]
        b = [[brawler_ids[int(x)] for x in row] for row in team_b[sel]]
        probs[sel] = served.prob_batch(a, b, map_ids.get(int(mi), 0), modes.get(int(oi), ""))
    if not np.isfinite(probs).all():
        raise SystemExit(f"baseline {path} produced non-finite probabilities")
    return probs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--halflife-days", type=float, default=30.0)
    ap.add_argument("--all-eras", action="store_true",
                    help="explicit research/backtest mode: train on pre-balance history too")
    ap.add_argument("--min-ts", type=int, default=0,
                    help="custom inclusive UTC epoch cutoff; mutually exclusive with --all-eras")
    # On by default since 2026-09-03. It was `store_true`, and collect.py's unattended
    # --retrain-on-shift argv never passed it, so every automatic retrain quietly produced a
    # model without the term and published it — the deployed artifact lost the capability for a
    # full retrain cycle with nothing erroring. Two other guards now back this up: collect.py
    # names the flag explicitly, and export_model.py refuses a capability downgrade.
    # This is only the default for NEW training runs. ModelConfig.class_synergy stays
    # default-False deliberately: that default is deserialization semantics for checkpoints
    # written before the term existed (the paired-baseline load below rebuilds a ModelConfig
    # from a stored config dict, and would fail load_state_dict if "absent" meant "on").
    ap.add_argument("--class-synergy", action=argparse.BooleanOptionalAction, default=True,
                    help="learnable symmetric class x class within-team synergy matrix "
                         "(archetype-level; pools every same-class pairing into one estimate), "
                         "interpretable as 'which archetype pairs win together'. On by default; "
                         "--no-class-synergy trains without it. The learned signal is weak "
                         "— see docs/model-evaluation.md.")
    ap.add_argument("--p-full", type=float, default=0.7,
                    help="probability a training example keeps its full 3v3 (rest are masked "
                         "to random partial draft states). 0.7 held full-comp parity with the "
                         "unmasked control while matching 0.5's partial-state quality; raise "
                         "it if the paired full-comp gate ever regresses")
    ap.add_argument("--max-full-delta", type=float, default=0.002,
                    help="hard gate: abort (exit 1, no artifacts written) if full-comp val "
                         "logloss exceeds the incumbent's by more than this, on val rows the "
                         "incumbent never trained on. A budget shared by consecutive retrains: "
                         "loss already accepted since the last no-worse model (gate_drift) is "
                         "subtracted. 0 when the incumbent records a larger training set, or "
                         "none, or no gate_drift. Set <0 to disable.")
    ap.add_argument("--baseline", type=Path, default=None,
                    help="model the regression gate compares against, scored on this run's val "
                         "rows: a served .npz (what the API runs) or a .pt checkpoint. Default: "
                         "data/processed/winprob.npz if present, else winprob.pt. Unattended "
                         "runs should point this at the PUBLISHED artifact — the model on the "
                         "site is not always this script's last output.")
    ap.add_argument("--gate-frac", type=float, default=0.10,
                    help="hold the newest this fraction of games (by battle time; at least "
                         "10,000, at most half) out of training. The regression gate scores the "
                         "incumbent and the winner on "
                         "the held-out games played after the incumbent's own data. 0 trains on "
                         "every game and leaves the gate nothing to score.")
    ap.add_argument("--wait-for-data", action="store_true",
                    help="Exit 75 before training if a scheduled retrain needs more games")
    ap.add_argument("--require-baseline", action="store_true",
                    help="exit 1 (no artifacts written) if no paired baseline could be scored, "
                         "instead of training ungated. Set on every unattended retrain.")
    ap.add_argument("--seed", type=int, default=0,
                    help="base RNG seed for weight init and masking; with --candidates N the "
                         "models use seeds seed..seed+N-1. The train/val split does not depend "
                         "on it: it is a hash of each game's battle time (stable_val_mask), the "
                         "same in every run, so candidates and retrains share val rows.")
    ap.add_argument("--candidates", type=int, default=1,
                    help="best-of-N: train this many models (seeds seed..seed+N-1) on the SAME "
                         "split and keep the lowest full-comp val logloss; the gate is applied to "
                         "the winner only. Seeds move full-comp val logloss by up to ~0.0005; "
                         "keeping the best of N keeps that luck from deciding the gate. Costs Nx "
                         "training time.")
    args = ap.parse_args()

    if args.candidates < 1:
        raise SystemExit("--candidates must be >= 1")
    if not 0 <= args.gate_frac < 1:
        raise SystemExit("--gate-frac must be in [0, 1)")
    if args.min_ts < 0:
        raise SystemExit("--min-ts must be >= 0")
    if args.all_eras and args.min_ts:
        raise SystemExit("--all-eras and --min-ts are mutually exclusive")

    era = current_balance_era()
    if args.all_eras:
        analysis_start_ts, analysis_era_id = 0, ""
    elif args.min_ts:
        analysis_start_ts = args.min_ts
        analysis_era_id = era.id if era and era.start_ts == analysis_start_ts else f"custom:{analysis_start_ts}"
    elif era:
        analysis_start_ts, analysis_era_id = era.start_ts, era.id
    else:
        analysis_start_ts, analysis_era_id = 0, ""

    # Global numpy seed for anything left using it. The split no longer does (stable_val_mask);
    # per-candidate weight init and mask draws are seeded inside _train_candidate.
    np.random.seed(args.seed)

    ds = D.build_dataset(min_ts=analysis_start_ts)
    n = len(ds)
    print(f"dataset ({analysis_era_id or 'all eras'}): {D.summary(ds)}")
    released = {b.id for b in pickable_brawlers()}
    if args.wait_for_data:
        if not args.require_baseline or not args.baseline or args.baseline.suffix != ".npz":
            raise SystemExit("--wait-for-data requires --baseline MODEL.npz --require-baseline")
        if args.all_eras or args.min_ts or not era:
            raise SystemExit("Automatic retraining needs the active balance era")
        # Start after at least one normal crawler batch of eligible games.
        if n < 5000:
            print(f"Waiting for current-era data ({n}/5000 labeled games)")
            raise SystemExit(75)
    if n < 200:
        print("Not enough labeled data yet — let the crawl collect more, then retrain.")
        return

    ta, tb = torch.tensor(ds.team_a), torch.tensor(ds.team_b)
    mp, mo = torch.tensor(ds.map_idx), torch.tensor(ds.mode_idx)
    y = torch.tensor(ds.y)

    # Forward holdout: the newest --gate-frac of games stay out of training entirely, and the gate
    # scores on them. They come after this run's data, like the games the live model predicts. A
    # random in-period split flatters whichever model trained on the same weeks (2026-12-20).
    fwd_cut = forward_cutoff(ds.ts, args.gate_frac)
    in_window = ds.ts <= fwd_cut
    held_i = np.flatnonzero(~in_window)

    # recency weights (time-decay, normalized to mean 1 over the training window)
    tmax = int(ds.ts[in_window].max())
    if tmax > 0:
        w = np.power(0.5, (tmax - ds.ts) / (args.halflife_days * 86400.0)).astype(np.float32)
        w = w / w[in_window].mean()
    else:
        w = np.ones(n, dtype=np.float32)
    wt = torch.tensor(w)

    # In-window val split for early stopping and best-of-N, the same in every run.
    is_val = stable_val_mask(ds.ts, args.val_frac)
    val_i, tr_i = np.flatnonzero(in_window & is_val), np.flatnonzero(in_window & ~is_val)
    n_val = len(val_i)
    if n_val == 0 or len(tr_i) == 0:
        raise SystemExit(f"train/val split left an empty side ({len(tr_i)} train, {n_val} val)")
    if len(held_i):
        print(f"held out of training for the gate: the newest {len(held_i):,} games "
              f"(ts > {fwd_cut})")
    vai, tri = torch.tensor(val_i), torch.tensor(tr_i)
    yv = ds.y[val_i]
    if args.wait_for_data:
        new = newly_released(args.baseline, released)
        observed = set(np.unique(ds.team_a[tr_i])) | set(np.unique(ds.team_b[tr_i]))
        unseen = sorted(b for b in new if E.encode_brawler(b) not in observed)
        if unseen or len(np.unique(yv)) < 2 or len(np.unique(ds.y[tr_i])) < 2:
            print(f"Waiting for both outcomes and training examples for released IDs {unseen}")
            raise SystemExit(75)

    def net_probs(net: nn.Module, rows: np.ndarray) -> np.ndarray:
        r = torch.tensor(rows)
        with torch.no_grad():
            return torch.sigmoid(net(ta[r], tb[r], mp[r], mo[r])).numpy()

    # --- baselines (seed-independent given the split) ---
    const_ll = log_loss(yv, np.full_like(yv, 0.5), labels=[0, 1])
    x_tr = brawler_diff_features(ds.team_a[tr_i], ds.team_b[tr_i], E.num_brawlers())
    x_va = brawler_diff_features(ds.team_a[val_i], ds.team_b[val_i], E.num_brawlers())
    logreg = LogisticRegression(max_iter=2000, C=1.0)
    logreg.fit(x_tr, ds.y[tr_i])
    p_lr = logreg.predict_proba(x_va)[:, 1]
    lr_ll, lr_auc = log_loss(yv, p_lr, labels=[0, 1]), roc_auc_score(yv, p_lr)
    lr_acc = float(((p_lr > 0.5) == yv.astype(bool)).mean())

    # --- paired no-regression baseline ---
    # The incumbent model and this run's winner, scored on the same held-out games, which neither
    # trained on (gate_rows). Comparing against docs/metrics.json alone would mix data drift into
    # the delta. The incumbent is the served .npz by default — on 2026-12-01 the published model
    # was trained outside this script (11.5M archived Ranked games), and a CI runner has no
    # winprob.pt at all, so a .pt-only gate silently skipped and let a small-data retrain
    # overwrite it.
    baseline = None
    baseline_path = args.baseline
    if baseline_path is None:
        npz_default = PROCESSED_DIR / "winprob.npz"
        baseline_path = npz_default if npz_default.exists() else PROCESSED_DIR / "winprob.pt"
    pb, gi, prev, rows_why = None, None, None, ""
    incumbent_analysis: dict = {}
    if not baseline_path.exists():
        print(f"no baseline at {baseline_path} — the regression gate cannot run")
    elif baseline_path.suffix == ".npz":
        incumbent_analysis = _npz_analysis(baseline_path)
    else:
        ck = torch.load(baseline_path, map_location="cpu", weights_only=True)
        incumbent_analysis = ck.get("analysis") or {}
        # Filter to current ModelConfig fields so a checkpoint written with a since-removed
        # config key (e.g. a retired experimental term) still loads as the paired baseline.
        pcfg = ModelConfig(**{k: v for k, v in ck["config"].items()
                              if k in ModelConfig.__dataclass_fields__})
        if (pcfg.num_brawlers, pcfg.num_maps, pcfg.num_modes) == (
                E.num_brawlers(), E.num_maps(), E.num_modes()):
            prev = WinProbNet(pcfg)
            prev.load_state_dict(ck["state_dict"])
            prev = prev.eval().with_untrained_fallbacks(
                incumbent_analysis.get("trained_brawler_ids", []))
        else:
            print(f"{baseline_path.name} was trained on a different vocabulary — skipping the "
                  "paired baseline")
    if baseline_path.exists() and (baseline_path.suffix == ".npz" or prev is not None):
        keep, rows_why = gate_rows(ds.ts[held_i], incumbent_analysis)
        gi = held_i[keep]
        if rows_why:
            print(f"gate rows: {len(gi):,} of {len(held_i):,} held-out games; {rows_why}")
        if len(gi) < MIN_GATE_ROWS or len(np.unique(ds.y[gi])) < 2:
            short = (f"only {len(gi):,} held-out games that neither model trained on "
                     f"(the gate needs {MIN_GATE_ROWS:,})")
            if args.wait_for_data:
                print(f"Waiting for games: {short}")
                raise SystemExit(75)
            if args.require_baseline:
                raise SystemExit(f"--require-baseline: {short} — no artifacts written")
            print(f"{short} — the regression gate cannot run")
            gi = None
        elif prev is not None:
            pb = net_probs(prev, gi)
        else:
            pb = _served_probs(baseline_path, ds.team_a[gi], ds.team_b[gi],
                               ds.map_idx[gi], ds.mode_idx[gi])
    if pb is not None:
        yg = ds.y[gi]
        baseline = {
            "path": str(baseline_path),
            "logloss": float(log_loss(yg, pb, labels=[0, 1])),
            "acc": float(((pb > 0.5) == yg.astype(bool)).mean()),
            "auc": float(roc_auc_score(yg, pb)),
            "ece": float(expected_calibration_error(pb, yg)),
            "training_rows": provenance_training_rows(incumbent_analysis),
            "gate_drift": provenance_drift(incumbent_analysis),
            "gate_rows": int(len(gi)),
            "gate_rows_why": rows_why or None,
        }
        print(f"paired baseline: {baseline_path} (full-comp logloss {baseline['logloss']:.4f} "
              f"on {len(gi):,} held-out games)")
    elif args.require_baseline:
        raise SystemExit(f"--require-baseline: no paired baseline scored from {baseline_path} — "
                         "no artifacts written")

    cfg = ModelConfig(E.num_brawlers(), E.num_maps(), E.num_modes(), mask_row=E.num_brawlers(),
                      class_synergy=args.class_synergy)

    # Seed-independent tensors every candidate reuses; passed by reference, never mutated.
    shared = {
        "ta": ta, "tb": tb, "mp": mp, "mo": mo,
        "tr_i": tr_i, "vai": vai, "yv": yv,
        "ta_tr": ds.team_a[tr_i], "tb_tr": ds.team_b[tr_i],
        "ta_val_np": ds.team_a[val_i], "tb_val_np": ds.team_b[val_i],
        "y_tr": y[tri], "wt_tr": wt[tri], "mp_tr": mp[tri], "mo_tr": mo[tri],
    }

    # --- best-of-N: train candidates on the shared split, keep the lowest full-comp val logloss ---
    n_cand = args.candidates
    candidates = []
    for i in range(n_cand):
        seed = args.seed + i
        if n_cand > 1:
            print(f"\n--- candidate {i + 1}/{n_cand} (seed {seed}) …")
        c = _train_candidate(seed, cfg, args, shared)
        if baseline:
            c["gate_p"] = net_probs(c["model"], gi)
            c["gate_ll"] = float(log_loss(ds.y[gi], c["gate_p"], labels=[0, 1]))
        candidates.append(c)
        if n_cand > 1:
            d = f"{c['gate_ll'] - baseline['logloss']:+.4f}" if baseline else "n/a"
            print(f"    full-comp val logloss {c['m_ll']:.4f}  (held-out delta vs incumbent {d})")
    best = min(candidates, key=lambda c: c["m_ll"])
    if n_cand > 1:
        lls = ", ".join(f"{c['m_ll']:.4f}" for c in candidates)
        print(f"\n=== best-of-{n_cand}: chose seed {best['seed']} "
              f"(full-comp val logloss {best['m_ll']:.4f}, lowest of [{lls}]) ===")

    # Gate allowance for this run: what is left of the budget, between comparable training sets.
    train_rows = int(len(tr_i))
    gate_delta, gate_why = (effective_full_delta(args.max_full_delta, train_rows,
                                                 baseline["training_rows"], baseline["gate_drift"])
                            if baseline else (args.max_full_delta, ""))
    drift_after = 0.0   # an ungated model starts a fresh budget

    # Bind the winning candidate into the names the rest of the routine (report, gate, charts) uses.
    model = best["model"]
    pv = best["pv"]
    m_ll, m_auc, m_acc, m_ece = best["m_ll"], best["m_auc"], best["m_acc"], best["m_ece"]
    mix_ll = best["mix_ll"]
    history_mix, history_full = best["history_mix"], best["history_full"]
    chosen_seed = best["seed"]

    print("\n=== validation metrics, full comps (logloss/ECE: lower better; acc/AUC: higher better) ===")
    print(f"{'model':<22}{'logloss':>10}{'acc':>8}{'AUC':>8}{'ECE':>8}")
    print(f"{'always 0.5':<22}{const_ll:>10.4f}{0.5:>8.3f}{'-':>8}{'-':>8}")
    print(f"{'logreg (brawlers)':<22}{lr_ll:>10.4f}{lr_acc:>8.3f}{lr_auc:>8.3f}{'-':>8}")
    print(f"{'embedding net':<22}{m_ll:>10.4f}{m_acc:>8.3f}{m_auc:>8.3f}{m_ece:>8.3f}")
    fwd = None
    if len(held_i) and len(np.unique(ds.y[held_i])) == 2:
        p_fwd = net_probs(model, held_i)
        fwd = {"rows": int(len(held_i)), "after_ts": fwd_cut,
               "logloss": float(log_loss(ds.y[held_i], p_fwd, labels=[0, 1])),
               "auc": float(roc_auc_score(ds.y[held_i], p_fwd))}
        print(f"{'  on held-out games':<22}{fwd['logloss']:>10.4f}{'':>8}{fwd['auc']:>8.3f}"
              f"   ({fwd['rows']:,} newest games, never trained on)")
    if baseline:
        yg, pg = ds.y[gi], best["gate_p"]
        g_auc = float(roc_auc_score(yg, pg))
        print(f"on the {baseline['gate_rows']:,} gate games:")
        print(f"{'  incumbent':<22}{baseline['logloss']:>10.4f}{baseline['acc']:>8.3f}"
              f"{baseline['auc']:>8.3f}{baseline['ece']:>8.3f}")
        print(f"{'  embedding net':<22}{best['gate_ll']:>10.4f}"
              f"{float(((pg > 0.5) == yg.astype(bool)).mean()):>8.3f}{g_auc:>8.3f}"
              f"{expected_calibration_error(pg, yg):>8.3f}")
        delta = best["gate_ll"] - baseline["logloss"]
        drift_after = next_gate_drift(baseline["gate_drift"], delta)
        print(f"paired full-comp delta vs incumbent (held-out games): "
              f"logloss {delta:+.4f}  AUC {g_auc - baseline['auc']:+.4f}; "
              f"gate drift {_fmt_drift(baseline['gate_drift'])} -> {drift_after:.4f}")
        # Hard gate BEFORE any artifact is written. With best-of-N the gate judges the WINNER —
        # if even the best of N candidates regressed past the threshold, publish nothing, so the
        # unattended crawler path can't ratchet a regression in (this run's winprob.pt would
        # otherwise become the next run's baseline).
        if gate_why:
            print(f"regression gate allowance {args.max_full_delta} -> {gate_delta}: {gate_why}")
        if 0 <= gate_delta < delta:
            raise SystemExit(
                f"full-comp regression gate: best-of-{n_cand} paired logloss delta {delta:+.4f} "
                f"exceeds the allowance {gate_delta} — no artifacts written. "
                + (f"Kept the incumbent: {gate_why}." if gate_why else
                   "Raise --p-full (more full-comp weight) or --candidates (more seeds) and retrain."))

    # --- partial-draft states: how much is knowing more of the draft worth? ---
    # Each row masks the whole val split to one fixed (known_ours, known_theirs) state.
    # The 1v0 row is also compared against a shrunk brawler-map winrate marginal built on the
    # train split — the cheapest possible single-pick predictor. If the net loses to it, the
    # mask-in-mean design is washing out the single-pick signal and needs rework.
    wins = np.zeros((E.num_maps(), int(cfg.mask_row) + 1), dtype=np.float64)
    games = np.zeros_like(wins)
    for team, won in ((ds.team_a[tr_i], ds.y[tr_i]), (ds.team_b[tr_i], 1.0 - ds.y[tr_i])):
        for j in range(3):
            np.add.at(games, (ds.map_idx[tr_i], team[:, j]), 1.0)
            np.add.at(wins, (ds.map_idx[tr_i], team[:, j]), won)
    emp_wr = (wins + 5.0) / (games + 10.0)   # shrunk toward 0.5 with 10 pseudo-games

    partial_metrics = {"mixture_logloss": mix_ll, "p_full": args.p_full, "states": {}}
    print("\n=== partial draft states, val (value of knowing more of the draft) ===")
    print(f"{'state':<10}{'logloss':>10}{'AUC':>8}{'ECE':>8}{'mean|p-.5|':>12}")
    for ka, kb in ((1, 0), (1, 1), (2, 1), (2, 2), (3, 2), (3, 3)):
        srng = np.random.default_rng(chosen_seed + 100 + 10 * ka + kb)
        sa_np = mask_to_known(ds.team_a[val_i], ka, cfg.mask_row, srng)
        sb_np = mask_to_known(ds.team_b[val_i], kb, cfg.mask_row, srng)
        sa, sb = torch.from_numpy(sa_np), torch.from_numpy(sb_np)
        with torch.no_grad():
            ps = torch.sigmoid(model(sa, sb, mp[vai], mo[vai])).numpy()
        s_ll = float(log_loss(yv, ps, labels=[0, 1]))
        s_auc = float(roc_auc_score(yv, ps))
        s_ece = float(expected_calibration_error(ps, yv))
        spread = float(np.abs(ps - 0.5).mean())
        partial_metrics["states"][f"{ka}v{kb}"] = {
            "logloss": s_ll, "auc": s_auc, "ece": s_ece, "mean_abs_edge": spread,
        }
        print(f"{f'{ka}v{kb}':<10}{s_ll:>10.4f}{s_auc:>8.3f}{s_ece:>8.3f}{spread:>12.3f}")
        if (ka, kb) == (1, 0):
            known_ids = sa_np[sa_np != cfg.mask_row]                     # the one known pick/row
            p_emp = emp_wr[ds.map_idx[val_i], known_ids]
            e_ll = float(log_loss(yv, p_emp, labels=[0, 1]))
            partial_metrics["empirical_1v0_logloss"] = e_ll
            verdict = "net >= empirical marginal, OK" if s_ll <= e_ll else \
                "NET LOSES to the empirical marginal — single-pick signal is being washed out"
            print(f"{'  1v0 emp':<10}{e_ll:>10.4f}{'-':>8}{'-':>8}{'-':>12}   {verdict}")

    # --- save artifacts ---
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    # Provenance export_model.py copies into the served .npz's ``_analysis``. ``training_rows`` is
    # what the next run's gate reads to decide whether its noise allowance applies.
    # ``end_ts`` tells it which held-out games this model never saw; ``gate_drift`` is the loss
    # budget already spent (next_gate_drift).
    analysis = {"era_id": analysis_era_id, "start_ts": analysis_start_ts,
                "end_ts": tmax, "training_rows": train_rows, "gate_drift": drift_after,
                "trained_brawler_ids": best["trained_brawler_ids"],
                "catalog_sha256": catalog_digest(), "released_ids": sorted(released)}
    # The exact vocabulary this model was trained against, by embedding row. export_model.py
    # compares these ids to the live reference at export time — identity, not just counts, so
    # a same-size catalog swap between train and export fails loudly instead of silently
    # re-pinning ids onto neighbours' trained rows.
    map_rows = np.bincount(ds.map_idx[tr_i], minlength=E.num_maps())
    trained_vocab = {
        "brawler_ids": [int(b) for b, _ in sorted(E.brawler_encoder().items(), key=lambda kv: kv[1])],
        "map_ids": [int(m) for m, _ in sorted(E.map_encoder().items(), key=lambda kv: kv[1])],
        "modes": [s for s, _ in sorted(E.mode_encoder().items(), key=lambda kv: kv[1])],
        # Training rows per map, aligned with map_ids. The vocab is the whole ranked-mode catalog,
        # most of which never carries a game; export_model.py pins only rows these counts show
        # were actually learned, so an untrained map serves the mean trained row, not its init.
        "map_train_rows": [int(map_rows[r]) for _, r in
                           sorted(E.map_encoder().items(), key=lambda kv: kv[1])],
    }
    torch.save({
        "state_dict": model.state_dict(),
        "config": cfg.to_dict(),
        "vocab": trained_vocab,
        "analysis": analysis,
    },
               PROCESSED_DIR / "winprob.pt")
    DOCS.mkdir(parents=True, exist_ok=True)
    metrics = {
        "n_total": n, "n_val": int(n_val), "n_held_out": int(len(held_i)),
        # The winner on the newest games, which it never trained on (None if none were held out).
        "forward": fwd,
        "analysis_era_id": analysis_era_id,
        "analysis_start_ts": analysis_start_ts,
        "const": {"logloss": float(const_ll)},
        "logreg": {"logloss": float(lr_ll), "acc": lr_acc, "auc": float(lr_auc)},
        "embedding": {"logloss": float(m_ll), "acc": m_acc, "auc": float(m_auc), "ece": m_ece},
        "embedding_partial": partial_metrics,
        # Incumbent scored on the held-out games neither model trained on (gate_rows).
        "baseline_prev_checkpoint": baseline,
        # Best-of-N provenance: which seed shipped and how the candidates compared (empty deltas
        # when there was no paired baseline, e.g. after a vocabulary change).
        "n_candidates": n_cand,
        "chosen_seed": chosen_seed,
        "analysis": analysis,
        "gate": {"max_full_delta": args.max_full_delta, "applied": gate_delta,
                 "tightened_because": gate_why or None,
                 "rows": baseline["gate_rows"] if baseline else None,
                 "held_out_after_ts": fwd_cut if len(held_i) else None,
                 "drift_before": baseline["gate_drift"] if baseline else None,
                 "drift_after": drift_after},
        "candidates": [{"seed": c["seed"], "logloss": c["m_ll"],
                        "delta": (c["gate_ll"] - baseline["logloss"]) if baseline else None}
                       for c in candidates],
    }
    (DOCS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history_mix, marker="o", ms=3, label="masked mixture")
    ax[0].plot(history_full, marker="o", ms=3, label="full comps")
    ax[0].axhline(0.6931, ls="--", c="gray", label="always 0.5")
    ax[0].axhline(lr_ll, ls=":", c="orange", label="logreg (full comps)")
    ax[0].set_title("validation log-loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    edges = np.linspace(0, 1, 11)
    mids, accs = [], []
    for i in range(10):
        m = (pv > edges[i]) & (pv <= edges[i + 1]) if i else (pv >= edges[i]) & (pv <= edges[i + 1])
        if m.sum():
            mids.append(pv[m].mean()); accs.append(yv[m].mean())
    ax[1].plot([0, 1], [0, 1], ls="--", c="gray")
    ax[1].plot(mids, accs, marker="o")
    ax[1].set_title(f"calibration (ECE={m_ece:.3f})")
    ax[1].set_xlabel("predicted P(win)"); ax[1].set_ylabel("observed win-rate")
    fig.tight_layout()
    fig.savefig(DOCS / "training.png", dpi=120)

    print(f"\nsaved model  -> {PROCESSED_DIR / 'winprob.pt'}")
    print(f"saved charts -> {DOCS / 'training.png'}")
    print(f"saved metrics-> {DOCS / 'metrics.json'}")


if __name__ == "__main__":
    main()
