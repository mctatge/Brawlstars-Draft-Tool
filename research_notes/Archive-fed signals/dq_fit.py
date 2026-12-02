"""Stage-weight fit (DESIGN.md v2): antisymmetric board features, L2 logistic without intercept,
C by lobby-grouped 5-fold CV, ``w_k proportional to max(beta_k, 0) / sd_k`` per group with role fixed at 0.10.

Features. For group g and component k, a board's raw feature is
``r_gk = E_orders[sum_A dev_k - sum_B dev_k]`` over the picks made in group-g states, where
``dev_k`` is the pick's within-state deviation from the candidates' mean. Dividing by the pooled
within-state sd of k in group g (``sqrt(sum SS / sum df)`` over the training boards' states)
gives the standardized feature ``x_gk``. One logistic regression takes the features of both
groups at once (OPEN: map, model, counter, synergy, exposure, response; LAST: map, model,
counter, synergy) and its coefficients are turned into weights group by group.

Why ``beta / sd``. Within a state the blend ranks candidates by ``sum_k w_k v_k``; the logistic
predictor is ``sum_k beta_k (v_k - mean) / sd_k``. Equal rankings need ``w_k`` proportional to
``beta_k / sd_k``; negative coefficients are floored at zero because blend weights must be
non-negative.
"""
from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression

from bsdraft.engine import scoring as S

ROLE_WEIGHT = 0.10
N_FOLDS = 5
FOLD_SALT = "archive-signals-dq-fold-v1"
C_GRID = tuple(float(c) for c in np.logspace(-5, 3, 17))


def fold_of(lobby_id: str, k: int = N_FOLDS) -> int:
    """Deterministic lobby -> fold, independent of row order and library versions."""
    return int(hashlib.sha256(f"{FOLD_SALT}/{lobby_id}".encode()).hexdigest()[:12], 16) % k


def feature_names(comps_by_group: Mapping[str, Sequence[str]]) -> List[Tuple[str, str]]:
    return [(g, k) for g in (S.GROUP_OPEN, S.GROUP_LAST) for k in comps_by_group[g]]


def pooled_sd(results: Sequence[dict], names) -> Dict[Tuple[str, str], float]:
    out = {}
    for g, k in names:
        ss = math.fsum(r["ss"][g][k] for r in results)
        df = sum(r["df"][g][k] for r in results)
        out[(g, k)] = math.sqrt(ss / df) if df > 0 and ss > 0 else float("nan")
    return out


def design(results: Sequence[dict], names, sd) -> np.ndarray:
    X = np.array([[r["feat"][g][k] for g, k in names] for r in results], dtype=float)
    scale = np.array([sd[n] for n in names], dtype=float)
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError(f"degenerate pooled sd: {dict(zip(names, scale))}")
    return X / scale


def fit_beta(X: np.ndarray, y: np.ndarray, C: float) -> np.ndarray:
    m = LogisticRegression(C=C, fit_intercept=False, solver="lbfgs", max_iter=100_000, tol=1e-10)
    m.fit(X, y.astype(int))
    return m.coef_[0].astype(float)


def _logloss(X, y, beta) -> np.ndarray:
    z = X @ beta
    # log(1 + exp(-s z)), s = +-1, computed stably
    s = np.where(y, 1.0, -1.0)
    return np.logaddexp(0.0, -s * z)


def cv_curve(X: np.ndarray, y: np.ndarray, folds: np.ndarray, grid=C_GRID) -> List[dict]:
    """Out-of-fold mean log loss per C over the distinct fold labels in ``folds``."""
    labels = sorted(set(folds.tolist()))
    curve = []
    for C in grid:
        losses = np.empty(len(y))
        for f in labels:
            te = folds == f
            beta = fit_beta(X[~te], y[~te], C)
            losses[te] = _logloss(X[te], y[te], beta)
        curve.append({"C": C, "cv_log_loss": float(losses.mean())})
    return curve


def choose_C(X, y, folds, grid=C_GRID) -> Tuple[float, List[dict]]:
    curve = cv_curve(X, y, folds, grid)
    best = min(range(len(curve)), key=lambda i: (curve[i]["cv_log_loss"], i))
    return curve[best]["C"], curve


def weights_from_beta(beta: Sequence[float], names, sd, comps_by_group) -> Dict[str, Optional[dict]]:
    """Per group: ``w_k = 0.9 * u_k / sum(u)``, ``u_k = max(beta_k, 0) / sd_k``, role 0.10, every
    other signal 0 (the 7-key canonical dict load_stage_weights produces). None for a group whose
    coefficients are all <= 0 (it then keeps DEFAULT_WEIGHTS)."""
    b = dict(zip(names, beta))
    out: Dict[str, Optional[dict]] = {}
    keys = tuple(S.DEFAULT_WEIGHTS) + S.STAGE_SIGNALS
    for g in (S.GROUP_OPEN, S.GROUP_LAST):
        u = {k: max(b[(g, k)], 0.0) / sd[(g, k)] for k in comps_by_group[g]}
        tot = math.fsum(u.values())
        if not tot > 0:
            out[g] = None
            continue
        w = {k: 0.0 for k in keys}
        for k, v in u.items():
            w[k] = (1.0 - ROLE_WEIGHT) * v / tot
        w["role"] = ROLE_WEIGHT
        out[g] = w
    return out


def groups_for_blend(weights: Mapping[str, Optional[dict]]) -> Dict[str, dict]:
    """Drop groups the fit left at DEFAULT (None): ``weights_for_group`` then serves DEFAULT."""
    return {g: w for g, w in weights.items() if w is not None}


def fit_arm(results: Sequence[dict], y: np.ndarray, folds: np.ndarray, comps_by_group,
            grid=C_GRID) -> dict:
    """Choose C by grouped CV over ``folds``, refit on everything, return beta, sd, weights."""
    names = feature_names(comps_by_group)
    sd = pooled_sd(results, names)
    X = design(results, names, sd)
    C, curve = choose_C(X, y, folds, grid)
    beta = fit_beta(X, y, C)
    weights = weights_from_beta(beta, names, sd, comps_by_group)
    return {"names": names, "sd": sd, "C": C, "cv_curve": curve, "beta": beta,
            "weights": weights, "X": X}
