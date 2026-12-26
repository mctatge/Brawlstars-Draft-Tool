"""Serve the win-probability model in pure NumPy — no torch at runtime.

Loads the weights exported by ``scripts/export_model.py`` (``winprob.npz``) and replicates
``WinProbNet.forward`` exactly:

    logit = [ S(A, ctx) - S(B, ctx) ] + [ PA·QB - PB·QA ] + [ T(A) - T(B) ]

where ctx = concat(map_emb, mode_emb); S is the strength MLP over the mean brawler
embedding + ctx (Linear -> ReLU -> [Dropout, a no-op at eval] -> Linear); P/Q are the
low-rank counter embeddings; and T(team) = sum_{i<j} M[cls(i), cls(j)] is the optional
class-level within-team synergy term (present only when the export carries ``class_syn`` —
older artifacts omit it and this file skips the term). Training still uses PyTorch
(``scripts/train.py``); only inference is reimplemented here so the deployed API needs
neither torch nor the training deps.

Batch shapes: ``prob_batch`` scores one board per row; ``prob_marginals`` does the same and is
bit-identical to calling ``prob`` per board; ``prob_cross`` scores every ``(A_i, B_j)`` pair by
factorizing the same forward (per-team terms once, the counter head as matrix products) — it must
change whenever ``_forward`` does.

Partial drafts: artifacts trained with masked drafts carry a ``mask_row`` in their config —
a trained "unknown slot" embedding row. When present (``supports_partial``), teams with
fewer than 3 picks are padded with that row and scored directly; the prediction
marginalizes over how real drafts continued from such boards. Legacy artifacts reject
partial teams (callers gate on ``supports_partial`` and fall back to team completion).

Patch offsets (serve-time only — training has no such term): after a balance-era bump the API
used to drop the model until a retrain on the new era passed its gate. With
``allow_patch_adjusted=True`` (the API's mode) a model trained on exactly the previous era is
still served when ``data/reference/patch_changes.json`` lists the numeric changes the current era
brought in; each changed brawler then adds a fixed per-team logit offset (see
``bsdraft.data.patch_changes``), so the logit above gains ``+ sum_A o_a - sum_B o_b``. The
offsets are not trained weights and do not exist in ``WinProbNet``; every forward path below
(``_forward`` and ``prob_cross``) applies them identically.

Degrades gracefully in two ways:

  * if no export exists yet, ``available`` is False and ``prob`` returns 0.5, so the engine can
    still run on empirical stats alone;
  * if the reference catalog is **newer than the model** — a brawler or map the export has no
    embedding row for — that id falls back to the mean embedding instead of raising. This is not
    hypothetical: the catalog ships in git (Render redeploy) while the model ships as a GitHub
    Release asset (hot-swap), so a new brawler is live in the catalog from the moment it is
    committed until the next retrain. Without the guard, indexing past the export's vocabulary
    raises ``IndexError`` and every draft touching that brawler/map 500s.
"""
from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from bsdraft.constants import BRAWLER_CLASSES, MODE_CAMEL_TO_DISPLAY, PROCESSED_DIR, TEAM_SIZE
from bsdraft.data.balance_eras import current_balance_era
from bsdraft.data import encoders as E
from bsdraft.data import reference as R

DEFAULT_PATH = PROCESSED_DIR / "winprob.npz"
logger = logging.getLogger(__name__)

_N_CLASSES = len(BRAWLER_CLASSES)          # class-level synergy: 7 archetypes; index 7 = unknown/mask

# Embedding matrices, grouped by the vocabulary that indexes them.
_BRAWLER_MATRICES = ("brawler.weight", "counter_p.weight", "counter_q.weight")
_MAP_MATRICES = ("map_emb.weight",)
_MODE_MATRICES = ("mode_emb.weight",)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class WinProbModel:
    def __init__(self, path: Optional[Path] = None, *, validate_current_era: bool = False,
                 allow_patch_adjusted: bool = False):
        self.path = Path(path) if path else DEFAULT_PATH
        # Set when a previous-era model is served with patch offsets: the era they lead into.
        self.patch_adjusted_for: str = ""
        self._patch_offsets: Dict[int, float] = {}       # brawler id -> logit offset
        self._offset_rows: Optional[np.ndarray] = None   # per embedding row, built after load
        self.cfg: Optional[dict] = None
        self._w: Optional[Dict[str, np.ndarray]] = None
        self.analysis_era_id: str = ""
        self.analysis_start_ts: int = 0
        # Vocabulary sizes this export was trained with (before the fallback row is appended).
        self._vocab: Dict[str, int] = {}
        self._warned = False
        # id -> trained row, from the vocabulary pinned into the export. Empty for older
        # artifacts, which fall back to the live positional encoders.
        self._brawler_rows: Dict[int, int] = {}
        # The export can pin a catalog row before its first Ranked training example.
        self._untrained = R.ranked_pending_ids()
        self._map_rows: Dict[int, int] = {}
        self._mode_rows: Dict[str, int] = {}
        # class index per brawler row (len num_brawlers+2: real rows, mask, OOV/fallback), for the
        # optional class-level synergy term; None when the export has no class_syn matrix.
        self._class_rows: Optional[np.ndarray] = None
        self._w64: Optional[Dict[str, np.ndarray]] = None   # float64 copy for prob_cross, lazy
        self._row_index = None    # (sorted pinned ids, their rows) for vectorized row lookup, lazy
        if self.path.exists():
            data = np.load(self.path, allow_pickle=False)
            if "_analysis" in data.files:
                try:
                    analysis = json.loads(data["_analysis"].item())
                    if not isinstance(analysis, dict):
                        raise ValueError("expected analysis object")
                    self.analysis_era_id = str(analysis.get("era_id") or "")
                    self.analysis_start_ts = int(analysis.get("start_ts") or 0)
                    trained = analysis.get("trained_brawler_ids")
                    if isinstance(trained, list) and all(type(b) is int for b in trained):
                        self._untrained = self._untrained.difference(trained)
                except (TypeError, ValueError, json.JSONDecodeError):
                    logger.warning("ignoring malformed analysis provenance in %s", self.path)
            if validate_current_era:
                era = current_balance_era()
                stale = era and (self.analysis_start_ts != era.start_ts or
                                 self.analysis_era_id != era.id)
                adjusted = None
                if stale and allow_patch_adjusted:
                    from bsdraft.data import patch_changes
                    try:
                        adjusted = patch_changes.offsets_for(self.analysis_era_id,
                                                             self.analysis_start_ts)
                    except (ValueError, KeyError, TypeError, OSError) as e:
                        logger.warning("ignoring patch_changes.json: %s", e)
                if adjusted is not None:
                    self.patch_adjusted_for, self._patch_offsets = adjusted
                    logger.info(
                        "serving %s (era %s) with patch offsets for era %s: %d brawler(s) shifted",
                        self.path.name, self.analysis_era_id, era.id, len(self._patch_offsets))
                elif stale:
                    logger.warning(
                        "model artifact %s is for era %s / %s, current era is %s / %s; "
                        "serving empirical stats only until the model is retrained",
                        self.path.name, self.analysis_era_id or "legacy",
                        self.analysis_start_ts, era.id, era.start_ts)
                    return
            self.cfg = json.loads(data["_config"].item())
            self._w = {k: data[k].astype(np.float32) for k in data.files
                       if k not in ("_config", "_analysis") and not k.startswith("_vocab_")}
            self._load_vocab(data)
            self._add_fallback_rows()
            self._class_rows = self._build_class_rows()
            self._offset_rows = self._build_offset_rows()

    def _load_vocab(self, data) -> None:
        """Read the pinned id->row tables written by ``scripts/export_model.py``. Without them a
        catalog refresh can silently re-map an existing map onto a neighbour's trained row (map
        indices are positional over a (mode, name)-sorted list); with them the mapping is exact
        and refreshes are harmless."""
        files = set(data.files)
        if {"_vocab_brawler_ids"} <= files:
            ids = data["_vocab_brawler_ids"].tolist()
            self._brawler_rows = {int(b): i for i, b in enumerate(ids)}
        if {"_vocab_map_ids", "_vocab_map_rows"} <= files:
            self._map_rows = {int(m): int(r) for m, r in
                              zip(data["_vocab_map_ids"].tolist(), data["_vocab_map_rows"].tolist())}
        if {"_vocab_modes", "_vocab_mode_rows"} <= files:
            self._mode_rows = {str(m): int(r) for m, r in
                               zip(data["_vocab_modes"].tolist(), data["_vocab_mode_rows"].tolist())}

    def _add_fallback_rows(self) -> None:
        """Append a mean-embedding row to every lookup matrix and remember the original vocab
        size. Ids beyond that size (catalog newer than the model) are steered to this row: an
        "average" brawler/map is a neutral prior, whereas clamping to row 0 would silently
        impersonate a specific brawler (index 0 is Shelly)."""
        w = self._w
        rows = self._brawler_rows or R.brawler_index()
        unseen = {rows[b] for b in self._untrained if b in rows}
        for key in _BRAWLER_MATRICES + _MAP_MATRICES + _MODE_MATRICES:
            m = w.get(key)
            if m is None:
                continue
            self._vocab[key] = m.shape[0]
            base = m
            if key in _BRAWLER_MATRICES and self.supports_partial:
                base = m[: int(self.cfg["mask_row"])]   # the mask row is not a real brawler
            if key in _BRAWLER_MATRICES and unseen:
                # Do not mix the random initializations into their own fallback.
                keep = [i for i in range(len(base)) if i not in unseen]
                if keep:
                    base = base[keep]
            if key in _MAP_MATRICES and self._map_rows:
                # Only pinned rows are learned maps: row 0 (unknown bucket) and catalog maps
                # without games keep their random init and would pull the mean toward zero.
                base = m[sorted(set(self._map_rows.values()))]
            w[key] = np.vstack([m, base.mean(axis=0, keepdims=True)])

    def _build_class_rows(self) -> Optional[np.ndarray]:
        """Class index for every possible brawler row, for the class-level synergy term. Built from
        the reference catalog + the fixed ``BRAWLER_CLASSES`` order — the exact mapping training
        used — keyed by the export's pinned brawler vocabulary. The mask row and the appended
        OOV/fallback row map to the unknown class (``_N_CLASSES``) and are excluded from synergy.
        Returns None when the export carries no ``class_syn`` matrix or predates pinned vocab."""
        if self._w is None or "class_syn" not in self._w or not self._brawler_rows:
            return None
        cls_idx = {c: i for i, c in enumerate(BRAWLER_CLASSES)}
        cls_by_id = {b.id: b.cls for b in R.load_brawlers()}
        n1 = self._vocab.get("brawler.weight")           # num_brawlers + 1 (real rows + mask)
        if n1 is None:
            return None
        rows = np.full(n1 + 1, _N_CLASSES, dtype=np.int64)   # +1 covers the OOV/fallback row
        for bid, row in self._brawler_rows.items():
            if 0 <= row < n1 - 1:                        # real brawler rows only
                rows[row] = cls_idx.get(cls_by_id.get(bid), _N_CLASSES)
        return rows

    def _build_offset_rows(self) -> Optional[np.ndarray]:
        """Patch logit offset per brawler embedding row (real rows, mask, OOV fallback), or None
        when no offsets apply. A brawler the export has no row for gets none: it already scores
        as the mean embedding, and the shared fallback row must not carry one brawler's shift."""
        n1 = self._vocab.get("brawler.weight")
        if not self._patch_offsets or n1 is None:
            return None
        rows = np.zeros(n1 + 1, dtype=np.float64)
        mask = int(self.cfg["mask_row"]) if self.supports_partial else -1
        for bid, off in self._patch_offsets.items():
            r = self._brawler_row(bid)
            if 0 <= r < n1 and r != mask:
                rows[r] = off
        return rows if rows.any() else None

    def _patch_term(self, a: np.ndarray, b: np.ndarray) -> Optional[np.ndarray]:
        """``sum_A o - sum_B o`` per board for (N, 3) row arrays, or None with no offsets."""
        if self._offset_rows is None:
            return None
        return self._offset_rows[a].sum(axis=1) - self._offset_rows[b].sum(axis=1)

    def _brawler_row(self, brawler_id: int) -> int:
        """Trained row for a brawler id. An id the export predates returns a sentinel past the
        vocabulary, which :meth:`_safe` turns into the mean-embedding fallback."""
        if brawler_id in self._untrained:
            return self._vocab["brawler.weight"]
        if self._brawler_rows:
            return self._brawler_rows.get(int(brawler_id), self._vocab.get("brawler.weight", 0))
        return E.encode_brawler(brawler_id)

    def _map_row(self, map_id) -> int:
        """Trained row for a map id. A map the export did not pin — newer than the model, or in
        the catalog but never trained on — returns the sentinel that :meth:`_safe` turns into
        the mean learned-map row."""
        if self._map_rows:
            return self._map_rows.get(int(map_id), self._vocab.get("map_emb.weight", 0))
        return E.encode_map(map_id)

    def _mode_row(self, mode: str) -> int:
        if self._mode_rows:
            display = MODE_CAMEL_TO_DISPLAY.get(mode, mode)
            return self._mode_rows.get(display, self._vocab.get("mode_emb.weight", 0))
        return E.encode_mode(mode)

    def _safe(self, idx, key: str):
        """Map any out-of-vocabulary index to the appended mean row. Accepts a scalar or an
        ndarray; returns the same shape."""
        n = self._vocab.get(key)
        if n is None:
            return idx
        arr = np.asarray(idx)
        if bool((arr >= n).any()):
            if not self._warned:
                self._warned = True
                logger.warning(
                    "no trained row in %s (%s has %d rows): unknown ids are using "
                    "the mean embedding — retrain + re-export to give them real rows",
                    self.path.name, key, n)
            arr = np.where(arr >= n, n, arr)
        return arr if np.ndim(idx) else int(arr)

    @property
    def available(self) -> bool:
        return self._w is not None

    @property
    def supports_partial(self) -> bool:
        """True when the artifact carries a trained "unknown slot" row, so ``prob`` /
        ``prob_batch`` accept teams with fewer than 3 picks. Legacy exports don't."""
        return bool(self.cfg) and self.cfg.get("mask_row") is not None

    def _team_rows(self, team: Sequence[int]) -> List[int]:
        """Embedding rows for one team, padding missing slots with the mask row."""
        if len(team) > TEAM_SIZE:
            raise ValueError(f"team has {len(team)} brawlers; draft teams hold at most {TEAM_SIZE}")
        rows = [self._brawler_row(x) for x in team]
        if len(rows) < TEAM_SIZE:
            if not self.supports_partial:
                raise ValueError(
                    f"{self.path.name} predates partial-draft support: pass full "
                    f"{TEAM_SIZE}-brawler teams, or check supports_partial before calling")
            rows += [int(self.cfg["mask_row"])] * (TEAM_SIZE - len(rows))
        return rows

    def _rows_for(self, teams: Sequence[Sequence[int]]) -> np.ndarray:
        """``np.array([self._team_rows(t) for t in teams])`` (N, 3) without the per-team calls,
        which were most of the cost of building a ~100-board batch. A team that ``_team_rows``
        would reject still raises its error."""
        n = len(teams)
        if not n:
            return np.zeros((0, TEAM_SIZE), dtype=np.int64)
        partial = self.supports_partial
        lens = np.fromiter((len(t) for t in teams), dtype=np.int64, count=n)
        if lens.max() > TEAM_SIZE or (not partial and lens.min() < TEAM_SIZE):
            self._team_rows(next(t for t in teams                # raises the canonical error
                                 if len(t) > TEAM_SIZE or (not partial and len(t) < TEAM_SIZE)))
        ids = np.fromiter(itertools.chain.from_iterable(teams), dtype=np.int64, count=int(lens.sum()))
        rows = np.full((n, TEAM_SIZE), int(self.cfg["mask_row"]) if partial else 0, dtype=np.int64)
        rows[np.arange(TEAM_SIZE)[None, :] < lens[:, None]] = self._id_rows(ids)   # row-major fill
        return rows

    def _id_rows(self, ids: np.ndarray) -> np.ndarray:
        """:meth:`_brawler_row` for an array of ids: the pinned row, or the past-the-vocabulary
        sentinel that :meth:`_safe` turns into the mean-embedding fallback."""
        if not self._brawler_rows:
            return np.array([self._brawler_row(int(x)) for x in ids.tolist()], dtype=np.int64)
        if self._row_index is None:
            keys = np.array(sorted(self._brawler_rows), dtype=np.int64)
            self._row_index = (keys, np.array([self._brawler_row(k) for k in keys.tolist()],
                                              dtype=np.int64))
        keys, vals = self._row_index
        at = np.minimum(np.searchsorted(keys, ids), len(keys) - 1)
        return np.where(keys[at] == ids, vals[at], self._vocab.get("brawler.weight", 0))

    def prob(self, team_a_ids: Sequence[int], team_b_ids: Sequence[int], map_id: int, mode: str) -> float:
        """P(team_a beats team_b). Teams are 0-3 brawler ids; short teams need a
        partial-draft artifact (``supports_partial``) and score the board as it stands."""
        if not self.available:
            return 0.5
        return self.prob_batch([list(team_a_ids)], [list(team_b_ids)], map_id, mode)[0]

    def prob_batch(
        self,
        teams_a: List[List[int]],
        teams_b: List[List[int]],
        map_id: int,
        mode: str,
    ) -> List[float]:
        return self._forward(teams_a, teams_b, map_id, mode, rowwise=False)

    def prob_marginals(
        self,
        teams_a: List[List[int]],
        teams_b: List[List[int]],
        map_id: int,
        mode: str,
    ) -> List[float]:
        """Batched ``prob`` for many boards at once, **bit-for-bit identical** to calling
        :meth:`prob` per pair. Used by the pick recommender, which scores ~100 candidates that
        share one enemy team and differ only by the added ally.

        The gather / context / counter stages are already per-row independent, so batching them
        is exact. The only stage BLAS accumulates differently for a tall matrix than for a single
        row is the strength MLP's matmul — so it is computed one board at a time (``rowwise``),
        each an M=1 GEMM identical to the per-candidate call. This still amortizes all the
        per-candidate Python/array overhead (row lookups, ``_safe`` reductions, ``tile``,
        ``concatenate``, ``.tolist``) that dominated the loop, without changing any result."""
        return self._forward(teams_a, teams_b, map_id, mode, rowwise=True)

    def _forward(
        self,
        teams_a: List[List[int]],
        teams_b: List[List[int]],
        map_id: int,
        mode: str,
        rowwise: bool,
    ) -> List[float]:
        if not self.available:
            return [0.5] * len(teams_a)
        w = self._w
        n = len(teams_a)
        if n == 0:
            # np.array([]) is float64, which cannot index the embeddings: an empty batch (e.g. a
            # roster that leaves no candidates) used to raise IndexError instead of scoring nothing.
            return []
        # Rows come from the export's pinned vocabulary when it has one (exact, immune to catalog
        # reordering); otherwise from the live positional encoders. _safe() then steers any id the
        # export has no row for to the appended mean embedding instead of raising IndexError.
        # (The mask row pads short teams first and is a trained row, in range by construction.)
        a = self._safe(self._rows_for(teams_a), "brawler.weight")         # (N, 3)
        b = self._safe(self._rows_for(teams_b), "brawler.weight")         # (N, 3)

        # ctx = concat(map_emb, mode_emb), broadcast across the batch
        ctx = np.concatenate(
            [
                np.tile(w["map_emb.weight"][self._safe(self._map_row(map_id), "map_emb.weight")], (n, 1)),
                np.tile(w["mode_emb.weight"][self._safe(self._mode_row(mode), "mode_emb.weight")], (n, 1)),
            ],
            axis=1,
        )

        def strength(team: np.ndarray) -> np.ndarray:
            team_vec = w["brawler.weight"][team].mean(axis=1)        # (N, d_brawler), order-invariant
            h = np.concatenate([team_vec, ctx], axis=1)
            if rowwise:
                # One M=1 GEMM per board: reproduces prob()'s exact accumulation order (BLAS
                # blocks a tall matmul differently, which would perturb the logit by ~1 float32
                # ULP). Everything else here is already batched. A row identical to one already
                # scored reuses its result — the same M=1 GEMM on the same bytes gives the same
                # bits — which halves the recommender's pass, whose enemy side is one team
                # repeated for every candidate.
                w0, b0 = w["strength.0.weight"].T, w["strength.0.bias"]
                w3, b3 = w["strength.3.weight"].T, w["strength.3.bias"]
                out = np.empty(h.shape[0], dtype=h.dtype)
                seen: Dict[bytes, float] = {}
                for i in range(h.shape[0]):
                    key = h[i].tobytes()
                    v = seen.get(key)
                    if v is None:
                        hi = h[i:i + 1] @ w0 + b0                    # Linear (M=1)
                        hi = np.maximum(hi, 0.0)                     # ReLU (Dropout no-op at eval)
                        v = seen[key] = (hi @ w3 + b3)[0, 0]
                    out[i] = v
                return out
            h = h @ w["strength.0.weight"].T + w["strength.0.bias"]  # Linear
            h = np.maximum(h, 0.0)                                   # ReLU (Dropout is a no-op at eval)
            out = h @ w["strength.3.weight"].T + w["strength.3.bias"]
            return out[:, 0]

        s = strength(a) - strength(b)
        pa = w["counter_p.weight"][a].sum(axis=1)  # (N, r)
        qa = w["counter_q.weight"][a].sum(axis=1)
        pb = w["counter_p.weight"][b].sum(axis=1)
        qb = w["counter_q.weight"][b].sum(axis=1)
        counter = (pa * qb).sum(axis=1) - (pb * qa).sum(axis=1)

        logit = s + counter
        # Class-level synergy: sum of the symmetric class-pair weight over the 3 slot pairs,
        # excluding mask / unknown-class slots. Present only when the export carries class_syn.
        csyn_w = w.get("class_syn")
        if csyn_w is not None and self._class_rows is not None:
            M = csyn_w + csyn_w.T                                       # symmetrize (N_CLASSES^2)
            logit = logit + (self._class_synergy(a, M) - self._class_synergy(b, M))
        patch = self._patch_term(a, b)
        if patch is not None:
            logit = logit + patch
        return _sigmoid(logit).tolist()

    def _class_synergy(self, team_rows: np.ndarray, M: np.ndarray) -> np.ndarray:
        """T(team) per row of ``team_rows`` (N, 3): the symmetric class-pair weight ``M`` summed
        over the three slot pairs, skipping any pair with a mask / unknown-class slot."""
        c = self._class_rows[team_rows]                                 # (N, 3) class idx
        real = c < _N_CLASSES
        cc = np.minimum(c, _N_CLASSES - 1)                             # safe gather
        tot = np.zeros(team_rows.shape[0], dtype=np.float64)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            both = (real[:, i] & real[:, j]).astype(np.float64)
            tot = tot + both * M[cc[:, i], cc[:, j]]
        return tot

    def _weights64(self) -> Dict[str, np.ndarray]:
        """Float64 copies of the weights, built once. The export never changes after load (a
        retrain hot-swaps a whole new model object), so the copy cannot go stale."""
        if self._w64 is None:
            self._w64 = {k: v.astype(np.float64) for k, v in self._w.items()}
        return self._w64

    def prob_cross(
        self,
        teams_a: Sequence[Sequence[int]],
        teams_b: Sequence[Sequence[int]],
        map_id: int,
        mode: str,
    ) -> np.ndarray:
        """``P(teams_a[i] beats teams_b[j])`` for EVERY pair, as an ``(len(teams_a),
        len(teams_b))`` array — the same number :meth:`prob_batch` gives for that pair.

        Factorized instead of batching all ``Na·Nb`` boards: every logit term splits into a part
        that depends on one team only, plus the low-rank counter head,

            logit[i, j] = [S(A_i) + T(A_i)] - [S(B_j) + T(B_j)] + PA_i·QB_j - QA_i·PB_j

        so the strength MLP and the class-synergy term run once per team (``Na + Nb`` rows, not
        ``Na·Nb``) and the counter head is two ``(Na, r) x (r, Nb)`` matrix products. That makes
        "every candidate against every enemy reply" cost about two batched marginals.

        Computed in float64 from the float32 export, so it agrees with ``prob_batch`` (float32)
        to that path's own rounding — pinned to 1e-6 on every pair by the tests — and a pair's
        value does not depend on what else is in the batch. Keep it in step with ``_forward``:
        any change to the forward formula must land in both."""
        na, nb = len(teams_a), len(teams_b)
        if not self.available:
            return np.full((na, nb), 0.5)
        if na == 0 or nb == 0:
            return np.zeros((na, nb))
        w = self._weights64()
        a = self._safe(self._rows_for(teams_a), "brawler.weight")         # (Na, 3)
        b = self._safe(self._rows_for(teams_b), "brawler.weight")         # (Nb, 3)
        ctx = np.concatenate([
            w["map_emb.weight"][self._safe(self._map_row(map_id), "map_emb.weight")],
            w["mode_emb.weight"][self._safe(self._mode_row(mode), "mode_emb.weight")],
        ])
        csyn_w = w.get("class_syn")
        M = csyn_w + csyn_w.T if csyn_w is not None and self._class_rows is not None else None

        def side(team: np.ndarray) -> np.ndarray:
            """Everything in the logit that reads one team alone: S(team) + T(team)."""
            team_vec = w["brawler.weight"][team].mean(axis=1)
            h = np.concatenate([team_vec, np.broadcast_to(ctx, (team.shape[0], ctx.shape[0]))], axis=1)
            h = np.maximum(h @ w["strength.0.weight"].T + w["strength.0.bias"], 0.0)
            out = (h @ w["strength.3.weight"].T + w["strength.3.bias"])[:, 0]
            out = out + self._class_synergy(team, M) if M is not None else out
            if self._offset_rows is not None:
                out = out + self._offset_rows[team].sum(axis=1)       # patch offsets (per team)
            return out

        pa, qa = w["counter_p.weight"][a].sum(axis=1), w["counter_q.weight"][a].sum(axis=1)
        pb, qb = w["counter_p.weight"][b].sum(axis=1), w["counter_q.weight"][b].sum(axis=1)
        # logit = S_A - S_B + PA·QB - QA·PB, then the sigmoid — in place: the (Na, Nb) temporaries
        # are the bulk of this call's allocation, and it runs on every open-board recommend.
        out = pa @ qb.T
        out -= qa @ pb.T
        out += side(a)[:, None]
        out -= side(b)[None, :]
        np.negative(out, out=out)
        np.exp(out, out=out)
        out += 1.0
        return np.reciprocal(out, out=out)
