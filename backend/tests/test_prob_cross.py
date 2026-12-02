"""WinProbModel.prob_cross: every (A_i, B_j) board at once, by factorization.

The stage-aware `response` signal needs P(our+c vs their+e) for ~100 candidates against ~100
enemy replies. `prob_cross` runs the strength MLP and the class-synergy term once per team and the
counter head as two matrix products. These tests pin it to `prob_batch` on EVERY pair, to 1e-6,
for the published export (class synergy + pinned vocabulary) and for minimal synthetic exports,
and cover its edges: empty inputs, the no-artifact model, legacy exports, unknown ids.

    PYTHONPATH=backend python -m pytest backend/tests/test_prob_cross.py
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from bsdraft.constants import PROCESSED_DIR
from bsdraft.data import reference as R
from bsdraft.models import serve as S

REAL = PROCESSED_DIR / "winprob.npz"
TOL = 1e-6

N_BRAWLER, N_MAP, N_MODE, D, RANK, HIDDEN = 6, 3, 2, 8, 3, 10


def _pairwise(model, teams_a, teams_b, map_id, mode) -> np.ndarray:
    """The definition: prob_batch on the flattened cross product."""
    flat = model.prob_batch([list(a) for a in teams_a for _ in teams_b],
                            [list(b) for _ in teams_a for b in teams_b], map_id, mode)
    return np.asarray(flat, dtype=float).reshape(len(teams_a), len(teams_b))


def _synthetic(tmp: Path, *, mask_row: bool = True, class_syn: bool = False,
               vocab=None) -> Path:
    rng = np.random.default_rng(11)
    rows = N_BRAWLER + (1 if mask_row else 0)
    cfg = {"synthetic": True}
    if mask_row:
        cfg["mask_row"] = N_BRAWLER
    arrays = {
        "_config": np.array(json.dumps(cfg)),
        "brawler.weight": rng.normal(size=(rows, D)).astype(np.float32),
        "map_emb.weight": rng.normal(size=(N_MAP, 2)).astype(np.float32),
        "mode_emb.weight": rng.normal(size=(N_MODE, 1)).astype(np.float32),
        "strength.0.weight": rng.normal(size=(HIDDEN, D + 3)).astype(np.float32),
        "strength.0.bias": rng.normal(size=(HIDDEN,)).astype(np.float32),
        "strength.3.weight": rng.normal(size=(1, HIDDEN)).astype(np.float32),
        "strength.3.bias": rng.normal(size=(1,)).astype(np.float32),
        "counter_p.weight": rng.normal(size=(rows, RANK)).astype(np.float32),
        "counter_q.weight": rng.normal(size=(rows, RANK)).astype(np.float32),
    }
    if class_syn:
        arrays["class_syn"] = rng.normal(scale=0.3, size=(7, 7)).astype(np.float32)
    if vocab is not None:
        arrays["_vocab_brawler_ids"] = np.array(vocab, dtype=np.int64)
    path = tmp / "winprob.npz"
    np.savez(path, **arrays)
    return path


class _Identity:
    """bsdraft.data.encoders stand-in: brawler id == embedding row."""
    def encode_brawler(self, bid):
        return bid

    def encode_map(self, mid):
        return 1

    def encode_mode(self, mode):
        return 1


@pytest.fixture
def identity_encoders(monkeypatch):
    monkeypatch.setattr(S, "E", _Identity())


@pytest.fixture(scope="module")
def real():
    if not REAL.exists():
        pytest.skip("the published winprob.npz is not in this checkout")
    model = S.WinProbModel(REAL)
    assert model.available and model.supports_partial
    return model


def _all_teams(ids, max_size=3):
    return [list(t) for k in range(max_size + 1) for t in itertools.combinations(ids, k)]


# --- the published export ----------------------------------------------------------------------

def test_real_model_matches_prob_batch_on_every_pair(real):
    """Every board shape the recommender builds — our 0..2 known + candidate against their 0..2
    known + reply, plus the bare sides — on several learned maps."""
    assert real._class_rows is not None, "the published export carries class synergy"
    ids = [b.id for b in R.pickable_brawlers()]
    maps = [m for m in R.load_ranked_maps() if m.id in real._map_rows]
    rng = np.random.default_rng(3)
    worst = 0.0
    for trial in range(9):
        mp = maps[trial % len(maps)]
        perm = [int(x) for x in rng.permutation(ids)]
        n_our, n_their = trial % 3, trial // 3
        our, their, rest = perm[:n_our], perm[n_our:n_our + n_their], perm[n_our + n_their:]
        teams_a = [our + [c] for c in rest[:35]] + [our]
        teams_b = [their + [e] for e in rest[5:45]] + [their]
        got = real.prob_cross(teams_a, teams_b, mp.id, mp.mode)
        assert got.shape == (len(teams_a), len(teams_b))
        worst = max(worst, float(np.abs(got - _pairwise(real, teams_a, teams_b, mp.id, mp.mode)).max()))
    assert worst < TOL, worst


def test_real_model_unknown_ids_fall_back_like_prob_batch(real):
    """A catalog newer than the export (unknown brawler / map ids) takes the mean-embedding row
    in prob_cross exactly as it does in prob_batch."""
    ids = [b.id for b in R.pickable_brawlers()][:6]
    teams_a = [[ids[0], 16_999_999], [ids[1]]]
    teams_b = [[ids[2], ids[3]], [16_999_998, ids[4], ids[5]]]
    for map_id, mode in ((99_999_999, "Gem Grab"), (R.load_ranked_maps()[0].id, "unknownMode")):
        got = real.prob_cross(teams_a, teams_b, map_id, mode)
        assert np.abs(got - _pairwise(real, teams_a, teams_b, map_id, mode)).max() < TOL


def test_real_model_is_antisymmetric_and_batch_independent(real):
    ids = [b.id for b in R.pickable_brawlers()]
    mp = next(m for m in R.load_ranked_maps() if m.id in real._map_rows)
    teams_a = [[ids[0], ids[1]], [ids[2]], [], [ids[3], ids[4], ids[5]]]
    teams_b = [[ids[6]], [ids[7], ids[8]], [ids[9], ids[10], ids[11]]]
    ab = real.prob_cross(teams_a, teams_b, mp.id, mp.mode)
    ba = real.prob_cross(teams_b, teams_a, mp.id, mp.mode)
    assert np.abs(ab + ba.T - 1.0).max() < 1e-12
    # A pair's value does not depend on what else is in the batch (float64 path).
    for i, a in enumerate(teams_a):
        for j, b in enumerate(teams_b):
            assert abs(real.prob_cross([a], [b], mp.id, mp.mode)[0, 0] - ab[i, j]) < 1e-12


# --- synthetic exports ------------------------------------------------------------------------

def test_synthetic_model_matches_prob_batch_on_every_pair(tmp_path, identity_encoders):
    model = S.WinProbModel(_synthetic(tmp_path))
    teams = _all_teams(range(N_BRAWLER))          # every 0..3-brawler team, 42 of them
    got = model.prob_cross(teams, teams, 1, "gemGrab")
    assert got.shape == (len(teams), len(teams))
    assert np.abs(got - _pairwise(model, teams, teams, 1, "gemGrab")).max() < TOL


def test_synthetic_class_synergy_export_matches_prob_batch(tmp_path):
    """Class synergy needs a pinned vocabulary of real ids (classes come from the catalog)."""
    vocab = [b.id for b in R.load_brawlers()][:N_BRAWLER]
    model = S.WinProbModel(_synthetic(tmp_path, class_syn=True, vocab=vocab))
    assert model._class_rows is not None
    teams = _all_teams(vocab)
    mp = R.load_ranked_maps()[0]
    got = model.prob_cross(teams, teams, mp.id, mp.mode)
    assert np.abs(got - _pairwise(model, teams, teams, mp.id, mp.mode)).max() < TOL


def test_legacy_export_scores_full_teams_and_rejects_partials(tmp_path, identity_encoders):
    model = S.WinProbModel(_synthetic(tmp_path, mask_row=False))
    assert not model.supports_partial
    full = [list(t) for t in itertools.combinations(range(N_BRAWLER), 3)]
    got = model.prob_cross(full, full, 1, "gemGrab")
    assert np.abs(got - _pairwise(model, full, full, 1, "gemGrab")).max() < TOL
    with pytest.raises(ValueError):
        model.prob_cross([[0, 1]], full, 1, "gemGrab")
    with pytest.raises(ValueError):
        model.prob_cross([[0, 1, 2, 3]], full, 1, "gemGrab")


def test_shapes_and_degraded_model(tmp_path, identity_encoders):
    model = S.WinProbModel(_synthetic(tmp_path))
    assert model.prob_cross([], [[0]], 1, "gemGrab").shape == (0, 1)
    assert model.prob_cross([[0]], [], 1, "gemGrab").shape == (1, 0)
    missing = S.WinProbModel(Path("/nonexistent/winprob.npz"))
    assert not missing.available
    out = missing.prob_cross([[0], [1]], [[2], [3], [4]], 1, "gemGrab")
    assert out.shape == (2, 3) and np.all(out == 0.5)


def test_empty_batch_scores_nothing_instead_of_raising(tmp_path, identity_encoders):
    """np.array([]) is float64 and cannot index the embeddings; an empty batch (a roster that
    leaves no candidates) used to raise IndexError from prob_batch / prob_marginals."""
    model = S.WinProbModel(_synthetic(tmp_path))
    assert model.prob_batch([], [], 1, "gemGrab") == []
    assert model.prob_marginals([], [], 1, "gemGrab") == []


def test_batched_row_lookup_equals_per_team_rows(tmp_path, real, identity_encoders):
    """_rows_for (used by every batch) builds exactly the rows _team_rows does, per team —
    pinned vocabulary, unknown ids (the past-the-vocabulary sentinel), padding — and for the
    encoder path of exports without a pinned vocabulary."""
    ids = [b.id for b in R.pickable_brawlers()]
    teams = [[], [ids[0]], [ids[1], 16_999_999], [ids[2], ids[3], ids[4]], [16_999_998]]
    assert real._rows_for(teams).tolist() == [real._team_rows(t) for t in teams]
    synthetic = S.WinProbModel(_synthetic(tmp_path))
    small = _all_teams(range(N_BRAWLER))
    assert synthetic._rows_for(small).tolist() == [synthetic._team_rows(t) for t in small]
    with pytest.raises(ValueError):
        real._rows_for([[ids[0]], ids[:4]])
