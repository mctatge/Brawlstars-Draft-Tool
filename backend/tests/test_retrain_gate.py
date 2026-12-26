"""The regression gate's noise allowance in scripts/train.py.

Added 2026-12-03. A crawler-only retrain on about 130k games scored +0.0030 full-comp logloss
against the 11.5M-game archive model. That was inside the 0.0035 seed-noise allowance, so it
passed and replaced the better model on the live site. The allowance only makes sense between
models trained on comparable data. These tests pin the rule: an incumbent that records a larger
training set, or records none, gets allowance 0.

    PYTHONPATH=backend python -m pytest backend/tests/test_retrain_gate.py
"""
from __future__ import annotations

import importlib.util
import json

import numpy as np
import pytest

from bsdraft.constants import REPO_ROOT


@pytest.fixture(scope="module")
def tr():
    """scripts/train.py isn't a package module — load it by path. It imports torch and sklearn
    at module scope, so skip cleanly on the serve deploy where they aren't installed."""
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    spec = importlib.util.spec_from_file_location(
        "train_under_test", REPO_ROOT / "backend" / "scripts" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- effective_full_delta: the pure decision ---------------------------------------------

def test_comparable_incumbent_keeps_the_noise_allowance(tr):
    assert tr.effective_full_delta(0.0035, 130_000, 120_000) == (0.0035, "")
    assert tr.effective_full_delta(0.0035, 130_000, 130_000) == (0.0035, "")


def test_larger_incumbent_gets_no_allowance(tr):
    allowance, why = tr.effective_full_delta(0.0035, 121_000, 11_482_633)
    assert allowance == 0.0
    assert "11,482,633" in why and "121,000" in why


def test_incumbent_without_provenance_gets_no_allowance(tr):
    allowance, why = tr.effective_full_delta(0.0035, 121_000, None)
    assert allowance == 0.0 and why


def test_disabled_or_zero_gate_is_left_alone(tr):
    assert tr.effective_full_delta(-1.0, 100, 10**7) == (-1.0, "")
    assert tr.effective_full_delta(0.0, 100, None) == (0.0, "")


def test_the_2026_12_03_regression_is_now_refused(tr):
    """The run that slipped through: +0.0030 against the archive model."""
    allowance, _ = tr.effective_full_delta(0.0035, 121_000, 11_482_633)
    delta = 0.0030
    assert 0 <= allowance < delta


# --- reading provenance -------------------------------------------------------------------

@pytest.mark.parametrize("analysis, expected", [
    ({"era_id": "2026-11-11", "training_rows": 11482633}, 11482633),
    ({"training_rows": 5.0}, 5),
    ({"era_id": "2026-11-11", "start_ts": 1794355200}, None),
    ({"training_rows": 0}, None),
    ({"training_rows": -3}, None),
    ({"training_rows": True}, None),
    ({"training_rows": "11482633"}, None),
    ([], None),
    (None, None),
])
def test_provenance_training_rows(tr, analysis, expected):
    assert tr.provenance_training_rows(analysis) == expected


def test_npz_analysis_reads_what_export_model_writes(tr, tmp_path):
    """export_model.py stores ``_analysis`` as a 0-d string array of JSON."""
    p = tmp_path / "winprob.npz"
    analysis = {"era_id": "2026-11-11", "start_ts": 1794355200, "training_rows": 11482633}
    np.savez(p, _analysis=np.array(json.dumps(analysis)), w=np.zeros(2))
    assert tr._npz_analysis(p) == analysis
    assert tr.provenance_training_rows(tr._npz_analysis(p)) == 11482633


def test_npz_analysis_missing_or_malformed_is_empty(tr, tmp_path):
    bare = tmp_path / "bare.npz"
    np.savez(bare, w=np.zeros(2))
    assert tr._npz_analysis(bare) == {}
    bad = tmp_path / "bad.npz"
    np.savez(bad, _analysis=np.array("not json"))
    assert tr._npz_analysis(bad) == {}


def test_validation_only_pending_brawler_matches_numpy_fallback(tr, tmp_path):
    """Rey occurs in training, Ruby only in validation. The same export must score both."""
    from types import SimpleNamespace
    from bsdraft.models.serve import WinProbModel
    from bsdraft.models.winprob import UNKNOWN_CLASS

    torch = tr.torch
    enc = tr.E.brawler_encoder()
    rey, ruby = 16000112, 16000113
    a = np.array([[0, 1, 2], [0, 1, 2], [0, 1, enc[ruby]], [0, 1, enc[rey]]])
    b = np.array([[3, 4, enc[rey]], [3, 4, 5], [3, 4, enc[rey]], [3, 4, enc[ruby]]])
    ctx = torch.ones(4, dtype=torch.long)
    shared = dict(ta=torch.tensor(a), tb=torch.tensor(b), mp=ctx, mo=ctx,
                  tr_i=np.arange(2), vai=torch.tensor([2, 3]), yv=np.array([1, 0]),
                  ta_tr=a[:2], tb_tr=b[:2], ta_val_np=a[2:], tb_val_np=b[2:],
                  y_tr=torch.tensor([0., 1.]), wt_tr=torch.ones(2), mp_tr=ctx[:2], mo_tr=ctx[:2])
    cfg = tr.ModelConfig(len(enc), 2, 2, mask_row=len(enc), class_synergy=True)
    args = SimpleNamespace(epochs=1, batch=2, p_full=1., lr=.001)
    result = tr._train_candidate(33, cfg, args, shared)
    trained = result["trained_brawler_ids"]
    assert rey in trained and ruby not in trained
    net = result["model"]
    assert net.brawler_class[enc[ruby]] == UNKNOWN_CLASS
    path = tmp_path / "model.npz"
    ids = np.array(sorted(enc, key=enc.get))
    np.savez(path, _config=json.dumps(cfg.to_dict()), _vocab_brawler_ids=ids,
             _vocab_map_ids=[400], _vocab_map_rows=[1], _vocab_modes=["Gem Grab"],
             _vocab_mode_rows=[1], _analysis=json.dumps({"trained_brawler_ids": trained}),
             **{k: v.numpy() for k, v in net.state_dict().items()})
    served = WinProbModel(path)
    teams_a, teams_b = ids[a[2:]].tolist(), ids[b[2:]].tolist()
    np.testing.assert_allclose(result["pv"], served.prob_batch(teams_a, teams_b, 400, "gemGrab"),
                               atol=1e-6)
    np.testing.assert_allclose(result["pv"], served.prob_cross(teams_a, teams_b, 400, "gemGrab").diagonal(),
                               atol=1e-6)


# --- forward holdout, clean gate rows and the drift budget (2026-12-20) ---------------------
#
# Until 2026-12-20 the gate scored a random in-period val split. The incumbent had trained on most
# of those rows and won each comparison by ~0.004, which was read as seed noise and became the
# 0.0035 allowance; eight crawler retrains then published at +0.0026..+0.0035. Against the archive
# model the bias ran the other way: crawler models scored level in-period but 0.002-0.004 worse
# on later games, and one replaced it. See research_notes/Retrain gate leakage/RESULTS.md.

def test_forward_cutoff_holds_out_the_newest_games(tr):
    ts = np.arange(1_000, 201_000)
    cut = tr.forward_cutoff(ts, 0.10)
    assert (ts > cut).sum() == 20_000 and ts[ts <= cut].max() < ts[ts > cut].min()
    shuffled = np.random.default_rng(0).permutation(ts)            # order-free
    assert tr.forward_cutoff(shuffled, 0.10) == cut


def test_forward_cutoff_holds_out_enough_to_gate_early_in_an_era(tr):
    ts = np.arange(30_000)
    assert (ts > tr.forward_cutoff(ts, 0.10)).sum() == tr.MIN_GATE_ROWS   # not 3,000
    small = np.arange(12_000)
    assert (small > tr.forward_cutoff(small, 0.10)).sum() == 6_000        # never more than half


def test_forward_cutoff_zero_holds_out_nothing(tr):
    ts = np.array([5, 9, 7])
    assert tr.forward_cutoff(ts, 0.0) == 9
    assert tr.forward_cutoff(np.array([], dtype=np.int64), 0.1) == 0


def test_stable_split_keeps_each_game_on_its_side_as_the_data_grows(tr):
    rng = np.random.default_rng(0)
    ts = np.sort(rng.integers(1_794_355_200, 1_797_800_000, size=200_000))
    old, new = tr.stable_val_mask(ts[:150_000], 0.15), tr.stable_val_mask(ts, 0.15)
    assert np.array_equal(old, new[:150_000])           # appended games never reshuffle old ones
    assert abs(new.mean() - 0.15) < 0.005
    shuffled = rng.permutation(len(ts))                  # a function of ts alone
    assert np.array_equal(tr.stable_val_mask(ts[shuffled], 0.15), new[shuffled])


def test_gate_scores_every_held_out_game_an_older_incumbent_never_saw(tr):
    mask, why = tr.gate_rows(np.array([30, 40, 50]), {"end_ts": 25})
    assert mask.all() and why == ""


def test_gate_skips_held_out_games_the_incumbent_trained_on(tr):
    """A model published before 2026-12-20 trained on every game up to its end_ts."""
    mask, why = tr.gate_rows(np.array([10, 20, 30, 40]), {"end_ts": 25})
    assert mask.tolist() == [False, False, True, True]
    assert "25" in why


@pytest.mark.parametrize("analysis", [{}, {"end_ts": None}, {"end_ts": True}, {"end_ts": 0}, None])
def test_gate_without_a_data_end_scores_everything_and_says_so(tr, analysis):
    mask, why = tr.gate_rows(np.array([10, 20]), analysis)
    assert mask.all() and "favour" in why


@pytest.mark.parametrize("analysis, expected", [
    ({"gate_drift": 0.0}, 0.0),
    ({"gate_drift": 0.0007}, 0.0007),
    ({"gate_drift": 1}, 1.0),
    ({}, None),
    ({"gate_drift": -0.001}, None),
    ({"gate_drift": float("nan")}, None),
    ({"gate_drift": True}, None),
    ({"gate_drift": "0.001"}, None),
    (None, None),
])
def test_provenance_drift(tr, analysis, expected):
    assert tr.provenance_drift(analysis) == expected


def test_drift_budget_shrinks_the_allowance(tr):
    assert tr.effective_full_delta(0.001, 900_000, 800_000, 0.0) == (0.001, "")
    left, why = tr.effective_full_delta(0.001, 900_000, 800_000, 0.0006)
    assert left == pytest.approx(0.0004) and "0.0006" in why
    left, _ = tr.effective_full_delta(0.001, 900_000, 800_000, 0.0025)
    assert left == 0.0


def test_incumbent_without_drift_record_gets_no_allowance(tr):
    left, why = tr.effective_full_delta(0.001, 900_000, 800_000, None)
    assert left == 0.0 and "gate drift" in why


def test_next_gate_drift_is_a_floored_running_sum(tr):
    assert tr.next_gate_drift(0.0, 0.0004) == pytest.approx(0.0004)
    assert tr.next_gate_drift(0.0004, 0.0005) == pytest.approx(0.0009)
    assert tr.next_gate_drift(0.0009, -0.0003) == pytest.approx(0.0006)
    assert tr.next_gate_drift(0.0006, -0.002) == 0.0
    assert tr.next_gate_drift(None, 0.0003) == pytest.approx(0.0003)


def test_a_run_of_small_losses_cannot_add_up_past_one_allowance(tr):
    """The 2026-12-13..21 chain, replayed against the budget: each step +0.003."""
    allowance, drift, accepted = 0.0035, 0.0, 0
    for delta in (0.0035, 0.0026, 0.0035, 0.0035, 0.0033, 0.0032, 0.0030):
        left, _ = tr.effective_full_delta(allowance, 900_000, 800_000, drift)
        if delta > left:
            continue
        drift, accepted = tr.next_gate_drift(drift, delta), accepted + 1
    assert accepted == 1 and drift <= allowance
