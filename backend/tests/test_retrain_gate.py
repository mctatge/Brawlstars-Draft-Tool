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
