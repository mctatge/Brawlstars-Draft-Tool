"""Automatic retraining compares the real release with the checked-out era and catalog."""
import json

import numpy as np
import pytest

from bsdraft.collect import retrain_inputs as gate
from bsdraft.constants import PROCESSED_DIR
from bsdraft.data.balance_eras import current_balance_era


def test_pending_changes():
    era = current_balance_era()
    meta = {"era_id": era.id, "start_ts": era.start_ts}
    assert gate.pending(meta, era, gate.LEGACY_CATALOG) == []
    assert gate.pending(meta, era, "new") == ["catalog"]
    meta.update(catalog_sha256="new")
    assert gate.pending(meta, era, "new") == []
    assert gate.pending(dict(meta, start_ts=0), era, "new") == ["balance"]
    assert gate.pending(dict(meta, era_id="old"), era, "other") == ["balance", "catalog"]
    with pytest.raises(ValueError, match="Missing active"):
        gate.pending(meta, None, "new")


def test_gadget_or_brawler_change_invalidates_model_stamp(tmp_path):
    for name in gate.CATALOG_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    seen = {gate.catalog_digest(tmp_path)}
    for name in gate.CATALOG_FILES:
        (tmp_path / name).write_text('{"gadgets": [1]}')
        seen.add(gate.catalog_digest(tmp_path))
    assert len(seen) == 1 + len(gate.CATALOG_FILES)


def test_must_have_training_examples_after_release(tmp_path):
    model = tmp_path / "test.npz"
    released = {5, 6, 16000112}
    np.savez(model, _analysis="{}", _vocab_brawler_ids=[5, 16000112])
    assert gate.newly_released(model, released) == {6, 16000112}
    np.savez(model, _analysis=json.dumps({"released_ids": [5, 6]}))
    assert gate.newly_released(model, released) == {16000112}


def test_prepublication_check_rejects_stale_provenance(tmp_path):
    example = PROCESSED_DIR / "winprob.npz"
    with np.load(example, allow_pickle=False) as source:
        parts = dict(source)
    era = current_balance_era()
    meta = dict(era_id=era.id, start_ts=era.start_ts, end_ts=era.start_ts+100,
                training_rows=8000, catalog_sha256=gate.catalog_digest())
    output = tmp_path / "test.npz"

    def check(**changes):
        parts["_analysis"] = json.dumps(dict(meta, **changes))
        np.savez(output, **parts)
        return gate.check(output, verify=True)

    assert check() == []
    for changes in [dict(era_id="earlier"), dict(start_ts=0), dict(end_ts=0),
                    dict(catalog_sha256="old"), dict(training_rows=0)]:
        with pytest.raises(ValueError):
            check(**changes)
