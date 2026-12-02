"""Repeat map_pair_holdout with a frozen Sept 13 neural checkpoint in both classifiers."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.special import logit
from bsdraft.constants import MODE_CAMEL_TO_DISPLAY
from bsdraft.models.serve import WinProbModel
from map_pair_holdout import (
    MODES,
    DAY,
    CAL,
    TEST,
    read_rows,
    train_tables,
    features,
    calibrate,
    evaluate,
)

CHECKPOINT_SHA = "7114829abdbac29fc64016386679428ed54ac5336dceeb006520187eb38c0403"
COMMIT = "2fe8fcb05129eccd539b09cd05a96eadee300d26"


def vocab_checks(r, mid, ids, model):
    valid_map = np.isin(mid, list(model._map_rows))[r[:, 1]]
    valid_id = np.isin(ids, list(model._brawler_rows))[r[:, 5:11]].all(axis=1)
    valid_mode = np.isin(
        [MODE_CAMEL_TO_DISPLAY[s] for s in MODES], list(model._mode_rows)
    )[r[:, 2]]
    usable = valid_map & valid_id & valid_mode
    details = {
        "total": len(r),
        "covered": int(usable.sum()),
        "missing_map": int((~valid_map).sum()),
        "missing_any_brawler": int((~valid_id).sum()),
        "missing_mode": int((~valid_mode).sum()),
    }
    return usable, details


def net_logits(r, mid, ids, model):
    out = np.empty(len(r))
    for map_index in np.unique(r[:, 1]):
        map_rows = np.flatnonzero(r[:, 1] == map_index)
        for mode_index in np.unique(r[map_rows, 2]):
            positions = map_rows[r[map_rows, 2] == mode_index]
            mode = MODE_CAMEL_TO_DISPLAY[MODES[mode_index]]
            for i in range(0, len(positions), 4096):
                subset = positions[i : i + 4096]
                teams = ids[r[subset, 5:11]]
                probs = model.prob_batch(
                    teams[:, :3].tolist(),
                    teams[:, 3:].tolist(),
                    int(mid[map_index]),
                    mode,
                )
                out[subset] = logit(probs)
    assert np.isfinite(out).all()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["matches", "checkpoint", "output"]:
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA:
        raise ValueError("Historical checkpoint bytes must match " + CHECKPOINT_SHA)
    model = WinProbModel(args.checkpoint)
    if not (
        model.available and model._brawler_rows and model._map_rows and model._mode_rows
    ):
        raise ValueError("Pinned checkpoint vocabulary required")
    r = read_rows(args.matches)
    mid, inv = np.unique(r[:, 1], return_inverse=True)
    r[:, 1] = inv
    ids, inv = np.unique(r[:, 5:11], return_inverse=True)
    r[:, 5:11] = inv.reshape((-1, 6))
    train = r[r[:, 0] < CAL]
    calibration = r[(r[:, 0] >= CAL) & (r[:, 0] < TEST)]
    test = r[r[:, 0] >= TEST]
    # Keep lookup tables identical to the empirical-only test. Both classifiers below
    # are calibrated/evaluated on exactly the same subset with all six trained embeddings.
    tables = train_tables(train, len(mid), len(ids))
    _, tc = vocab_checks(train, mid, ids, model)
    cal_ok, cc = vocab_checks(calibration, mid, ids, model)
    test_ok, hc = vocab_checks(test, mid, ids, model)
    test_population = test
    calibration = calibration[cal_ok]
    test = test[test_ok]

    def xmat(rows):
        p = features(rows, tables)
        return np.column_stack([p[:, :2], net_logits(rows, mid, ids, model), p[:, 2]])

    x = xmat(calibration)
    h = xmat(test)
    beta = [calibrate(x[:, :k], calibration[:, 4]) for k in (3, 4)]
    preds = [h[:, : len(b)] @ b for b in beta]
    out = {
        "frozen_commit": COMMIT,
        "checkpoint_sha256": digest,
        "inputs_in_order": [
            "mean map-brawler strength difference",
            "centered mean pooled pair win rate",
            "frozen network logit",
            "mean map-pair residual",
        ],
        "coverage": {"lookup": tc, "logistic_calibration": cc, "heldout": hc},
        "calibration_beta": [b.tolist() for b in beta],
        "slices": {},
    }
    for label, mask in [
        ("all", lambda rr: np.ones(len(rr), bool)),
        ("gem_grab", lambda rr: rr[:, 2] == 0),
        ("legendary_and_up", lambda rr: rr[:, 3] >= 16),
        ("masters_and_up", lambda rr: rr[:, 3] >= 19),
    ]:
        active = mask(test)
        v = evaluate(
            test[active, 0] // DAY, test[active, 4], [z[active] for z in preds]
        )
        v["available_population"] = int(mask(test_population).sum())
        out["slices"][label] = v
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                "coverage": out["coverage"],
                "heldout": {
                    k: [v["n"], v["delta_LL"]] for k, v in out["slices"].items()
                },
            }
        )
    )


if __name__ == "__main__":
    main()
