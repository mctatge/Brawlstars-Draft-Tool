"""Offline export of the frozen late-pick fit. No training dependencies required.

Run with PYTHONPATH=backend and a research checkout containing the fitted files:
    python -m bsdraft.engine.late_pack RESEARCH_CHECKOUT OUTPUT.npz

Verify parity before replacing late_strength.npz and its pinned SHA-256.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np


# Research commit containing the training scripts and evaluation reports.
SOURCE = "6dd64d507ec0a370439ce70312d445af9eec0b2f"
INPUTS = {
    "individual_policy.npz": "7e08d6933368aacb917f60fa9bd786530ead2e76e74c2cc12b6259c3cb8dd642",
    "individual_win.npz": "c8d4a1400e1373a9d8d188189f16c405c8c06396c21de12da8cacd1bbe2747a7",
    "rank_strength.npz": "889a73d187f7199b0dbfd9f38d5700b251c26d2c44810280837ca610e1bd7db9",
    "individual_choice_results.json": "c5ed6eaf75ac64fd4b4eb36668c372e8ca79f3d65ebf1851ba8e7474932b5111",
}
# The rank offsets were fit with a prior sd of 0.15 log-odds that was never tuned. On later games
# their calibration slope was about 0.5: right direction, twice too large. Halving them lowered
# held-out log loss in every rank (research_notes/Bracket effect shrinkage/RESULTS.md).
RANK_EFFECT_SCALE = 0.5


def _read(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != INPUTS[path.name]:
        raise ValueError(f"Unexpected frozen input {path.name}")
    if path.suffix == ".json":
        return json.loads(raw)
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        return dict(data)


def pack(checkout: Path, output: Path) -> None:
    bundle = checkout / "data/processed/counterpick-corrections"
    policy = _read(bundle / "individual_policy.npz")
    win = _read(bundle / "individual_win.npz")
    rank = _read(bundle / "rank_strength.npz")
    choice = _read(checkout / "research_notes/Counterpick exposure/individual_choice_results.json")
    ids, maps = win["ids"], win["maps"]
    np.testing.assert_array_equal(ids, policy["ids"])
    np.testing.assert_array_equal(ids, rank["ids"])
    # Two extra choice maps have no outcome fit.
    ix = np.searchsorted(policy["maps"], maps)
    np.testing.assert_array_equal(maps, policy["maps"][ix])

    outcome = json.loads(win["meta"].item())
    adjustment = json.loads(rank["meta"].item())
    n, m = len(ids), len(maps)
    row, col = np.triu_indices(n, 1)
    size = len(row)
    widths = (n, m*n, size, m*size, size)
    coef = win["coef"] * np.repeat(outcome["scales"], widths)
    main, local, direct, by_map, allies = np.split(coef, np.cumsum(widths)[:-1])
    strength = (main + local.reshape(m, n))[:, None, :] + RANK_EFFECT_SCALE * rank["bracket_effect"]
    # The fit enumerates pairs by larger ID. Store by smaller ID first to
    # match the policy's upper triangle. No class or division data is needed.
    pair = col*(col-1)//2 + row
    provenance = dict(research_commit=SOURCE, sha256=INPUTS, rank_effect_scale=RANK_EFFECT_SCALE,
                      strength_through=adjustment["training"]["through_utc"],
                      outcome_sets=outcome["archive"]["counts"]["sets"],
                      choice_fit=choice["fit"]["eligible"])
    with output.open("xb") as stream:
        np.savez_compressed(
            stream, ids=ids, maps=maps, brackets=adjustment["brackets"],
            era=policy["era"], era_start=policy["era_start"], beta=choice["beta"],
            strength=strength, opponent=(direct + by_map.reshape(m, size))[:, pair],
            teammate=allies[pair], slopes=policy["slopes"],
            **{k: policy[k][ix] for k in ("modes", "base", "usage", "counts", "effects")},
            provenance=json.dumps(provenance, sort_keys=True),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(args.checkout, args.output)
    print(sha256(args.output.read_bytes()).hexdigest())
