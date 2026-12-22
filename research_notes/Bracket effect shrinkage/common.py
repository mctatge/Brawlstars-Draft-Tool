"""Shared loaders for the bracket-effect shrinkage study. Research only."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from bsdraft.engine import late_strength as late

RANK_SHA256 = "889a73d187f7199b0dbfd9f38d5700b251c26d2c44810280837ca610e1bd7db9"
RANK_FORWARD_SHA256 = "11bab8199cdbf0fe1e5bd5a38867848fc6358b696581f74f217003e2f805f830"
DEV_BLOCKS = 28          # blocks 1..28, through 2026-12-15 03:44:55 UTC: development
TEAM_A = np.array([True, False, False, True, True, False])   # snake seats of the opening team


def effects(path: Path) -> np.ndarray:
    """The frozen ridge bracket effects (3 brackets x brawlers), in pack id order."""
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != RANK_SHA256:
        raise ValueError("unexpected rank_strength.npz")
    from io import BytesIO
    with np.load(BytesIO(raw), allow_pickle=False) as d:
        ids, e = d["ids"], d["bracket_effect"]
    bundle = late._load(late._PATH, late._SHA256)
    if bundle is None or list(bundle.ids) != ids.tolist():
        raise ValueError("pack vocabulary mismatch")
    s = bundle.tables["strength"]
    # The pack stores base + effect; brackets must differ by exactly the effect differences.
    np.testing.assert_allclose(s[:, 1] - s[:, 0], np.broadcast_to(e[1] - e[0], s[:, 0].shape), atol=1e-12)
    return e


def support(bundle, counts) -> np.ndarray:
    """Approximate training picks behind each effect: bracket lobbies x 6 x mean map usage."""
    usage = bundle.tables["usage"].mean(0)                       # brackets x brawlers
    usage = usage / usage.sum(1, keepdims=True)
    return usage * 6 * np.array([counts[b] for b in late._BRACKETS], float)[:, None]


def rank_forward(path: Path):
    raw = json.loads(path.read_bytes())
    if sha256(json.dumps(raw["boards"]).encode()).hexdigest() != raw["boards_sha256"] \
            or sha256(path.read_bytes()).hexdigest() != RANK_FORWARD_SHA256:
        raise ValueError("unexpected rank_forward.json")
    return raw


def lobby_terms(bundle, boards, e):
    """Per lobby: base logit for the opening team (no bracket effect), bracket index, signed
    pack indices (A then B), and result. Unsupported lobbies are dropped."""
    rows = []
    for b in boards:
        key = (b["mid"], b["mode"])
        if key not in bundle.maps or b["bracket"] not in late._BRACKETS \
                or not all(k in bundle.ids for k in b["picks"]) or len(set(b["picks"])) != 6:
            continue
        k = late._BRACKETS.index(b["bracket"])
        model = late._model(bundle, bundle.maps[key], k)
        idx = np.array([bundle.ids[p] for p in b["picks"]])
        a, o = idx[TEAM_A], idx[~TEAM_A]
        z = (model.team(a[None])[0] - model.team(o[None])[0] + model.opponent[np.ix_(a, o)].sum())
        z -= e[k, a].sum() - e[k, o].sum()
        rows.append((z, k, *a, *o, bool(b["first_won"])))
    r = np.array(rows, dtype=float)
    return r[:, 0], r[:, 1].astype(int), r[:, 2:5].astype(int), r[:, 5:8].astype(int), r[:, 8].astype(bool)
