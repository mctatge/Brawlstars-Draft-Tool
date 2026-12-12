"""Identify a pending catalog or patch retrain without downloading the match log."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from bsdraft.constants import REPO_ROOT
from bsdraft.data.balance_eras import current_balance_era

# The last reference before catalog stamps (f79e0b2). This lets the first
# scheduled run distinguish a legacy model from a genuine reference change.
LEGACY_CATALOG = "ce3793f97f9e143e30d5e0ff917c027e2e089b3c5625fa2fecef2922ed4fdec9"
LEGACY_UNRELEASED = {16000088, 16000112, 16000113}
CATALOG_FILES = ("data/reference/brawlers.json", "backend/bsdraft/data/class_overrides.json",
                 "data/reference/maps.json")


def catalog_digest(root: Path = REPO_ROOT) -> str:
    return sha256(b"\0".join((root / name).read_bytes() for name in CATALOG_FILES)).hexdigest()


def pending(analysis: dict, era, digest: str) -> list[str]:
    if not era:
        raise ValueError("Missing active balance era")
    changes = []
    if (analysis.get("era_id"), analysis.get("start_ts")) != (era.id, era.start_ts):
        changes.append("balance")
    if analysis.get("catalog_sha256", LEGACY_CATALOG) != digest:
        changes.append("catalog")
    return changes


def newly_released(model: Path, released: set[int]) -> set[int]:
    """Include a new release even when its ID was already in the old vocabulary."""
    import numpy as np

    with np.load(model, allow_pickle=False) as data:
        meta = json.loads(data["_analysis"].item())
        if "released_ids" in meta:
            previous = set(meta["released_ids"])
        else:
            previous = set(data["_vocab_brawler_ids"].tolist()) - LEGACY_UNRELEASED
    return released - previous


def check(model: Path, verify: bool = False) -> list[str]:
    import numpy as np

    with np.load(model, allow_pickle=False) as data:
        meta = json.loads(data["_analysis"].item())
    era = current_balance_era()
    changes = pending(meta, era, catalog_digest())
    if verify:
        if changes or not meta.get("catalog_sha256") or not meta.get("training_rows"):
            raise ValueError("Export missing training provenance or built for different inputs")
        if meta.get("end_ts", 0) < era.start_ts:
            raise ValueError("No current-era samples in export")
        from bsdraft.models.serve import WinProbModel
        exported = WinProbModel(model, validate_current_era=True)
        if not exported.available or not exported.supports_partial:
            raise ValueError("Export cannot score the current draft")
    return changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(",".join(check(args.model, args.verify)) or "current")
