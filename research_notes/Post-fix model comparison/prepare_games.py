"""Expand the pinned Ranked set archive into one training row per decided game.

The live model predicts a single game, so the publishable challenger must learn per-game
outcomes. Each set record keeps one draft for every round, and its ``record`` column lists
round winners (``T1-T2-T1``). A decided first-to-two set yields one row per decisive round
(draws dropped); a single decided low-tier game yields one row. Rows inherit the set's
final-game timestamp. Window: the live balance era from data/reference/balance_eras.json.

Run from the repo root with PYTHONPATH=backend. Writes train/validation NPZs to
data/processed/post-fix-comparison/games/ in the same schema train_challenger.py reads.
"""
import json
import runpy
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from bsdraft.constants import PROCESSED_DIR, RAW_DIR
from bsdraft.data import encoders as E, reference as R
from bsdraft.data.balance_eras import current_balance_era

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE / "prepare_sets.py"))  # reuse map/name/label helpers unchanged
ARCHIVE = RAW_DIR / "ranked-balance-2026-12-01"
OUTPUT = PROCESSED_DIR / "post-fix-comparison" / "games"
VALIDATION_START = S["VALIDATION_START"]
SLOTS = S["SLOTS"]


def map_lookup():
    # The era window starts before the Wendy-fix subset, so resolve map names from the
    # broader battle file that covers Nov 11 onward.
    S["map_lookup"].__globals__["SOURCE"] = ARCHIVE
    return S["map_lookup"]()


def game_winners(record):
    """Per-round winners (1 = team 1) for a valid record, or None."""
    label = S["record_label"](record)
    if label < 0:
        return None
    if label >= 2:  # single decided game
        return [label - 2]
    return [int(t == "T1") for t in record.split("-") if t != "D"]


def build():
    era = current_balance_era()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    map_ids = map_lookup()
    canonical, encode = S["canonical"], S["encode"]
    names = {canonical(b.name): E.encode_brawler(b.id) for b in R.load_brawlers()}
    parts = defaultdict(list)
    audit, labels = Counter(), Counter()
    latest_ts, seen = -1, set()
    for path in sorted((ARCHIVE / "ranked-sets").glob("*.parquet")):
        print(f"Reading {path.name}", flush=True)
        columns = ["battle_time", "map", "mode", "record"] + [f"{s}_{k}" for k in ("name", "elo", "tag") for s in SLOTS]
        for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=32768):
            ts = pc.strptime(pc.utf8_slice_codeunits(batch["battle_time"], 0, 15),
                             format="%Y%m%dT%H%M%S", unit="s").cast(pa.int64()).to_numpy()
            keep = ts >= era.start_ts
            audit["input_sets"] += int(keep.sum())
            if not keep.any():
                continue
            if any(batch[c].null_count for c in columns):
                raise ValueError("Unexpected null field in the pinned public archive")
            if np.any(ts[1:] < ts[:-1]) or ts[0] < latest_ts:
                raise ValueError("Input must be sorted by battle time")
            map_idx = encode(batch["map"], lambda n: E.encode_map(map_ids[n]), np.int16)
            mode_idx = encode(batch["mode"], E.encode_mode, np.int8)
            teams = np.column_stack([encode(batch[s + "_name"], lambda n: names[canonical(n)], np.int16) for s in SLOTS])
            if np.any(map_idx[keep] == 0) or np.any(mode_idx[keep] == 0):
                raise ValueError("Unknown map or mode")
            elo = np.column_stack([batch[s + "_elo"].to_numpy() for s in SLOTS])
            low = np.all((elo >= 1) & (elo <= 12), axis=1)
            tags = np.sort(np.column_stack([np.asarray(batch[s + "_tag"].to_numpy(zero_copy_only=False), dtype="S20")
                                            for s in SLOTS]), axis=1).view("S120").ravel()
            records = batch["record"].to_pylist()
            for i in np.flatnonzero(keep):
                if ts[i] != latest_ts:
                    latest_ts = ts[i]
                    seen.clear()
                winners = game_winners(records[i])
                if winners is None:
                    audit["no_decisive_record"] += 1
                    continue
                if len(winners) == 1 and not low[i]:
                    audit["single_record_not_low_tier"] += 1
                    continue
                if tags[i] in seen:
                    audit["duplicate_final_time_and_lobby"] += 1
                    continue
                seen.add(tags[i])
                audit["sets_used"] += 1
                for w in winners:
                    parts["team_a"].append(teams[i, :3]); parts["team_b"].append(teams[i, 3:])
                    parts["map_idx"].append(map_idx[i]); parts["mode_idx"].append(mode_idx[i])
                    parts["ts"].append(ts[i]); parts["y"].append(w)
                    labels[w] += 1
    arrays = {k: np.asarray(v) for k, v in parts.items()}
    parts.clear()
    audit["games"] = len(arrays["y"])
    late = arrays["ts"] >= VALIDATION_START
    for fname, mask in (("train", ~late), ("validation", late)):
        np.savez(OUTPUT / f"{fname}.npz", **{k: v[mask] for k, v in arrays.items()})
        audit[f"{fname}_games"] = int(mask.sum())
    summary = {"unit": "ranked_game", "era_id": era.id, "start_ts": era.start_ts, "counts": audit,
               "labels": labels, "validation_start_ts": VALIDATION_START,
               "first_ts": int(arrays["ts"].min()), "last_ts": int(arrays["ts"].max())}
    (OUTPUT / "encoding.json").write_text(json.dumps(summary, indent=2, default=int) + "\n")
    print(json.dumps(summary, default=int), flush=True)


if __name__ == "__main__":
    build()
