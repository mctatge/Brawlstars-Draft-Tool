"""Fit the existing win-probability net on encoded chronological Ranked set data.

Run from the repo root with PYTHONPATH=backend. Each NPZ supplies team_a,
team_b, map_idx, mode_idx, y and ts in the current bsdraft encoder vocabulary.
The two inputs are development data. The independent later test stays outside
this script. The epoch search uses the same partial-state distribution as the
production trainer, then refits from the same seed on both development periods.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from bsdraft.constants import REPO_ROOT
from bsdraft.data import encoders as E
from bsdraft.models.serve import WinProbModel
from bsdraft.models.winprob import ModelConfig, WinProbNet

sys.path.insert(0, str(REPO_ROOT / "backend" / "scripts"))
from export_model import export

START_TS = 1794508468
SEED = 42
BATCH = 8192
FULL_PROBABILITY = 0.70
LEARNING_RATE = 0.003
HALF_LIFE_DAYS = 30
PATIENCE = 2
MAX_EPOCHS = 10


def read_split(path, start_ts=START_TS):
    with np.load(path, allow_pickle=False) as source:
        fields = [source[k] for k in ("team_a", "team_b", "map_idx", "mode_idx")]
        y = source["y"].astype(np.float32, copy=False)
        ts = source["ts"].astype(np.int64, copy=False)
    n = len(y)
    expected = [(n, 3), (n, 3), (n,), (n,)]
    for field, shape, limit in zip(fields, expected, (E.num_brawlers(), E.num_brawlers(),
                                                      E.num_maps(), E.num_modes())):
        if (field.shape != shape or not np.issubdtype(field.dtype, np.integer)
                or field.min() < 0 or field.max() >= limit):
            raise ValueError(f"invalid encoded feature in {path}")
    if y.shape != (n,) or ts.shape != (n,) or ts.min() < start_ts or not np.isin(y, [0, 1]).all():
        raise ValueError(f"invalid targets or timestamps in {path}")
    return np.column_stack(fields).astype(np.int32), y, ts


def mask_distribution():
    # Give every (number of known allies, number of known enemies) equal mass
    # within the 30% partial draws, then choose the visible slots uniformly.
    patterns = np.arange(64)[:, None] >> np.arange(6) & 1
    states = [(sum(r[:3]), sum(r[3:])) for r in patterns]
    multiplicities = Counter(states)
    partial_count = len(multiplicities) - 2
    probabilities = np.zeros(64)
    for i, state in enumerate(states):
        if state == (3, 3):
            probabilities[i] = FULL_PROBABILITY
        elif state != (0, 0):
            probabilities[i] = (1 - FULL_PROBABILITY) / (partial_count * multiplicities[state])
    return patterns.astype(bool), probabilities


def fit(split, validation, cfg, device, epochs, batch_size, log):
    features, labels, times = split
    n = len(labels)
    print(f"Starting {'selection' if validation is not None else 'full refit'} on {n:,} sets", flush=True)
    weights = np.exp2((times - times.max()) / (86400 * HALF_LIFE_DAYS)).astype(np.float32)
    weights /= weights.mean(dtype=np.float64)
    # Keep integer-encoded rows on device. Shuffle row indices only.
    x = torch.from_numpy(features).to(device)
    targets = torch.from_numpy(labels).to(device)
    weights_t = torch.from_numpy(weights).to(device)
    patterns, probabilities = mask_distribution()
    mask_table = torch.from_numpy(patterns).to(device)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = WinProbNet(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    if validation is not None:
        vx = torch.from_numpy(validation[0]).to(device)
        vy = torch.from_numpy(validation[1]).to(device)
        vrng = np.random.default_rng(SEED + 1)
        fixed_masks = torch.from_numpy(vrng.choice(64, len(vy), p=probabilities)).to(device)
    best, best_epoch = math.inf, 0
    for epoch in range(1, epochs + 1):
        tick = time.monotonic()
        model.train()
        order = torch.from_numpy(rng.permutation(n).astype(np.int32)).to(device)
        masks = torch.from_numpy(rng.choice(64, n, p=probabilities).astype(np.int32)).to(device)
        for offset in range(0, n, batch_size):
            sl = slice(offset, offset + batch_size)
            indices = order[sl]
            rows = x.index_select(0, indices)
            teams = torch.where(mask_table[masks[sl]], rows[:, :6], cfg.mask_row)
            optimizer.zero_grad(set_to_none=True)
            logits = model(teams[:, :3], teams[:, 3:], rows[:, 6], rows[:, 7])
            loss = F.binary_cross_entropy_with_logits(logits, targets[indices],
                                                      weight=weights_t[indices], reduction="mean")
            loss.backward()
            optimizer.step()
        train_loss = float(loss.detach().cpu())
        if not math.isfinite(train_loss):
            raise ValueError("nonfinite training loss")
        record = {"epoch": epoch}
        if validation is not None:
            model.eval()
            with torch.no_grad():
                mixed_sum = torch.zeros((), device=device)
                full_sum = torch.zeros((), device=device)
                for offset in range(0, len(vy), batch_size):
                    sl = slice(offset, offset + batch_size)
                    rows = vx[sl]
                    teams = torch.where(mask_table[fixed_masks[sl]], rows[:, :6], cfg.mask_row)
                    mixed = model(teams[:, :3], teams[:, 3:], rows[:, 6], rows[:, 7])
                    full = model(rows[:, :3], rows[:, 3:6], rows[:, 6], rows[:, 7])
                    mixed_sum += F.binary_cross_entropy_with_logits(mixed, vy[sl], reduction="sum")
                    full_sum += F.binary_cross_entropy_with_logits(full, vy[sl], reduction="sum")
                mixed_loss = float(mixed_sum.cpu()) / len(vy)
                record.update(mixed_logloss=mixed_loss, full_logloss=float(full_sum.cpu()) / len(vy))
            if not math.isfinite(mixed_loss):
                raise ValueError("nonfinite validation loss")
            if mixed_loss < best - 0.0001:
                best, best_epoch = mixed_loss, epoch
        record["seconds"] = round(time.monotonic() - tick, 2)
        print(json.dumps(record), flush=True)
        log.append(record)
        if validation is not None and epoch - best_epoch >= PATIENCE:
            break
    return model.to("cpu").eval(), best_epoch


def verify_parity(model, path, development, vocab):
    serving = WinProbModel(path)
    if not serving.available or not serving.supports_partial or not serving.cfg["class_synergy"]:
        raise ValueError("Missing serving capabilities")
    rng = np.random.default_rng(SEED + 2)
    sample = development[0][rng.integers(len(development[0]), size=320)].copy()
    map_ids = {v: k for k, v in E.map_encoder().items()}
    mode_names = {v: k for k, v in E.mode_encoder().items()}
    predictions, expected = [], []
    for i, row in enumerate(sample):
        if not row[6] or not row[7] or map_ids[row[6]] not in serving._map_rows:
            continue  # the server averages unsupported map rows, unlike raw torch
        known_a, known_b = i % 4, (i // 4) % 4
        a = [vocab["brawler_ids"][v] for v in row[:known_a]]
        b = [vocab["brawler_ids"][v] for v in row[3:3 + known_b]]
        predictions.append(serving.prob(a, b, map_ids[row[6]], mode_names[row[7]]))
        row[known_a:3] = model.cfg.mask_row
        row[3 + known_b:6] = model.cfg.mask_row
        expected.append(row)
    if len(expected) < 16:
        raise ValueError("insufficient learned-map parity coverage")
    rows = torch.tensor(np.stack(expected))
    truth = model.win_prob(rows[:, :3], rows[:, 3:6], rows[:, 6], rows[:, 7]).numpy()
    error = np.abs(truth - predictions).max()
    if not np.isfinite(error) or error > 2e-6:
        raise ValueError(f"serving parity failed: {error}")
    return {"boards": len(truth), "max_absolute_probability_error": float(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=REPO_ROOT / "data/processed/post-fix-comparison")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--batch", type=int, default=BATCH)
    # Defaults reproduce the Wendy-fix set challenger. A publishable per-game model passes the
    # live era (id + start) so the serving API's era check accepts it.
    parser.add_argument("--start-ts", type=int, default=START_TS)
    parser.add_argument("--era-id", default="research:2026-11-12-wendy")
    parser.add_argument("--unit", default="ranked_set")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1:
        raise ValueError("epochs and batch must be positive")
    torch.set_num_threads(3)
    folder = args.directory
    train = read_split(folder / "train.npz", args.start_ts)
    val = read_split(folder / "validation.npz", args.start_ts)
    if train[2].max() >= val[2].min():
        raise ValueError("selection split is not strictly chronological")
    cfg = ModelConfig(E.num_brawlers(), E.num_maps(), E.num_modes(),
                      mask_row=E.num_brawlers(), class_synergy=True)
    # Store the selection independently so a completed run can be audited.
    log = {"start_ts": args.start_ts, "era_id": args.era_id, "unit": args.unit, "train_sets": len(train[1]), "validation_sets": len(val[1]),
           "seed": SEED, "lr": LEARNING_RATE, "batch": args.batch, "max_epochs": args.epochs,
           "p_full": FULL_PROBABILITY, "half_life_days": HALF_LIFE_DAYS, "patience": PATIENCE,
           "device": args.device, "torch": str(torch.__version__), "selection": [], "refit": []}
    model, epochs = fit(train, val, cfg, args.device, args.epochs, args.batch, log["selection"])
    del model
    log["chosen_epochs"] = epochs
    (folder / "challenger-training.json").write_text(json.dumps(log, indent=2) + "\n")
    all_development = tuple(np.concatenate((x, y)) for x, y in zip(train, val))
    del train
    model, _ = fit(all_development, None, cfg, args.device, epochs, args.batch, log["refit"])
    map_counts = np.bincount(all_development[0][:, 6], minlength=cfg.num_maps)
    map_items = sorted(E.map_encoder().items(), key=lambda item: item[1])
    vocab = {"brawler_ids": sorted(E.brawler_encoder(), key=E.brawler_encoder().get),
             "map_ids": [k for k, _ in map_items],
             "map_train_rows": [int(map_counts[i]) for _, i in map_items],
             "modes": sorted(E.mode_encoder(), key=E.mode_encoder().get)}
    analysis = {"era_id": args.era_id, "start_ts": args.start_ts,
                "end_ts": int(all_development[2].max()), "unit": args.unit,
                "training_rows": len(all_development[1])}
    ckpt = folder / "challenger.pt"
    npz = folder / "challenger.npz"
    torch.save({"state_dict": model.state_dict(), "config": cfg.to_dict(), "vocab": vocab,
                "analysis": analysis}, ckpt)
    export(ckpt, npz)
    log["parity"] = verify_parity(model, npz, val, vocab)
    log["final_fit"] = analysis
    log["finished_utc"] = datetime.now(timezone.utc).isoformat()
    (folder / "challenger-training.json").write_text(json.dumps(log, indent=2) + "\n")
    print("Export verified", log["parity"], flush=True)


if __name__ == "__main__":
    main()
