"""Retrospective opening comparison using the frozen November map table.

From repo root, with the research dependencies and local data:
    PYTHONPATH=backend python "research_notes/Opening map evidence/archive.py" \
        COUNTERPICK_CORRECTIONS_DIR ranked-battles.jsonl.gz season56.parquet

Only the November map rates, November choice policy and strength fit through
Dec 3 enter this replay. The Dec 4–10 Ranked sets contain no bans or pick
order. Treat each played pick as a hypothetical opener on the same empty
board. Compare all nine winner/loser pairs per set, splitting ties. These
are predictive checks on observed picks. No counterfactual win is observed.
"""
import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import compare
from bsdraft.constants import MODE_CAMEL_TO_DISPLAY
from bsdraft.data import archive, reference
from bsdraft.engine import late_strength as late, scoring, stats_store

# Season 56 from EliF77/brawlstars-ranked at 7d583a7a192dee032083046b299a5a58ad522bc3.
SEASON = "0a7b0c3064fb794b50dc0cd8ffb15c5f09a59f91a741a37efeb924e4daba3f65"
STATS = "8cb1b56b183ffefb2884756102aacaf3f2fe3a1684e4c86cf7f6654372170870"
BUNDLE = "67d4aa7ba8f2526c02b6a524c1404d3e914a8167af9fab3e6a52c8719ba0bed8"
START = datetime(2026, 12, 4, tzinfo=timezone.utc)
END = datetime(2026, 12, 11, tzinfo=timezone.utc)
DRY = 15000083
ARMS = compare.ARMS


def utc(ts):
    return datetime.fromtimestamp(int(ts), timezone.utc).isoformat()


def check(path, digest):
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Expected frozen {path.name}")


def inputs(args):
    """Remove both later fits before any forecast, retaining the November policy."""
    check(args.season, SEASON)
    check(args.fit / "stats_archive.json.gz", STATS)
    stats, brackets = stats_store.load_stats(args.fit / "stats_archive.json.gz")
    bundle = late._current_bundle()
    if bundle is None or late._SHA256 != BUNDLE:
        raise ValueError("Expected December forecast bundle")
    provenance = json.loads(bundle.tables["provenance"].item())
    model = args.fit / "individual_win.npz"
    check(model, provenance["sha256"][model.name])
    with np.load(model) as fit:
        info = json.loads(fit["meta"].item())
        np.testing.assert_array_equal(fit["ids"], bundle.tables["ids"])
        np.testing.assert_array_equal(fit["maps"], bundle.tables["maps"])
        # Undo rank offsets by reconstructing unadjusted main + map strength
        # directly from the earlier coefficients, matching late_pack.pack.
        n, m = len(fit["ids"]), len(fit["maps"])
        coef, scales = fit["coef"], info["scales"]
        strength = coef[:n] * scales[0] + coef[n:n+n*m].reshape(m, n) * scales[1]
    bounds = info["archive"]
    if (datetime.fromisoformat(bounds["last_utc"]) >= START
            or datetime.fromisoformat(bounds["after_utc"]).timestamp() != stats.ts_max):
        raise ValueError("Unexpected training windows")
    check(args.battles, bounds["inputs_sha256"]["battles"])
    map_ids = archive.map_name_ids(args.battles, stats.ts_max)
    assert map_ids["Dry Season"] == DRY and all(mid in map_ids.values() for mid, _ in bundle.maps)
    tables = dict(bundle.tables, strength=np.repeat(strength[:, None, :], 3, axis=1),
                  beta=np.array(0.))  # The fitted tilt used Dec 6–11 event choices.
    meta = dict(stats_sha256=STATS, map_log_sha256=bounds["inputs_sha256"]["battles"],
                season_sha256=SEASON, bundle_sha256=BUNDLE, outcome_sha256=provenance["sha256"][model.name],
                map_rounds=stats.n, map_through_utc=utc(stats.ts_max),
                outcome_through_utc=bounds["last_utc"], rank_offsets=False, choice_tilt=0)
    return stats, brackets, replace(bundle, tables=tables), map_ids, meta


def boards(stats, brackets, bundle):
    """One common legal pool per map/rank with no account adjustments."""
    pool = sorted(scoring.data_backed(list(bundle.ids), stats))
    assert set(bundle.ids).difference(pool) == {16000111}  # Thunder Frogs
    ids = tuple(bundle.ids[i] for i in pool)
    features = np.empty((3, len(bundle.maps), len(pool), 3))
    for rank, name in enumerate(late._BRACKETS):
        for (mid, _), map_index in bundle.maps.items():
            forecast = late._forecast(late._model(bundle, map_index, rank), (), (), ids)
            rates = [brackets[name].brawler_rate(i, mid) for i in pool]
            features[rank, map_index] = np.column_stack(
                (forecast, [r.winrate for r in rates], [r.games for r in rates]))
    scores = compare.scores(features)
    assert np.isfinite(scores).all() and scores.shape[-1] == len(ARMS)
    return pool, scores, features[..., 2]


def lobbies(path, map_ids, bundle, pool):
    """Validate against the official map log. Group repeated rounds into one set."""
    names = {archive.canonical(b.name): b.id for b in reference.pickable_brawlers()}
    counts, dry, parts = Counter(), Counter(), []
    dedupe = archive._Deduper()
    previous = -1
    # The Nov 27–Dec 10 comparison for Ash and Brock uses all complete sets.
    # The forecast comparison starts Dec 4 and requires six eligible brawlers.
    file = pq.ParquetFile(path)
    date_index = file.schema.names.index("battle_time")
    groups = [i for i in range(file.num_row_groups)
              if file.metadata.row_group(i).column(date_index).statistics.max >= "20261127"]
    for source in file.iter_batches(batch_size=100_000, row_groups=groups, columns=list(archive.COLUMNS)):
        batch = source.filter(pc.greater_equal(source["battle_time"], "20261127"))
        if not len(batch):
            continue
        ts = archive._set_ts(pa, pc, batch["battle_time"])
        if ts[0] < previous or (np.diff(ts) < 0).any() or ts[-1] >= END.timestamp():
            raise ValueError("Unexpected archive dates or order")
        previous = int(ts[-1])
        if any(column.null_count for column in batch.columns):
            raise ValueError("Unexpected null in pinned archive")
        mid = archive._decode(batch["map"], map_ids.__getitem__, int)
        mode = archive._decode(batch["mode"], MODE_CAMEL_TO_DISPLAY.__getitem__, str)
        mi = np.array([bundle.maps[(i, m)] for i, m in zip(mid, mode, strict=True)])
        picks = np.column_stack([archive._decode(batch[s + "_name"],
                                  lambda x: names[archive.canonical(x)], int) for s in archive.SLOTS])
        tags = pa.concat_arrays([batch[s + "_tag"] for s in archive.SLOTS]).dictionary_encode()
        elo = np.column_stack([batch[s + "_elo"].to_numpy() for s in archive.SLOTS])
        rank = (np.median(elo, axis=1).astype(int) - 13) // 3
        won = archive._decode(batch["record"], archive.record_label, int)
        valid = np.isin(won, [0, 1]) & np.isin(rank, [0, 1, 2]) & ((elo >= 1) & (elo <= 22)).all(1)
        for values in (picks, tags.indices.to_numpy().reshape(6, -1).T):
            valid &= (np.diff(np.sort(values, axis=1), axis=1) > 0).all(1)
        duplicate = dedupe.duplicates(pa, batch, ts, valid, previous)
        counts["duplicates"] += int(duplicate.sum())
        valid &= ~duplicate
        rounds = [archive._decode(batch["record"], lambda x: x.count(side), int) for side in ("T1", "T2")]
        for bid, name in [(16000051, "ash"), (16000003, "brock")]:
            for team in [0, 1]:
                mask = valid & (mid == DRY) & (rank == 1) & (picks[:, 3*team:3*team+3] == bid).any(1)
                dry[name + "_sets"] += int(mask.sum())
                dry[name + "_wins"] += int((won[mask] == 1-team).sum())
                dry[name + "_rounds"] += int((rounds[0][mask]+rounds[1][mask]).sum())
                dry[name + "_round_wins"] += int(rounds[team][mask].sum())
        valid &= ts >= START.timestamp()
        counts["before_pool_filter"] += int(valid.sum())
        usable = np.isin(picks, pool).all(1)
        assert (picks[valid & ~usable] == 16000111).any(1).all()
        valid &= usable
        if valid.any():
            idx = np.searchsorted(pool, picks[valid])
            first = archive._decode(batch["record"], lambda x: x.lstrip("D-").startswith("T1"), int)
            parts.append(np.column_stack([ts[valid], rank[valid], mi[valid], won[valid], first[valid],
                                          rounds[0][valid], rounds[1][valid], idx]))
    rows = np.concatenate(parts)
    counts["excluded_thunder_frogs"] = counts["before_pool_filter"] - len(rows)
    return rows, dict(counts), dict(dry)


def summarize(rows, scores, n, bundle):
    ts, rank, mid, won, first, t1, t2 = rows[:, :7].T
    cols = rank[:, None], mid[:, None], rows[:, 7:]
    small = n[cols] < 400
    # Re-sample maps as blocks so all six observed choices, their opponents,
    # the rank groups and all rounds of the same lobby stay together.
    rng = np.random.default_rng(43807)
    draws = rng.integers(len(bundle.maps), size=(5000, len(bundle.maps)))
    size = np.bincount(mid)
    control = None
    arms = {}
    for i, name in enumerate(ARMS):
        score = scores[..., i]
        x = score[cols]
        team1 = np.zeros(len(rows))
        for a in range(3):
            for b in range(3, 6):
                team1 += (x[:, a] > x[:, b]) + .5*(x[:, a] == x[:, b])
        team1 /= 9
        order = np.where(won, team1, 1-team1)
        if control is None:
            control = order
        delta = np.bincount(mid, weights=order-control)
        boot = delta[draws].sum(1) / size[draws].sum(1)
        errors = (x - (won[:, None] == (np.arange(6) < 3))) ** 2
        top = score.argmax(axis=2)
        arms[name] = dict(
            set_pair_order=order.mean(), delta=(order-control).mean(),
            delta_ci95_by_map=np.quantile(boot, [.025, .975]).tolist(),
            by_rank={label: order[rank == r].mean() for r, label in enumerate(late._BRACKETS)},
            dry_season=order[bundle.tables["maps"][mid] == DRY].mean(),
            first_decisive_order=np.where(first, team1, 1-team1).mean(),
            round_order=(t1*team1 + t2*(1-team1)).sum() / (t1+t2).sum(),
            mse=errors.mean(), small_mse=errors[small].mean(),
            changed_leaders=int((top != scores[..., 0].argmax(axis=2)).sum()),
            small_leaders=int((np.take_along_axis(n, top[..., None], axis=2) < 400).sum()))
    return dict(first_utc=utc(ts.min()), last_utc=utc(ts.max()), sets=len(rows),
                by_rank=dict(zip(late._BRACKETS, np.bincount(rank).tolist(), strict=True)),
                rounds=int((t1+t2).sum()), boards=int(np.prod(scores.shape[:2])),
                choices=scores.shape[2], small_picks=int(small.sum()), arms=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path, help="Directory holding stats_archive.json.gz and individual_win.npz")
    parser.add_argument("battles", type=Path, help="November ranked-battles.jsonl.gz")
    parser.add_argument("season", type=Path, help="Extended season56.parquet through Dec 10")
    args = parser.parse_args()
    stats, brackets, bundle, map_ids, meta = inputs(args)
    pool, scores, games = boards(stats, brackets, bundle)
    rows, selection, dry = lobbies(args.season, map_ids, bundle, pool)
    for bid, name in [(16000051, "ash"), (16000003, "brock")]:
        rate = brackets["Legendary"].brawler_rate(bid, DRY)
        dry[name + "_early_weighted_rounds"] = rate.games
        dry[name + "_early_smoothed_rate"] = rate.winrate
    report = dict(inputs=meta, selection=selection, map_weight_and_positive_prior=ARMS,
                  dry_season_legendary_nov27_dec10=dry, dec4_dec10=summarize(rows, scores, games, bundle))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
