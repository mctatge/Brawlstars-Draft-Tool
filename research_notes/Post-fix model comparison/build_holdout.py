"""Build frozen, anonymized official-battle and inferred-set holdouts after incumbent publication."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
from bsdraft.engine.tiers import match_bracket

# Exact append after the 4,182,359-row archive used by workflow 46462719005.
START_BYTE = 3_852_032_792
END_BYTE = 3_873_340_407
APPENDED_SHA = "1ac1019c4171735253cf7ef887f09b2a0cf6952eec238ddd6f14e0d8f1779957"
PUBLISHED_AT = int(datetime.fromisoformat("2026-11-30T16:33:44+00:00").timestamp())
MAX_ROUND_GAP_SECONDS = 8 * 60


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def prepare(raw):
    teams = [sorted(raw[k], key=lambda p: p["tag"]) for k in ("team_a", "team_b")]
    tags = [tuple(p["tag"] for p in team) for team in teams]
    assert len(set(tags[0] + tags[1])) == 6
    lobby = digest(sorted(tags[0] + tags[1]))
    # Fix sides independently of the position in a player's battle log and of the winner.
    swap = (tags[0] > tags[1]) ^ bool(int(lobby[:2], 16) % 2)
    if swap:
        teams.reverse()
    outcome = raw["a_won"]
    tiers = [p["trophies"] for team in teams for p in team]
    valid_tiers = all(isinstance(t, int) and 1 <= t <= 22 for t in tiers)
    board = tuple(tuple((p["tag"], p["brawler_id"], p.get("banned_brawler_id"))
                        for p in team) for team in teams)
    row = dict(ts=raw["ts"], map_id=raw["map_id"], map_name=raw["map_name"],
               mode=raw["mode"], team_a=[p["brawler_id"] for p in teams[0]],
               team_b=[p["brawler_id"] for p in teams[1]],
               a_won=None if outcome is None else bool(outcome) ^ swap,
               mean_tier=sum(tiers)/6 if valid_tiers else None,
               match_key=raw["match_key"], lobby_id=lobby)
    return row, board, valid_tiers and min(tiers) >= 13


def infer_set(group, reasons):
    # Grouping is deliberately stricter than the training source. Without a Supercell set ID,
    # ambiguous/incomplete groups are retained only by the separate battle-level evaluation.
    ordered = sorted(group, key=lambda t: t[0]["ts"])
    games = [r for r, _, _ in ordered]
    first, last = games[0], games[-1]
    if first["ts"] <= PUBLISHED_AT:
        reasons["starts_before_or_at_publication"] += 1
        return
    if not all(mythic for _, _, mythic in ordered):
        reasons["any_tier_below_mythic_or_missing"] += 1
        return
    if len(games) not in (2, 3):
        reasons["not_two_or_three_observed_rounds"] += 1
        return
    if any(r["map_id"] != first["map_id"] or r["mode"] != first["mode"] or board != ordered[0][1]
           for r, board, _ in ordered):
        reasons["inconsistent_board_or_bans"] += 1
        return
    if not all(0 < b["ts"] - a["ts"] <= MAX_ROUND_GAP_SECONDS for a, b in zip(games, games[1:])):
        reasons["noncontiguous_timing"] += 1
        return
    sequence = [r["a_won"] for r in games]
    if None in sequence or sequence.count(sequence[-1]) != 2:
        reasons["no_first_to_two_terminal_result"] += 1
        return
    return {**first, "ts": last["ts"], "start_ts": first["ts"], "a_won": last["a_won"],
            "match_key": digest([r["match_key"] for r in games]), "n_rounds": len(games),
            "round_keys": [r["match_key"] for r in games], "round_a_won": sequence}


def save(path, rows):
    rows.sort(key=lambda x: (x["ts"], x["match_key"]))
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    return {"n": len(rows), "lobbies": len({x["lobby_id"] for x in rows}),
            "dates_utc": dict(Counter(datetime.fromtimestamp(x["ts"], timezone.utc).date().isoformat()
                                      for x in rows)), "first_ts": rows[0]["ts"], "last_ts": rows[-1]["ts"],
            "team_a_wins": sum(x["a_won"] for x in rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def build_supplement(path, out, primary_lobbies):
    source_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert source_sha == "7b1bec6f01cc869ff532cde189d44e913734bdee6aac3243875bf803157aabc6"
    lobbies = defaultdict(list)
    battles = []
    skipped = Counter()
    brackets = Counter()
    sources = Counter()
    keys = set()
    with gzip.open(path, "rt") as stream:
        for line in stream:
            raw = json.loads(line)
            assert raw["match_key"] not in keys
            keys.add(raw["match_key"])
            if "home" in raw["collection_sources"]:
                skipped["includes_home_source"] += 1
                continue
            row, board, mythic = prepare(raw)
            if row["lobby_id"] in primary_lobbies:
                skipped["six_player_lobby_in_primary"] += 1
                continue
            lobbies[row["lobby_id"]].append((row, board, mythic))
            if row["ts"] <= PUBLISHED_AT:
                skipped["before_or_at_publication"] += 1
                continue
            if row["a_won"] is None:
                skipped["no_decisive_outcome"] += 1
                continue
            brackets[match_bracket(raw) or "unknown"] += 1
            sources["+".join(sorted(raw["collection_sources"]))] += 1
            battles.append(row)
    reasons = Counter()
    sets = [s for games in lobbies.values() if (s := infer_set(games, reasons)) is not None]
    manifest = {
        "source": str(path), "source_sha256": source_sha, "source_rows": len(keys),
        "filters": "No home source, no six-player lobby seen in a primary labeled battle, and same temporal boundary and battle/set outcome rules as primary.",
        "battle_exclusions_ordered": skipped, "set_group_exclusions": reasons,
        "included_battle_sources": sources, "included_battles_by_median_tier_bracket": brackets,
        "battles": save(out/"holdout_supplemental_battles.jsonl", battles),
        "sets": save(out/"holdout_supplemental_sets.jsonl", sets),
    }
    (out/"holdout_supplemental_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/matches.jsonl"))
    parser.add_argument("--supplement", type=Path, default=Path(
        "data/raw/ranked-balance-2026-12-01/since-wendy-fix/ranked-battles.jsonl.gz"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/post-fix-comparison"))
    args = parser.parse_args()
    with args.archive.open("rb") as f:
        f.seek(START_BYTE)
        raw = f.read(END_BYTE - START_BYTE)
    assert hashlib.sha256(raw).hexdigest() == APPENDED_SHA
    keys = set()
    lobbies = defaultdict(list)
    battles = []
    excluded = Counter()
    for line in raw.splitlines():
        match = json.loads(line)
        assert match["queue_type"] in ("soloRanked", "teamRanked")
        assert match["match_key"] not in keys
        keys.add(match["match_key"])
        row, board, mythic = prepare(match)
        lobbies[row["lobby_id"]].append((row, board, mythic))
        if row["ts"] <= PUBLISHED_AT:
            excluded["before_or_at_publication"] += 1
        elif row["a_won"] is None:
            excluded["no_decisive_outcome"] += 1
        else:
            battles.append(row)
    reasons = Counter()
    sets = [s for games in lobbies.values() if (s := infer_set(games, reasons)) is not None]
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": "Local official Supercell Ranked battle archive; next two complete 5,000-row crawler batches after the incumbent input",
        "source_byte_range": [START_BYTE, END_BYTE], "source_sha256": APPENDED_SHA,
        "source_rows": len(keys), "publication_time_utc": "2026-11-30T16:33:44Z",
        "individual_battle_exclusions": excluded, "set_group_exclusions": reasons,
        "set_rule": "Only whole six-player groups with two or three observed decisive rounds, all six Mythic+ on every round; fixed tags, team membership, brawlers, bans, mode and map. No round gap over 8 minutes. The winner first reaches two observed wins in the last round. More than one meeting by the same six in the input is conservatively discarded if it breaks these conditions. No official set ID.",
        "cluster": "SHA-256 of sorted six player tags across the entire time span, all maps and both sides",
        "battles": save(args.out/"holdout_battles.jsonl", battles),
        "sets": save(args.out/"holdout_sets.jsonl", sets),
    }
    (args.out/"holdout_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    build_supplement(args.supplement, args.out, {r["lobby_id"] for r in battles})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
