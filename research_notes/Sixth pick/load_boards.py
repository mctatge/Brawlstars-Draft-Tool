"""Read the first 25 complete blocks of the private forward.json sample.

The original forward_sample.py keeps one seeded decisive solo round per map
and six-player lobby, excluding prior lobbies and pre-cutoff backfills. Its
sequential-v1 hash assigns sides and seats from tags. The sixth lock is
therefore hypothetical. This separate replay never updates the original trial.
"""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path


BOARDS_SHA256 = "70dfca7aa42572dee617c3fc76bfdb4adb9e4b8b381ef0d26038fa2b76d69329"
BLOCKS_SHA256 = "235102d4d1590da02b6d62e5c0fa5dc845f4533869b4ca62d3d210be48390257"


@dataclass(frozen=True)
class Board:
    mid: int
    mode: str
    bracket: str
    bans: tuple[int, ...]
    picks: tuple[int, ...]
    first_won: bool

    @property
    def allies(self):
        return self.picks[1:3]

    @property
    def enemies(self):
        return self.picks[0], self.picks[3], self.picks[4]

    @property
    def pick(self):
        return self.picks[5]

    @property
    def won(self):
        return not self.first_won


def load_boards(path: Path) -> tuple[list[Board], dict]:
    """Allow an extended cache only when the selected prefix is unchanged."""
    raw = json.loads(path.read_bytes())
    sample, rows = raw["sample"], raw["boards"]
    if sha256(json.dumps(rows).encode()).hexdigest() != raw["boards_sha256"]:
        raise ValueError("Forward cache checksum mismatch")
    blocks = sample["blocks"][:25]
    if sha256(json.dumps(blocks, sort_keys=True).encode()).hexdigest() != BLOCKS_SHA256:
        raise ValueError("Unexpected forward block history")
    rows = rows[:blocks[-1]["cumulative_lobbies"]]
    if sha256(json.dumps(rows).encode()).hexdigest() != BOARDS_SHA256:
        raise ValueError("Unexpected sixth-pick sample")
    boards = [Board(r["mid"], r["mode"], r["bracket"], tuple(r["bans"]),
                    tuple(r["picks"]), r["first_won"]) for r in rows]
    # Never attribute the dates or totals of a later cache to this prefix.
    info = dict(
        after_utc="2026-12-12T17:18:00+00:00", first_utc="2026-12-12T17:18:03+00:00",
        through_utc=blocks[-1]["through_utc"], end_bytes=blocks[-1]["end"],
        complete_blocks=len(blocks), eligible_rounds=sum(b["eligible_rounds"] for b in blocks),
        lobbies=len(boards), rank=Counter(b.bracket for b in boards),
        maps=len({b.mid for b in boards}), order_salt="sequential-v1", round_seed=182719,
        boards_sha256=BOARDS_SHA256, blocks_sha256=BLOCKS_SHA256,
    )
    return boards, info
