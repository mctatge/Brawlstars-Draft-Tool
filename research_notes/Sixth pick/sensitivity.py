"""Bridge Too Far only. Run with the same boards and control arguments as replay.py."""
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np

from load_boards import load_boards
from metrics import ARMS, effect, summary
from replay import load_engine, replay


def masks(board):
    """Place each player last once, retaining both teams, the winner and all bans."""
    teams = board.enemies, (*board.allies, board.pick)
    for side, ours in enumerate(teams):
        a, b, c = teams[1 - side]
        for i, hidden in enumerate(ours):
            picks = (a, *ours[:i], *ours[i + 1:], b, c, hidden)
            yield replace(board, picks=picks, first_won=board.first_won if side else board.won)


def sensitivity(path, control):
    boards, info = load_boards(path)
    engine = load_engine(control, datetime.fromisoformat(info["after_utc"]).timestamp())
    bridge = [b for b in boards if b.mid == 15000072]
    rows, supported, _ = zip(*(replay(engine, m) for b in bridge for m in masks(b)))
    rows = np.asarray(rows).reshape(len(bridge), 6, len(ARMS), 4)
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite score")

    # The sixth mask exactly reproduces the original assignment.
    original = summary(np.array([b.won for b in bridge]), rows[:, -1])
    reference = json.loads(Path(__file__).with_name("results.json").read_text())
    if original != reference["diagnostics"]["Bridge Too Far"]:
        raise ValueError("Original Bridge Too Far results changed")

    # Three first-team masks followed by three second-team masks per lobby.
    pct = rows[:, :, :, 1]
    sign = np.array([1 if b.first_won else -1 for b in bridge])[:, None]
    gaps = sign * (pct[:, :3].mean(1) - pct[:, 3:].mean(1))
    return dict(
        map="Bridge Too Far", lobbies=len(bridge), masks=len(rows) * 6, supported=sum(supported),
        boards_sha256=info["boards_sha256"], original_percentile_gap=original["percentile_gap"],
        all_masks_percentile_gap=effect(gaps.mean(0), gaps),
        interval="Paired 95% normal interval on change from current, one gap per lobby.",
    )


if __name__ == "__main__":
    print(json.dumps(sensitivity(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, allow_nan=False))
