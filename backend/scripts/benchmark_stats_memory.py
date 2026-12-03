"""Measure stats peak RSS with a replayable synthetic history (no data files written).

Run each size in a fresh process so max RSS is comparable, for example:
    PYTHONPATH=backend python backend/scripts/benchmark_stats_memory.py --matches 10000
    PYTHONPATH=backend python backend/scripts/benchmark_stats_memory.py --matches 100000

The repeating vocabulary deliberately fixes table cardinality while history grows.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time

from bsdraft.engine import stats as stats_module


class History:
    def __init__(self, n: int):
        self.n = n

    def __iter__(self):
        for i in range(self.n):
            yield {
                "ts": 1_800_000_000 - (i % 100) * 86400,
                "a_won": i % 3 != 0,
                "map_id": 1 + i % 4,
                "team_a": [{"brawler_id": (i + j) % 20, "power": 11,
                            "trophies": (2, 11, 17, 20)[i % 4]} for j in range(3)],
                "team_b": [{"brawler_id": (i + j + 3) % 20, "power": 10,
                            "trophies": (2, 11, 17, 20)[i % 4]} for j in range(3)],
            }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matches", type=int, default=100000)
    args = ap.parse_args()
    started = time.monotonic()
    # Simulate the default streaming JSONL factory without a duplicate disk dataset.
    stats_module.iter_matches = lambda: iter(History(args.matches))
    stats, brackets = stats_module.build_bracketed()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({"matches": stats.n, "brackets": len(brackets),
                      "peak_rss_mib": round(rss / (1024 ** 2 if sys.platform == "darwin" else 1024), 2),
                      "seconds": round(time.monotonic() - started, 2)}))


if __name__ == "__main__":
    main()
