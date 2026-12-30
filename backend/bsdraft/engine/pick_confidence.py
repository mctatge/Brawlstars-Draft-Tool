"""Seven-day, open-draft selection rates for recommendation ranking."""

from collections import Counter, defaultdict
from hashlib import blake2b

WINDOW = 7 * 86400
PRIOR = 50  # open drafts at the historical map rate
HALF_CREDIT = 0.05
RANK_WEIGHTS = {"Mythic": .75, "Legendary": 1.}


class RecentDrafts:
    """Count each solo draft once even if the same six players play several rounds."""

    def __init__(self, newest):
        self.start = newest - WINDOW
        self.end = newest
        self.seen = set()
        self.maps = Counter()
        self.closed = defaultdict(Counter)
        self.picks = defaultdict(Counter)

    def add(self, row):
        if not self.start < (row.get("ts") or 0) <= self.end or row.get("queue_type") != "soloRanked":
            return
        if len(row["team_a"]) != 3 or len(row["team_b"]) != 3:
            return
        players = row["team_a"] + row["team_b"]
        tags = {(p.get("tag") or "").lstrip("#") for p in players}
        picks = {p.get("brawler_id") for p in players}
        bans = [p.get("banned_brawler_id") for p in players]
        if (len(tags) != 6 or "" in tags or len(picks) != 6 or not all(picks)
                or not all(bans) or picks.intersection(bans)
                or len(set(bans[:3])) != 3 or len(set(bans[3:])) != 3):
            return
        mid = row["map_id"]
        key = blake2b("/".join([str(mid), *sorted(tags)]).encode(), digest_size=16).digest()
        if key in self.seen:
            return
        self.seen.add(key)
        self.maps[mid] += 1
        self.closed[mid].update(set(bans))
        self.picks[mid].update(picks)

    def counts(self, brawlers):
        """Only aggregate opportunities and picks leave the build process."""
        return {
            mid: {b: (n - self.closed[mid][b], self.picks[mid][b]) for b in brawlers}
            for mid, n in self.maps.items()
        }


def discounts(state, stats):
    """Fraction of positive evidence to remove. Missing history leaves a pick alone."""
    weight = RANK_WEIGHTS.get(state.rank_bracket)
    if weight is None:
        return {}
    recent = getattr(stats, "recent_open_picks", {}).get(state.map_id)
    if not recent:
        return {}
    from bsdraft.engine import ban_rates

    prior = ban_rates.for_draft(state, stats)
    if prior is None:
        return {}
    result = {}
    for bid, (opened, picked) in recent.items():
        if bid not in prior.counts or not 0 <= picked <= opened:
            continue
        _, closed, used = prior.counts[bid]
        historical = used / max(1, prior.drafts - closed)
        rate = (picked + PRIOR * historical) / (opened + PRIOR)
        result[bid] = weight * (HALF_CREDIT / (HALF_CREDIT + rate))
    return result


def ranking_cost(state, stats, components, weights, map_input):
    """Deduct only map and standalone upside. The original forecast stays immutable."""
    rates = discounts(state, stats)
    if not rates:
        return None
    import numpy as np
    from bsdraft.engine import late_strength

    ids = components.candidates
    strengths = late_strength.candidate_strengths(state, ids, stats)
    if strengths is None:
        return None
    discount = np.array([rates.get(b, 0.) for b in ids])
    # The final pick blends the fitted logit with a neural estimate at half weight.
    cost = discount * np.maximum(0., strengths) * (.5 if components.position == 5 else 1.)
    p = components.model
    # p - sigmoid(logit(p) - cost), evaluated without taking a log of 0 or 1.
    lost = -np.expm1(-cost)
    reduction = p * (1 - p) * lost / (1 - p * lost)
    active = sum(w * components.active(k) for k, w in weights.items() if w)
    delta = (weights["map"] * discount * np.maximum(0., map_input - .5)
             + weights["model"] * reduction)
    return np.where(np.isfinite(delta), delta / active, 0.)
