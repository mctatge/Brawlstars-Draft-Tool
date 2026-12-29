"""Draft engine: ban recommendation, candidate pick recommendation, composition meter."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Dict, List, Optional

from bsdraft.constants import BRAWLER_CLASSES
from bsdraft.data import reference as R
from bsdraft.engine.bans import BanScore
from bsdraft.engine.scoring import (
    GROUP_OPEN,
    MIN_RECO_GAMES,
    MIN_TABLE_MATCHES,
    STAGE_SIGNALS,
    PickScore,
    _class_of,
    _name_map,
    compute_components,
    data_backed,
    enemy_pool_for,
    pick_scores,
    weight_group,
    weights_for,
)
from bsdraft.engine.state import DraftState
from bsdraft.engine.stats import DraftStats
from bsdraft.engine import ban_rates
from bsdraft.engine import bans as bans_mod
from bsdraft.engine import composition as composition_mod
from bsdraft.engine import gameplan as gameplan_mod
from bsdraft.engine import itemstats as itemstats_mod
from bsdraft.engine import purchases as purchases_mod
from bsdraft.models.serve import WinProbModel

# The recommend floor (MIN_RECO_GAMES) and the cold-start guard (MIN_TABLE_MATCHES) live in
# scoring.py beside `data_backed`, because the stage signals model the enemy's pool with the same
# rule; they are re-exported here, where they have always been imported from.
__all__ = ["DraftEngine", "MIN_RECO_GAMES", "MIN_TABLE_MATCHES"]


MASTERS_POOL = 36


def _masters_pool(state: DraftState, stats: DraftStats, candidates: List[int]) -> Optional[set[int]]:
    """Rank only legal, fieldable choices by historical picks per draft left open."""
    if state.rank_bracket != "Masters" or len(candidates) <= MASTERS_POOL:
        return None
    rates = ban_rates.for_draft(state, stats)
    if rates is None:
        return None
    names = _name_map()

    def key(bid):
        row = rates.counts.get(bid)
        if row is None or row[1] == rates.drafts:
            # A Ranked debut after the snapshot has no historical opportunities.
            use = stats.use_rate(bid, state.map_id)
        else:
            _, closed, picks = row
            use = picks / (rates.drafts - closed)
        return -use, names[bid]

    return set(sorted(candidates, key=key)[:MASTERS_POOL])


class DraftEngine:
    def __init__(self, stats: Optional[DraftStats] = None, model: Optional[WinProbModel] = None,
                 bracket_stats: Optional[Dict[str, DraftStats]] = None):
        self.stats = stats if stats is not None else DraftStats()
        self.bracket_stats: Dict[str, DraftStats] = bracket_stats or {}
        self.model = model
        self.roster = None        # dict[brawler_id, Mastery] when a player roster is loaded
        self.roster_name = ""

    def _stats_for(self, state: DraftState) -> DraftStats:
        """The requested rank-bracket table when it exists, else the global stats."""
        return self.bracket_stats.get(state.rank_bracket, self.stats)

    def candidates(self, state: DraftState, roster=None) -> List[int]:
        used = state.picked_or_banned()
        ids = [b.id for b in R.ranked_brawlers(self.stats) if b.id not in used]
        if roster is not None:
            ids = [i for i in ids if i in roster]  # only brawlers the player owns
        return ids

    def recommend_bans(self, state: DraftState, top: int = 6, roster=None) -> List[BanScore]:
        """Rank bans by what they deny given the board — see `engine/bans.py` for the
        projection and why the list re-ranks as the ban set fills in."""
        return bans_mod.recommend(state, self._stats_for(state), self.model, top=top, roster=roster)

    def _data_backed(self, cands: List[int]) -> List[int]:
        """Drop candidates the collected data has essentially never seen, so a brawler with no
        record is never *recommended* from priors alone (see ``scoring.data_backed``: gated on the
        GLOBAL table, never empty)."""
        return data_backed(cands, self.stats)

    def recommend_picks(self, state: DraftState, top: int = 10, weights=None, roster=None,
                        personal=None) -> List[PickScore]:
        """The top picks for this board, scored through ``scoring.compute_components`` +
        ``scoring.blend`` — the same path the offline evaluation scores with.

        ``weights`` is one flat weight dict for this call; None takes the board's stage group
        weights (``scoring.weights_for``). A stage signal (exposure / response) is computed only
        when its weight is nonzero and the board is in the ``open`` group, against the enemy pool
        E: pickable minus picked minus banned, data-backed, and never roster-filtered — the
        roster narrows what WE can pick, not what they can."""
        stats = self._stats_for(state)
        cands = self._data_backed(self.candidates(state, roster))
        if ((state.counterpick_risk or state.sixth_pick_blend)
                and (weights is not None or state.rank_bracket not in self.bracket_stats)):
            state = replace(state, counterpick_risk=False, sixth_pick_blend=False)
        w = weights or weights_for(state)
        stage = [k for k in STAGE_SIGNALS if float(w.get(k, 0.0)) != 0.0]
        pool = None
        if stage and weight_group(state) == GROUP_OPEN:
            # Without a roster our candidates ARE that pool (same filter, same gate): reuse them.
            pool = cands if roster is None else enemy_pool_for(state, self.stats)
        comps = compute_components(state, cands, stats, self.model, enemy_pool=pool, signals=stage)
        # Reuse the API's ordered-turn gates, including its protection for gaps in the board.
        # The shortlist never restricts our forecast of later picks or the enemy pool.
        shortlist = None
        if comps.position is not None and (state.counterpick_risk or state.sixth_pick_blend):
            shortlist = _masters_pool(state, stats, cands)
        return pick_scores(state, comps, w, roster=roster, personal=personal, top=top,
                           shortlist=shortlist)

    def recommend_purchases(self, owned: Dict[int, "purchases_mod.OwnedState"],
                            top: int = 20, rank_bracket: Optional[str] = None,
                            power_floor: Optional[int] = None, min_per_kind: int = 0) -> List[dict]:
        """Rank a player's most efficient next purchases from their ownership snapshot and Ranked
        bracket (which selects the stats table).
        Delegates to :mod:`bsdraft.engine.purchases`, feeding it the stats + item win-rate table
        (the table degrades to None when unbuilt, so the advisor falls back to economy priors)."""
        stats = self.bracket_stats.get(rank_bracket, self.stats) if rank_bracket else self.stats
        return purchases_mod.recommend_purchases(
            owned, stats, itemstats=itemstats_mod.get_itemstats(), top=top,
            rank_bracket=rank_bracket, power_floor=power_floor, min_per_kind=min_per_kind,
            boosted=R.load_ranked_boosted())

    def composition_report(self, state: DraftState) -> dict:
        return composition_mod.analyze(state)

    def game_plan(self, state: DraftState) -> dict:
        """Post-draft plan. Gets the same bracket stats table and model the pick board scores
        with, so the data-backed half of the plan reads from exactly what ranked the picks."""
        return gameplan_mod.game_plan(state, self._stats_for(state), self.model)

    def composition(self, state: DraftState) -> dict:
        counts = Counter(_class_of(b) for b in state.our_team)
        return {cls: counts.get(cls, 0) for cls in BRAWLER_CLASSES if counts.get(cls, 0)}


def _demo() -> None:
    stats = DraftStats()
    model = WinProbModel()
    engine = DraftEngine(stats, model)
    by_name = {b.name.lower(): b.id for b in R.load_brawlers()}

    bb_maps = [m for m in R.load_ranked_maps() if m.mode == "Brawl Ball" and stats.map_games.get(m.id, 0) > 0]
    mp = max(bb_maps, key=lambda m: stats.map_games.get(m.id, 0))
    print(f"Map: {mp.name} ({mp.mode})   model={'ON' if model.available else 'OFF'}   "
          f"games={stats.map_games.get(mp.id, 0)}")

    def show_bans(title, st):
        print(f"\n{title}")
        for b in engine.recommend_bans(st, top=6):
            swing = f"{b.ban_value:+.4f}" if b.ban_value is not None else "  n/a "
            note = " (ours!)" if b.self_deny else (f" -> {b.replacement}" if b.replacement else "")
            print(f"  {b.name:<14} {b.cls:<14} swing={swing} threat={b.threat:.3f} "
                  f"map_wr={b.map_winrate:.3f} use={b.use_rate:.0%}{note}")

    # The same map twice: banning the top target re-ranks what's left, because the survivors'
    # substitutes changed. A static threat table would just shift everything up one row.
    empty = DraftState(map_id=mp.id, mode=mp.mode)
    show_bans("Top ban suggestions (swing = projected gain in our win prob):", empty)
    first = engine.recommend_bans(empty, top=1)
    if first:
        show_bans(f"After banning {first[0].name} — note the re-ranking, not just the removal:",
                  DraftState(map_id=mp.id, mode=mp.mode, bans=[first[0].brawler_id]))

    def show(title, st):
        print(f"\n{title}")
        for s in engine.recommend_picks(st, top=6):
            extra = ""
            if s.synergy is not None:
                extra += f" syn={s.synergy:.3f}"
            if s.counter is not None:
                extra += f" cnt={s.counter:.3f}"
            if s.win_prob is not None:
                extra += f" model={s.win_prob:.3f}"
            print(f"  {s.name:<14} {s.cls:<14} score={s.score:.3f} map_wr={s.map_winrate:.3f} "
                  f"role={s.role_fit:.2f}{extra} conf={s.confidence:.2f}")

    show("First-pick suggestions (nothing on the board):",
         DraftState(map_id=mp.id, mode=mp.mode, we_pick_first=True))

    enemies = [by_name.get(n) for n in ("edgar", "mortis")]
    allies = [by_name.get("gene")]
    bans = [by_name.get(n) for n in ("spike", "surge")]
    st2 = DraftState(
        map_id=mp.id, mode=mp.mode, we_pick_first=False,
        our_team=[a for a in allies if a], their_team=[e for e in enemies if e],
        bans=[b for b in bans if b],
    )
    show("We pick (ally: Gene | enemies: Edgar, Mortis | banned: Spike, Surge):", st2)
    print("\nOur composition:", engine.composition(st2) or "(empty)")


if __name__ == "__main__":
    _demo()
