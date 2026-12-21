"""Readiness: pricing the distance between a player's copy of a brawler and the maxed one the
meta table describes.

Two families of assertion here. The first pins the deficit arithmetic — caps, provenance, the
confidence fade, and the gear-slot rule that stops power being charged twice. The second pins the
*separation* the whole phase exists for: the objective blend must be identical whether or not a
roster is loaded, so the two blind-pick columns print comparable numbers.

    PYTHONPATH=backend python -m pytest backend/tests/test_readiness.py
"""
from __future__ import annotations

import dataclasses

import pytest

from bsdraft.api import schemas as S
from bsdraft.engine import readiness as RD
from bsdraft.engine.personal import PersonalStats
from bsdraft.engine.readiness import Fielded, readiness
from bsdraft.engine.scoring import DEFAULT_WEIGHTS, PickScore, score_candidate
from bsdraft.engine.state import DraftState

SHELLY, COLT, BULL, GUS, RT = 16000000, 16000001, 16000002, 16000061, 16000066
MODE, MAP = "Brawl Ball", 15000001


class _Rate:
    def __init__(self, winrate, confidence=1.0, games=100):
        self.winrate, self.confidence, self.games = winrate, confidence, games


class _StubStats:
    def __init__(self, map_rates, counter_rates=None):
        self._map, self._counter = map_rates, counter_rates or {}

    def brawler_rate(self, bid, map_id):
        return _Rate(self._map.get(bid, 0.5))

    def synergy(self, a, b):
        return _Rate(0.5)

    def counter(self, a, b):
        return _Rate(self._counter.get(a, 0.5))

    def top_brawlers(self, map_id, n=40, min_games=3):
        return []


class _Entry:
    """Roster stand-in carrying a readiness view, like the API's _ReqMastery."""

    def __init__(self, fielded: Fielded, score: float = 0.5):
        self.score = score
        self._f = fielded

    def gaps(self):
        return []

    def fielded(self):
        return self._f


def _score(cand, stats, roster):
    state = DraftState(map_id=MAP, mode=MODE, our_team=[], their_team=[BULL])
    return score_candidate(state, cand, stats, model=None, weights=DEFAULT_WEIGHTS, roster=roster)


# --------------------------------------------------------------------- the deficit arithmetic


def test_a_fully_fielded_copy_takes_no_deficit():
    deficit, reasons = readiness(Fielded.ready())
    assert deficit == 0.0 and reasons == []


def test_measured_power_deficit_is_charged_and_labelled_measured():
    d9, r9 = readiness(Fielded(power=9))
    assert d9 == pytest.approx(RD.power_deficit_table()[9])
    assert [x.source for x in r9] == [RD.MEASURED]
    assert r9[0].label == "P9"


def test_deficit_is_monotone_in_power():
    d = [readiness(Fielded(power=p))[0] for p in (11, 10, 9)]
    assert d[0] <= d[1] <= d[2]


def test_unknown_power_is_not_a_penalty():
    """power == 0 is the wire default for a client that predates the field. The floor gate keeps
    such entries deliberately; charging them a maximal deficit would turn a compatibility shim
    into a scoring penalty."""
    deficit, reasons = readiness(Fielded(power=0, n_gears=0))
    assert deficit == 0.0
    assert not any(x.label.startswith("P") for x in reasons)
    assert not any("gear" in x.label for x in reasons)


def test_hypercharge_is_surfaced_but_unpriced():
    """Battle logs carry no hypercharge field, so no estimator exists. It must be visible and
    worth exactly nothing — not silently dropped, and not guessed at."""
    deficit, reasons = readiness(Fielded(has_hypercharge=False))
    assert deficit == 0.0
    hc = [x for x in reasons if x.label == RD.GAP_NO_HYPERCHARGE]
    assert len(hc) == 1 and hc[0].points == 0.0 and hc[0].source == RD.UNPRICED
    # +0.0, not -0.0: the latter compares equal but serializes as "-0.0".
    assert str(hc[0].points) == "0.0"


def test_three_missing_buffies_are_individually_explained_and_priced():
    """Availability + explicit ownership closes the old ambiguity. The flat prior is deliberately
    conservative and each functional slot remains visible rather than becoming an opaque bundle."""
    per_slot, provenance = RD.buffie_deficit()
    f = Fielded(buffies={slot: False for slot in RD.BUFFIE_SLOTS})
    deficit, reasons = readiness(f, buffies_available=True)
    assert deficit == pytest.approx(3 * per_slot)
    assert [r.label for r in reasons] == [
        RD.GAP_NO_GADGET_BUFFIE, RD.GAP_NO_STAR_BUFFIE, RD.GAP_NO_HYPER_BUFFIE,
    ]
    assert [r.points for r in reasons] == pytest.approx([-per_slot] * 3)
    assert {r.source for r in reasons} == {provenance}


def test_the_checked_in_buffy_constant_is_a_gated_measurement():
    """The shipped readiness.json carries a Buffy block that passed every gate, so scores use the
    measured value, not the 0.010 fallback. See docs/readiness.md, "Buffy effect size"."""
    block = RD.load_readiness().get("buffie")
    assert block and block["ok"] is True and not block.get("forced")
    assert block["per_slot"]["z"] >= block["params"]["min_abs_z"]
    per_slot, provenance = RD.buffie_deficit()
    assert provenance == RD.MEASURED and per_slot == block["ship"]
    # a floor: never above the point estimate it was derived from
    assert 0.0 < per_slot <= block["per_slot"]["beta"]


@pytest.fixture
def buffie_block(monkeypatch):
    """Point readiness at an in-memory artifact carrying a ``buffie`` block."""
    def use(block):
        doc = {"buffie": block} if block is not None else {}
        monkeypatch.setattr(RD, "load_readiness", lambda: doc)
        RD.buffie_deficit.cache_clear()
    yield use
    RD.buffie_deficit.cache_clear()


def test_a_gated_buffy_measurement_replaces_the_prior_and_is_labelled_measured(buffie_block):
    buffie_block({"ok": True, "ship": 0.02})
    f = Fielded(buffies={slot: False for slot in RD.BUFFIE_SLOTS})
    deficit, reasons = readiness(f, buffies_available=True)
    assert deficit == pytest.approx(0.06)
    assert {r.source for r in reasons} == {RD.MEASURED}


def test_a_measured_zero_ships_as_zero_not_as_the_prior(buffie_block):
    """'No effect beyond the margin' is an answer; the chips stay visible at 0.0, measured."""
    buffie_block({"ok": True, "ship": 0.0})
    f = Fielded(buffies={slot: False for slot in RD.BUFFIE_SLOTS})
    deficit, reasons = readiness(f, buffies_available=True)
    assert deficit == 0.0
    assert len(reasons) == 3 and all(r.points == 0.0 and r.source == RD.MEASURED for r in reasons)


@pytest.mark.parametrize("block", [
    None,
    {"ok": False, "ship": None},
    {"ok": True, "ship": 0.02, "forced": True},   # a forced write never reaches a score
    {"ok": True, "ship": "x"},
    {"ok": True, "ship": -0.01},
    {"ok": True, "ship": 0.5},                    # absurd per-slot value
])
def test_anything_but_a_clean_buffy_measurement_keeps_the_declared_prior(buffie_block, block):
    buffie_block(block)
    assert RD.buffie_deficit() == (RD.MISSING_BUFFIE, RD.ESTIMATED)


def test_unknown_or_unavailable_buffies_are_neutral():
    # Old roster schema: no ownership field. Never reinterpret a missing wire value as all false.
    assert readiness(Fielded(buffies=None), buffies_available=True) == (0.0, [])
    # Current roster, but a brawler outside the curated availability set (e.g. R-T).
    explicit_none = Fielded(buffies={slot: False for slot in RD.BUFFIE_SLOTS})
    assert readiness(explicit_none, buffies_available=False) == (0.0, [])


def test_partial_buffie_object_penalizes_only_explicit_false_values():
    # A partial upstream rollout must not invent the two absent slots as missing.
    f = Fielded(buffies={"gadget": False})
    deficit, reasons = readiness(f, buffies_available=True)
    assert deficit == pytest.approx(RD.buffie_deficit()[0])
    assert [r.label for r in reasons] == [RD.GAP_NO_GADGET_BUFFIE]


def test_hyper_buffie_is_not_double_charged_below_its_power_gate():
    f = Fielded(power=10, buffies={slot: False for slot in RD.BUFFIE_SLOTS})
    deficit, reasons = readiness(f, buffies_available=True)
    assert deficit == pytest.approx(RD.power_deficit_table()[10] + 2 * RD.buffie_deficit()[0])
    labels = [r.label for r in reasons]
    assert RD.GAP_NO_GADGET_BUFFIE in labels and RD.GAP_NO_STAR_BUFFIE in labels
    assert RD.GAP_NO_HYPER_BUFFIE not in labels


def test_missing_loadout_is_estimated_not_measured():
    _, reasons = readiness(Fielded(has_starpower=False, has_gadget=False))
    assert {x.source for x in reasons} == {RD.ESTIMATED}


def test_no_declared_prior_can_outrank_a_measurement():
    """The ordering invariant: a hand-set guess must never move a score more than a measured
    effect, or the labels stop meaning anything."""
    assert RD._ordering_invariant_holds()


def test_gear_slots_that_power_has_not_unlocked_are_not_charged():
    """Ranked opens the second gear slot at Power 10. Charging a Power 9 copy for an empty second
    slot would bill the same shortfall twice — once as power, once as a missing gear."""
    p9_one_gear = readiness(Fielded(power=9, n_gears=1))[0]
    assert p9_one_gear == pytest.approx(RD.power_deficit_table()[9])
    # ...while a Power 11 copy with one gear IS missing a slot it could fill.
    p11_one_gear = readiness(Fielded(power=11, n_gears=1))[0]
    assert p11_one_gear == pytest.approx(RD.gear_slot_deficit()[0])


def test_the_checked_in_gear_constant_is_a_gated_measurement():
    """The shipped readiness.json carries a gear block that passed every gate, so an empty slot is
    priced from the panel measurement, not the 0.007 fallback. See docs/readiness.md, "Gear slots"."""
    block = RD.load_readiness().get("gear")
    assert block and block["ok"] is True and not block.get("forced")
    assert block["placebo"]["ok"] is True
    assert abs(block["no_gears"]["z"]) >= block["params"]["min_abs_z"]
    per_slot, provenance = RD.gear_slot_deficit()
    assert provenance == RD.MEASURED and per_slot == block["ship"]
    # a floor: the two-slot charge never exceeds the point estimate it was derived from
    assert 0.0 < 2 * per_slot <= -block["no_gears"]["rd"]


@pytest.fixture
def gear_block(monkeypatch):
    """Point readiness at an in-memory artifact carrying a ``gear`` block."""
    def use(block):
        doc = {"gear": block} if block is not None else {}
        monkeypatch.setattr(RD, "load_readiness", lambda: doc)
        RD.gear_slot_deficit.cache_clear()
    yield use
    RD.gear_slot_deficit.cache_clear()


def test_a_gated_gear_measurement_prices_each_unlocked_empty_slot(gear_block):
    gear_block({"ok": True, "ship": 0.0125})
    deficit, reasons = readiness(Fielded(power=11, n_gears=0))
    assert deficit == pytest.approx(0.025)
    assert [(r.label, r.source) for r in reasons] == [("no gear", RD.MEASURED)]
    # Power 9 has one slot unlocked: charged once, never for the locked second slot.
    p9 = readiness(Fielded(power=9, n_gears=0))[0]
    assert p9 == pytest.approx(RD.power_deficit_table()[9] + 0.0125)


@pytest.mark.parametrize("block", [
    None,
    {"ok": False, "ship": 0.0125},
    {"ok": True, "ship": 0.0125, "forced": True},  # a forced write never reaches a score
    {"ok": True, "ship": "x"},
    {"ok": True, "ship": -0.01},
    {"ok": True, "ship": 0.5},                     # absurd per-slot value
])
def test_anything_but_a_clean_gear_measurement_keeps_the_declared_prior(gear_block, block):
    gear_block(block)
    assert RD.gear_slot_deficit() == (RD.MISSING_GEAR_SLOT, RD.ESTIMATED)


def test_reasons_sum_to_the_deficit():
    """The chips a user sees must add up to the movement in the number."""
    for f in (Fielded(power=9, has_starpower=False, has_hypercharge=False),
              Fielded(power=10, has_gadget=False, n_gears=0),
              Fielded(power=11, has_starpower=False, has_gadget=False, n_gears=0)):
        deficit, reasons = readiness(f)
        assert sum(x.points for x in reasons) == pytest.approx(-deficit)


def test_deficit_never_exceeds_the_cap():
    worst = Fielded(power=1, has_starpower=False, has_gadget=False, n_gears=0, has_hypercharge=False)
    assert readiness(worst)[0] <= RD.READY_CAP


def test_confidence_fades_the_deficit_out():
    """Your own record on this copy already contains the handicap, so charging it again
    double-counts. At full confidence the correction vanishes entirely."""
    f = Fielded(power=9)
    full = readiness(f, 0.0)[0]
    half = readiness(f, 0.5)[0]
    none = readiness(f, 1.0)[0]
    assert full > half > none == 0.0
    assert half == pytest.approx(full * 0.5)


def test_a_missing_readiness_view_is_zero_not_maximal():
    """Duck-typed roster entries without .fielded() (older stubs, other hosts) must degrade to
    'no information', never to 'maximally under-built'."""
    assert readiness(None) == (0.0, [])


# --------------------------------------------------------------------- the separation


def test_base_score_is_identical_with_and_without_a_roster():
    """The property that makes the meta and roster columns comparable. Before this phase the
    personalized read renormalized over a larger denominator and printed a higher number for the
    same board."""
    stats = _StubStats({SHELLY: 0.62}, {SHELLY: 0.58})
    meta = _score(SHELLY, stats, None)
    personal = _score(SHELLY, stats, {SHELLY: _Entry(Fielded.ready(), score=1.0)})
    assert meta.base_score == personal.base_score


def test_a_ready_brawler_scores_exactly_its_base():
    stats = _StubStats({SHELLY: 0.62}, {SHELLY: 0.58})
    p = _score(SHELLY, stats, {SHELLY: _Entry(Fielded.ready())})
    assert p.readiness == 0.0 and p.item_edge == 0.0 and p.history_edge == 0.0
    assert p.score == p.base_score


def test_under_leveled_copies_score_strictly_below_the_base():
    stats = _StubStats({SHELLY: 0.62}, {SHELLY: 0.58})
    base = _score(SHELLY, stats, None).base_score
    p9 = _score(SHELLY, stats, {SHELLY: _Entry(Fielded(power=9))})
    p10 = _score(SHELLY, stats, {SHELLY: _Entry(Fielded(power=10))})
    p11 = _score(SHELLY, stats, {SHELLY: _Entry(Fielded(power=11))})
    assert p9.score < p10.score < p11.score == base
    assert p9.score == pytest.approx(base - RD.power_deficit_table()[9])


def test_gus_all_false_buffies_move_the_personalized_score_by_three_points():
    """The full scorer—not only the arithmetic helper—must join candidate availability to roster
    ownership. This is the exact user report that motivated the feature."""
    stats = _StubStats({GUS: 0.62}, {GUS: 0.58})
    f = Fielded(buffies={slot: False for slot in RD.BUFFIE_SLOTS})
    p = _score(GUS, stats, {GUS: _Entry(f)})
    assert p.readiness == pytest.approx(3 * RD.buffie_deficit()[0])
    assert p.score == pytest.approx(p.base_score - 3 * RD.buffie_deficit()[0])
    assert [r.label for r in p.readiness_reasons] == [
        RD.GAP_NO_GADGET_BUFFIE, RD.GAP_NO_STAR_BUFFIE, RD.GAP_NO_HYPER_BUFFIE,
    ]


def test_r_t_all_false_buffies_are_neutral_in_the_full_scorer():
    stats = _StubStats({RT: 0.62}, {RT: 0.58})
    f = Fielded(buffies={slot: False for slot in RD.BUFFIE_SLOTS})
    p = _score(RT, stats, {RT: _Entry(f)})
    assert p.readiness == 0.0 and p.readiness_reasons == []
    assert p.score == p.base_score


def test_score_stays_inside_zero_and_one():
    """Adding signed adjustments to a weighted average makes the sum unbounded, and the frontend
    renders it as a percentage — an uncapped deficit could print a negative win rate."""
    stats = _StubStats({SHELLY: 0.02})
    worst = Fielded(power=1, has_starpower=False, has_gadget=False, n_gears=0, has_hypercharge=False)
    p = _score(SHELLY, stats, {SHELLY: _Entry(worst)})
    assert 0.0 <= p.score <= 1.0


def test_item_edge_is_inert_until_the_table_exists():
    """The seam ships wired but contributing exactly nothing — itemstats.json has never been
    built. Bit-identical, not approximately identical."""
    assert RD.item_edge() is None
    stats = _StubStats({SHELLY: 0.62})
    p = _score(SHELLY, stats, {SHELLY: _Entry(Fielded.ready())})
    assert p.item_edge == 0.0
    assert p.score == p.base_score


# --------------------------------------------------------------------- the player's record


class _StubPersonal:
    """Personal stats with a fixed per-brawler edge over the baseline and a chosen overall rate."""

    def __init__(self, edges, games=40.0, overall=0.5):
        self._edges, self._games, self._overall = edges, games, overall

    def brawler_rate(self, bid, map_id=None):
        return _Rate(0.5 + self._edges.get(bid, 0.0), confidence=0.8, games=self._games)

    def baseline_rate(self, bid, map_id=None):
        return 0.5

    def overall_rate(self):
        return _Rate(self._overall, confidence=0.8, games=200.0)


def _with_personal(cand, stats, personal, roster=None):
    state = DraftState(map_id=MAP, mode=MODE, our_team=[], their_team=[BULL])
    return score_candidate(state, cand, stats, model=None, weights=DEFAULT_WEIGHTS,
                           roster=roster, personal=personal)


def test_history_edge_is_capped():
    """An established record reaches the one-point ceiling in either direction, no further."""
    stats = _StubStats({SHELLY: 0.55})
    p = _with_personal(SHELLY, stats, _StubPersonal({SHELLY: 0.40}))
    assert p.history_edge == pytest.approx(RD.HISTORY_CAP)
    n = _with_personal(SHELLY, stats, _StubPersonal({SHELLY: -0.40}))
    assert n.history_edge == pytest.approx(-RD.HISTORY_CAP)


@pytest.mark.parametrize("games", [0.25, 1.6, 2, 3.8, 4, 10, 19.9, 20, 40])
@pytest.mark.parametrize("sign", [-1, 1])
def test_history_limit_grows_with_weighted_games(games, sign):
    stats = _StubStats({SHELLY: 0.55})
    p = _with_personal(SHELLY, stats, _StubPersonal({SHELLY: sign * 0.04}, games))
    assert p.history_edge == pytest.approx(sign * min(games * 0.0005, 0.01))
    assert p.personal_games == games
    assert p.personal_winrate == 0.5 + sign * 0.04
    assert p.score == pytest.approx(p.base_score + p.history_edge)


def test_small_edges_below_the_limit_keep_their_fitted_value():
    stats = _StubStats({SHELLY: 0.55})
    p = _with_personal(SHELLY, stats, _StubPersonal({SHELLY: -0.001}, games=4))
    assert p.history_edge == pytest.approx(-0.001)


def test_short_streaks_cannot_erase_a_one_point_lead():
    stats = _StubStats({SHELLY: 0.55, COLT: 0.54})
    matches = [
        dict(match_key=(b, i), player_tags=["AAA"], a_won=(b == COLT),
             team_a=[dict(tag="AAA", brawler_id=b)], team_b=[])
        for b in (SHELLY, COLT) for i in range(4)
    ]
    personal = PersonalStats("AAA", matches, fallback=stats)
    state = DraftState(map_id=MAP, mode=MODE)
    ahead, behind = [
        score_candidate(state, b, stats, model=None, weights={"map": 1.0}, personal=personal)
        for b in (SHELLY, COLT)
    ]
    assert ahead.personal_winrate < behind.personal_winrate
    assert ahead.base_score - behind.base_score == pytest.approx(0.01)
    assert ahead.score - behind.score == pytest.approx(0.006)


@pytest.mark.parametrize("games,share", [(2, 0.1), (8, 0.4), (20, 1.0), (40, 1.0)])
def test_balanced_history_has_limited_effect_on_missing_items(games, share):
    stats = _StubStats({SHELLY: 0.55})
    roster = {SHELLY: _Entry(Fielded(power=11, has_starpower=False, n_gears=0))}
    base = _score(SHELLY, stats, roster)
    personal = _StubPersonal({}, games)
    p = _with_personal(SHELLY, stats, personal, roster)
    assert p.history_edge == 0.0
    assert base.readiness > 0
    assert p.readiness == pytest.approx(base.readiness * (1 - share * personal.brawler_rate(SHELLY).confidence))
    assert sum(r.points for r in p.readiness_reasons) == pytest.approx(-p.readiness)


def test_history_edge_ignores_the_players_overall_rate():
    """Netting a per-player constant out of every candidate cannot reorder the list — it only moves
    the level. Folding it in silently added ~5.5 points to every row on a 40%-overall account, so
    the overall rate is a header fact, not a per-pick adjustment."""
    stats = _StubStats({SHELLY: 0.55})
    weak = _with_personal(SHELLY, stats, _StubPersonal({SHELLY: 0.01}, overall=0.40))
    strong = _with_personal(SHELLY, stats, _StubPersonal({SHELLY: 0.01}, overall=0.60))
    assert weak.history_edge == strong.history_edge
    assert weak.score == strong.score


def test_an_unplayed_brawler_gets_no_history_adjustment():
    stats = _StubStats({SHELLY: 0.55})
    p = _with_personal(SHELLY, stats, _StubPersonal({}, games=0.0))
    assert p.history_edge == 0.0 and p.score == p.base_score


def test_history_edge_stays_well_below_the_measured_power_effect():
    """An unvalidated product knob must not rival a measured one, or the provenance labels stop
    meaning anything to a reader comparing two chips."""
    assert RD.HISTORY_CAP < RD.power_deficit_table()[9]


# --------------------------------------------------------------------- the wire


def test_every_pickscore_field_survives_onto_the_wire():
    """/api/recommend builds its response with ``PickRec(**vars(p))`` and pydantic ignores unknown
    keys, so a PickScore field with no PickRec counterpart is dropped with no error, no warning and
    no test failure. This is that test."""
    engine_fields = {f.name for f in dataclasses.fields(PickScore)}
    wire_fields = set(S.PickRec.model_fields)
    missing = engine_fields - wire_fields
    assert not missing, f"PickScore fields silently dropped from the API response: {sorted(missing)}"


def test_readiness_reasons_serialize_through_pydantic():
    """The reasons are frozen dataclasses, not dicts — the wire model needs from_attributes or the
    splat raises at request time rather than at import."""
    _, reasons = readiness(Fielded(power=9, has_hypercharge=False))
    rec = S.PickRec(brawler_id=SHELLY, name="Shelly", cls="Damage Dealer", score=0.5,
                    map_winrate=0.5, role_fit=0.5, confidence=1.0, breakdown={},
                    readiness_reasons=reasons)
    assert [r.label for r in rec.readiness_reasons] == ["P9", RD.GAP_NO_HYPERCHARGE]
    assert [r.source for r in rec.readiness_reasons] == [RD.MEASURED, RD.UNPRICED]


def test_api_roster_stand_ins_all_expose_a_readiness_view():
    """The roster dict holds three different mastery-likes depending on host and source. A missing
    .fielded() on any of them silently drops readiness for that whole path."""
    import bsdraft.api.main as M
    from bsdraft.engine.mastery import Mastery

    buffies = {"gadget": False, "star_power": True, "hypercharge": False}
    req = M._ReqMastery(0.5, [RD.GAP_NO_STAR_POWER], power=9, n_gears=1,
                        buffies=buffies)
    assert req.fielded() == Fielded(power=9, has_starpower=False, has_gadget=True,
                                    n_gears=1, has_hypercharge=True, buffies=buffies)

    # A boosted brawler arrives fully maxed, so it must take no deficit at all.
    assert M._BoostedMastery().fielded() == Fielded.ready()
    assert readiness(M._BoostedMastery().fielded())[0] == 0.0

    m = Mastery(brawler_id=SHELLY, power=9, rank=10, trophies=500, highest_trophies=500,
                has_starpower=True, has_gadget=True, has_gears=True, has_hypercharge=False)
    assert m.fielded().power == 9 and m.fielded().has_hypercharge is False


def test_roster_schema_is_declared_and_monotonic():
    assert S.ROSTER_SCHEMA == 3
    assert S.RosterResponse(loaded=True, tag="X", name="Y").roster_schema == S.ROSTER_SCHEMA


def test_buffies_wire_distinguishes_unknown_from_explicit_none_owned():
    old = S.OwnedBrawler(id=SHELLY, mastery=0.5)
    assert old.buffies is None
    current = S.OwnedBrawler(
        id=SHELLY, mastery=0.5,
        buffies={"gadget": False, "star_power": False, "hypercharge": False},
    )
    dumped = current.model_dump()
    assert dumped["buffies"] == {
        "gadget": False, "star_power": False, "hypercharge": False,
    }
    partial = S.OwnedBuffies(gadget=False)
    assert partial.model_dump(exclude_none=True) == {"gadget": False}
    with pytest.raises(ValueError):
        S.OwnedBuffies(gadget=False, star_power=False, hypercharge=False, cosmetic=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
