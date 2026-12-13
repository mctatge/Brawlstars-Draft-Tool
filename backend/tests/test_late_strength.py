"""Standalone checks for the frozen late-pick model. No research files required."""
from dataclasses import replace
from hashlib import sha256
from math import exp, prod
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from bsdraft.data import reference
from bsdraft.engine import late_strength as late
from bsdraft.engine.state import DraftState
from bsdraft.engine.stats import DraftStats, PRIOR

FP = 15000440
GENE, GROM, SPIKE, GUS, SPROUT, EDGAR, MICO = (
    16000021, 16000048, 16000005, 16000061, 16000037, 16000043, 16000075)
BANS = [16000065, 16000001, 16000031, 16000003, 16000103, 16000071]


def flaring(fifth=False, rank="Legendary"):
    return DraftState(FP, "Knockout", [GENE, GROM] if fifth else [GENE], [SPIKE, GUS],
                      BANS.copy(), rank_bracket=rank, counterpick_risk=True)


def public_pool(state):
    return [b.id for b in reference.pickable_brawlers() if b.id not in state.picked_or_banned()]


def observed(state):
    stats = DraftStats([])
    stats.map_games[state.map_id] = 1000
    for b in public_pool(state):
        stats.bm_games[state.map_id, b] = 100
    return stats


def exhaustive(state, pool):
    """Scalar calculation on small pools. Remove illegal choices explicitly
    and sum each ordered pair of future picks on the completed 3v3 teams."""
    bundle = late._load(late._PATH, late._SHA256)
    model = late._model(bundle, bundle.maps[(FP, state.mode)], 1)
    ours, theirs, candidates = ([bundle.ids[b] for b in group]
                                  for group in (state.our_team, state.their_team, pool))

    def power(team):
        return sum(model.strength[x] for x in team) + sum(
            model.teammate[x, y] for x in team for y in team if x < y)

    def weight(x, friends, enemies):
        return (model.base[x] * prod(model.ally[y, x] for y in friends)
                * prod(model.enemy[y, x] for y in enemies))

    def finish(team):
        replies = [x for x in candidates if x not in team]
        values, weights = [], []
        for reply in replies:
            other = [*theirs, reply]
            matchup = sum(model.opponent[x, y] for x in team for y in other)
            p = 1 / (1 + exp(power(other) - power(team) - matchup))
            values.append(p)
            weights.append(weight(reply, theirs, team) * exp(-model.beta*p))
        return np.average(values, weights=weights)

    expected = []
    for pick in candidates:
        locked = [*ours, pick]
        if len(locked) == 3:
            expected.append(finish(locked))
        else:
            mates = [x for x in candidates if x != pick]
            expected.append(np.average([finish([*locked, x]) for x in mates],
                                       weights=[weight(x, locked, theirs) for x in mates]))
    return expected


class LateStrengthTest(unittest.TestCase):
    def test_all_flaring_phoenix_candidates_match_frozen_forecasts(self):
        # Research 6dd64d5, individual_policy.forecast with broad RankStrength
        # adjustments. Hash all candidates in ID order rounded to 1e-9.
        expected = {
            (4, "Mythic"): "e81f7146eb21b91708461e8a31926b3e55eb55f4c10d321b9eaf9b25f9f2bafd",
            (4, "Legendary"): "c9f6a15e53f68216f097352aa3e74f8fbc8fe4991c4109b84c5abcfee62b61fe",
            (4, "Masters"): "6692b38712b1189d080ba87c8155a4dc9b4d5765e4f1cd09c9b5e5ee432013c3",
            (5, "Mythic"): "ad3de86f15159640cbae29332c54b157ba75dcab68ef5e05366435fb35657893",
            (5, "Legendary"): "1393b94b5a76e2c5a6882eccb320e6a894ddc872c8e0bc616af0a834a23fdad9",
            (5, "Masters"): "1c44950eafd37adfe6799431072f7b02a8564da6a56f5350efc0d203c50ee6df",
        }
        for (seat, bracket), digest in expected.items():
            with self.subTest(seat=seat, bracket=bracket):
                state = flaring(seat == 5, bracket)
                pool, stats = public_pool(state), observed(state)
                values = late.project(state, pool, stats)
                self.assertEqual(values.shape, (len(pool),))
                self.assertEqual(values.dtype, np.float64)
                self.assertEqual(sha256(np.rint(values * 1e9).astype("<i8")).hexdigest(), digest)
                if bracket == "Legendary":
                    i = pool.index(GROM if seat == 4 else SPROUT)
                    self.assertAlmostEqual(values[i], .43228895206456 if seat == 4 else .42694090323765, 12)
                order = np.random.default_rng(37).permutation(len(pool))
                state.our_team.reverse()
                state.their_team.reverse()
                state.bans.reverse()
                state.roster = {pool[0]: {}}
                reordered = late.project(state, [pool[j] for j in order], stats)
                np.testing.assert_array_equal(reordered, values[order])
                # A caller editing the returned vector must not poison the shared cache.
                reordered[0] = 0.
                np.testing.assert_array_equal(late.project(state, pool, stats), values)

    def test_other_maps_and_shared_bans_match_research(self):
        # Public board inputs from the held-out Ranked replay, with duplicate
        # bans across teams. Neither player identifiers nor outcomes are used.
        for mid, rank, ours, bans, expected in (
            (15000300, "Mythic", [16000054], [14, 14, 40, 41, 69, 102],
             [.39777036753857237, .4374745322853047, .352658796592621]),
            (15000306, "Masters", [16000006, 16000105], [41, 43, 73, 110, 111, 111],
             [.5398744820099839, .5546660257599224, .4565754636234133]),
        ):
            state = DraftState(mid, "Hot Zone", ours, [16000078, SPIKE],
                               [16000000 + b for b in bans], rank_bracket=rank, counterpick_risk=True)
            values = late.project(state, public_pool(state), observed(state))
            np.testing.assert_allclose(values[[0, 17, -1]], expected, rtol=0, atol=1e-12)

    def test_exact_legal_replies(self):
        pool = [SPROUT, EDGAR, MICO, 16000006, 16000018, 16000015]
        for fifth in (True, False):
            state = flaring(fifth)
            for choices in (pool, pool[:2 if fifth else 3]):
                result = late.project(state, choices, observed(state))
                np.testing.assert_allclose(result, exhaustive(state, choices), rtol=0, atol=1e-12)

    def test_ineligible_boards(self):
        state = flaring()
        pool, stats = public_pool(state), observed(state)
        invalid = [
            dict(our_team=[], their_team=[], we_pick_first=False),
            dict(our_team=[], their_team=[SPIKE], we_pick_first=True),
            dict(their_team=[SPIKE], we_pick_first=True),
            dict(our_team=[GENE, GROM], their_team=[SPIKE, GUS, MICO], we_pick_first=False),
            dict(we_pick_first=False), dict(blind=True), dict(our_team=[SPIKE]), dict(solo_queue=False),
            dict(bans=[GENE]), dict(bans=[-1]), dict(our_team=[-1]),
            dict(bans=BANS + [BANS[0]]), dict(mode="Bounty"),
            *(dict(rank_bracket=k) for k in ("Pro", None, "Diamond", "Bronze", "")),
        ]
        for changes in invalid:
            bad = replace(state, **changes)
            self.assertIsNone(late.project(bad, public_pool(bad), stats), changes)
        for bad in ([], pool[:2], [*pool, pool[0]], [*pool, SPIKE], [*pool, BANS[0]], [*pool, -1]):
            self.assertIsNone(late.project(state, bad, stats))
        state.counterpick_risk = False
        self.assertIsNone(late.project(state, pool, stats))
        state = flaring()
        state.map_id = 15000502  # Supported choice data, no outcome model.
        self.assertIsNone(late.project(state, pool, observed(state)))

    def test_evidence_floor_and_stale_stats(self):
        state = flaring()
        pool, stats = public_pool(state), observed(state)
        stats.map_games[FP] = 0
        self.assertIsNone(late.project(state, pool, stats))
        stats.fallback = observed(state)
        self.assertIsNotNone(late.project(state, pool, stats))
        stats.bm_games.clear()
        stats.bm_games[FP, GROM] = 200
        stats.bm_games[FP, SPROUT] = PRIOR - 1
        self.assertIsNone(late.project(state, pool, stats))
        stats.bm_games[FP, SPROUT] = PRIOR
        self.assertIsNotNone(late.project(state, pool, stats))
        stats.analysis_era_id = "stale"
        self.assertIsNone(late.project(state, pool, stats))

    def test_absent_corrupt_or_wrong_era_bundle(self):
        state = flaring()
        pool, stats = public_pool(state), observed(state)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.npz"
            with patch.object(late, "_PATH", path):
                self.assertIsNone(late.project(state, pool, stats))
            corrupt = Path(tmp) / "corrupt.npz"
            corrupt.write_bytes(b"bad archive")
            with patch.object(late, "_PATH", corrupt):
                self.assertIsNone(late.project(state, pool, stats))
                with patch.object(late, "_SHA256", sha256(corrupt.read_bytes()).hexdigest()):
                    self.assertIsNone(late.project(state, pool, stats))
        with patch.object(late, "current_balance_era", return_value=None):
            self.assertIsNone(late.project(state, pool, stats))
        for error in (FileNotFoundError(), PermissionError(), ValueError(), KeyError(), AttributeError()):
            with patch.object(late, "current_balance_era", side_effect=error):
                self.assertIsNone(late.project(state, pool, stats))
        era = late.current_balance_era()
        with patch.object(late, "current_balance_era", return_value=replace(era, start_ts=era.start_ts+1)):
            self.assertIsNone(late.project(state, pool, stats))

    def test_catalog_ids_must_match_but_class_labels_are_irrelevant(self):
        state = flaring()
        pool, stats = public_pool(state), observed(state)
        expected = late.project(state, pool, stats)
        catalog = reference.pickable_brawlers()
        late._load.cache_clear()
        with patch.object(reference, "pickable_brawlers", return_value=catalog[:-1]):
            self.assertIsNone(late.project(state, pool, stats))
        late._load.cache_clear()
        labels = [replace(b, cls="Unknown") for b in catalog]
        with patch.object(reference, "pickable_brawlers", return_value=labels):
            np.testing.assert_array_equal(late.project(state, pool, stats), expected)


if __name__ == "__main__":
    unittest.main()
