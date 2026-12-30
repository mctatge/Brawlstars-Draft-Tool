"""Map coverage and fallback behavior for the gadget advisor."""

from bsdraft.data.reference import load_ranked_maps
from bsdraft.engine.gadget_maps import map_traits


def test_ranked_and_tournament_layouts_have_usable_traits():
    # Snapshot of /api/reference on 2026-12-08 plus the five extra tournament maps.
    ranked = {
        15000083, 15000022, 15000082, 15000005,
        15000132, 15000118, 15000050, 15000025,
        15000115, 15000010, 15000007, 15000011,
        15000072, 15000053, 15000018, 15000019,
        15000306, 15000292, 15000293, 15000300,
        15000368, 15000440, 15000703, 15000548,
    }
    tournament = {15000008, 15000009, 15000026, 15000143, 15000367}
    catalog = {m.id: m for m in load_ranked_maps()}
    for map_id in ranked | tournament:
        game_map = catalog[map_id]
        traits = map_traits(map_id, game_map.mode)
        assert traits, game_map.name
        assert traits <= {"open", "walls", "bushy", "choke", "water", "sparse_cover", "opening"}
        assert not {"walls", "sparse_cover"} <= traits
        assert not map_traits(map_id, "unknown")


def test_heist_distinguishes_water_lanes_from_breakable_cover():
    bridge = map_traits(15000072, "Heist")
    potato = map_traits(15000053, "Heist")
    assert {"water", "open", "sparse_cover"} <= bridge
    assert {"walls", "bushy", "choke"} <= potato
    assert "water" not in potato


def test_only_reviewed_variants_in_the_right_mode_inherit_traits():
    assert map_traits(15001310, "Brawl Ball") == map_traits(15000143, "Brawl Ball")
    assert not map_traits(15001310, "Heist")
    assert not map_traits(15000077, "Heist")  # A different Bridge Too Far ID.
    assert not map_traits(None, "Heist")
    assert not map_traits(-1, "Heist")
