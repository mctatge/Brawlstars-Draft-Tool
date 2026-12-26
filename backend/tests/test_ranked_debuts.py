"""A ban proves bannability. Only a live, labeled Ranked pick unlocks a staged brawler."""
from fastapi.testclient import TestClient

from bsdraft.api import main
from bsdraft.data import reference as R
from bsdraft.engine.drift import detect_drift, detect_new_content
from bsdraft.engine.engine import DraftEngine, MIN_RECO_GAMES
from bsdraft.engine.stats import DraftStats
from bsdraft.engine.stats_store import load_stats, merge_stats, save_stats

REY, RUBY, RETIRED = 16000112, 16000113, 16000088
DAY = 86400
BOARD = {"mode": "Knockout", "map_id": 15000440, "top": 200, "rank_bracket": "Mythic"}


def match(pick=16000000, day=1):
    return {
        "ts": day * DAY, "map_id": BOARD["map_id"], "a_won": True,
        "team_a": [{"brawler_id": pick, "banned_brawler_id": RUBY},
                   {"brawler_id": 16000001}, {"brawler_id": 16000002}],
        "team_b": [{"brawler_id": 16000003, "banned_brawler_id": REY},
                   {"brawler_id": 16000004}, {"brawler_id": 16000005}],
    }


def test_ranked_activation_across_stats_swaps(monkeypatch, tmp_path):
    engine = DraftEngine(DraftStats([match(), dict(match(REY), a_won=None)]))
    monkeypatch.setattr(main, "_engine", engine)
    client = TestClient(main.app)
    path = tmp_path / "stats.json.gz"

    def swap(rows):
        save_stats(DraftStats(rows), {}, path)
        engine.stats, engine.bracket_stats = load_stats(path)

    def pools():
        ref = client.get("/api/reference").json()
        return tuple({b["id"] for b in ref[k]} for k in ("brawlers", "ban_only_brawlers"))

    def suggestions(endpoint="recommend", phase="pick", **kwargs):
        body = dict(BOARD, **kwargs)
        if endpoint == "recommend":
            body["phase"] = phase
        res = client.post("/api/" + endpoint, json=body)
        assert res.status_code == 200
        return {b["brawler_id"] for b in res.json()[phase + "s"]}

    engine.stats.brawler_rate(REY)  # creates an empty defaultdict entry
    base, bans = pools()
    assert bans == {REY, RUBY}
    assert base.isdisjoint(bans | {RETIRED})
    assert suggestions(bans=[REY, RUBY]) == base
    assert suggestions(phase="ban").isdisjoint(bans)
    for endpoint in ("recommend", "top_picks"):
        for team in ("our_team", "their_team"):
            res = client.post("/api/" + endpoint, json={**BOARD, team: [RUBY]})
            assert res.status_code == 422

    swap([match(REY)])
    assert pools() == (base | {REY}, {RUBY})
    assert REY not in suggestions("top_picks")
    assert REY not in suggestions(phase="ban")
    assert suggestions(their_team=[REY]) == base

    swap([match(REY)] * int(MIN_RECO_GAMES) + [match(RUBY)])
    assert pools() == (base | {REY, RUBY}, set())
    for ids in (suggestions(), suggestions("top_picks"), suggestions(phase="ban")):
        assert REY in ids and RUBY not in ids
    assert REY not in suggestions(bans=[REY])
    assert REY not in suggestions(our_team=[REY])
    assert {b.id for b in R.pickable_brawlers()} == base


def test_archive_cannot_activate_a_brawler_and_era_excludes_old_picks():
    live = DraftStats([match(REY), match(day=2)], analysis_start_ts=2 * DAY)
    archive = DraftStats([match(RUBY, day=2)], analysis_start_ts=2 * DAY)
    merged, _ = merge_stats((live, {}), (archive, {}))
    assert merged.b_games[RUBY] > 0
    assert R.ranked_brawlers(merged) == R.pickable_brawlers()


def test_debut_alerts_only_on_first_ranked_picks_in_recent_window():
    unknown = 99999999
    assert detect_new_content([REY, RUBY, RETIRED, unknown]) == [REY, RUBY, unknown]
    assert detect_new_content([REY], known_ids=[REY]) == []
    assert not detect_drift([match(), dict(match(REY), a_won=None)]).shifted
    debut = detect_drift([match(), match(REY, day=2)])
    assert debut.shifted and debut.new_brawlers == [REY]
    later = detect_drift([match(REY, day=11), match(REY, day=2),
                          match(RUBY, day=10), match(unknown, day=1)])
    assert later.new_brawlers == [RUBY, unknown]
