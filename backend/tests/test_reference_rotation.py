"""The reference API distinguishes the seasonal rotation from all free Ranked brawlers."""
from datetime import datetime, timezone
from types import SimpleNamespace

from fastapi.testclient import TestClient

from bsdraft.api import main as M, schemas as S
from bsdraft.data import reference as R


def test_reference_rotation_excludes_grants_detected_free_and_unpickable_ids(monkeypatch):
    berry, tara, meg, nori, shelly = (
        R.brawler_by_name(n).id for n in ("Berry", "Tara", "Meg", "Nori", "Shelly"))
    doc = {"active": {"brawlers": ["Berry", "Tara", "Meg"]},
           "grants": [{"brawler": "Nori", "since": "2026-08-25"}]}
    monkeypatch.setattr(R, "_ranked_boosted_doc", lambda: doc)
    monkeypatch.setattr(R, "_now_utc", lambda: datetime(2026, 8, 26, tzinfo=timezone.utc))
    pickable = tuple(b for b in R.pickable_brawlers() if b.id != meg)
    monkeypatch.setattr(R, "pickable_brawlers", lambda: pickable)
    monkeypatch.setattr(M, "_engine", SimpleNamespace(
        stats=SimpleNamespace(map_games={}, free_brawler_ids=(shelly,)), bracket_stats={}))

    response = TestClient(M.app).get("/api/reference")
    assert response.status_code == 200
    body = response.json()
    assert body["seasonal_boosted"] == [berry, tara]
    assert set(body["seasonal_boosted"]) <= {b["id"] for b in body["brawlers"]}
    # Verified grants still count. Inferred ids from old statistics must never grant a loan.
    assert set(body["boosted"]) == {berry, tara, meg, nori}


def test_reference_schema_defaults_seasonal_rotation_to_empty():
    response = S.ReferenceResponse(brawlers=[], maps=[], modes=[])
    assert response.model_dump()["seasonal_boosted"] == []


def test_live_endpoints_apply_bans_and_queue_rules(monkeypatch):
    states = []
    def record(state, **kwargs):
        states.append(state)
        return []
    engine = SimpleNamespace(composition=lambda state: {}, composition_report=lambda state: {"warnings": []},
                             game_plan=lambda state: {}, recommend_bans=record, recommend_picks=record)
    monkeypatch.setattr(M, "_engine", engine)
    client = TestClient(M.app)
    for bracket, phase, bans, solo in (("Gold", "pick", [], False), ("Diamond", "ban", [123], False),
                                       ("Masters", "ban", [123], True), ("Pro", "ban", [123], True)):
        request = {"mode": "Brawl Ball", "map_id": 1, "rank_bracket": bracket, "bans": [123]}
        response = client.post("/api/recommend", json={**request, "phase": "ban", "solo_queue": False})
        assert response.status_code == 200 and response.json()["phase"] == phase
        assert states[-1].bans == bans and states[-1].solo_queue == solo
        response = client.post("/api/top_picks", json=request)
        assert response.status_code == 200 and states[-1].bans == bans
