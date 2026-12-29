"""Verification tests for the Vercel FastAPI backend and serverless replay."""

from fastapi.testclient import TestClient

from api.index import app

client = TestClient(app)


def test_vercel_health_and_static_index():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"

    home = client.get("/")
    assert home.status_code == 200
    assert "HomeMind AI" in home.text
    assert "AI Lab" not in home.text
    assert "8-Step" not in home.text


def test_vercel_state_tick_and_event_lifecycle():
    s0 = client.post("/api/state", json={"session_id": "t1", "seed": 42, "ops": []})
    assert s0.status_code == 200
    assert s0.json()["snapshot"]["tick"] == 0

    t1 = client.post("/api/tick", json={"session_id": "t1", "seed": 42, "ops": [], "ticks": 2})
    assert t1.status_code == 200
    data1 = t1.json()
    assert data1["snapshot"]["tick"] == 2
    assert len(data1["ops"]) == 1

    # Trigger and clear hazard event without advancing simulation clock
    ev = client.post(
        "/api/event",
        json={"session_id": "t1", "seed": 42, "ops": data1["ops"], "action": "trigger", "event_type": "gas_leak", "room": "Kitchen"},
    )
    assert ev.status_code == 200
    assert ev.json()["snapshot"]["tick"] == 2
    assert "Kitchen" in ev.json()["snapshot"]["active_events"]["gas_leak_rooms"]

    clr = client.post(
        "/api/event",
        json={"session_id": "t1", "seed": 42, "ops": ev.json()["ops"], "action": "clear_all"},
    )
    assert clr.status_code == 200
    assert clr.json()["snapshot"]["tick"] == 2
    assert clr.json()["snapshot"]["active_events"]["gas_leak_rooms"] == []
    assert clr.json()["snapshot"]["active_events"]["blocked_cells"] == []


def test_vercel_chat_safety_gate_and_cold_start_replay():
    # High-risk unlock should pause for confirmation
    r1 = client.post(
        "/api/chat",
        json={"session_id": "t2", "seed": 42, "ops": [], "text": "Unlock the front door", "user_confirmed": False},
    )
    assert r1.status_code == 200
    j1 = r1.json()
    assert j1["result"]["status"] == "pending_confirmation"

    # Safety-critical smoke_alarm disarm must be vetoed
    r_veto = client.post(
        "/api/device",
        json={"session_id": "t2", "seed": 42, "ops": j1["ops"], "device_id": "smoke_alarm", "action": "disarm", "user_confirmed": True},
    )
    assert r_veto.status_code == 200
    assert r_veto.json()["results"][0]["status"] == "vetoed"

    # Simulate cold-start / different lambda instance via fresh session_id using previous ops
    r_replay = client.post(
        "/api/tick",
        json={"session_id": "cold-instance-999", "seed": 42, "ops": r_veto.json()["ops"], "ticks": 3},
    )
    assert r_replay.status_code == 200
    assert r_replay.json()["snapshot"]["tick"] == 3


def test_vercel_modules_and_all_demo_steps():
    sr = client.post("/api/modules/search", json={"session_id": "t3", "seed": 42, "ops": [], "mode": "navigation", "target_room": "Kitchen"})
    assert sr.status_code == 200
    assert len(sr.json()["algorithms"]) == 4

    csp = client.post("/api/modules/csp")
    assert csp.status_code == 200
    assert csp.json()["solved"] is True
    assert csp.json()["valid"] is True

    sd = client.post("/api/modules/scenario_d", json={"session_id": "t3", "seed": 42, "ops": [], "pre_authorized": False, "user_confirmed": False})
    assert sd.status_code == 200
    assert sd.json()["result"]["door_result"]["status"] == "pending_confirmation"

    se = client.post("/api/modules/scenario_e", json={"session_id": "t3", "seed": 42, "ops": []})
    assert se.status_code == 200
    assert se.json()["result"]["report"]["em_monotone"] is True

    for idx in range(8):
        d = client.post(f"/api/demo/{idx}", json={"session_id": "t3", "seed": 42, "ops": []})
        assert d.status_code == 200
        assert "title" in d.json()["output"]


def test_vercel_rewrite_path_restoration():
    # Simulate Vercel rewrite /api/:path* -> /api/index?__path=/api/:path*
    h = client.get("/api/index?__path=/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    st = client.post("/api/index?__path=/api/state", json={"session_id": "rw1", "seed": 42, "ops": []})
    assert st.status_code == 200
    assert st.json()["snapshot"]["tick"] == 0

    dm = client.post("/api/index?__path=/api/demo/0", json={"session_id": "rw1", "seed": 42, "ops": []})
    assert dm.status_code == 200
    assert "title" in dm.json()["output"]

    # Simulate header fallback when rewrite strips query params
    hdr = client.post(
        "/api/index",
        headers={"X-HomeMind-Path": "/api/state"},
        json={"session_id": "rw2", "seed": 42, "ops": []},
    )
    assert hdr.status_code == 200
    assert hdr.json()["snapshot"]["tick"] == 0

    # Direct /api/index hit returns health
    idx = client.get("/api/index")
    assert idx.status_code == 200
    assert idx.json()["status"] == "ok"
