"""Acceptance tests for Module VI: KB Agent, Wumpus World, Frames, Ontology, Events, Troubleshooter."""

from homeai.m06_knowledge import (
    HomeTroubleshooter,
    HybridWumpusAgent,
    KnowledgeBasedAgent,
    WumpusWorld,
    build_home_frame_system,
    build_home_ontology,
    build_sample_home_timeline,
    parse_hhmm,
    verify_entailment_example,
)


def test_wumpus_agent_90_percent_safe_on_solvable_caves():
    ent = verify_entailment_example()
    assert ent["entails_no_pit_1_2"] is True
    assert ent["entails_pit_3_1"] is True

    # Classic solvable cave: Pit at (3,1) and (3,3), Wumpus at (1,3), Gold at (2,3)
    classic = WumpusWorld(pits={(3, 1), (3, 3), (4, 4)}, wumpus=(1, 3), gold=(2, 3), skin="home")
    c_agent = HybridWumpusAgent()
    c_res = c_agent.run_episode(classic)
    assert c_res["alive"] is True
    assert c_res["safe_climb_out"] is True
    assert c_res["entered_unsafe"] is False

    # Evaluate across 25 random solvable caves
    solvable_tested = 0
    safe_successes = 0
    seed = 1
    while solvable_tested < 25:
        w = WumpusWorld(seed=seed, pit_prob=0.18)
        seed += 1
        if not w.is_solvable():
            continue
        solvable_tested += 1
        ag = HybridWumpusAgent()
        res = ag.run_episode(w)
        assert res["entered_unsafe"] is False
        assert res["alive"] is True
        if res["won"] or res["safe_climb_out"]:
            safe_successes += 1

    assert (safe_successes / solvable_tested) >= 0.90


def test_kb_agent_percept_tell_ask(sim):
    kb_agent = KnowledgeBasedAgent()
    percept = sim.reset(seed=42)
    # Darken living room and set motion True
    percept.room_sensors["Living Room"]["motion"] = True
    percept.room_sensors["Living Room"]["lux"] = 40.0
    actions = kb_agent.act(percept)
    assert any(a.device_id == "light_living" and a.action == "turn_on" for a in actions)


def test_frames_inheritance_overrides_and_procedural_attachments():
    fs = build_home_frame_system()
    # Inherited defaults
    assert fs.get_value("light_living", "power_watts") == 18.0
    assert fs.get_value("light_living", "risk_level") == "low"
    assert fs.get_value("front_door_lock", "risk_level") == "high"
    # Overridden slot value
    assert fs.get_value("light_kitchen", "power_watts") == 20.0
    # IF-NEEDED procedural calculation (18W * 7 Rs/kWh / 1000 = 0.126 Rs/hr)
    assert fs.get_value("light_living", "hourly_cost_rs") == 0.126
    # IF-ADDED procedural trigger
    prev_len = len(fs.notifications)
    fs.set_value("front_door_lock", "state", "unlocked")
    assert len(fs.notifications) > prev_len


def test_ontology_categories_partof_substances_and_beliefs():
    ont = build_home_ontology()
    assert ont.is_a("SmartBulb", "ElectricalDevice")
    assert ont.is_a("light_living", "ElectricalDevice")
    assert ont.is_a("Electricity", "Substance")
    assert ont.are_disjoint("LightingDevice", "HeavyAppliance")
    assert ont.is_part_of("ac_temp_sensor", "ac_living")
    assert ont.is_part_of("ac_temp_sensor", "HomeMindHouse")  # transitive PartOf!

    high_kitchen = ont.query_devices(room="Kitchen", min_watts=1000.0)
    ids = {d["id"] for d in high_kitchen}
    assert {"oven_stove", "dishwasher"} <= ids
    assert any(b.agent == "Asha" for b in ont.beliefs)


def test_event_calculus_and_troubleshooter():
    ec = build_sample_home_timeline()
    on_1805, trace_on = ec.holds_at("On(oven_stove)", parse_hhmm("18:05"))
    on_1830, trace_off = ec.holds_at("On(oven_stove)", parse_hhmm("18:30"))
    grid_1410, _ = ec.holds_at("GridPower(house)", parse_hhmm("14:10"))
    grid_1500, _ = ec.holds_at("GridPower(house)", parse_hhmm("15:00"))

    assert on_1805 is True and len(trace_on) > 0
    assert on_1830 is False and len(trace_off) > 0
    assert grid_1410 is False
    assert grid_1500 is True

    dx = HomeTroubleshooter().diagnose("AC not cooling", {"window_open": True})
    assert dx["rule_id"] == "DX_AC_01"
    assert len(dx["recommended_checks"]) >= 2
