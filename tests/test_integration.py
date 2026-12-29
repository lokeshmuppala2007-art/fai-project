"""End-to-end integration tests for Orchestrator Scenarios A-E and LangChain tools (Offline)."""

from homeai.core.orchestrator import HomeMindOrchestrator
from homeai.core.types import ActionStatus
from homeai.llm.langchain_agent import HomeMindLangChainAgent
from homeai.llm.tools import build_homemind_tools


def test_scenario_a_good_night_end_to_end():
    orch = HomeMindOrchestrator(seed=42)
    res = orch.handle_user_request("I'm going to bed, get the house ready and keep the bill low.", user_confirmed=True)
    assert res["status"] == "ok"
    assert res["routine"] == "good_night"
    assert res["appliance_schedule"] is not None
    modules_hit = {s.module for s in res["trace"].steps}
    assert any("Module VIII" in m for m in modules_hit)
    assert any("Module VII" in m for m in modules_hit)
    assert any("Module IV" in m for m in modules_hit)
    assert any("Module IX" in m for m in modules_hit)
    assert len(res["explanation"]) > 10


def test_scenario_b_gas_emergency_and_evacuation():
    orch = HomeMindOrchestrator(seed=42)
    # Unconfirmed user request should trigger gas_valve confirmation while turning off oven & planning route
    res = orch.handle_user_request("Get to the kitchen fast, I think I smell gas.", user_confirmed=False)
    assert res["hazard_info"]["p_gas"] > 0.3
    assert res["safety_answer"]["is_safe"] is False
    assert len(res["astar_path"]) >= 2
    assert len(res["evacuation_path"]) >= 2
    gas_res = [r for r in res["results"] if r.action.device_id == "gas_valve"][0]
    assert gas_res.status == ActionStatus.PENDING_CONFIRMATION


def test_scenario_c_why_heater_off():
    orch = HomeMindOrchestrator(seed=42)
    res = orch.handle_user_request("Why is the heater off?")
    assert res["status"] == "ok"
    assert len(res["proof"]) >= 1
    assert "Module V" in {s.module for s in res["trace"].steps}


def test_scenario_d_elderly_fall_and_safety_gate():
    orch = HomeMindOrchestrator(seed=42)
    # Without pre-auth or confirmation, unlocking front door is held for confirmation
    d_pending = orch.run_elderly_fall_scenario(pre_authorized=False, user_confirmed=False)
    assert d_pending["healthcare"]["p_fall"] > 0.7
    assert d_pending["door_result"].status == ActionStatus.PENDING_CONFIRMATION

    # With pre-authorized paramedic rule, door unlocks
    d_ok = orch.run_elderly_fall_scenario(pre_authorized=True)
    assert d_ok["door_result"].status == ActionStatus.EXECUTED


def test_scenario_e_weekly_self_improvement_and_langchain_tools():
    orch = HomeMindOrchestrator(seed=42)
    e_res = orch.run_weekly_self_improvement()
    assert e_res["report"]["em_monotone"] is True
    assert e_res["report"]["after_rl_cost_rs"] > 0.0

    # Verify LangChain tool wrappers execute cleanly offline
    tools = {t.name: t for t in build_homemind_tools(orch)}
    assert "check_safety" in tools and "schedule_appliances" in tools
    safety_out = tools["check_safety"].invoke({"device_id": "smoke_alarm", "action": "disarm"})
    assert safety_out["verdict"] == "veto"
    occ_out = tools["estimate_occupancy"].invoke({})
    assert 0.0 <= occ_out["p_occupied"] <= 1.0

    lc_agent = HomeMindLangChainAgent(orch)
    reply = lc_agent.handle_message("Schedule washing machine and EV charger tonight")
    assert reply["command"]["intent"] == "schedule_appliances"
    assert reply["result"]["status"] == "ok"
