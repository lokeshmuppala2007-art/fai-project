"""Unit tests for Module I: PEAS, five agent architectures, AI landscape, and ethics."""

from homeai.core.agent_core import AgentCore
from homeai.core.types import ActionStatus, CandidateAction, HomeCommand, SafetyVerdict
from homeai.m01_agents import (
    ENVIRONMENT_CLASSIFICATION,
    HOMEMIND_AI_MAP,
    HOMEMIND_PEAS,
    FairnessConflictResolver,
    PrivacyManager,
    SafetyPolicyGate,
    compare_agents,
    validate_llm_command,
)


def test_peas_and_ai_landscape():
    assert len(HOMEMIND_PEAS.performance_measure) >= 4
    assert len(ENVIRONMENT_CLASSIFICATION) == 6
    assert any("Narrow AI" in row["AI Type"] for row in HOMEMIND_AI_MAP)


def test_five_agent_types_comparison_runs():
    rows = compare_agents(seed=42, days=1)
    assert len(rows) == 5
    names = {r["Agent"] for r in rows}
    assert names == {
        "Simple Reflex Agent",
        "Model-Based Reflex Agent",
        "Goal-Based Agent",
        "Utility-Based Agent",
        "Learning Agent",
    }
    for row in rows:
        assert row["Energy (kWh)"] >= 0.0
        assert 0.0 <= row["Comfort Score (/100)"] <= 100.0


def test_ethics_safety_privacy_and_fairness(sim):
    gate = SafetyPolicyGate()
    percept = sim.reset(seed=42)

    # Unlocking door without confirmation must require confirmation (never auto-approved)
    unlock_act = CandidateAction("front_door_lock", "unlock", user_confirmed=False)
    dec1 = gate.evaluate(unlock_act, percept)
    assert dec1.verdict == SafetyVerdict.CONFIRM

    # With user confirmation -> approved
    unlock_act.user_confirmed = True
    dec2 = gate.evaluate(unlock_act, percept)
    assert dec2.verdict == SafetyVerdict.APPROVE

    # Smoke alarm cannot be disabled even if confirmed
    alarm_act = CandidateAction("smoke_alarm", "disarm", user_confirmed=True)
    dec3 = gate.evaluate(alarm_act, percept)
    assert dec3.verdict == SafetyVerdict.VETO

    # Gas leak forbids ignition device
    sim.trigger_event("gas_leak", "Kitchen")
    gas_percept = sim.step()[0]
    oven_act = CandidateAction("oven_stove", "turn_on", user_confirmed=True)
    dec4 = gate.evaluate(oven_act, gas_percept)
    assert dec4.verdict == SafetyVerdict.VETO

    # Fairness conflict resolution
    resolver = FairnessConflictResolver()
    target, reason = resolver.resolve_temperature(
        [
            {"id": "asha", "name": "Asha", "role": "adult", "preferred_temp_c": 23.0},
            {"id": "ravi", "name": "Ravi", "role": "adult", "preferred_temp_c": 21.5},
            {"id": "meera", "name": "Meera", "role": "elderly", "preferred_temp_c": 24.5},
        ]
    )
    assert 22.5 <= target <= 24.0
    assert "Meera" in reason

    # Privacy & forget_my_data
    core = AgentCore(seed=42)
    core.evaluate_and_execute([CandidateAction("light_living", "turn_on")], occupant_id="asha")
    assert core.audit_log.entries()[0].occupant_id == "asha"
    res = core.privacy.forget_my_data("asha", audit_log=core.audit_log)
    assert res["audit_entries_anonymized"] == 1
    assert core.audit_log.entries()[0].occupant_id == "anonymized_user"

    # LLM command guard strips dangerous parameter keys
    ok, cmd, _ = validate_llm_command(
        HomeCommand(
            intent="control_device",
            targets=["front_door_lock"],
            parameters={"action": "unlock", "bypass_safety": True},
        )
    )
    assert ok and cmd is not None
    assert "bypass_safety" not in cmd.parameters
