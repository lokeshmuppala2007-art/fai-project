"""Unit tests for the Smart Home Simulator and Data Generator."""

from pathlib import Path

from homeai.core.types import ActionStatus, CandidateAction, RiskLevel, SafetyDecision, SafetyVerdict
from homeai.data.generate_dataset import generate_synthetic_datasets
from homeai.data.loaders import load_energy_log, load_hazard_events, load_sensors_log, load_user_actions
from homeai.simulator.adapter import SimulatedDeviceAdapter
from homeai.simulator.world import SmartHomeSimulator


def test_simulator_deterministic_reset_and_step():
    s1 = SmartHomeSimulator(seed=42)
    s2 = SmartHomeSimulator(seed=42)
    p1 = s1.reset(seed=42)
    p2 = s2.reset(seed=42)
    assert p1.outdoor_temp_c == p2.outdoor_temp_c
    assert p1.room_sensors["Living Room"] == p2.room_sensors["Living Room"]

    for _ in range(10):
        p1, r1, _, info1 = s1.step()
        p2, r2, _, info2 = s2.step()
        assert r1 == r2
        assert info1 == info2
        assert p1.room_sensors["Living Room"]["temp_c"] == p2.room_sensors["Living Room"]["temp_c"]


def test_device_controls_and_smoke_alarm_protection(sim):
    ok, _ = sim.apply_raw_action("light_living", "dim", {"brightness": 40})
    assert ok
    assert sim.registry.get("light_living").state == "on"
    assert sim.registry.get("light_living").attributes["brightness"] == 40

    # Smoke alarm cannot be disabled even at device layer
    ok2, msg2 = sim.apply_raw_action("smoke_alarm", "disarm")
    assert not ok2
    assert "cannot" in msg2.lower()


def test_device_adapter_enforces_safety_decision(sim):
    adapter = SimulatedDeviceAdapter(sim)
    act = CandidateAction("front_door_lock", "unlock")

    confirm_decision = SafetyDecision(
        verdict=SafetyVerdict.CONFIRM,
        reason="High risk",
        risk_level=RiskLevel.HIGH,
    )
    res_pending = adapter.execute_action(act, confirm_decision)
    assert res_pending.status == ActionStatus.PENDING_CONFIRMATION
    assert sim.registry.get("front_door_lock").state == "locked"

    act.user_confirmed = True
    res_ok = adapter.execute_action(act, confirm_decision)
    assert res_ok.status == ActionStatus.EXECUTED
    assert sim.registry.get("front_door_lock").state == "unlocked"


def test_events_and_dataset_generation(tmp_path: Path):
    paths = generate_synthetic_datasets(output_dir=tmp_path, days=2, seed=42)
    for p in paths.values():
        assert p.exists()
    sensors = load_sensors_log(tmp_path)
    actions = load_user_actions(tmp_path)
    energy = load_energy_log(tmp_path)
    hazards = load_hazard_events(tmp_path)
    assert len(sensors) == 2 * 24 * 12
    assert len(energy) == len(sensors)
    assert len(hazards) == len(sensors)
    assert len(actions) > 0
