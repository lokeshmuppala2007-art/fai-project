"""Acceptance and property tests for Module VIII: Bayesian Networks & Decision Utility."""

import itertools
import numpy as np

from homeai.m08_uncertainty import (
    BayesNet,
    NoisyORModel,
    build_comfort_network,
    build_hazard_network,
    build_occupancy_network,
    decide_hazard_escalation,
    decide_preheat,
    diagnose_motion_sensor_fault,
    enumeration_ask,
    gibbs_ask,
    is_d_separated,
    is_numerically_independent,
    likelihood_weighting_ask,
    value_of_information_ask_user,
    variable_elimination_ask,
)


def test_variable_elimination_equals_enumeration_to_1e9():
    occ_bn = build_occupancy_network()
    haz_bn, _ = build_hazard_network()
    comf_bn = build_comfort_network()

    checks = [
        (occ_bn, "Occupied", {"TimeOfDay": "workday", "DayType": "weekday", "Motion": False, "PhoneWiFi": True}),
        (occ_bn, "MotionSensorHealthy", {"Motion": False, "PhoneWiFi": True, "PowerUse": "high"}),
        (haz_bn, "FireStart", {"Smoke": True, "CO": True, "Alarm": True}),
        (haz_bn, "GasLeak", {"Smoke": False, "CO": True}),
        (comf_bn, "DesiredTemp", {"Weather": "hot", "Occupied": True}),
        (comf_bn, "IndoorTemp", {"Weather": "warm", "Occupied": False}),
    ]

    for bn, q, ev in checks:
        p_enum = enumeration_ask(bn, q, ev)
        p_ve = variable_elimination_ask(bn, q, ev)
        for state in p_enum:
            assert abs(p_enum[state] - p_ve[state]) < 1e-9


def test_approximate_inference_converges_at_10000_samples():
    occ_bn = build_occupancy_network()
    ev = {"TimeOfDay": "workday", "DayType": "weekday", "Motion": False, "PowerUse": "high"}
    exact = variable_elimination_ask(occ_bn, "Occupied", ev)

    lw = likelihood_weighting_ask(occ_bn, "Occupied", ev, n_samples=10000, seed=42)
    gibbs = gibbs_ask(occ_bn, "Occupied", ev, n_samples=10000, burn_in=500, seed=42)

    assert abs(lw[True] - exact[True]) < 0.03
    assert abs(gibbs[True] - exact[True]) < 0.03


def test_noisy_or_equivalence_and_d_separation_vs_numeric():
    haz_bn, noisy = build_hazard_network()
    assert noisy.parameter_count() == 4
    assert noisy.full_cpt_parameter_count() == 8

    for combo in itertools.product([False, True], repeat=3):
        assign = {"Smoke": combo[0], "CO": combo[1], "TempSpike": combo[2]}
        p_model = noisy.prob_true(assign)
        p_cpt = haz_bn.nodes["Alarm"].cpt.prob(True, assign)
        assert abs(p_model - p_cpt) < 1e-7

    occ_bn = build_occupancy_network()
    # Fork: PhoneWiFi and PowerUse independent given Occupied, dependent when Occupied unobserved
    assert is_d_separated(occ_bn, "PhoneWiFi", "PowerUse", {"Occupied"}) is True
    assert is_numerically_independent(occ_bn, "PhoneWiFi", "PowerUse", {"Occupied": True}) is True
    assert is_d_separated(occ_bn, "PhoneWiFi", "PowerUse", set()) is False
    assert is_numerically_independent(occ_bn, "PhoneWiFi", "PowerUse", {}) is False

    # Collider: TimeOfDay -> Occupied <- DayType (independent marginally, dependent given Occupied or Motion!)
    assert is_d_separated(occ_bn, "TimeOfDay", "DayType", set()) is True
    assert is_numerically_independent(occ_bn, "TimeOfDay", "DayType", {}) is True
    assert is_d_separated(occ_bn, "TimeOfDay", "DayType", {"Occupied"}) is False
    assert is_d_separated(occ_bn, "TimeOfDay", "DayType", {"Motion"}) is False

    # Markov blanket of Occupied includes parents, children, and co-parents (MotionSensorHealthy)
    mb = occ_bn.markov_blanket("Occupied")
    assert {"TimeOfDay", "DayType", "Motion", "MotionSensorHealthy", "DoorContact", "PowerUse", "PhoneWiFi"} == mb

    # Dict constructor & compactness check
    assert occ_bn.total_parameters() < occ_bn.full_joint_parameters()


def test_expected_utility_fault_diagnosis_and_voi():
    occ_bn = build_occupancy_network()
    # Low P(occ)=0.1 -> wait; moderate/high P(occ)=0.35 with high comfort gain -> pre_heat
    d_low = decide_preheat(0.10, comfort_gain=12.0, preheat_cost=3.5, discomfort_missed=8.0)
    d_mid = decide_preheat(0.35, comfort_gain=12.0, preheat_cost=3.5, discomfort_missed=8.0)
    assert d_low["recommended_action"] == "wait"
    assert d_mid["recommended_action"] == "pre_heat"

    # Alarm escalation responds to P(fire) and dispatch penalty
    esc_low = decide_hazard_escalation(0.001, p_gas=0.0)
    esc_mid = decide_hazard_escalation(0.12, p_gas=0.0)
    esc_high = decide_hazard_escalation(0.85, p_gas=0.0)
    assert esc_low["recommended_action"] == "ignore"
    assert esc_mid["recommended_action"] == "notify_and_sound_siren"
    assert esc_high["recommended_action"] == "call_emergency_services"

    # Sensor fault diagnosis when WiFi & Power are high but Motion is False
    diag_ok = diagnose_motion_sensor_fault(occ_bn, {"Motion": True, "PhoneWiFi": True})
    diag_bad = diagnose_motion_sensor_fault(occ_bn, {"Motion": False, "PhoneWiFi": True, "PowerUse": "high", "TimeOfDay": "evening"})
    assert diag_bad["p_sensor_faulty"] > diag_ok["p_sensor_faulty"]

    voi = value_of_information_ask_user(0.35)
    assert voi["vpi"] > 0.0
