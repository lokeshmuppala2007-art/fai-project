"""
Module VIII (Uncertainty in AI) - Applications of Uncertainty: Expected Utility, Fault Diagnosis & VOI.

Implements:
  (a) Syllabus Module VIII: Applications of Uncertainty (Expected Utility decision-making,
      Sensor-Fault Diagnosis, and Value of Perfect Information / VOI).
  (b) Plain idea: Posterior probabilities alone don't act—Expected Utility combines P(State | e)
      with action payoffs U(action, state) to decide whether to pre-heat at P(occ)=0.35, whether
      to notify vs call emergency services at P(fire)=0.12, whether a sensor is faulty, and
      whether asking the user is worth the interruption cost (VOI).
  (c) Complexity: O(|actions| * |states|) on top of exact Variable Elimination inference.
"""

from __future__ import annotations

from typing import Any

from homeai.m08_uncertainty.bayes_net import BayesNet
from homeai.m08_uncertainty.variable_elimination import variable_elimination_ask


def decide_preheat(
    p_occupied: float,
    *,
    comfort_gain: float = 12.0,
    preheat_cost: float = 3.5,
    discomfort_missed: float = 8.0,
) -> dict[str, Any]:
    """Expected-utility decision: pre-heat HVAC vs wait given P(Occupied)."""
    p_occ = max(0.0, min(1.0, float(p_occupied)))
    p_empty = 1.0 - p_occ

    # EU(preheat) = p_occ * (comfort_gain - preheat_cost) + p_empty * (-preheat_cost)
    eu_preheat = p_occ * (comfort_gain - preheat_cost) + p_empty * (-preheat_cost)
    # EU(wait) = p_occ * (-discomfort_missed) + p_empty * 0
    eu_wait = p_occ * (-discomfort_missed)

    action = "pre_heat" if eu_preheat > eu_wait else "wait"
    return {
        "p_occupied": round(p_occ, 4),
        "eu_preheat": round(eu_preheat, 3),
        "eu_wait": round(eu_wait, 3),
        "recommended_action": action,
    }


def value_of_information_ask_user(
    p_occupied: float,
    *,
    comfort_gain: float = 12.0,
    preheat_cost: float = 3.5,
    discomfort_missed: float = 8.0,
    interruption_cost: float = 0.8,
) -> dict[str, Any]:
    """Compute Value of Perfect Information (VPI) of asking the user if they are coming home."""
    p_occ = max(0.0, min(1.0, float(p_occupied)))
    p_empty = 1.0 - p_occ

    base = decide_preheat(
        p_occ,
        comfort_gain=comfort_gain,
        preheat_cost=preheat_cost,
        discomfort_missed=discomfort_missed,
    )
    eu_without_info = max(base["eu_preheat"], base["eu_wait"])

    # If user says Occupied=True -> preheat gives (comfort_gain - preheat_cost); if False -> wait gives 0
    best_if_occ = max(comfort_gain - preheat_cost, -discomfort_missed)
    best_if_empty = max(-preheat_cost, 0.0)
    eu_with_info = p_occ * best_if_occ + p_empty * best_if_empty
    vpi = max(0.0, eu_with_info - eu_without_info)
    worth_asking = vpi > interruption_cost

    return {
        "p_occupied": round(p_occ, 4),
        "eu_without_info": round(eu_without_info, 3),
        "eu_with_perfect_info": round(eu_with_info, 3),
        "vpi": round(vpi, 3),
        "interruption_cost": interruption_cost,
        "worth_asking_user": worth_asking,
    }


def decide_hazard_escalation(
    p_fire: float,
    p_gas: float = 0.0,
    *,
    false_dispatch_cost: float = 120.0,
    missed_fire_cost: float = 1000.0,
    notify_cost: float = 2.0,
) -> dict[str, Any]:
    """Decide among 'ignore', 'notify_and_sound_siren', or 'call_emergency_services' via EU."""
    p_haz = min(1.0, max(float(p_fire), float(p_gas), 1.0 - (1.0 - float(p_fire)) * (1.0 - float(p_gas))))
    p_safe = 1.0 - p_haz

    eu_ignore = p_haz * (-missed_fire_cost) + p_safe * 0.0
    eu_notify = p_haz * (-0.35 * missed_fire_cost - notify_cost) + p_safe * (-notify_cost)
    eu_emergency = p_haz * (-10.0) + p_safe * (-false_dispatch_cost)

    options = {
        "ignore": round(eu_ignore, 3),
        "notify_and_sound_siren": round(eu_notify, 3),
        "call_emergency_services": round(eu_emergency, 3),
    }
    best = max(options, key=lambda k: options[k])
    return {
        "p_fire": round(p_fire, 4),
        "p_gas": round(p_gas, 4),
        "p_hazard": round(p_haz, 4),
        "expected_utilities": options,
        "recommended_action": best,
    }


def diagnose_motion_sensor_fault(occ_bn: BayesNet, evidence: dict[str, Any]) -> dict[str, Any]:
    """Infer P(MotionSensorHealthy | evidence) to detect a broken motion sensor."""
    post = variable_elimination_ask(occ_bn, "MotionSensorHealthy", evidence)
    p_fault = post[False]
    return {
        "p_sensor_healthy": round(post[True], 4),
        "p_sensor_faulty": round(p_fault, 4),
        "fault_suspected": p_fault > 0.25,
        "evidence": evidence,
    }
