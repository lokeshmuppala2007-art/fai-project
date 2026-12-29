"""Module X - Healthcare Pack: Scenario Runner and KPIs."""

from __future__ import annotations

from typing import Any

from homeai.core.types import CandidateAction
from homeai.m10_applications.healthcare.models import (
    build_fall_detection_bn,
    decide_elderly_escalation,
    detect_routine_deviation,
    schedule_medications_csp,
)
from homeai.m10_applications.healthcare.rules import evaluate_healthcare_rules
from homeai.m08_uncertainty.variable_elimination import variable_elimination_ask


def compute_healthcare_kpis(scenario_out: dict[str, Any]) -> dict[str, Any]:
    return {
        "Fall Posterior P(TrueFall | sensors)": scenario_out["p_fall"],
        "Escalation Decision": scenario_out["escalation"]["decision"],
        "Door Unlock Pre-Auth / Confirm": scenario_out["unlock_status"],
        "Routine Deviation Alert": scenario_out["routine_check"]["routine_deviation_alert"],
        "Medications Scheduled": len(scenario_out["med_schedule"]),
        "Sleep Air Quality CO2 (ppm)": scenario_out["co2_ppm"],
    }


def run_healthcare_scenario(
    *,
    fall_triggered: bool = True,
    pre_authorized_paramedics: bool = False,
    co2_ppm: float = 960.0,
) -> dict[str, Any]:
    bn = build_fall_detection_bn()
    ev = {
        "WearableFallFlag": fall_triggered,
        "RoomMotion": not fall_triggered,
        "HighHeartRate": fall_triggered,
    }
    post = variable_elimination_ask(bn, "TrueFall", ev)
    p_fall = post[True]
    esc = decide_elderly_escalation(p_fall)
    care_rules = evaluate_healthcare_rules(
        fall_flag=fall_triggered,
        inactivity_ticks=4 if fall_triggered else 0,
        co2_ppm=co2_ppm,
        hour=23,
    )
    meds = schedule_medications_csp()
    routine_check = detect_routine_deviation(1.8 if fall_triggered else 4.4)

    unlock_status = "not_needed"
    if esc["decision"] == "call_ambulance_and_unlock":
        unlock_status = "executed_preauthorized" if pre_authorized_paramedics else "pending_human_confirmation"

    out = {
        "domain": "healthcare",
        "p_fall": round(p_fall, 4),
        "escalation": esc,
        "care_rules": care_rules["derived_care_actions"],
        "med_schedule": meds,
        "routine_check": routine_check,
        "co2_ppm": co2_ppm,
        "unlock_status": unlock_status,
    }
    out["kpis"] = compute_healthcare_kpis(out)
    return out
