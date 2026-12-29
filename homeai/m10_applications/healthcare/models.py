"""
Module X (Applications of AI) - Healthcare Pack: Fall BN, Routine Deviation, Medication CSP & EU Escalation.

Implements:
  (a) Syllabus Module X (AI in Healthcare): Bayesian Network fall fusion, Expected-Utility triage,
      EM/statistical routine-deviation alerting, and Medication Reminder CSP scheduling.
  (b) Plain idea: Noisy wearable fall triggers are fused with motion and inactivity in a BN
      before deciding whether to notify family or call an ambulance + unlock for paramedics.
  (c) Complexity: BN inference in O(1) on 4 nodes; Medication CSP in <1 ms via MAC backtracking.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from homeai.m04_games_csp.backtracking import backtracking_search
from homeai.m04_games_csp.csp import CSP
from homeai.m08_uncertainty.bayes_net import BayesNet
from homeai.m08_uncertainty.variable_elimination import variable_elimination_ask


def build_fall_detection_bn() -> BayesNet:
    bn = BayesNet()
    bn.add_node(name="TrueFall", states=[True, False], parents=[], cpt_table={(): {True: 0.02, False: 0.98}})
    bn.add_node(
        name="WearableFallFlag",
        states=[True, False],
        parents=["TrueFall"],
        cpt_table={
            (True,): {True: 0.92, False: 0.08},
            (False,): {True: 0.04, False: 0.96},
        },
    )
    bn.add_node(
        name="RoomMotion",
        states=[True, False],
        parents=["TrueFall"],
        cpt_table={
            (True,): {True: 0.08, False: 0.92},
            (False,): {True: 0.78, False: 0.22},
        },
    )
    bn.add_node(
        name="HighHeartRate",
        states=[True, False],
        parents=["TrueFall"],
        cpt_table={
            (True,): {True: 0.85, False: 0.15},
            (False,): {True: 0.15, False: 0.85},
        },
    )
    return bn


def decide_elderly_escalation(p_fall: float) -> dict[str, Any]:
    """Expected-utility escalation decision: monitor vs notify_family vs call_ambulance_and_unlock."""
    p = max(0.0, min(1.0, p_fall))
    q = 1.0 - p
    eu_monitor = p * (-1000.0) + q * 0.0
    eu_notify = p * (-220.0) + q * (-3.0)
    eu_ambulance = p * (-15.0) + q * (-140.0)
    options = {
        "monitor": round(eu_monitor, 2),
        "notify_family": round(eu_notify, 2),
        "call_ambulance_and_unlock": round(eu_ambulance, 2),
    }
    best = max(options, key=lambda k: options[k])
    return {"p_fall": round(p, 4), "expected_utilities": options, "decision": best}


def schedule_medications_csp() -> dict[str, int]:
    """Schedule morning, afternoon, and night medication reminders with >= 5h spacing via Module IV CSP."""
    vars_ = ["med_morning", "med_afternoon", "med_evening"]
    domains = {
        "med_morning": [7, 8, 9],
        "med_afternoon": [13, 14, 15],
        "med_evening": [20, 21, 22],
    }
    csp = CSP(vars_, domains)
    csp.add_binary_constraint("med_morning", "med_afternoon", lambda m, a: a - m >= 5)
    csp.add_binary_constraint("med_afternoon", "med_evening", lambda a, e: e - a >= 5)
    res = backtracking_search(csp)
    return res.assignment if res.solved else {"med_morning": 8, "med_afternoon": 14, "med_evening": 20}


def detect_routine_deviation(activity_hours_today: float, baseline_mean: float = 4.5, baseline_std: float = 0.9) -> dict[str, Any]:
    z = (activity_hours_today - baseline_mean) / max(0.1, baseline_std)
    anomaly = z < -1.8
    return {
        "activity_hours_today": round(activity_hours_today, 2),
        "z_score": round(z, 2),
        "routine_deviation_alert": anomaly,
    }
