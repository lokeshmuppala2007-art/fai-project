"""
Module VIII (Uncertainty in AI) - HomeMind Domain Bayesian Networks (Occupancy, Hazard, Comfort).

Implements:
  (a) Syllabus Module VIII: Representing Knowledge in Uncertain Domains & Noisy-OR /
      Discretized Gaussian representations across three smart-home Bayesian Networks.
  (b) Plain idea: Models noisy sensors explicitly:
      1) Occupancy BN: TimeOfDay, DayType -> Occupied -> {Motion (with SensorHealthy), DoorContact, PowerUse, PhoneWiFi}.
      2) Hazard BN: Cooking, FireStart, GasLeak -> {Smoke, CO, TempSpike} -> Alarm (Noisy-OR).
      3) Comfort BN: Weather, Occupied, Activity -> DesiredTemp, DesiredLighting, plus Discretized Gaussian IndoorTemp.
  (c) Complexity: Compact factored networks (~25-45 parameters vs hundreds in full joint).
"""

from __future__ import annotations

from typing import Any

from homeai.core.types import Percept
from homeai.m08_uncertainty.bayes_net import BayesNet
from homeai.m08_uncertainty.noisy_or import (
    NoisyORModel,
    linear_gaussian_discretized_cpt,
)


def build_occupancy_network() -> BayesNet:
    """Network 1: Household Occupancy with Sensor Reliability node."""
    bn = BayesNet()
    bn.add_node(
        name="TimeOfDay",
        states=["night", "morning", "workday", "evening"],
        parents=[],
        cpt_table={(): {"night": 0.30, "morning": 0.15, "workday": 0.35, "evening": 0.20}},
    )
    bn.add_node(
        name="DayType",
        states=["weekday", "weekend"],
        parents=[],
        cpt_table={(): {"weekday": 0.71, "weekend": 0.29}},
    )
    bn.add_node(
        name="Occupied",
        states=[True, False],
        parents=["TimeOfDay", "DayType"],
        cpt_table={
            ("night", "weekday"): {True: 0.96, False: 0.04},
            ("night", "weekend"): {True: 0.95, False: 0.05},
            ("morning", "weekday"): {True: 0.85, False: 0.15},
            ("morning", "weekend"): {True: 0.90, False: 0.10},
            ("workday", "weekday"): {True: 0.25, False: 0.75},
            ("workday", "weekend"): {True: 0.75, False: 0.25},
            ("evening", "weekday"): {True: 0.88, False: 0.12},
            ("evening", "weekend"): {True: 0.82, False: 0.18},
        },
    )
    bn.add_node(
        name="MotionSensorHealthy",
        states=[True, False],
        parents=[],
        cpt_table={(): {True: 0.96, False: 0.04}},
    )
    bn.add_node(
        name="Motion",
        states=[True, False],
        parents=["Occupied", "MotionSensorHealthy"],
        cpt_table={
            (True, True): {True: 0.84, False: 0.16},
            (True, False): {True: 0.05, False: 0.95},
            (False, True): {True: 0.04, False: 0.96},
            (False, False): {True: 0.02, False: 0.98},
        },
    )
    bn.add_node(
        name="DoorContact",
        states=["opened", "closed"],
        parents=["Occupied"],
        cpt_table={
            (True,): {"opened": 0.35, "closed": 0.65},
            (False,): {"opened": 0.03, "closed": 0.97},
        },
    )
    bn.add_node(
        name="PowerUse",
        states=["high", "low"],
        parents=["Occupied"],
        cpt_table={
            (True,): {"high": 0.78, "low": 0.22},
            (False,): {"high": 0.10, "low": 0.90},
        },
    )
    bn.add_node(
        name="PhoneWiFi",
        states=[True, False],
        parents=["Occupied"],
        cpt_table={
            (True,): {True: 0.93, False: 0.07},
            (False,): {True: 0.06, False: 0.94},
        },
    )
    return bn


def build_hazard_network() -> tuple[BayesNet, NoisyORModel]:
    """Network 2: Fire / Gas Leak / Cooking / Intruder -> Sensors -> Noisy-OR Alarm."""
    bn = BayesNet()
    bn.add_node(name="Cooking", states=[True, False], parents=[], cpt_table={(): {True: 0.12, False: 0.88}})
    bn.add_node(name="FireStart", states=[True, False], parents=[], cpt_table={(): {True: 0.005, False: 0.995}})
    bn.add_node(name="GasLeak", states=[True, False], parents=[], cpt_table={(): {True: 0.01, False: 0.99}})

    bn.add_node(
        name="Smoke",
        states=[True, False],
        parents=["Cooking", "FireStart"],
        cpt_table={
            (True, True): {True: 0.98, False: 0.02},
            (True, False): {True: 0.28, False: 0.72},
            (False, True): {True: 0.94, False: 0.06},
            (False, False): {True: 0.015, False: 0.985},
        },
    )
    bn.add_node(
        name="CO",
        states=[True, False],
        parents=["FireStart", "GasLeak"],
        cpt_table={
            (True, True): {True: 0.99, False: 0.01},
            (True, False): {True: 0.85, False: 0.15},
            (False, True): {True: 0.92, False: 0.08},
            (False, False): {True: 0.01, False: 0.99},
        },
    )
    bn.add_node(
        name="TempSpike",
        states=[True, False],
        parents=["Cooking", "FireStart"],
        cpt_table={
            (True, True): {True: 0.96, False: 0.04},
            (True, False): {True: 0.20, False: 0.80},
            (False, True): {True: 0.88, False: 0.12},
            (False, False): {True: 0.02, False: 0.98},
        },
    )

    noisy_or = NoisyORModel(
        node="Alarm",
        causes=["Smoke", "CO", "TempSpike"],
        inhibition_probs={"Smoke": 0.08, "CO": 0.10, "TempSpike": 0.35},
        leak_prob=0.01,
    )
    bn.add_node(
        name="Alarm",
        states=[True, False],
        parents=["Smoke", "CO", "TempSpike"],
        cpt_table=noisy_or.expand_to_cpt_dict(),
    )
    return bn, noisy_or


def build_comfort_network() -> BayesNet:
    """Network 3: Comfort network including Discretized Linear-Gaussian IndoorTemp."""
    bn = BayesNet()
    bn.add_node(
        name="Weather",
        states=["cool", "warm", "hot"],
        parents=[],
        cpt_table={(): {"cool": 0.25, "warm": 0.45, "hot": 0.30}},
    )
    bn.add_node(
        name="Occupied",
        states=[True, False],
        parents=[],
        cpt_table={(): {True: 0.65, False: 0.35}},
    )
    bn.add_node(
        name="Activity",
        states=["sleeping", "active", "away"],
        parents=["Occupied"],
        cpt_table={
            (True,): {"sleeping": 0.35, "active": 0.65, "away": 0.0},
            (False,): {"sleeping": 0.0, "active": 0.0, "away": 1.0},
        },
    )
    bn.add_node(
        name="DesiredTemp",
        states=["cool_22", "comfort_24", "eco_26"],
        parents=["Weather", "Activity"],
        cpt_table={
            ("cool", "sleeping"): {"cool_22": 0.10, "comfort_24": 0.65, "eco_26": 0.25},
            ("cool", "active"): {"cool_22": 0.15, "comfort_24": 0.70, "eco_26": 0.15},
            ("cool", "away"): {"cool_22": 0.02, "comfort_24": 0.18, "eco_26": 0.80},
            ("warm", "sleeping"): {"cool_22": 0.20, "comfort_24": 0.70, "eco_26": 0.10},
            ("warm", "active"): {"cool_22": 0.45, "comfort_24": 0.50, "eco_26": 0.05},
            ("warm", "away"): {"cool_22": 0.02, "comfort_24": 0.13, "eco_26": 0.85},
            ("hot", "sleeping"): {"cool_22": 0.40, "comfort_24": 0.55, "eco_26": 0.05},
            ("hot", "active"): {"cool_22": 0.75, "comfort_24": 0.23, "eco_26": 0.02},
            ("hot", "away"): {"cool_22": 0.05, "comfort_24": 0.15, "eco_26": 0.80},
        },
    )
    bn.add_node(
        name="DesiredLighting",
        states=["bright", "dim", "off"],
        parents=["Activity"],
        cpt_table={
            ("sleeping",): {"bright": 0.02, "dim": 0.18, "off": 0.80},
            ("active",): {"bright": 0.75, "dim": 0.20, "off": 0.05},
            ("away",): {"bright": 0.01, "dim": 0.04, "off": 0.95},
        },
    )
    # Discretized linear-Gaussian indoor temperature node given Weather & DesiredTemp
    bins = [("cool_<23C", float("-inf"), 23.0), ("moderate_23_26C", 23.0, 26.0), ("warm_>26C", 26.0, float("inf"))]
    parent_states = {
        "Weather": ["cool", "warm", "hot"],
        "DesiredTemp": ["cool_22", "comfort_24", "eco_26"],
    }
    weather_base = {"cool": 21.5, "warm": 25.5, "hot": 29.0}
    target_pull = {"cool_22": -2.2, "comfort_24": -0.6, "eco_26": 0.6}
    indoor_cpt = linear_gaussian_discretized_cpt(
        ["Weather", "DesiredTemp"],
        parent_states,
        bins,
        mean_fn=lambda a: weather_base[a["Weather"]] + target_pull[a["DesiredTemp"]],
        std=1.2,
    )
    bn.add_node(
        name="IndoorTemp",
        states=[b[0] for b in bins],
        parents=["Weather", "DesiredTemp"],
        cpt_table=indoor_cpt,
    )
    return bn


def evidence_from_percept(percept: Percept) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract Occupancy BN evidence and Hazard BN evidence from a live Simulator Percept."""
    h = percept.hour
    tod = "night" if (h >= 22 or h < 6) else ("morning" if h < 9 else ("workday" if h < 18 else "evening"))
    day_type = "weekend" if percept.is_weekend else "weekday"

    any_motion = any(s.get("motion", False) for s in percept.room_sensors.values())
    total_w = sum(float(d.get("power_watts", 0.0)) for d in percept.device_states.values())
    wifi_any = any("True" in m for m in percept.messages if m.startswith("wifi:"))

    occ_ev = {
        "TimeOfDay": tod,
        "DayType": day_type,
        "Motion": any_motion,
        "PowerUse": "high" if total_w > 400.0 else "low",
        "PhoneWiFi": wifi_any,
    }

    kitchen = percept.room_sensors.get("Kitchen", {})
    haz_ev = {
        "Smoke": kitchen.get("smoke_level", 0.0) > 0.35,
        "CO": kitchen.get("gas_level", 0.0) > 0.35,
        "TempSpike": kitchen.get("temp_c", 24.0) > 33.0,
    }
    return occ_ev, haz_ev
