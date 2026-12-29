"""Module X (Applications of AI) - Agriculture Pack: Crop Frames, Rain BN, Irrigation Planner & Q-Learning."""

from __future__ import annotations

from typing import Any

import numpy as np

from homeai.m06_knowledge.frames import FrameSystem
from homeai.m07_planning.forward_search import forward_state_space_search
from homeai.m07_planning.strips import GroundAction, Literal, PlanningProblem
from homeai.m08_uncertainty.bayes_net import BayesNet
from homeai.m08_uncertainty.variable_elimination import variable_elimination_ask


def build_crop_frame_system() -> FrameSystem:
    fs = FrameSystem()
    fs.define_frame("Crop")
    fs.set_slot_spec("Crop", "season", default="all_year", has_default=True)
    fs.set_slot_spec("Crop", "min_moisture_pct", default=40.0, has_default=True)
    fs.set_slot_spec("Crop", "water_need_litres", default=4.0, has_default=True)

    fs.define_frame("Tomato", instance_of=["Crop"])
    fs.set_slot_spec("Tomato", "min_moisture_pct", value=45.0, has_value=True)
    fs.set_slot_spec("Tomato", "water_need_litres", value=6.0, has_value=True)

    fs.define_frame("Basil", instance_of=["Crop"])
    fs.set_slot_spec("Basil", "min_moisture_pct", value=38.0, has_value=True)
    fs.set_slot_spec("Basil", "water_need_litres", value=3.0, has_value=True)

    fs.define_frame("Spinach", instance_of=["Crop"])
    fs.set_slot_spec("Spinach", "season", value="cool", has_value=True)
    fs.set_slot_spec("Spinach", "min_moisture_pct", value=42.0, has_value=True)
    return fs


def build_rain_weather_bn() -> BayesNet:
    bn = BayesNet()
    bn.add_node(name="CloudCover", states=["high", "low"], parents=[], cpt_table={(): {"high": 0.35, "low": 0.65}})
    bn.add_node(name="HumidityHigh", states=[True, False], parents=[], cpt_table={(): {True: 0.45, False: 0.55}})
    bn.add_node(
        name="RainSoon",
        states=[True, False],
        parents=["CloudCover", "HumidityHigh"],
        cpt_table={
            ("high", True): {True: 0.85, False: 0.15},
            ("high", False): {True: 0.40, False: 0.60},
            ("low", True): {True: 0.25, False: 0.75},
            ("low", False): {True: 0.03, False: 0.97},
        },
    )
    bn.add_node(
        name="SoilDry",
        states=[True, False],
        parents=["RainSoon"],
        cpt_table={
            (True,): {True: 0.10, False: 0.90},
            (False,): {True: 0.65, False: 0.35},
        },
    )
    return bn


def plan_irrigation_sequence() -> list[str]:
    """Use Module VII STRIPS planner to generate safe irrigation sequence."""
    init = frozenset({
        Literal.parse("ValveClosed(irrigation_valve)"),
        Literal.parse("PumpOff(garden_pump)"),
        Literal.parse("MoistureChecked"),
    })
    goal = frozenset({Literal.parse("Irrigated(Garden)"), Literal.parse("ValveClosed(irrigation_valve)")})
    actions = [
        GroundAction("OpenValve(irrigation_valve)", frozenset({Literal.parse("ValveClosed(irrigation_valve)"), Literal.parse("MoistureChecked")}), frozenset(), frozenset({Literal.parse("ValveOpen(irrigation_valve)")}), frozenset({Literal.parse("ValveClosed(irrigation_valve)")})),
        GroundAction("RunDripCycle(Garden)", frozenset({Literal.parse("ValveOpen(irrigation_valve)")}), frozenset(), frozenset({Literal.parse("Irrigated(Garden)")}), frozenset()),
        GroundAction("CloseValve(irrigation_valve)", frozenset({Literal.parse("ValveOpen(irrigation_valve)"), Literal.parse("Irrigated(Garden)")}), frozenset(), frozenset({Literal.parse("ValveClosed(irrigation_valve)")}), frozenset({Literal.parse("ValveOpen(irrigation_valve)")})),
    ]
    prob = PlanningProblem("garden_irrigation", init, goal, actions=actions)
    res = forward_state_space_search(prob, heuristic="goal_count")
    return res.action_names


def train_irrigation_q_policy(episodes: int = 400, seed: int = 42) -> dict[tuple[int, int], int]:
    """Learn tabular Q-learning policy over (moisture_bin in {0:dry,1:ok,2:wet}, rain_soon in {0,1}) -> {0:skip,1:light,2:deep}."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((3, 2, 3), dtype=float)
    alpha, gamma, eps = 0.2, 0.9, 0.3

    for _ in range(episodes):
        moisture = float(rng.uniform(25.0, 65.0))
        for _day in range(14):
            rain_soon = int(rng.random() < 0.28)
            m_bin = 0 if moisture < 40.0 else (1 if moisture <= 65.0 else 2)
            act = int(rng.integers(0, 3)) if rng.random() < eps else int(np.argmax(Q[m_bin, rain_soon]))

            litres = 0.0 if act == 0 else (4.0 if act == 1 else 9.0)
            rain_gain = 18.0 if rain_soon and rng.random() < 0.8 else 0.0
            evap = float(rng.uniform(6.0, 10.0))
            next_m = max(10.0, min(95.0, moisture - evap + rain_gain + litres * 1.9))

            stress_pen = (40.0 - next_m) * 1.8 if next_m < 40.0 else (next_m - 80.0) * 0.6 if next_m > 80.0 else 0.0
            reward = -(0.45 * litres + stress_pen)

            nm_bin = 0 if next_m < 40.0 else (1 if next_m <= 65.0 else 2)
            n_rain = int(rng.random() < 0.28)
            Q[m_bin, rain_soon, act] += alpha * (reward + gamma * float(np.max(Q[nm_bin, n_rain])) - Q[m_bin, rain_soon, act])
            moisture = next_m

    return {(m, r): int(np.argmax(Q[m, r])) for m in range(3) for r in range(2)}
