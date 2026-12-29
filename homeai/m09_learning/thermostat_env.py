"""
Module IX (General Model of Learning Agents) - Smart-Home Thermostat RL Environment.

Implements:
  (a) Syllabus Module IX: Reinforcement Learning environment (discretized states, HVAC
      actions, tariff/comfort/switching reward, and baseline controller benchmarks).
  (b) Plain idea: Models 24-hour smart thermostat control where state = (indoor_temp_bin,
      outdoor_temp_bin, hour_block, occupied), actions = (0: Off, 1: Eco 25C, 2: Comfort 23C),
      and reward = -energy_cost_rs - discomfort_penalty - switching_penalty.
  (c) Complexity: 120 discrete states x 3 actions; each simulated day is 24 hourly steps.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from homeai.core.config import load_tariff_config


class ThermostatEnv:
    """Fast episodic RL environment for smart thermostat tariff + comfort optimization."""

    ACTIONS = {0: "off", 1: "eco_cool_25C", 2: "comfort_cool_23C"}

    def __init__(self, preferred_temp_c: float = 23.0, seed: int = 42) -> None:
        self.preferred_temp_c = preferred_temp_c
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        tariff_cfg = load_tariff_config()
        rates = [7.0] * 24
        for band in tariff_cfg["bands"].values():
            r = float(band["rate_per_kwh"])
            for h in band["hours"]:
                rates[int(h)] = r
        self.tariff_rates = rates

        self.hour: int = 0
        self.indoor_temp: float = 25.0
        self.outdoor_temp: float = 27.0
        self.occupied: int = 1
        self.prev_action: int = 0
        self.day_offset: float = 0.0

    def _outdoor_at(self, hour: int) -> float:
        base = 29.5 + self.day_offset + 5.5 * math.sin(2.0 * math.pi * (hour - 9.0) / 24.0)
        return round(base + float(self.rng.normal(0.0, 0.3)), 2)

    def _occupied_at(self, hour: int) -> int:
        if 9 <= hour <= 17:
            return 1 if self.rng.random() < 0.12 else 0
        return 1 if self.rng.random() < 0.94 else 0

    def state_tuple(self) -> tuple[int, int, int, int]:
        # indoor_temp_bin: <22.5(0), 22.5-24.0(1), 24.0-25.5(2), 25.5-27.0(3), >27.0(4)
        tin = self.indoor_temp
        t_in_bin = 0 if tin < 22.5 else (1 if tin < 24.0 else (2 if tin < 25.5 else (3 if tin < 27.0 else 4)))
        tout = self.outdoor_temp
        t_out_bin = 0 if tout < 26.0 else (1 if tout < 31.0 else 2)
        # hour_block: night(0: 22-5), morning(1: 6-11), peak_afternoon(2: 12-20), late_ev(3: 21)
        h = self.hour
        h_block = 0 if (h >= 22 or h < 6) else (1 if h < 12 else (2 if h < 21 else 3))
        return (t_in_bin, t_out_bin, h_block, self.occupied)

    def reset(self, seed: int | None = None) -> tuple[int, int, int, int]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.hour = 0
        self.day_offset = float(self.rng.uniform(-1.5, 2.5))
        self.indoor_temp = float(self.rng.uniform(23.5, 26.5))
        self.outdoor_temp = self._outdoor_at(0)
        self.occupied = self._occupied_at(0)
        self.prev_action = 0
        return self.state_tuple()

    def step(self, action: int) -> tuple[tuple[int, int, int, int], float, bool, dict[str, Any]]:
        # Thermal evolution + HVAC cooling power
        drift = 0.28 * (self.outdoor_temp - self.indoor_temp)
        cooling = 0.0
        kwh = 0.0
        if action == 1:  # eco 25.0C
            if self.indoor_temp + drift > 24.5:
                cooling = min(2.2, (self.indoor_temp + drift) - 24.5)
                kwh = 0.55 * (cooling / 2.2) + 0.15
        elif action == 2:  # comfort 23.0C
            if self.indoor_temp + drift > 23.0:
                cooling = min(3.2, (self.indoor_temp + drift) - 23.0)
                kwh = 0.95 * (cooling / 3.2) + 0.25

        self.indoor_temp = round(self.indoor_temp + drift - cooling, 2)
        energy_cost = kwh * self.tariff_rates[self.hour]

        # Discomfort penalty when occupied and warm > 24.8 C or cold < 21.0 C
        discomfort = 0.0
        if self.occupied:
            if self.indoor_temp > 24.8:
                discomfort = 2.5 + (self.indoor_temp - 24.8) * 4.5
            elif self.indoor_temp < 21.0:
                discomfort = 2.0 + (21.0 - self.indoor_temp) * 3.5

        switching_pen = 0.15 if (action != self.prev_action and action != 0) else 0.0
        self.prev_action = action

        reward = -(0.45 * energy_cost + discomfort + switching_pen)

        self.hour += 1
        done = self.hour >= 24
        if not done:
            self.outdoor_temp = self._outdoor_at(self.hour)
            self.occupied = self._occupied_at(self.hour)

        info = {
            "kwh": round(kwh, 4),
            "cost_rs": round(energy_cost, 3),
            "discomfort": round(discomfort, 3),
            "comfortable_hour": int(self.occupied == 0 or (21.0 <= self.indoor_temp <= 25.0)),
        }
        return self.state_tuple(), round(reward, 4), done, info


def evaluate_thermostat_policy(
    policy_fn: Any,
    *,
    episodes: int = 25,
    seed: int = 100,
) -> dict[str, float]:
    """Evaluate any policy `policy_fn(state, env) -> action` over `episodes` simulated days."""
    env = ThermostatEnv(seed=seed)
    total_cost = 0.0
    total_kwh = 0.0
    total_discomfort = 0.0
    total_reward = 0.0
    comfort_hours = 0

    for ep in range(episodes):
        state = env.reset(seed=seed + ep)
        done = False
        while not done:
            act = int(policy_fn(state, env))
            state, r, done, info = env.step(act)
            total_reward += r
            total_cost += info["cost_rs"]
            total_kwh += info["kwh"]
            total_discomfort += info["discomfort"]
            comfort_hours += info["comfortable_hour"]

    return {
        "Avg Daily Cost (Rs.)": round(total_cost / episodes, 2),
        "Avg Daily Energy (kWh)": round(total_kwh / episodes, 2),
        "Avg Discomfort": round(total_discomfort / episodes, 2),
        "Comfort Hours (/24)": round(comfort_hours / episodes, 2),
        "Avg Daily Reward": round(total_reward / episodes, 2),
    }


def baseline_always_on(state: tuple[int, int, int, int], env: ThermostatEnv) -> int:
    return 2  # Always comfort cool 23C


def baseline_fixed_schedule(state: tuple[int, int, int, int], env: ThermostatEnv) -> int:
    # Fixed schedule: comfort cool 06..22, eco at night (ignores occupancy & indoor temp!)
    return 2 if 6 <= env.hour <= 22 else 1


def baseline_reflex_rule(state: tuple[int, int, int, int], env: ThermostatEnv) -> int:
    # Module I simple reflex rule: cool when temp > 25C, else off
    return 2 if env.indoor_temp > 25.0 else 0
