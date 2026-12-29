"""
Module III (Informed Search Strategies) - 24-Hour Thermostat Schedule Local Search Problem.

Implements:
  (a) Syllabus Module III: Local search state-space & objective landscape for Hill-Climbing & Beam Search.
  (b) Plain idea: A 24-hour thermostat schedule is a tuple of 24 integer setpoints (18..28 C).
      Each neighbor changes one hour by +/-1 C. The objective balances occupied comfort minus
      time-of-use electricity cost and switching penalties, creating natural local optima and
      plateaus where pre-cooling before peak hours improves total score.
  (c) Complexity: O(24) = O(1) per objective evaluation; up to 48 neighbors per state.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from homeai.core.config import load_tariff_config


class ThermostatScheduleProblem:
    """Local search problem for optimizing a 24-hour thermostat setpoint schedule."""

    MIN_TEMP = 18
    MAX_TEMP = 28

    def __init__(
        self,
        preferred_temp_c: float = 23.0,
        tariff_rates: list[float] | None = None,
        occupied_hours: set[int] | None = None,
    ) -> None:
        self.preferred_temp_c = preferred_temp_c
        if tariff_rates is None:
            tariff_cfg = load_tariff_config()
            rates = [7.0] * 24
            for band in tariff_cfg["bands"].values():
                rate = float(band["rate_per_kwh"])
                for h in band["hours"]:
                    rates[int(h)] = rate
            self.tariff_rates = rates
        else:
            self.tariff_rates = list(tariff_rates)

        # Typical occupied hours (0-7 sleeping, 8-17 away, 18-23 home)
        self.occupied_hours = occupied_hours if occupied_hours is not None else (
            set(range(0, 8)) | set(range(18, 24))
        )
        # Diurnal outdoor temperatures (C)
        self.outdoor_curve = [
            round(29.0 + 6.0 * math.sin(2.0 * math.pi * (h - 9.0) / 24.0), 2)
            for h in range(24)
        ]

    def random_state(self, rng: np.random.Generator) -> tuple[int, ...]:
        return tuple(int(rng.integers(self.MIN_TEMP, self.MAX_TEMP + 1)) for _ in range(24))

    def neighbors(self, state: tuple[int, ...]) -> list[tuple[int, ...]]:
        nbrs: list[tuple[int, ...]] = []
        base = list(state)
        for h in range(24):
            if base[h] + 1 <= self.MAX_TEMP:
                cand = base.copy()
                cand[h] += 1
                nbrs.append(tuple(cand))
            if base[h] - 1 >= self.MIN_TEMP:
                cand = base.copy()
                cand[h] -= 1
                nbrs.append(tuple(cand))
        return nbrs

    def objective(self, state: tuple[int, ...]) -> float:
        """Higher is better: comfort reward minus energy cost, switching wear, and non-smooth penalties."""
        total_score = 0.0
        indoor = float(state[0])
        for h in range(24):
            sp = float(state[h])
            t_out = self.outdoor_curve[h]
            # Thermal drift toward outdoor + cooling effort to reach setpoint
            indoor = 0.35 * t_out + 0.65 * indoor
            cooling_need = max(0.0, indoor - sp)
            indoor = indoor - 0.85 * cooling_need

            kwh = 0.45 * cooling_need
            cost = kwh * self.tariff_rates[h]

            if h in self.occupied_hours:
                err = abs(indoor - self.preferred_temp_c)
                # Comfort bonus + sharp penalty outside +-1C band
                comfort = 4.0 - (2.2 * err if err <= 1.0 else 2.2 + 3.5 * (err - 1.0))
            else:
                # Unoccupied hours prefer saving energy (slight bonus for higher setpoint)
                comfort = 0.25 * (sp - 23.0)

            # Smoothness / anti-cycling term creates realistic coupling between hours
            switch_pen = 0.0
            if h > 0 and abs(state[h] - state[h - 1]) > 2:
                switch_pen = 0.45 * (abs(state[h] - state[h - 1]) - 2)

            total_score += comfort - 0.55 * cost - switch_pen
        return round(total_score, 4)

    def breakdown(self, state: tuple[int, ...]) -> dict[str, Any]:
        total_kwh = 0.0
        total_cost = 0.0
        indoor = float(state[0])
        max_err = 0.0
        for h in range(24):
            sp = float(state[h])
            indoor = 0.35 * self.outdoor_curve[h] + 0.65 * indoor
            cooling_need = max(0.0, indoor - sp)
            indoor = indoor - 0.85 * cooling_need
            kwh = 0.45 * cooling_need
            total_kwh += kwh
            total_cost += kwh * self.tariff_rates[h]
            if h in self.occupied_hours:
                max_err = max(max_err, abs(indoor - self.preferred_temp_c))
        return {
            "score": self.objective(state),
            "daily_kwh": round(total_kwh, 2),
            "daily_cost_rs": round(total_cost, 2),
            "max_occupied_error_c": round(max_err, 2),
        }
