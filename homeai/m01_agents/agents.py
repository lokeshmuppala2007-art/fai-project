"""
Module I (Introduction to AI) - Five Intelligent Agent Architectures.

Implements:
  (a) Syllabus Module I: Intelligent Agents and their types (Simple Reflex, Model-Based Reflex,
      Goal-Based, Utility-Based, and Learning Agent).
  (b) Plain idea: Each agent class shares a single `act(percept)` interface and controls the same
      smart-home thermostat and lighting scenario. Simple reflex reacts only to the current percept,
      model-based tracks internal state, goal-based pursues explicit targets, utility-based balances
      comfort vs. tariff cost vs. safety risk, and learning-based adapts from critic rewards.
  (c) Time/Space complexity per tick: O(|rooms| + |actions|) time and O(|rooms|) state memory.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from typing import Any

import numpy as np

from homeai.core.types import CandidateAction, Percept
from homeai.simulator.world import SmartHomeSimulator


class BaseHomeAgent(ABC):
    """Common interface for all five AIMA agent architectures."""

    name: str = "BaseAgent"
    agent_type: str = "base"

    def reset(self) -> None:
        """Reset any internal memory before a new episode."""

    @abstractmethod
    def act(self, percept: Percept) -> list[CandidateAction]:
        """Select candidate device actions given the latest Percept."""


class SimpleReflexAgent(BaseHomeAgent):
    """Condition-action rules based strictly on the immediate percept."""

    name = "Simple Reflex Agent"
    agent_type = "simple_reflex"

    def act(self, percept: Percept) -> list[CandidateAction]:
        actions: list[CandidateAction] = []
        living = percept.room_sensors["Living Room"]
        ac_state = percept.device_states["ac_living"]["state"]
        light_state = percept.device_states["light_living"]["state"]

        # Rule 1: If motion and dark -> turn light on, else turn off
        if living["motion"] and living["lux"] < 150.0:
            if light_state != "on":
                actions.append(
                    CandidateAction(
                        "light_living",
                        "turn_on",
                        source_module="Module I (SimpleReflex)",
                        reason="Condition: motion=True and lux<150 -> turn light on.",
                    )
                )
        elif not living["motion"] and light_state == "on":
            actions.append(
                CandidateAction(
                    "light_living",
                    "turn_off",
                    source_module="Module I (SimpleReflex)",
                    reason="Condition: motion=False -> turn light off.",
                )
            )

        # Rule 2: If living temp > 25.5 C -> AC cool to 23 C; if < 22 C -> AC off
        if living["temp_c"] > 25.5:
            actions.append(
                CandidateAction(
                    "ac_living",
                    "set_temp",
                    {"setpoint_c": 23.0, "mode": "cool"},
                    source_module="Module I (SimpleReflex)",
                    reason=f"Condition: temp={living['temp_c']}C > 25.5C -> cool to 23C.",
                )
            )
        elif living["temp_c"] < 22.0 and ac_state == "on":
            actions.append(
                CandidateAction(
                    "ac_living",
                    "turn_off",
                    source_module="Module I (SimpleReflex)",
                    reason=f"Condition: temp={living['temp_c']}C < 22.0C -> turn AC off.",
                )
            )

        # Rule 3: Gas hazard safety reflex
        kitchen = percept.room_sensors["Kitchen"]
        if kitchen["gas_level"] > 0.4 and percept.device_states["oven_stove"]["state"] == "on":
            actions.append(
                CandidateAction(
                    "oven_stove",
                    "turn_off",
                    source_module="Module I (SimpleReflex)",
                    reason="Emergency reflex: high gas level -> shut off stove.",
                )
            )
        return actions


class ModelBasedReflexAgent(BaseHomeAgent):
    """Maintains internal state (last motion ticks, inferred occupancy, temp trend)."""

    name = "Model-Based Reflex Agent"
    agent_type = "model_based_reflex"

    def __init__(self, occupancy_hold_ticks: int = 6) -> None:
        self.occupancy_hold_ticks = occupancy_hold_ticks
        self.ticks_since_motion: dict[str, int] = {}
        self.temp_history: deque[float] = deque(maxlen=4)

    def reset(self) -> None:
        self.ticks_since_motion.clear()
        self.temp_history.clear()

    def act(self, percept: Percept) -> list[CandidateAction]:
        actions: list[CandidateAction] = []
        living = percept.room_sensors["Living Room"]
        self.temp_history.append(float(living["temp_c"]))

        # Update internal occupancy belief for each room with hysteresis
        for room, s in percept.room_sensors.items():
            if s["motion"]:
                self.ticks_since_motion[room] = 0
            else:
                self.ticks_since_motion[room] = self.ticks_since_motion.get(room, 999) + 1

        living_believed_occupied = self.ticks_since_motion.get("Living Room", 999) <= self.occupancy_hold_ticks
        any_believed_home = any(
            t <= self.occupancy_hold_ticks * 2 for t in self.ticks_since_motion.values()
        ) or (22 <= percept.hour or percept.hour < 6)

        light_state = percept.device_states["light_living"]["state"]
        ac_state = percept.device_states["ac_living"]["state"]

        if living_believed_occupied and living["lux"] < 150.0 and not (23 <= percept.hour or percept.hour < 5):
            if light_state != "on":
                actions.append(
                    CandidateAction(
                        "light_living",
                        "turn_on",
                        source_module="Module I (ModelBased)",
                        reason="Internal model predicts Living Room occupied and dark.",
                    )
                )
        elif not living_believed_occupied and light_state == "on":
            actions.append(
                CandidateAction(
                    "light_living",
                    "turn_off",
                    source_module="Module I (ModelBased)",
                    reason="No motion for >30 min -> room inferred empty -> turn light off.",
                )
            )

        # Hysteresis thermostat control using occupancy belief
        if any_believed_home and living["temp_c"] > 25.0:
            if ac_state != "on":
                actions.append(
                    CandidateAction(
                        "ac_living",
                        "set_temp",
                        {"setpoint_c": 23.5, "mode": "cool"},
                        source_module="Module I (ModelBased)",
                        reason="Home believed occupied & warm -> turn AC to 23.5C.",
                    )
                )
        elif (not any_believed_home or living["temp_c"] < 22.8) and ac_state == "on":
            actions.append(
                CandidateAction(
                    "ac_living",
                    "turn_off",
                    source_module="Module I (ModelBased)",
                    reason="Home empty or cooled below 22.8C -> turn AC off.",
                )
            )
        return actions


class GoalBasedAgent(BaseHomeAgent):
    """Formulates explicit state goals (sleep_ready, energy_saving, comfort) and acts to achieve them."""

    name = "Goal-Based Agent"
    agent_type = "goal_based"

    def __init__(self, target_temp_c: float = 23.5) -> None:
        self.target_temp_c = target_temp_c
        self.current_goal: str = "comfort"

    def reset(self) -> None:
        self.current_goal = "comfort"

    def select_goal(self, percept: Percept) -> str:
        any_motion = any(s["motion"] for s in percept.room_sensors.values())
        if percept.hour >= 22 or percept.hour < 6:
            return "sleep_ready"
        if not any_motion and 9 <= percept.hour <= 17:
            return "energy_saving"
        return "comfort"

    def act(self, percept: Percept) -> list[CandidateAction]:
        self.current_goal = self.select_goal(percept)
        actions: list[CandidateAction] = []
        living = percept.room_sensors["Living Room"]
        devs = percept.device_states

        if self.current_goal == "sleep_ready":
            if devs["light_living"]["state"] == "on":
                actions.append(
                    CandidateAction("light_living", "turn_off", source_module="Module I (GoalBased)", reason="Goal=sleep_ready: turn off living light.")
                )
            if devs["blinds_living"]["state"] == "open":
                actions.append(
                    CandidateAction("blinds_living", "close", source_module="Module I (GoalBased)", reason="Goal=sleep_ready: close living blinds.")
                )
            if living["temp_c"] > 25.5:
                actions.append(
                    CandidateAction("ac_living", "set_temp", {"setpoint_c": 24.5, "mode": "cool"}, source_module="Module I (GoalBased)", reason="Goal=sleep_ready: maintain night setpoint 24.5C.")
                )
            elif devs["ac_living"]["state"] == "on" and living["temp_c"] <= 24.0:
                actions.append(
                    CandidateAction("ac_living", "turn_off", source_module="Module I (GoalBased)", reason="Goal=sleep_ready: night comfort target achieved.")
                )

        elif self.current_goal == "energy_saving":
            if devs["light_living"]["state"] == "on":
                actions.append(
                    CandidateAction("light_living", "turn_off", source_module="Module I (GoalBased)", reason="Goal=energy_saving: extinguish unused lights.")
                )
            if devs["ac_living"]["state"] == "on":
                actions.append(
                    CandidateAction("ac_living", "turn_off", source_module="Module I (GoalBased)", reason="Goal=energy_saving: turn AC off while unoccupied.")
                )

        else:  # comfort
            if living["motion"] and living["lux"] < 150.0 and devs["light_living"]["state"] != "on":
                actions.append(
                    CandidateAction("light_living", "turn_on", source_module="Module I (GoalBased)", reason="Goal=comfort: illuminate occupied room.")
                )
            elif not living["motion"] and devs["light_living"]["state"] == "on":
                actions.append(
                    CandidateAction("light_living", "turn_off", source_module="Module I (GoalBased)", reason="Goal=comfort: turn off unoccupied room light.")
                )
            if living["temp_c"] > self.target_temp_c + 1.0:
                actions.append(
                    CandidateAction("ac_living", "set_temp", {"setpoint_c": self.target_temp_c, "mode": "cool"}, source_module="Module I (GoalBased)", reason=f"Goal=comfort: reach {self.target_temp_c}C.")
                )
            elif living["temp_c"] <= self.target_temp_c - 0.5 and devs["ac_living"]["state"] == "on":
                actions.append(
                    CandidateAction("ac_living", "turn_off", source_module="Module I (GoalBased)", reason="Goal=comfort: setpoint reached.")
                )
        return actions


class UtilityBasedAgent(BaseHomeAgent):
    """Maximizes expected utility U = comfort - cost_weight * energy_cost - risk_penalty."""

    name = "Utility-Based Agent"
    agent_type = "utility_based"

    def __init__(
        self,
        preferred_temp_c: float = 23.0,
        comfort_weight: float = 3.8,
        cost_weight: float = 0.45,
    ) -> None:
        self.preferred_temp_c = preferred_temp_c
        self.comfort_weight = comfort_weight
        self.cost_weight = cost_weight
        self.ticks_since_motion = 10

    def reset(self) -> None:
        self.ticks_since_motion = 10

    def _estimate_utility(
        self,
        *,
        temp_c: float,
        occupied: bool,
        tariff_rate: float,
        ac_mode: str,
        fan_on: bool,
        gas_high: bool,
    ) -> float:
        # Predicted next temp delta over one 5-min step
        next_temp = temp_c
        power_kw = 0.0
        if ac_mode == "cool_23":
            next_temp = temp_c - 0.45
            power_kw += 1.5
        elif ac_mode == "cool_25":
            next_temp = temp_c - 0.25 if temp_c > 25.0 else temp_c
            power_kw += 1.1 if temp_c > 25.0 else 0.0
        if fan_on:
            next_temp -= 0.12
            power_kw += 0.055

        energy_cost = power_kw * (5.0 / 60.0) * tariff_rate
        comfort_penalty = max(0.0, abs(next_temp - self.preferred_temp_c) - 0.8) if occupied else 0.0
        risk_penalty = 20.0 if (gas_high and ac_mode != "off") else 0.0
        return -(self.comfort_weight * comfort_penalty + self.cost_weight * energy_cost + risk_penalty)

    def act(self, percept: Percept) -> list[CandidateAction]:
        living = percept.room_sensors["Living Room"]
        kitchen = percept.room_sensors["Kitchen"]
        if living["motion"]:
            self.ticks_since_motion = 0
        else:
            self.ticks_since_motion += 1

        occupied = self.ticks_since_motion <= 6 or (22 <= percept.hour or percept.hour < 6)
        gas_high = kitchen["gas_level"] > 0.4 or living["gas_level"] > 0.4

        candidates = [
            ("off", False),
            ("off", True),
            ("cool_25", False),
            ("cool_23", False),
        ]
        best_choice = candidates[0]
        best_u = float("-inf")
        for ac_mode, fan_on in candidates:
            u = self._estimate_utility(
                temp_c=float(living["temp_c"]),
                occupied=occupied,
                tariff_rate=percept.tariff_rate,
                ac_mode=ac_mode,
                fan_on=fan_on,
                gas_high=gas_high,
            )
            if u > best_u:
                best_u = u
                best_choice = (ac_mode, fan_on)

        actions: list[CandidateAction] = []
        ac_choice, fan_choice = best_choice
        if ac_choice == "off":
            if percept.device_states["ac_living"]["state"] == "on":
                actions.append(
                    CandidateAction("ac_living", "turn_off", source_module="Module I (UtilityBased)", reason=f"Utility={best_u:.3f}: AC off saves Rs.{percept.tariff_rate}/kWh tariff.")
                )
        else:
            sp = 23.0 if ac_choice == "cool_23" else 25.0
            actions.append(
                CandidateAction("ac_living", "set_temp", {"setpoint_c": sp, "mode": "cool"}, source_module="Module I (UtilityBased)", reason=f"Utility={best_u:.3f}: AC setpoint {sp}C maximizes comfort-cost utility.")
            )

        if fan_choice and percept.device_states["fan_bed1"]["state"] != "on":
            actions.append(
                CandidateAction("fan_bed1", "turn_on", source_module="Module I (UtilityBased)", reason="Low-watt fan improves comfort cheaply.")
            )
        elif not fan_choice and percept.device_states["fan_bed1"]["state"] == "on":
            actions.append(
                CandidateAction("fan_bed1", "turn_off", source_module="Module I (UtilityBased)", reason="Turn off fan when unnecessary.")
            )

        # Light control with utility
        if occupied and living["lux"] < 150.0 and not (23 <= percept.hour or percept.hour < 5):
            if percept.device_states["light_living"]["state"] != "on":
                actions.append(CandidateAction("light_living", "dim", {"brightness": 65}, source_module="Module I (UtilityBased)", reason="Dimmed light balances visual comfort and power."))
        elif percept.device_states["light_living"]["state"] == "on":
            actions.append(CandidateAction("light_living", "turn_off", source_module="Module I (UtilityBased)", reason="No visual utility -> turn light off."))

        return actions


class LearningAgent(BaseHomeAgent):
    """General Learning Agent (Performance Element + Critic + Learning Element + Problem Generator).

    In Phase 1, uses an online tabular Q-value performance element updated by the critic;
    in Phase 7 (Module IX), supports plugging in the trained Q-learning / Decision Tree / k-NN policy.
    """

    name = "Learning Agent"
    agent_type = "learning"

    def __init__(self, seed: int = 42, epsilon: float = 0.08, alpha: float = 0.25, gamma: float = 0.9) -> None:
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        self.q_table: dict[tuple[int, int, int], np.ndarray] = {}
        self.last_state: tuple[int, int, int] | None = None
        self.last_action_idx: int | None = None
        self.external_policy: Any = None
        self.critic_history: list[float] = []

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.last_state = None
        self.last_action_idx = None
        self.critic_history.clear()

    def attach_learned_policy(self, policy_fn: Any) -> None:
        """Attach a trained Module IX policy (e.g. Q-learning / Decision Tree)."""
        self.external_policy = policy_fn

    @staticmethod
    def _discretize_state(percept: Percept) -> tuple[int, int, int]:
        temp = percept.room_sensors["Living Room"]["temp_c"]
        temp_bin = 0 if temp < 22.5 else (1 if temp <= 24.8 else 2)
        tariff_bin = {"off_peak": 0, "normal": 1, "peak": 2}.get(percept.tariff_band, 1)
        occ_bin = 1 if any(s["motion"] for s in percept.room_sensors.values()) or (percept.hour >= 22 or percept.hour < 6) else 0
        return (temp_bin, tariff_bin, occ_bin)

    def critic_update(self, reward: float, next_percept: Percept) -> None:
        """Critic evaluates performance and updates the learning element."""
        self.critic_history.append(reward)
        if self.last_state is None or self.last_action_idx is None:
            return
        next_s = self._discretize_state(next_percept)
        if self.last_state not in self.q_table:
            self.q_table[self.last_state] = np.zeros(3, dtype=float)
        if next_s not in self.q_table:
            self.q_table[next_s] = np.zeros(3, dtype=float)
        td_target = reward + self.gamma * float(np.max(self.q_table[next_s]))
        td_error = td_target - float(self.q_table[self.last_state][self.last_action_idx])
        self.q_table[self.last_state][self.last_action_idx] += self.alpha * td_error

    def act(self, percept: Percept) -> list[CandidateAction]:
        if self.external_policy is not None:
            return list(self.external_policy(percept))

        state = self._discretize_state(percept)
        if state not in self.q_table:
            # Sensible prior initialization: [off, eco_24.5, cool_23.0]
            self.q_table[state] = np.array([0.0, 0.1 if state[0] == 2 else -0.2, 0.2 if (state[0] == 2 and state[2] == 1) else -0.5])

        # Problem generator: epsilon-greedy exploration
        if self.rng.random() < self.epsilon:
            action_idx = int(self.rng.integers(0, 3))
            mode_note = "Problem Generator exploration"
        else:
            action_idx = int(np.argmax(self.q_table[state]))
            mode_note = "Performance Element greedy Q-choice"

        self.last_state = state
        self.last_action_idx = action_idx

        actions: list[CandidateAction] = []
        if action_idx == 0:
            if percept.device_states["ac_living"]["state"] == "on":
                actions.append(CandidateAction("ac_living", "turn_off", source_module="Module I/IX (LearningAgent)", reason=f"{mode_note}: turn AC off."))
        elif action_idx == 1:
            actions.append(CandidateAction("ac_living", "set_temp", {"setpoint_c": 24.5, "mode": "cool"}, source_module="Module I/IX (LearningAgent)", reason=f"{mode_note}: eco setpoint 24.5C."))
        else:
            actions.append(CandidateAction("ac_living", "set_temp", {"setpoint_c": 23.0, "mode": "cool"}, source_module="Module I/IX (LearningAgent)", reason=f"{mode_note}: comfort setpoint 23.0C."))

        living = percept.room_sensors["Living Room"]
        if living["motion"] and living["lux"] < 150.0 and not (23 <= percept.hour or percept.hour < 5):
            if percept.device_states["light_living"]["state"] != "on":
                actions.append(CandidateAction("light_living", "dim", {"brightness": 70}, source_module="Module I/IX (LearningAgent)", reason="Occupied & dark -> dimmed light."))
        elif not living["motion"] and percept.device_states["light_living"]["state"] == "on":
            actions.append(CandidateAction("light_living", "turn_off", source_module="Module I/IX (LearningAgent)", reason="Empty room -> light off."))
        return actions


def compare_agents(seed: int = 42, days: int = 3) -> list[dict[str, Any]]:
    """Run all five agent types on the exact same smart-home scenario and return comparison metrics."""
    agents: list[BaseHomeAgent] = [
        SimpleReflexAgent(),
        ModelBasedReflexAgent(),
        GoalBasedAgent(),
        UtilityBasedAgent(),
        LearningAgent(seed=seed),
    ]
    ticks = days * 24 * 12
    results: list[dict[str, Any]] = []

    for agent in agents:
        sim = SmartHomeSimulator(seed=seed, enable_random_hazards=False, sensor_failure_prob=0.01)
        percept = sim.reset(seed=seed)
        agent.reset()
        total_reward = 0.0
        for _ in range(ticks):
            actions = agent.act(percept)
            next_percept, reward, _, _ = sim.step(actions)
            total_reward += reward
            if isinstance(agent, LearningAgent):
                agent.critic_update(reward, next_percept)
            percept = next_percept

        gt = sim.get_ground_truth()
        avg_disc_per_tick = sim.total_discomfort_penalty / max(1, ticks)
        comfort_score = round(max(0.0, min(100.0, 100.0 - avg_disc_per_tick * 35.0)), 2)
        results.append(
            {
                "Agent": agent.name,
                "Type": agent.agent_type,
                "Energy (kWh)": gt["cumulative_energy_kwh"],
                "Energy Cost (Rs.)": gt["cumulative_cost_rs"],
                "Discomfort Penalty": round(sim.total_discomfort_penalty, 2),
                "Comfort Score (/100)": comfort_score,
                "Safety Violations": gt["safety_violations"],
                "Total Reward": round(total_reward, 2),
            }
        )
    return results
