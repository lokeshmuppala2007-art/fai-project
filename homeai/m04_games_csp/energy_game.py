"""
Module IV (Optimal Decisions in Games) - Adversarial Home Energy Planning Game vs. Nature.

Implements:
  (a) Syllabus Module IV: Games as search problems & Alpha-Beta Pruning for worst-case robustness.
  (b) Plain idea: Models smart-home energy management as a two-player zero-sum game where MAX
      is HomeMind choosing an appliance/HVAC strategy and MIN is "Nature" triggering worst-case
      tariff spikes, heat waves, or power limits. Solving via Alpha-Beta selects a robust minimax
      policy and compares it against an optimistic/expected-case baseline.
  (c) Complexity: O(b^m) tiny strategic game tree (b <= 4, depth = 4).
"""

from __future__ import annotations

from typing import Any

from homeai.m04_games_csp.alphabeta import alphabeta_search
from homeai.m04_games_csp.game import Game

# State: (step_idx, indoor_temp_c, tariff_multiplier, accumulated_score)
EnergyGameState = tuple[int, float, float, float]


class HomeEnergyGame(Game):
    """Two-player zero-sum game: MAX = Assistant energy action, MIN = Nature weather/tariff event."""

    MAX_ACTIONS = ("pre_cool_eco", "shift_to_offpeak", "full_comfort", "battery_discharge")
    MIN_ACTIONS = ("mild_normal", "tariff_spike", "heat_wave")

    def __init__(self, horizon_steps: int = 2) -> None:
        self.horizon_steps = horizon_steps  # number of (MAX, MIN) rounds = horizon_steps

    @property
    def initial_state(self) -> EnergyGameState:
        return (0, 24.5, 1.0, 0.0)

    def to_move(self, state: EnergyGameState) -> str:
        return "MAX" if state[0] % 2 == 0 else "MIN"

    def actions(self, state: EnergyGameState) -> list[str]:
        return list(self.MAX_ACTIONS if self.to_move(state) == "MAX" else self.MIN_ACTIONS)

    def result(self, state: EnergyGameState, action: str) -> EnergyGameState:
        step, temp, mult, score = state
        if self.to_move(state) == "MAX":
            # Store chosen action encoded in step parity? Let's keep state clean via 5-tuple!
            return (step + 1, temp, mult, score, action)  # type: ignore[return-value]
        raise RuntimeError("Use 5-tuple state")


class HomeEnergyAdversarialGame(Game):
    """Clean 5-tuple state representation for MAX (Assistant) vs MIN (Nature)."""

    MAX_ACTIONS = ("pre_cool_eco", "shift_to_offpeak", "full_comfort", "battery_backup")
    MIN_ACTIONS = ("mild_weather", "tariff_spike_2x", "heat_wave_plus5c")

    def __init__(self, rounds: int = 2) -> None:
        self.max_plies = rounds * 2

    @property
    def initial_state(self) -> tuple[int, float, str, float]:
        return (0, 24.5, "none", 0.0)

    def to_move(self, state: tuple[int, float, str, float]) -> str:
        return "MAX" if state[0] % 2 == 0 else "MIN"

    def actions(self, state: tuple[int, float, str, float]) -> list[str]:
        return list(self.MAX_ACTIONS if self.to_move(state) == "MAX" else self.MIN_ACTIONS)

    def result(self, state: tuple[int, float, str, float], action: str) -> tuple[int, float, str, float]:
        ply, temp, pending_max, score = state
        if self.to_move(state) == "MAX":
            return (ply + 1, temp, action, score)

        # Nature responds to MAX's pending action
        tariff_mult = 2.0 if action == "tariff_spike_2x" else 1.0
        outdoor_heat = 5.0 if action == "heat_wave_plus5c" else 0.5

        if pending_max == "pre_cool_eco":
            next_temp = temp - 1.2 + 0.25 * outdoor_heat
            cost = 4.5 * tariff_mult
            comfort = max(0.0, 8.0 - abs(next_temp - 23.0) * 2.0)
        elif pending_max == "shift_to_offpeak":
            next_temp = temp + 0.35 * outdoor_heat
            cost = 2.0 * (1.2 if tariff_mult > 1.0 else 1.0)
            comfort = max(0.0, 7.0 - abs(next_temp - 23.5) * 2.2)
        elif pending_max == "full_comfort":
            next_temp = 22.5 + 0.1 * outdoor_heat
            cost = 8.5 * tariff_mult
            comfort = 10.0
        else:  # battery_backup
            next_temp = temp - 0.5 + 0.2 * outdoor_heat
            cost = 3.0  # immune to grid tariff spike!
            comfort = max(0.0, 7.8 - abs(next_temp - 23.0) * 1.8)

        round_utility = round(comfort - cost, 3)
        return (ply + 1, round(next_temp, 2), "none", round(score + round_utility, 3))

    def is_terminal(self, state: tuple[int, float, str, float]) -> bool:
        return state[0] >= self.max_plies

    def utility(self, state: tuple[int, float, str, float], player: str) -> float:
        return state[3] if player == "MAX" else -state[3]


def compare_robust_vs_expected_energy_choice() -> dict[str, Any]:
    """Compare Alpha-Beta worst-case (minimax) choice against expected-case (average over Nature)."""
    game = HomeEnergyAdversarialGame(rounds=2)
    ab_res = alphabeta_search(game, game.initial_state)

    # Expected-case assuming Nature events have probs: mild=0.6, tariff_spike=0.2, heat_wave=0.2
    probs = {"mild_weather": 0.6, "tariff_spike_2x": 0.2, "heat_wave_plus5c": 0.2}
    expected_scores: dict[str, float] = {}
    for act in game.actions(game.initial_state):
        s_after_max = game.result(game.initial_state, act)
        ev = sum(
            p * game.result(s_after_max, nat)[3]
            for nat, p in probs.items()
        )
        expected_scores[act] = round(ev, 3)

    expected_best = max(expected_scores, key=lambda k: expected_scores[k])
    return {
        "robust_minimax_action": ab_res.best_action,
        "robust_worst_case_value": ab_res.value,
        "robust_action_values": ab_res.action_values,
        "expected_case_action": expected_best,
        "expected_case_values": expected_scores,
        "nodes_expanded": ab_res.nodes_expanded,
        "pruned_branches": ab_res.pruned_branches,
    }
