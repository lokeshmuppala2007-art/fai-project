"""
Module IX (General Model of Learning Agents) - Tabular Q-Learning (Off-Policy RL).

Implements:
  (a) Syllabus Module IX: Introduction to Reinforcement Learning (Q-Learning with epsilon-greedy
      exploration + decay, TD target r + gamma * max_a' Q(s', a'), learning curve & policy heatmap).
  (b) Plain idea: Q-learning learns action-value estimates Q(s, a) directly from trial-and-error
      environment rewards without needing a transition model, converging to the optimal policy
      even while following an exploratory epsilon-greedy policy.
  (c) Complexity: O(episodes * horizon) training time; O(|S| * |A|) Q-table memory.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from homeai.m09_learning.thermostat_env import ThermostatEnv


class QLearningAgent:
    """Tabular off-policy Q-Learning agent for ThermostatEnv."""

    def __init__(
        self,
        *,
        alpha: float = 0.15,
        gamma: float = 0.92,
        epsilon_start: float = 0.6,
        epsilon_min: float = 0.03,
        epsilon_decay: float = 0.992,
        seed: int = 42,
    ) -> None:
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.q_table: dict[tuple[int, int, int, int], np.ndarray] = {}
        self.episode_rewards: list[float] = []

    def _get_q(self, state: tuple[int, int, int, int]) -> np.ndarray:
        if state not in self.q_table:
            self.q_table[state] = np.zeros(3, dtype=float)
        return self.q_table[state]

    def select_action(self, state: tuple[int, int, int, int], epsilon: float = 0.0) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(0, 3))
        q_vals = self._get_q(state)
        return int(np.argmax(q_vals))

    def train(self, env: ThermostatEnv | None = None, episodes: int = 600) -> QLearningAgent:
        env = env or ThermostatEnv(seed=self.seed)
        self.rng = np.random.default_rng(self.seed)
        self.q_table.clear()
        self.episode_rewards = []
        eps = self.epsilon_start

        for ep in range(episodes):
            state = env.reset(seed=self.seed + ep)
            ep_reward = 0.0
            done = False
            while not done:
                action = self.select_action(state, epsilon=eps)
                next_state, reward, done, _ = env.step(action)
                ep_reward += reward

                q_s = self._get_q(state)
                q_next = 0.0 if done else float(np.max(self._get_q(next_state)))
                td_target = reward + self.gamma * q_next
                q_s[action] += self.alpha * (td_target - float(q_s[action]))
                state = next_state

            self.episode_rewards.append(round(ep_reward, 3))
            eps = max(self.epsilon_min, eps * self.epsilon_decay)
        return self

    def policy_heatmap_matrix(self, occupied: int = 1, outdoor_bin: int = 1) -> np.ndarray:
        """Return 5x4 matrix (indoor_temp_bin x hour_block) of greedy learned actions."""
        mat = np.zeros((5, 4), dtype=int)
        for t_in in range(5):
            for hb in range(4):
                mat[t_in, hb] = self.select_action((t_in, outdoor_bin, hb, occupied), epsilon=0.0)
        return mat
