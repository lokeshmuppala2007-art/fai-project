"""
Module IX (General Model of Learning Agents) - Tabular SARSA (On-Policy RL).

Implements:
  (a) Syllabus Module IX: Introduction to Reinforcement Learning (on-policy SARSA update:
      Q(s,a) <- Q(s,a) + alpha * (r + gamma * Q(s', a') - Q(s,a))).
  (b) Plain idea: Unlike Q-learning (which backs up the greedy max over next actions), SARSA
      updates using the actual next action a' chosen by its exploration policy, yielding safer
      on-policy behavior during learning.
  (c) Complexity: O(episodes * horizon) time; O(|S| * |A|) space.
"""

from __future__ import annotations

import numpy as np

from homeai.m09_learning.thermostat_env import ThermostatEnv


class SARSAAgent:
    """Tabular on-policy SARSA agent for ThermostatEnv."""

    def __init__(
        self,
        *,
        alpha: float = 0.15,
        gamma: float = 0.92,
        epsilon_start: float = 0.5,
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
        return int(np.argmax(self._get_q(state)))

    def train(self, env: ThermostatEnv | None = None, episodes: int = 600) -> SARSAAgent:
        env = env or ThermostatEnv(seed=self.seed)
        self.rng = np.random.default_rng(self.seed)
        self.q_table.clear()
        self.episode_rewards = []
        eps = self.epsilon_start

        for ep in range(episodes):
            state = env.reset(seed=self.seed + ep)
            action = self.select_action(state, epsilon=eps)
            ep_reward = 0.0
            done = False
            while not done:
                next_state, reward, done, _ = env.step(action)
                ep_reward += reward
                next_action = self.select_action(next_state, epsilon=eps)
                q_s = self._get_q(state)
                q_next = 0.0 if done else float(self._get_q(next_state)[next_action])
                q_s[action] += self.alpha * (reward + self.gamma * q_next - float(q_s[action]))
                state, action = next_state, next_action

            self.episode_rewards.append(round(ep_reward, 3))
            eps = max(self.epsilon_min, eps * self.epsilon_decay)
        return self
