"""
Module IX (General Model of Learning Agents) - Markov Decision Processes (MDP) & Dynamic Programming.

Implements:
  (a) Syllabus Module IX: Introduction to Reinforcement Learning (MDP formulation: states,
      actions, transition model, rewards, discount factor gamma, utility & policy).
  (b) Plain idea: An MDP models sequential decision making under uncertainty via Bellman's
      equation U(s) = R(s) + gamma * max_a sum_{s'} P(s'|s,a) U(s'). Value iteration and
      policy iteration solve small known MDPs as a theoretical reference before model-free RL.
  (c) Complexity: O(|S|^2 * |A|) per Bellman backup sweep.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class TabularMDP:
    states: list[Any]
    actions: list[Any]
    transitions: dict[tuple[Any, Any], list[tuple[float, Any]]]  # (s, a) -> [(prob, next_s), ...]
    rewards: dict[tuple[Any, Any], float]                       # (s, a) -> immediate reward
    gamma: float = 0.9


def value_iteration(mdp: TabularMDP, eps: float = 1e-4, max_iters: int = 300) -> tuple[dict[Any, float], dict[Any, Any]]:
    """Solve `mdp` via Bellman Value Iteration."""
    U = {s: 0.0 for s in mdp.states}
    for _ in range(max_iters):
        delta = 0.0
        U_next = dict(U)
        for s in mdp.states:
            best = float("-inf")
            for a in mdp.actions:
                r = mdp.rewards.get((s, a), 0.0)
                exp_u = sum(p * U[ns] for p, ns in mdp.transitions.get((s, a), [(1.0, s)]))
                best = max(best, r + mdp.gamma * exp_u)
            U_next[s] = best
            delta = max(delta, abs(U_next[s] - U[s]))
        U = U_next
        if delta < eps * (1.0 - mdp.gamma) / max(mdp.gamma, 1e-6):
            break

    policy: dict[Any, Any] = {}
    for s in mdp.states:
        policy[s] = max(
            mdp.actions,
            key=lambda a: mdp.rewards.get((s, a), 0.0)
            + mdp.gamma * sum(p * U[ns] for p, ns in mdp.transitions.get((s, a), [(1.0, s)])),
        )
    return U, policy
