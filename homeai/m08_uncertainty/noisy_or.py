"""
Module VIII (Uncertainty in AI) - Efficient Representation of Conditional Distributions.

Implements:
  (a) Syllabus Module VIII: Efficient Representation of Conditional Distributions (Noisy-OR,
      Deterministic nodes, and Discretized Linear-Gaussian continuous temperature nodes).
  (b) Plain idea: Instead of filling an exponential 2^k CPT for a node with k causes (such as
      Alarm given Fire, GasLeak, Intrusion), Noisy-OR assumes independent failure ("inhibition")
      probabilities q_i, needing only k+1 parameters. Deterministic and discretized Gaussian
      nodes represent exact formulas and continuous sensor variables cleanly.
  (c) Complexity: Noisy-OR uses O(k) parameters instead of O(2^k); expansion to CPT is O(2^k).
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Callable

import numpy as np


class NoisyORModel:
    """Noisy-OR distribution P(Effect=True | causes) = 1 - (1 - leak) * prod_{c=True} q_c."""

    def __init__(
        self,
        node: str,
        causes: list[str],
        inhibition_probs: dict[str, float],
        leak_prob: float = 0.01,
    ) -> None:
        self.node = node
        self.causes = list(causes)
        self.inhibition_probs = dict(inhibition_probs)
        self.leak_prob = leak_prob

    def prob_true(self, parent_assignment: dict[str, bool]) -> float:
        p_false = 1.0 - self.leak_prob
        for c in self.causes:
            if parent_assignment.get(c, False):
                p_false *= self.inhibition_probs[c]
        return float(max(0.0, min(1.0, 1.0 - p_false)))

    def expand_to_cpt_dict(self) -> dict[tuple[bool, ...], dict[bool, float]]:
        table: dict[tuple[bool, ...], dict[bool, float]] = {}
        for combo in itertools.product([False, True], repeat=len(self.causes)):
            assign = dict(zip(self.causes, combo))
            pt = self.prob_true(assign)
            table[combo] = {True: round(pt, 8), False: round(1.0 - pt, 8)}
        return table

    def parameter_count(self) -> int:
        # k inhibition parameters + 1 leak parameter
        return len(self.causes) + 1

    def full_cpt_parameter_count(self) -> int:
        return 2 ** len(self.causes)


def deterministic_cpt_dict(
    parents: list[str],
    parent_states: dict[str, list[Any]],
    states: list[Any],
    fn: Callable[[dict[str, Any]], Any],
) -> dict[tuple[Any, ...], dict[Any, float]]:
    """Build a deterministic 0/1 CPT dict from `fn(parent_assignment) -> child_state`."""
    table: dict[tuple[Any, ...], dict[Any, float]] = {}
    for combo in itertools.product(*(parent_states[p] for p in parents)):
        assign = dict(zip(parents, combo))
        target = fn(assign)
        table[combo] = {s: (1.0 if s == target else 0.0) for s in states}
    return table


def linear_gaussian_discretized_cpt(
    parents: list[str],
    parent_states: dict[str, list[Any]],
    bins: list[tuple[str, float, float]],
    mean_fn: Callable[[dict[str, Any]], float],
    std: float,
) -> dict[tuple[Any, ...], dict[str, float]]:
    """Discretize a linear-Gaussian conditional P(Y | Parents) ~ N(mean_fn(Parents), std^2) over bins."""
    def norm_cdf(x: float, mu: float, sigma: float) -> float:
        return 0.5 * (1.0 + math.erf((x - mu) / (sigma * math.sqrt(2.0))))

    table: dict[tuple[Any, ...], dict[str, float]] = {}
    for combo in itertools.product(*(parent_states[p] for p in parents)):
        assign = dict(zip(parents, combo))
        mu = float(mean_fn(assign))
        probs: dict[str, float] = {}
        for label, lo, hi in bins:
            cdf_hi = 1.0 if math.isinf(hi) else norm_cdf(hi, mu, std)
            cdf_lo = 0.0 if math.isinf(lo) else norm_cdf(lo, mu, std)
            probs[label] = max(0.0, cdf_hi - cdf_lo)
        s = sum(probs.values())
        table[combo] = {k: v / s for k, v in probs.items()}
    return table
