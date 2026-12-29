"""
Module VIII (Uncertainty in AI) - D-Separation & Numeric Independence Cross-Check.

Implements:
  (a) Syllabus Module VIII: Semantics of Bayesian Networks (d-separation via Bayes-Ball
      active-trail reachability and numerical cross-checking against the joint distribution).
  (b) Plain idea: Two variables X and Y are d-separated given evidence Z iff no active undirected
      path connects X to Y. Chains (A->B->C) and forks (A<-B->C) are blocked when B is in Z,
      while colliders (A->B<-C) are blocked UNLESS B or one of its descendants is in Z.
  (c) Complexity: O(|V| + |E|) graph traversal via Bayes-Ball BFS.
"""

from __future__ import annotations

from collections import deque
import itertools
from typing import Any

import numpy as np

from homeai.m08_uncertainty.bayes_net import BayesNet


def is_d_separated(bn: BayesNet, x: str, y: str, evidence: set[str] | list[str]) -> bool:
    """Return True iff `x` and `y` are d-separated given `evidence` using the Bayes-Ball algorithm."""
    z = set(evidence)
    if x in z or y in z:
        return True
    if x == y:
        return False

    # Precompute ancestors of evidence Z (for collider activation!)
    ancestors_of_z: set[str] = set()
    q_anc = deque(z)
    while q_anc:
        cur = q_anc.popleft()
        for p in bn.nodes[cur].parents:
            if p not in ancestors_of_z:
                ancestors_of_z.add(p)
                q_anc.append(p)
    activated_colliders = z | ancestors_of_z

    # State: (node, direction) where direction in {"up", "down"}
    # "up": arrived at node from a child; "down": arrived at node from a parent.
    visited: set[tuple[str, str]] = set()
    queue: deque[tuple[str, str]] = deque([(x, "up"), (x, "down")])

    while queue:
        node, direction = queue.popleft()
        if (node, direction) in visited:
            continue
        visited.add((node, direction))

        if node == y:
            return False  # Found an active trail -> NOT d-separated

        if direction == "up":
            if node not in z:
                # Can pass up to parents (chain) and down to other children (fork)
                for p in bn.nodes[node].parents:
                    queue.append((p, "up"))
                for ch in bn.nodes[node].children:
                    queue.append((ch, "down"))
        else:  # direction == "down" (came from a parent)
            if node not in z:
                # Chain continuation down to children
                for ch in bn.nodes[node].children:
                    queue.append((ch, "down"))
            if node in activated_colliders:
                # Collider opened! Can bounce up to other parents
                for p in bn.nodes[node].parents:
                    queue.append((p, "up"))

    return True


def is_numerically_independent(
    bn: BayesNet,
    x: str,
    y: str,
    evidence: dict[str, Any],
    tol: float = 1e-7,
) -> bool:
    """Numerically verify P(X, Y | E=e) == P(X | E=e) * P(Y | E=e) over the full joint."""
    other_vars = [v for v in bn.topo_order if v not in evidence and v not in {x, y}]
    pxy = np.zeros((len(bn.nodes[x].states), len(bn.nodes[y].states)), dtype=float)

    for ix, vx in enumerate(bn.nodes[x].states):
        for iy, vy in enumerate(bn.nodes[y].states):
            total = 0.0
            for combo in itertools.product(*(bn.nodes[v].states for v in other_vars)):
                assign = dict(evidence)
                assign[x] = vx
                assign[y] = vy
                for var, val in zip(other_vars, combo):
                    assign[var] = val
                total += bn.joint_probability(assign)
            pxy[ix, iy] = total

    z_prob = float(pxy.sum())
    if z_prob <= 1e-12:
        return True
    pxy /= z_prob
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    return bool(np.allclose(pxy, px * py, atol=tol))
