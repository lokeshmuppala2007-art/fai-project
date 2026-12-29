"""
Module VIII (Uncertainty in AI) - Exact Inference by Enumeration (ENUMERATION-ASK).

Implements:
  (a) Syllabus Module VIII: Exact Inference in Bayesian Networks (ENUMERATION-ASK).
  (b) Plain idea: Computes the posterior P(X | e) by summing the chain-rule joint product
      over all hidden (unobserved, non-query) variables in topological order, then normalizing.
      Serves as the exact mathematical reference for Variable Elimination and sampling.
  (c) Complexity: Time O(2^n) in number of variables, Space O(n) recursion depth.
"""

from __future__ import annotations

from typing import Any

from homeai.m08_uncertainty.bayes_net import BayesNet


def enumeration_ask(
    bn: BayesNet,
    query_var: str,
    evidence: dict[str, Any],
) -> dict[Any, float]:
    """AIMA ENUMERATION-ASK: exact posterior distribution P(query_var | evidence)."""
    if query_var in evidence:
        return {s: (1.0 if s == evidence[query_var] else 0.0) for s in bn.nodes[query_var].states}

    def enumerate_all(vars_left: list[str], ev: dict[str, Any]) -> float:
        if not vars_left:
            return 1.0
        y = vars_left[0]
        rest = vars_left[1:]
        node = bn.nodes[y]
        if y in ev:
            return node.cpt.prob(ev[y], ev) * enumerate_all(rest, ev)
        total = 0.0
        for val in node.states:
            ext = dict(ev)
            ext[y] = val
            total += node.cpt.prob(val, ext) * enumerate_all(rest, ext)
        return total

    dist: dict[Any, float] = {}
    for val in bn.nodes[query_var].states:
        ext = dict(evidence)
        ext[query_var] = val
        dist[val] = enumerate_all(bn.topo_order, ext)

    total_mass = sum(dist.values())
    if total_mass <= 0.0:
        uniform = 1.0 / len(dist)
        return {k: uniform for k in dist}
    return {k: v / total_mass for k, v in dist.items()}
