"""
Module VIII (Uncertainty in AI) - Exact Inference by Variable Elimination.

Implements:
  (a) Syllabus Module VIII: Exact Inference in Bayesian Networks (Variable Elimination:
      Factor product, sum-out marginalization, normalization, min-fill elimination ordering).
  (b) Plain idea: Instead of recomputing repeated sub-sums as Enumeration does, Variable
      Elimination caches intermediate factor arrays, restricts observed evidence, and multiplies
      only factors mentioning each hidden variable before summing it out—matching Enumeration
      exactly while running exponentially faster on sparse networks.
  (c) Complexity: Exponential only in treewidth of the moralized graph (linear on polytrees).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from homeai.m08_uncertainty.bayes_net import BayesNet


class Factor:
    """Discrete probability factor over an ordered list of variables, backed by NumPy ndarray."""

    def __init__(
        self,
        variables: list[str],
        states_map: dict[str, list[Any]],
        values: np.ndarray,
    ) -> None:
        self.variables = list(variables)
        self.states_map = {v: list(states_map[v]) for v in self.variables}
        self.values = np.array(values, dtype=float)

    @classmethod
    def from_node(cls, bn: BayesNet, node_name: str, evidence: dict[str, Any]) -> Factor:
        node = bn.nodes[node_name]
        scope = list(node.parents) + [node_name]
        shape = tuple(len(bn.nodes[v].states) for v in scope)
        arr = node.cpt.matrix.reshape(shape)
        states_map = {v: bn.nodes[v].states for v in scope}

        # Restrict any variable present in `evidence`
        slices: list[Any] = []
        kept_vars: list[str] = []
        for v in scope:
            if v in evidence:
                idx = bn.nodes[v].states.index(evidence[v])
                slices.append(idx)
            else:
                slices.append(slice(None))
                kept_vars.append(v)

        restricted = np.array(arr[tuple(slices)], dtype=float)
        return cls(kept_vars, {v: states_map[v] for v in kept_vars}, restricted)

    def pointwise_product(self, other: Factor) -> Factor:
        """Multiply two factors using aligned NumPy broadcasting."""
        if not self.variables:
            return Factor(other.variables, other.states_map, float(self.values) * other.values)
        if not other.variables:
            return Factor(self.variables, self.states_map, self.values * float(other.values))

        merged_vars = list(self.variables)
        for v in other.variables:
            if v not in merged_vars:
                merged_vars.append(v)
        states_map = {**self.states_map, **other.states_map}

        idx_map = {v: i for i, v in enumerate(merged_vars)}
        shape_a = [1] * len(merged_vars)
        order_a = []
        for ax, v in enumerate(self.variables):
            shape_a[idx_map[v]] = self.values.shape[ax]
            order_a.append(idx_map[v])

        shape_b = [1] * len(merged_vars)
        order_b = []
        for ax, v in enumerate(other.variables):
            shape_b[idx_map[v]] = other.values.shape[ax]
            order_b.append(idx_map[v])

        # Align axes of self and other into merged_vars order
        perm_a = sorted(range(len(self.variables)), key=lambda i: idx_map[self.variables[i]])
        a_aligned = np.transpose(self.values, perm_a).reshape(shape_a)

        perm_b = sorted(range(len(other.variables)), key=lambda i: idx_map[other.variables[i]])
        b_aligned = np.transpose(other.values, perm_b).reshape(shape_b)

        return Factor(merged_vars, states_map, a_aligned * b_aligned)

    def sum_out(self, var: str) -> Factor:
        if var not in self.variables:
            return self
        axis = self.variables.index(var)
        new_vars = [v for v in self.variables if v != var]
        new_states = {v: self.states_map[v] for v in new_vars}
        new_vals = self.values.sum(axis=axis)
        return Factor(new_vars, new_states, new_vals)

    def to_normalized_dict(self, query_var: str) -> dict[Any, float]:
        assert self.variables == [query_var]
        arr = np.maximum(0.0, self.values)
        total = float(arr.sum())
        if total <= 0.0:
            u = 1.0 / len(arr)
            return {s: u for s in self.states_map[query_var]}
        norm = arr / total
        return {s: float(norm[i]) for i, s in enumerate(self.states_map[query_var])}


def _relevant_ancestors(bn: BayesNet, targets: set[str]) -> set[str]:
    """Prune barren leaf nodes irrelevant to query + evidence."""
    kept = set(targets)
    stack = list(targets)
    while stack:
        cur = stack.pop()
        for p in bn.nodes[cur].parents:
            if p not in kept:
                kept.add(p)
                stack.append(p)
    return kept


def _min_fill_order(hidden: list[str], factors: list[Factor]) -> list[str]:
    """Choose elimination order greedily minimizing factor-scope fill-in."""
    remaining = set(hidden)
    scopes = [set(f.variables) for f in factors]
    order: list[str] = []
    while remaining:
        best_v = min(
            remaining,
            key=lambda v: len(set().union(*(sc for sc in scopes if v in sc)) - {v}),
        )
        order.append(best_v)
        merged = set().union(*(sc for sc in scopes if best_v in sc)) - {best_v}
        scopes = [sc for sc in scopes if best_v not in sc] + ([merged] if merged else [])
        remaining.remove(best_v)
    return order


def variable_elimination_ask(
    bn: BayesNet,
    query_var: str,
    evidence: dict[str, Any],
    *,
    order_strategy: str = "min_fill",
) -> dict[Any, float]:
    """AIMA ELIMINATION-ASK: exact inference via Variable Elimination."""
    if query_var in evidence:
        return {s: (1.0 if s == evidence[query_var] else 0.0) for s in bn.nodes[query_var].states}

    relevant = _relevant_ancestors(bn, {query_var} | set(evidence.keys()))
    factors = [Factor.from_node(bn, name, evidence) for name in bn.topo_order if name in relevant]
    hidden = [name for name in bn.topo_order if name in relevant and name != query_var and name not in evidence]

    if order_strategy == "min_fill":
        elim_order = _min_fill_order(hidden, factors)
    else:
        elim_order = list(reversed(hidden))

    for var in elim_order:
        with_var = [f for f in factors if var in f.variables]
        without_var = [f for f in factors if var not in f.variables]
        if with_var:
            prod = with_var[0]
            for f in with_var[1:]:
                prod = prod.pointwise_product(f)
            summed = prod.sum_out(var)
            without_var.append(summed)
        factors = without_var

    result_factor = factors[0]
    for f in factors[1:]:
        result_factor = result_factor.pointwise_product(f)

    return result_factor.to_normalized_dict(query_var)
