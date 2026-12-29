"""
Module IV (Optimal Decisions in Games & CSPs) - Constraint Satisfaction Problem (CSP) Core.

Implements:
  (a) Syllabus Module IV: Defining Constraint Satisfaction Problems (variables, finite domains,
      unary/binary/global constraints).
  (b) Plain idea: A CSP represents a scheduling or assignment task via variables with finite
      domains and explicit constraints that valid assignments must satisfy—enabling domain-independent
      propagation (AC-3) and backtracking search rather than ad-hoc nested loops.
  (c) Complexity: General CSP solving is NP-complete; binary consistency check is O(1) per constraint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class CSPResult:
    strategy: str
    solved: bool
    assignment: dict[str, Any] = field(default_factory=dict)
    assignments_tried: int = 0
    backtracks: int = 0
    ac3_revisions: int = 0
    runtime_ms: float = 0.0
    best_cost: float | None = None


class CSP:
    """Generic Constraint Satisfaction Problem with unary, binary, and global constraints."""

    def __init__(
        self,
        variables: list[str],
        domains: dict[str, list[Any]],
        neighbors: dict[str, set[str]] | None = None,
    ) -> None:
        self.variables = list(variables)
        self.domains: dict[str, list[Any]] = {v: list(domains[v]) for v in self.variables}
        self.neighbors: dict[str, set[str]] = (
            {v: set(neighbors.get(v, set())) for v in self.variables}
            if neighbors is not None
            else {v: set() for v in self.variables}
        )
        self.unary_constraints: dict[str, list[Callable[[Any], bool]]] = {v: [] for v in self.variables}
        self.binary_constraints: dict[tuple[str, str], list[Callable[[Any, Any], bool]]] = {}
        self.global_constraints: list[Callable[[dict[str, Any]], bool]] = []

    def add_unary_constraint(self, var: str, pred: Callable[[Any], bool]) -> None:
        self.unary_constraints[var].append(pred)

    def add_binary_constraint(
        self,
        u: str,
        v: str,
        pred: Callable[[Any, Any], bool],
    ) -> None:
        """Add symmetric constraint: pred(val_u, val_v) must hold."""
        self.neighbors[u].add(v)
        self.neighbors[v].add(u)
        self.binary_constraints.setdefault((u, v), []).append(pred)
        self.binary_constraints.setdefault((v, u), []).append(lambda vv, vu, p=pred: p(vu, vv))

    def add_global_constraint(self, pred: Callable[[dict[str, Any]], bool]) -> None:
        """Global constraint checked on partial or full assignment dicts."""
        self.global_constraints.append(pred)

    def satisfies_unary(self, var: str, val: Any) -> bool:
        return all(fn(val) for fn in self.unary_constraints.get(var, []))

    def satisfies_pair(self, u: str, val_u: Any, v: str, val_v: Any) -> bool:
        for fn in self.binary_constraints.get((u, v), []):
            if not fn(val_u, val_v):
                return False
        return True

    def is_consistent(self, var: str, val: Any, assignment: dict[str, Any]) -> bool:
        """Check unary, binary (with already assigned neighbors), and global constraints."""
        if not self.satisfies_unary(var, val):
            return False
        for nbr in self.neighbors[var]:
            if nbr in assignment and not self.satisfies_pair(var, val, nbr, assignment[nbr]):
                return False
        if self.global_constraints:
            candidate = dict(assignment)
            candidate[var] = val
            for gfn in self.global_constraints:
                if not gfn(candidate):
                    return False
        return True
