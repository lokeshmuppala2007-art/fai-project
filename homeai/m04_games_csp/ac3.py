"""
Module IV (Optimal Decisions in Games & CSPs) - Constraint Propagation (AC-3 & Forward Checking).

Implements:
  (a) Syllabus Module IV: Constraint Propagation (Node Consistency, Arc Consistency AC-3,
      and Forward Checking).
  (b) Plain idea: Before or during search, AC-3 enforces that for every value x in variable Xi's
      domain, every constrained neighbor Xj has at least one compatible value y. Pruning
      impossible values early avoids dead-end subtrees during backtracking.
  (c) Complexity: AC-3 takes O(c * d^3) worst-case time where c is number of binary arcs and d
      is maximum domain size; Forward Checking takes O(deg * d) per assignment.
"""

from __future__ import annotations

from collections import deque
from typing import Any

from homeai.m04_games_csp.csp import CSP


def enforce_node_consistency(csp: CSP, domains: dict[str, list[Any]]) -> tuple[bool, dict[str, list[Any]]]:
    """Prune values violating unary constraints."""
    new_domains = {v: [val for val in vals if csp.satisfies_unary(v, val)] for v, vals in domains.items()}
    consistent = all(len(vals) > 0 for vals in new_domains.values())
    return consistent, new_domains


def revise(csp: CSP, domains: dict[str, list[Any]], xi: str, xj: str) -> bool:
    """Remove values from domains[xi] that have no consistent support in domains[xj]."""
    revised = False
    kept: list[Any] = []
    for x in domains[xi]:
        if any(csp.satisfies_pair(xi, x, xj, y) for y in domains[xj]):
            kept.append(x)
        else:
            revised = True
    if revised:
        domains[xi] = kept
    return revised


def ac3(
    csp: CSP,
    domains: dict[str, list[Any]] | None = None,
    initial_queue: list[tuple[str, str]] | None = None,
) -> tuple[bool, dict[str, list[Any]], int]:
    """Run AC-3 arc consistency propagation, returning (consistent, domains, revision_count)."""
    ok, doms = enforce_node_consistency(csp, domains or csp.domains)
    if not ok:
        return False, doms, 0

    if initial_queue is not None:
        queue: deque[tuple[str, str]] = deque(initial_queue)
    else:
        queue = deque((u, v) for u in csp.variables for v in csp.neighbors[u])

    revisions = 0
    while queue:
        xi, xj = queue.popleft()
        if revise(csp, doms, xi, xj):
            revisions += 1
            if not doms[xi]:
                return False, doms, revisions
            for xk in csp.neighbors[xi]:
                if xk != xj:
                    queue.append((xk, xi))

    return True, doms, revisions


def forward_check(
    csp: CSP,
    var: str,
    val: Any,
    assignment: dict[str, Any],
    domains: dict[str, list[Any]],
) -> tuple[bool, dict[str, list[Any]]]:
    """Prune inconsistent values from unassigned neighbors after assigning `var = val`."""
    new_domains = {v: list(vals) for v, vals in domains.items()}
    new_domains[var] = [val]
    candidate = dict(assignment)
    candidate[var] = val

    for nbr in csp.neighbors[var]:
        if nbr in candidate:
            continue
        filtered = [y for y in new_domains[nbr] if csp.satisfies_pair(var, val, nbr, y)]
        if not filtered:
            return False, new_domains
        new_domains[nbr] = filtered

    # Also check global constraints on partial assignment if any
    if csp.global_constraints:
        for gfn in csp.global_constraints:
            if not gfn(candidate):
                return False, new_domains

    return True, new_domains
