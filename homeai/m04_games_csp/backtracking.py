"""
Module IV (Optimal Decisions in Games & CSPs) - Backtracking Search for CSPs.

Implements:
  (a) Syllabus Module IV: Backtracking Search for CSPs (MRV, Degree heuristic, LCV,
      Forward Checking, MAC, and Branch-and-Bound cost minimization).
  (b) Plain idea: Backtracking assigns one variable at a time and backtracks when constraints fail.
      Minimum Remaining Values (MRV) fails early on the most constrained variable, Least Constraining
      Value (LCV) tries flexible values first, and MAC maintains arc consistency at each step.
  (c) Complexity: Worst-case O(d^n), dramatically pruned in practice by MRV + LCV + MAC.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from homeai.m04_games_csp.ac3 import ac3, enforce_node_consistency, forward_check
from homeai.m04_games_csp.csp import CSP, CSPResult


def _select_unassigned_var(
    csp: CSP,
    assignment: dict[str, Any],
    domains: dict[str, list[Any]],
    strategy: str,
) -> str:
    unassigned = [v for v in csp.variables if v not in assignment]
    if strategy == "first":
        return unassigned[0]
    if strategy == "mrv":
        return min(unassigned, key=lambda v: len(domains[v]))
    # mrv_degree: tie-break by largest degree among remaining unassigned neighbors
    return min(
        unassigned,
        key=lambda v: (
            len(domains[v]),
            -sum(1 for nbr in csp.neighbors[v] if nbr not in assignment),
        ),
    )


def _order_domain_values(
    csp: CSP,
    var: str,
    assignment: dict[str, Any],
    domains: dict[str, list[Any]],
    strategy: str,
) -> list[Any]:
    vals = list(domains[var])
    if strategy != "lcv" or len(vals) <= 1:
        return vals

    def conflicts(val: Any) -> int:
        ruled_out = 0
        for nbr in csp.neighbors[var]:
            if nbr in assignment:
                continue
            for y in domains[nbr]:
                if not csp.satisfies_pair(var, val, nbr, y):
                    ruled_out += 1
        return ruled_out

    return sorted(vals, key=conflicts)


def backtracking_search(
    csp: CSP,
    *,
    select_var: str = "mrv_degree",
    order_val: str = "lcv",
    inference: str = "mac",
    run_initial_ac3: bool = True,
    max_assignments: int = 100000,
) -> CSPResult:
    """Solve `csp` using configurable backtracking search."""
    t0 = time.perf_counter()
    ac3_revs = 0
    ok, doms = enforce_node_consistency(csp, csp.domains)
    if not ok:
        return CSPResult(
            strategy=f"{select_var}+{order_val}+{inference}",
            solved=False,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if run_initial_ac3 and inference in {"mac", "ac3"}:
        ok, doms, revs = ac3(csp, doms)
        ac3_revs += revs
        if not ok:
            return CSPResult(
                strategy=f"{select_var}+{order_val}+{inference}",
                solved=False,
                ac3_revisions=ac3_revs,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )

    assignments_tried = 0
    backtracks = 0

    def backtrack(assignment: dict[str, Any], cur_domains: dict[str, list[Any]]) -> dict[str, Any] | None:
        nonlocal assignments_tried, backtracks, ac3_revs
        if len(assignment) == len(csp.variables):
            return dict(assignment)
        if assignments_tried >= max_assignments:
            return None

        var = _select_unassigned_var(csp, assignment, cur_domains, select_var)
        for val in _order_domain_values(csp, var, assignment, cur_domains, order_val):
            assignments_tried += 1
            if not csp.is_consistent(var, val, assignment):
                continue

            next_assignment = dict(assignment)
            next_assignment[var] = val

            if inference == "forward_checking":
                fc_ok, next_doms = forward_check(csp, var, val, assignment, cur_domains)
                if not fc_ok:
                    backtracks += 1
                    continue
            elif inference == "mac":
                next_doms = {k: list(v) for k, v in cur_domains.items()}
                next_doms[var] = [val]
                queue = [(nbr, var) for nbr in csp.neighbors[var] if nbr not in next_assignment]
                mac_ok, next_doms, revs = ac3(csp, next_doms, initial_queue=queue)
                ac3_revs += revs
                if not mac_ok:
                    backtracks += 1
                    continue
            else:
                next_doms = cur_domains

            res = backtrack(next_assignment, next_doms)
            if res is not None:
                return res
            backtracks += 1

        return None

    sol = backtrack({}, doms)
    return CSPResult(
        strategy=f"{select_var}+{order_val}+{inference}",
        solved=sol is not None,
        assignment=sol or {},
        assignments_tried=assignments_tried,
        backtracks=backtracks,
        ac3_revisions=ac3_revs,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
    )


def optimize_csp_min_cost(
    csp: CSP,
    cost_fn: Callable[[dict[str, Any]], float],
    *,
    select_var: str = "mrv_degree",
    inference: str = "mac",
) -> CSPResult:
    """Find the minimum-cost valid CSP assignment using Branch-and-Bound over MAC backtracking."""
    t0 = time.perf_counter()
    ok, doms, ac3_revs = ac3(csp, csp.domains)
    if not ok:
        return CSPResult(strategy="BranchAndBound(MAC)", solved=False, ac3_revisions=ac3_revs)

    best_sol: dict[str, Any] | None = None
    best_cost = float("inf")
    assignments_tried = 0
    backtracks = 0

    def dfs(assignment: dict[str, Any], cur_domains: dict[str, list[Any]]) -> None:
        nonlocal best_sol, best_cost, assignments_tried, backtracks, ac3_revs
        if len(assignment) == len(csp.variables):
            c = float(cost_fn(assignment))
            if c < best_cost:
                best_cost = c
                best_sol = dict(assignment)
            return

        # Admissible optimistic bound check when partial cost already exceeds best_cost
        if float(cost_fn(assignment)) >= best_cost:
            backtracks += 1
            return

        var = _select_unassigned_var(csp, assignment, cur_domains, select_var)
        for val in cur_domains[var]:
            assignments_tried += 1
            if not csp.is_consistent(var, val, assignment):
                continue
            next_assignment = dict(assignment)
            next_assignment[var] = val

            if inference == "mac":
                next_doms = {k: list(v) for k, v in cur_domains.items()}
                next_doms[var] = [val]
                queue = [(nbr, var) for nbr in csp.neighbors[var] if nbr not in next_assignment]
                mac_ok, next_doms, revs = ac3(csp, next_doms, initial_queue=queue)
                ac3_revs += revs
                if not mac_ok:
                    backtracks += 1
                    continue
            else:
                next_doms = cur_domains

            dfs(next_assignment, next_doms)

    dfs({}, doms)
    return CSPResult(
        strategy=f"BranchAndBound({select_var}+{inference})",
        solved=best_sol is not None,
        assignment=best_sol or {},
        assignments_tried=assignments_tried,
        backtracks=backtracks,
        ac3_revisions=ac3_revs,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        best_cost=round(best_cost, 3) if best_sol is not None else None,
    )
