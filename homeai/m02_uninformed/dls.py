"""
Module II (Uninformed Search Strategies) - Depth-Limited Search (DLS).

Implements:
  (a) Syllabus Module II: Depth-Limited Search with explicit cutoff vs. failure distinction.
  (b) Plain idea: DLS runs depth-first search up to a fixed depth bound `limit`. If no solution
      is found because branches hit `limit`, it returns `status="cutoff"` rather than `"failure"`,
      letting callers know a deeper goal may still exist.
  (c) Complexity: Time O(b^l), Space O(b*l) where l is the depth limit.
"""

from __future__ import annotations

import time
from typing import Any

from homeai.m02_uninformed.problem import Node, Problem, SearchResult


def depth_limited_search(
    problem: Problem,
    limit: int,
    *,
    avoid_path_cycles: bool = True,
    record_history: bool = False,
) -> SearchResult:
    """Run Depth-Limited Search with depth bound `limit`."""
    t0 = time.perf_counter()
    nodes_generated = 1
    nodes_expanded = 0
    max_depth = 0
    max_frontier = 1
    history: list[dict] = []

    def recursive_dls(node: Node, current_path: set[Any], depth_budget: int) -> tuple[Node | None, bool]:
        nonlocal nodes_generated, nodes_expanded, max_depth, max_frontier
        max_depth = max(max_depth, node.depth)
        max_frontier = max(max_frontier, node.depth + 1)

        if problem.goal_test(node.state):
            if record_history:
                history.append({"current": node.state, "frontier": [], "explored": list(current_path)})
            return node, False

        if depth_budget == 0:
            return None, True

        cutoff_occurred = False
        nodes_expanded += 1
        if record_history:
            history.append({"current": node.state, "frontier": [], "explored": list(current_path)})

        for child in node.expand(problem):
            nodes_generated += 1
            if avoid_path_cycles and child.state in current_path:
                continue
            next_path = current_path | {child.state}
            result_node, child_cutoff = recursive_dls(child, next_path, depth_budget - 1)
            if result_node is not None:
                return result_node, False
            if child_cutoff:
                cutoff_occurred = True

        return None, cutoff_occurred

    root = Node(problem.initial_state)
    goal_node, cutoff = recursive_dls(root, {root.state}, limit)

    if goal_node is not None:
        return SearchResult(
            algorithm=f"DLS(limit={limit})",
            found=True,
            status="found",
            actions=goal_node.solution(),
            states=goal_node.states(),
            path_cost=round(goal_node.path_cost, 4),
            depth=goal_node.depth,
            nodes_generated=nodes_generated,
            nodes_expanded=nodes_expanded,
            max_frontier_size=max_frontier,
            max_depth=max_depth,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            history=history,
        )

    return SearchResult(
        algorithm=f"DLS(limit={limit})",
        found=False,
        status="cutoff" if cutoff else "failure",
        nodes_generated=nodes_generated,
        nodes_expanded=nodes_expanded,
        max_frontier_size=max_frontier,
        max_depth=max_depth,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        history=history,
    )
