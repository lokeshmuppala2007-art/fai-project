"""
Module II (Uninformed Search Strategies) - Iterative Deepening Depth-First Search (IDDFS).

Implements:
  (a) Syllabus Module II: Iterative deepening depth-first search.
  (b) Plain idea: IDDFS repeatedly runs Depth-Limited Search with increasing depth limits
      0, 1, 2, ... until a goal is found or the search fails without hitting a cutoff.
      It combines BFS's completeness and shallowest-goal optimality with DFS's linear O(b*d) space.
  (c) Complexity: Time O(b^d), Space O(b*d) where d is the shallowest goal depth.
"""

from __future__ import annotations

import time

from homeai.m02_uninformed.dls import depth_limited_search
from homeai.m02_uninformed.problem import Problem, SearchResult


def iterative_deepening_dfs(
    problem: Problem,
    max_depth: int = 35,
    *,
    record_history: bool = False,
) -> SearchResult:
    """Run Iterative Deepening DFS up to `max_depth`."""
    t0 = time.perf_counter()
    total_generated = 0
    total_expanded = 0
    peak_frontier = 1
    peak_depth = 0
    all_history: list[dict] = []

    for depth in range(max_depth + 1):
        res = depth_limited_search(problem, limit=depth, avoid_path_cycles=True, record_history=record_history)
        total_generated += res.nodes_generated
        total_expanded += res.nodes_expanded
        peak_frontier = max(peak_frontier, res.max_frontier_size)
        peak_depth = max(peak_depth, res.max_depth)
        if record_history:
            all_history.extend(res.history)

        if res.found:
            return SearchResult(
                algorithm="IDDFS",
                found=True,
                status="found",
                actions=res.actions,
                states=res.states,
                path_cost=res.path_cost,
                depth=res.depth,
                nodes_generated=total_generated,
                nodes_expanded=total_expanded,
                max_frontier_size=peak_frontier,
                max_depth=peak_depth,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
                history=all_history,
            )

        if res.status == "failure":
            return SearchResult(
                algorithm="IDDFS",
                found=False,
                status="failure",
                nodes_generated=total_generated,
                nodes_expanded=total_expanded,
                max_frontier_size=peak_frontier,
                max_depth=peak_depth,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
                history=all_history,
            )

    return SearchResult(
        algorithm="IDDFS",
        found=False,
        status="cutoff",
        nodes_generated=total_generated,
        nodes_expanded=total_expanded,
        max_frontier_size=peak_frontier,
        max_depth=peak_depth,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        history=all_history,
    )
