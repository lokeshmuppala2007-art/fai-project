"""
Module III (Informed Search Strategies) - Greedy Best-First Search.

Implements:
  (a) Syllabus Module III: Best-First Search (Greedy evaluation f(n) = h(n)).
  (b) Plain idea: Greedy Best-First Search expands whichever frontier node appears closest to
      the goal according to heuristic h(n), ignoring the path cost g(n) paid so far.
      It is often very fast, but can get misled down costly or longer routes (not optimal).
  (c) Complexity: Worst-case Time and Space O(b^m), though good heuristics prune sharply.
"""

from __future__ import annotations

import heapq
import time
from typing import Any, Callable

from homeai.m02_uninformed.problem import Node, Problem, SearchResult


def greedy_best_first_search(
    problem: Problem,
    heuristic: Callable[[Any], float],
    *,
    graph_search: bool = True,
    record_history: bool = False,
    max_expansions: int = 50000,
) -> SearchResult:
    """Run Greedy Best-First Search using f(n) = h(n)."""
    t0 = time.perf_counter()
    root = Node(problem.initial_state)
    counter = 0
    frontier: list[tuple[float, int, Node]] = [(float(heuristic(root.state)), counter, root)]
    frontier_states = {root.state}
    explored: set[Any] = set()
    nodes_generated = 1
    nodes_expanded = 0
    max_frontier = 1
    max_depth = 0
    history: list[dict] = []

    while frontier and nodes_expanded < max_expansions:
        _, _, node = heapq.heappop(frontier)
        frontier_states.discard(node.state)
        if graph_search and node.state in explored:
            continue
        max_depth = max(max_depth, node.depth)

        if problem.goal_test(node.state):
            if record_history:
                history.append({
                    "current": node.state,
                    "frontier": list(frontier_states),
                    "explored": list(explored),
                })
            return SearchResult(
                algorithm="Greedy Best-First",
                found=True,
                status="found",
                actions=node.solution(),
                states=node.states(),
                path_cost=round(node.path_cost, 4),
                depth=node.depth,
                nodes_generated=nodes_generated,
                nodes_expanded=nodes_expanded,
                max_frontier_size=max_frontier,
                max_depth=max_depth,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
                history=history,
            )

        if graph_search:
            explored.add(node.state)
        nodes_expanded += 1

        for child in node.expand(problem):
            nodes_generated += 1
            if graph_search and (child.state in explored or child.state in frontier_states):
                continue
            counter += 1
            h_val = float(heuristic(child.state))
            heapq.heappush(frontier, (h_val, counter, child))
            frontier_states.add(child.state)
            max_frontier = max(max_frontier, len(frontier))

        if record_history:
            history.append({
                "current": node.state,
                "frontier": list(frontier_states),
                "explored": list(explored),
            })

    return SearchResult(
        algorithm="Greedy Best-First",
        found=False,
        status="failure",
        nodes_generated=nodes_generated,
        nodes_expanded=nodes_expanded,
        max_frontier_size=max_frontier,
        max_depth=max_depth,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        history=history,
    )
