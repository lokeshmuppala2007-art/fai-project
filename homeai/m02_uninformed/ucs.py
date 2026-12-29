"""
Module II (Uninformed Search Strategies) - Uniform-Cost Search (UCS).

Implements:
  (a) Syllabus Module II: Uniform Cost Search (Dijkstra-style best-first by path cost g(n)).
  (b) Plain idea: UCS expands the node with the lowest cumulative path cost g(n) using a
      min-heap priority queue, testing for the goal only when a node is popped for expansion.
      It is guaranteed complete and optimal whenever all step costs are strictly positive.
  (c) Complexity: Time and Space O(b^(1 + floor(C*/eps))), where C* is optimal cost and eps > 0 min step cost.
"""

from __future__ import annotations

import heapq
import time
from typing import Any

from homeai.m02_uninformed.problem import Node, Problem, SearchResult


def uniform_cost_search(
    problem: Problem,
    *,
    graph_search: bool = True,
    record_history: bool = False,
    max_expansions: int = 50000,
) -> SearchResult:
    """Run Uniform-Cost Search on `problem`."""
    t0 = time.perf_counter()
    root = Node(problem.initial_state)
    counter = 0
    frontier: list[tuple[float, int, Node]] = [(0.0, counter, root)]
    best_cost: dict[Any, float] = {root.state: 0.0}
    explored: set[Any] = set()
    nodes_generated = 1
    nodes_expanded = 0
    max_frontier = 1
    max_depth = 0
    history: list[dict] = []

    while frontier and nodes_expanded < max_expansions:
        cost, _, node = heapq.heappop(frontier)
        if graph_search and node.state in explored:
            continue
        if graph_search and cost > best_cost.get(node.state, float("inf")):
            continue

        max_depth = max(max_depth, node.depth)
        if problem.goal_test(node.state):
            if record_history:
                history.append({
                    "current": node.state,
                    "frontier": [item[2].state for item in frontier],
                    "explored": list(explored),
                })
            return SearchResult(
                algorithm="UCS",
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
            if graph_search:
                if child.state in explored:
                    continue
                if child.path_cost < best_cost.get(child.state, float("inf")):
                    best_cost[child.state] = child.path_cost
                    counter += 1
                    heapq.heappush(frontier, (child.path_cost, counter, child))
                    max_frontier = max(max_frontier, len(frontier))
            else:
                counter += 1
                heapq.heappush(frontier, (child.path_cost, counter, child))
                max_frontier = max(max_frontier, len(frontier))

        if record_history:
            history.append({
                "current": node.state,
                "frontier": [item[2].state for item in frontier],
                "explored": list(explored),
            })

    return SearchResult(
        algorithm="UCS",
        found=False,
        status="failure",
        nodes_generated=nodes_generated,
        nodes_expanded=nodes_expanded,
        max_frontier_size=max_frontier,
        max_depth=max_depth,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        history=history,
    )
