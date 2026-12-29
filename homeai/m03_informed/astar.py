"""
Module III (Informed Search Strategies) - A* Search.

Implements:
  (a) Syllabus Module III: A* Search (f(n) = g(n) + h(n)).
  (b) Plain idea: A* evaluates nodes by combining actual path cost g(n) from the start with
      estimated remaining cost h(n) to the goal. When h(n) is admissible (never overestimates),
      A* is guaranteed optimal while expanding far fewer nodes than Uniform-Cost Search.
  (c) Complexity: Exponential in the worst case, O(b^d) / O(|E| log |V|) in practice with
      accurate heuristics; optimal & complete with positive step costs and admissible h.
"""

from __future__ import annotations

import heapq
import time
from typing import Any, Callable

from homeai.m02_uninformed.problem import Node, Problem, SearchResult


def astar_search(
    problem: Problem,
    heuristic: Callable[[Any], float],
    *,
    graph_search: bool = True,
    record_history: bool = False,
    max_expansions: int = 50000,
    algorithm_name: str = "A*",
) -> SearchResult:
    """Run A* Search with evaluation function f(n) = g(n) + h(n)."""
    t0 = time.perf_counter()
    root = Node(problem.initial_state)
    counter = 0
    f0 = float(heuristic(root.state))
    frontier: list[tuple[float, float, int, Node]] = [(f0, 0.0, counter, root)]
    best_g: dict[Any, float] = {root.state: 0.0}
    explored: set[Any] = set()
    nodes_generated = 1
    nodes_expanded = 0
    max_frontier = 1
    max_depth = 0
    history: list[dict] = []

    while frontier and nodes_expanded < max_expansions:
        f_val, g_val, _, node = heapq.heappop(frontier)
        if graph_search and g_val > best_g.get(node.state, float("inf")):
            continue
        if graph_search and node.state in explored:
            continue

        max_depth = max(max_depth, node.depth)
        if problem.goal_test(node.state):
            if record_history:
                history.append({
                    "current": node.state,
                    "frontier": [item[3].state for item in frontier],
                    "explored": list(explored),
                })
            return SearchResult(
                algorithm=algorithm_name,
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
                if child.path_cost < best_g.get(child.state, float("inf")):
                    # Allow reopening if an inadmissible heuristic popped a suboptimal path earlier
                    explored.discard(child.state)
                    best_g[child.state] = child.path_cost
                    counter += 1
                    f_child = child.path_cost + float(heuristic(child.state))
                    heapq.heappush(frontier, (f_child, child.path_cost, counter, child))
                    max_frontier = max(max_frontier, len(frontier))
            else:
                counter += 1
                f_child = child.path_cost + float(heuristic(child.state))
                heapq.heappush(frontier, (f_child, child.path_cost, counter, child))
                max_frontier = max(max_frontier, len(frontier))

        if record_history:
            history.append({
                "current": node.state,
                "frontier": [item[3].state for item in frontier],
                "explored": list(explored),
            })

    return SearchResult(
        algorithm=algorithm_name,
        found=False,
        status="failure",
        nodes_generated=nodes_generated,
        nodes_expanded=nodes_expanded,
        max_frontier_size=max_frontier,
        max_depth=max_depth,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        history=history,
    )
