"""
Module II (Uninformed Search Strategies) - Depth-First Search (DFS).

Implements:
  (a) Syllabus Module II: Blind search algorithms (Depth-First Search, Graph & Tree variants).
  (b) Plain idea: DFS always expands the deepest node in the current frontier using a LIFO stack.
      It requires only O(b*m) memory for tree search, but is neither optimal nor complete in
      infinite or cyclic state spaces without cycle checking.
  (c) Complexity: Time O(b^m), Space O(b*m) (tree search) or O(|V|) (graph search), where m is max depth.
"""

from __future__ import annotations

import time
from typing import Any

from homeai.m02_uninformed.problem import Node, Problem, SearchResult


def depth_first_search(
    problem: Problem,
    *,
    graph_search: bool = True,
    record_history: bool = False,
    max_expansions: int = 50000,
    tree_max_depth: int = 100,
) -> SearchResult:
    """Run Depth-First Search on `problem`."""
    t0 = time.perf_counter()
    root = Node(problem.initial_state)
    frontier: list[Node] = [root]
    explored: set[Any] = set()
    frontier_states = {root.state}
    nodes_generated = 1
    nodes_expanded = 0
    max_frontier = 1
    max_depth = 0
    history: list[dict] = []

    while frontier and nodes_expanded < max_expansions:
        node = frontier.pop()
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
                algorithm="DFS",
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

        if not graph_search and node.depth >= tree_max_depth:
            continue

        # Push in reverse action order so first action is popped first
        for child in reversed(node.expand(problem)):
            nodes_generated += 1
            if graph_search and (child.state in explored or child.state in frontier_states):
                continue
            frontier.append(child)
            frontier_states.add(child.state)
            max_frontier = max(max_frontier, len(frontier))

        if record_history:
            history.append({
                "current": node.state,
                "frontier": list(frontier_states),
                "explored": list(explored),
            })

    return SearchResult(
        algorithm="DFS",
        found=False,
        status="failure",
        nodes_generated=nodes_generated,
        nodes_expanded=nodes_expanded,
        max_frontier_size=max_frontier,
        max_depth=max_depth,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        history=history,
    )
