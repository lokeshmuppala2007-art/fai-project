"""
Module II (Uninformed Search Strategies) - Breadth-First Search (BFS).

Implements:
  (a) Syllabus Module II: Blind search algorithms (Breadth-First Search, Graph & Tree variants).
  (b) Plain idea: BFS expands the shallowest unexpanded node first using a FIFO queue.
      It guarantees finding the path with the fewest steps (optimal when all step costs are equal),
      at the cost of storing all frontier nodes in memory.
  (c) Complexity: Time O(b^d), Space O(b^d), where b is branching factor and d is shallowest goal depth.
"""

from __future__ import annotations

from collections import deque
import time

from homeai.m02_uninformed.problem import Node, Problem, SearchResult


def breadth_first_search(
    problem: Problem,
    *,
    graph_search: bool = True,
    record_history: bool = False,
    max_expansions: int = 50000,
) -> SearchResult:
    """Run Breadth-First Search on `problem`."""
    t0 = time.perf_counter()
    root = Node(problem.initial_state)
    nodes_generated = 1
    nodes_expanded = 0
    max_depth = 0

    if problem.goal_test(root.state):
        return SearchResult(
            algorithm="BFS",
            found=True,
            status="found",
            actions=[],
            states=[root.state],
            path_cost=0.0,
            depth=0,
            nodes_generated=1,
            nodes_expanded=0,
            max_frontier_size=1,
            max_depth=0,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    frontier: deque[Node] = deque([root])
    frontier_states = {root.state}
    explored: set[Any] = set()
    max_frontier = 1
    history: list[dict] = []

    while frontier and nodes_expanded < max_expansions:
        node = frontier.popleft()
        frontier_states.discard(node.state)
        if graph_search:
            explored.add(node.state)
        nodes_expanded += 1
        max_depth = max(max_depth, node.depth)

        for child in node.expand(problem):
            nodes_generated += 1
            if graph_search and (child.state in explored or child.state in frontier_states):
                continue
            if problem.goal_test(child.state):
                if record_history:
                    history.append({
                        "current": child.state,
                        "frontier": list(frontier_states),
                        "explored": list(explored),
                    })
                return SearchResult(
                    algorithm="BFS",
                    found=True,
                    status="found",
                    actions=child.solution(),
                    states=child.states(),
                    path_cost=round(child.path_cost, 4),
                    depth=child.depth,
                    nodes_generated=nodes_generated,
                    nodes_expanded=nodes_expanded,
                    max_frontier_size=max_frontier,
                    max_depth=max(max_depth, child.depth),
                    runtime_ms=(time.perf_counter() - t0) * 1000.0,
                    history=history,
                )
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
        algorithm="BFS",
        found=False,
        status="failure",
        nodes_generated=nodes_generated,
        nodes_expanded=nodes_expanded,
        max_frontier_size=max_frontier,
        max_depth=max_depth,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        history=history,
    )
