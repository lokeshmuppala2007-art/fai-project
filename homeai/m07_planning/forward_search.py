"""
Module VII (State Space Planning) - Forward Progression State-Space Planner.

Implements:
  (a) Syllabus Module VII: Algorithms for Planning with State-Space Search (Forward / Progression)
      plus From Problem-Solving to Planning comparison.
  (b) Plain idea: Starts at the initial state and applies applicable STRIPS actions forward using
      A* guided by a domain-independent heuristic (relaxed-plan / ignore-preconditions / BFS)
      until a state satisfying all goal literals is reached.
  (c) Complexity: Exponential worst-case in reachable fluents, pruned sharply by relaxed-plan h.
"""

from __future__ import annotations

import heapq
import time

from homeai.m07_planning.plan_heuristics import (
    h_goal_count,
    h_ignore_delete_lists,
    h_ignore_preconditions,
)
from homeai.m07_planning.strips import GroundAction, Literal, PlanResult, PlanningProblem


def forward_state_space_search(
    problem: PlanningProblem,
    *,
    heuristic: str = "relaxed_plan",
    max_expansions: int = 10000,
) -> PlanResult:
    """Solve `problem` using progression (forward) A* / BFS."""
    t0 = time.perf_counter()

    def eval_h(st: frozenset[Literal]) -> float:
        if heuristic == "bfs":
            return 0.0
        if heuristic == "goal_count":
            return h_goal_count(st, problem)
        if heuristic == "ignore_pre":
            return h_ignore_preconditions(st, problem)
        return h_ignore_delete_lists(st, problem)

    init = problem.initial_state
    if problem.goal_satisfied(init):
        return PlanResult(
            planner=f"Forward({heuristic})",
            found=True,
            actions=[],
            plan_length=0,
            nodes_expanded=0,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    counter = 0
    h0 = eval_h(init)
    frontier: list[tuple[float, int, int, frozenset[Literal], list[GroundAction]]] = [
        (h0, 0, counter, init, [])
    ]
    best_g: dict[frozenset[Literal], int] = {init: 0}
    expanded = 0

    while frontier and expanded < max_expansions:
        _, g, _, state, plan = heapq.heappop(frontier)
        if g > best_g.get(state, 10**9):
            continue
        if problem.goal_satisfied(state):
            return PlanResult(
                planner=f"Forward({heuristic})",
                found=True,
                actions=plan,
                plan_length=len(plan),
                nodes_expanded=expanded,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )

        expanded += 1
        for act in problem.actions:
            if not act.is_applicable(state):
                continue
            nxt = act.apply(state)
            ng = g + 1
            if ng < best_g.get(nxt, 10**9):
                nh = eval_h(nxt)
                if nh == float("inf"):
                    continue
                best_g[nxt] = ng
                counter += 1
                heapq.heappush(frontier, (ng + nh, ng, counter, nxt, plan + [act]))

    return PlanResult(
        planner=f"Forward({heuristic})",
        found=False,
        nodes_expanded=expanded,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
    )


def compare_blind_vs_informed_planning(problem: PlanningProblem) -> list[dict]:
    """Demonstrate 'From Problem-Solving to Planning': blind progression vs relaxed-plan heuristic."""
    rows = []
    for h_name in ("bfs", "goal_count", "relaxed_plan"):
        res = forward_state_space_search(problem, heuristic=h_name)
        rows.append(
            {
                "Method": res.planner,
                "Found": res.found,
                "Plan Length": res.plan_length,
                "Nodes Expanded": res.nodes_expanded,
                "Time (ms)": round(res.runtime_ms, 3),
            }
        )
    return rows
