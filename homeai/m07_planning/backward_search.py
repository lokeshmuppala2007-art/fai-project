"""
Module VII (State Space Planning) - Backward Regression State-Space Planner.

Implements:
  (a) Syllabus Module VII: Algorithms for Planning with State-Space Search (Backward / Regression).
  (b) Plain idea: Starting from the goal literal set, backward search selects only actions that
      contribute at least one needed literal and delete none of the remaining goals, regressing
      the subgoal set via `(G - add(a)) | pre(a)` until the initial state satisfies all subgoals.
  (c) Complexity: Branches only over goal-relevant actions (usually much smaller than forward branching).
"""

from __future__ import annotations

import heapq
import time

from homeai.m07_planning.strips import GroundAction, Literal, PlanResult, PlanningProblem


def backward_regression_search(
    problem: PlanningProblem,
    *,
    max_expansions: int = 10000,
) -> PlanResult:
    """Solve `problem` by regressing subgoal sets backward from `goal_pos` to `initial_state`."""
    t0 = time.perf_counter()
    init = problem.initial_state
    goal_set = problem.goal_pos

    if goal_set.issubset(init):
        return PlanResult(
            planner="Backward(Regression)",
            found=True,
            actions=[],
            plan_length=0,
            nodes_expanded=0,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    counter = 0
    # Priority: g + remaining_unmet_in_init
    h0 = len(goal_set - init)
    frontier: list[tuple[int, int, int, frozenset[Literal], list[GroundAction]]] = [
        (h0, 0, counter, goal_set, [])
    ]
    best_g: dict[frozenset[Literal], int] = {goal_set: 0}
    expanded = 0

    while frontier and expanded < max_expansions:
        _, g, _, subgoals, rev_plan = heapq.heappop(frontier)
        if g > best_g.get(subgoals, 10**9):
            continue
        if subgoals.issubset(init):
            plan = list(reversed(rev_plan))
            return PlanResult(
                planner="Backward(Regression)",
                found=True,
                actions=plan,
                plan_length=len(plan),
                nodes_expanded=expanded,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )

        expanded += 1
        for act in problem.actions:
            # Relevant & consistent: contributes to subgoals and deletes no remaining subgoal
            if act.add_eff.isdisjoint(subgoals):
                continue
            if not act.del_eff.isdisjoint(subgoals):
                continue
            # Also skip if preconditions contradict themselves (not possible in ground positive STRIPS)
            regressed = (subgoals - act.add_eff) | act.pre_pos
            ng = g + 1
            if ng < best_g.get(regressed, 10**9):
                best_g[regressed] = ng
                nh = len(regressed - init)
                counter += 1
                heapq.heappush(frontier, (ng + nh, ng, counter, regressed, rev_plan + [act]))

    return PlanResult(
        planner="Backward(Regression)",
        found=False,
        nodes_expanded=expanded,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
    )
