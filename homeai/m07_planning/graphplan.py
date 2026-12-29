"""
Module VII (State Space Planning) - GraphPlan Algorithm.

Implements:
  (a) Syllabus Module VII: Planning Graphs (GRAPHPLAN solution extraction with backtracking
      and nogood memoization, returning minimum-level parallel & linearized plans).
  (b) Plain idea: GraphPlan grows the Planning Graph one level at a time until all goals
      appear pairwise non-mutex, then searches backward from the goal level for a conflict-free
      subset of actions per level, caching failed subgoal sets ("nogoods") to avoid repeat work.
  (c) Complexity: Guaranteed to find a plan with the minimum number of parallel time steps.
"""

from __future__ import annotations

import time

from homeai.m07_planning.planning_graph import PlanningGraph, _pair
from homeai.m07_planning.strips import GroundAction, Literal, PlanResult, PlanningProblem


def graphplan_search(problem: PlanningProblem, max_levels: int = 12) -> PlanResult:
    """Solve `problem` using the GraphPlan algorithm."""
    t0 = time.perf_counter()
    if problem.goal_satisfied(problem.initial_state):
        return PlanResult(
            planner="GraphPlan",
            found=True,
            actions=[],
            plan_length=0,
            nodes_expanded=0,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            details={"levels": 0, "layered_plan": []},
        )

    pg = PlanningGraph(problem)
    nogoods: dict[int, set[frozenset[Literal]]] = {}
    search_calls = 0

    def extract_solution(goals: frozenset[Literal], level: int) -> list[list[GroundAction]] | None:
        nonlocal search_calls
        search_calls += 1
        if level == 0:
            return [] if goals.issubset(pg.s_levels[0]) else None
        if goals in nogoods.get(level, set()):
            return None

        # Choose one conflict-free action set covering all goals in level - 1
        goals_list = sorted(goals, key=str)
        a_mux = pg.act_mutexes[level - 1]
        a_pool = pg.a_levels[level - 1]

        # Precompute achievers for each goal (prefer real actions or NoOp cleanly)
        achievers_for: dict[Literal, list[GroundAction]] = {}
        for g in goals_list:
            cands = [a for a in a_pool if g in a.add_eff]
            # Try NoOp first if available (keeps plan minimal), then real actions
            cands.sort(key=lambda a: (0 if a.is_noop else 1, a.name))
            achievers_for[g] = cands

        def pick_actions(idx: int, chosen: list[GroundAction]) -> list[list[GroundAction]] | None:
            if idx == len(goals_list):
                prev_goals = frozenset().union(*(a.pre_pos for a in chosen))
                sub_plan = extract_solution(prev_goals, level - 1)
                if sub_plan is not None:
                    return sub_plan + [chosen]
                return None

            g = goals_list[idx]
            # Already covered by a previously chosen action?
            if any(g in a.add_eff for a in chosen):
                return pick_actions(idx + 1, chosen)

            for act in achievers_for[g]:
                if any(
                    act.name != prev.name and _pair(act.name, prev.name) in a_mux
                    for prev in chosen
                ):
                    continue
                res = pick_actions(idx + 1, chosen + [act])
                if res is not None:
                    return res
            return None

        sol = pick_actions(0, [])
        if sol is None:
            nogoods.setdefault(level, set()).add(goals)
        return sol

    prev_nogood_size = -1
    for level in range(1, max_levels + 1):
        pg.expand_one_level()
        if pg.goals_reachable_non_mutex(level):
            layered = extract_solution(frozenset(problem.goal_pos), level)
            if layered is not None:
                # Flatten parallel layers excluding NoOps while deduplicating within layer
                seq: list[GroundAction] = []
                layered_names: list[list[str]] = []
                for layer in layered:
                    layer_real: list[GroundAction] = []
                    seen_in_layer: set[str] = set()
                    for a in layer:
                        if not a.is_noop and a.name not in seen_in_layer:
                            seen_in_layer.add(a.name)
                            layer_real.append(a)
                    seq.extend(layer_real)
                    layered_names.append([a.name for a in layer_real])
                return PlanResult(
                    planner="GraphPlan",
                    found=True,
                    actions=seq,
                    plan_length=len(seq),
                    nodes_expanded=search_calls,
                    runtime_ms=(time.perf_counter() - t0) * 1000.0,
                    details={
                        "levels": level,
                        "layered_plan": layered_names,
                        "planning_graph": pg,
                    },
                )
        if pg.leveled_off:
            cur_ng = len(nogoods.get(level, set()))
            if cur_ng == prev_nogood_size:
                break
            prev_nogood_size = cur_ng

    return PlanResult(
        planner="GraphPlan",
        found=False,
        nodes_expanded=search_calls,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        details={"levels": len(pg.a_levels), "planning_graph": pg},
    )
