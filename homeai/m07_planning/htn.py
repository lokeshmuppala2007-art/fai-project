"""
Module VII (State Space Planning) - Hierarchical Task Network (HTN) Planning.

Implements:
  (a) Syllabus Module VII: Hierarchical Planning (High-Level Actions / HLAs, refinement methods,
      recursive hierarchical search vs flat planning).
  (b) Plain idea: Smart-home routines naturally decompose hierarchically—for example,
      `GoodNight` refines into `CloseAllBlinds`, `LightsAndTVOff`, `NightClimate`, and
      `SecurePerimeter` (which in turn refines into `Lock(front_door_lock)`,
      `Lock(garden_door_lock)`, `ArmAlarm(alarm_siren)`). HTN search prunes irrelevant
      action permutations and produces clean plans in a fraction of flat search expansions.
  (c) Complexity: O(|refinements|) when task hierarchy matches domain structure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

from homeai.m07_planning.strips import GroundAction, Literal, PlanResult, PlanningProblem


@dataclass
class HTNMethod:
    hla_name: str
    method_name: str
    subtasks: list[str]


DEFAULT_HTN_METHODS: dict[str, list[HTNMethod]] = {
    "good_night": [
        HTNMethod(
            "good_night",
            "standard_good_night",
            ["PrepareSleepEnvironment", "SetNightClimate", "SecurePerimeter"],
        )
    ],
    "PrepareSleepEnvironment": [
        HTNMethod(
            "PrepareSleepEnvironment",
            "blinds_and_media",
            [
                "CloseBlinds(blinds_living)",
                "TurnOff(light_living)",
                "TurnOff(light_kitchen)",
                "TurnOff(tv_living)",
            ],
        )
    ],
    "SetNightClimate": [
        HTNMethod("SetNightClimate", "eco_setpoint", ["SetThermostatEco(ac_living)"])
    ],
    "SecurePerimeter": [
        HTNMethod(
            "SecurePerimeter",
            "lock_and_arm",
            ["Lock(front_door_lock)", "Lock(garden_door_lock)", "ArmAlarm(alarm_siren)"],
        ),
        HTNMethod(
            "SecurePerimeter",
            "front_only_lock_and_arm",
            ["Lock(front_door_lock)", "ArmAlarm(alarm_siren)"],
        ),
    ],
    "leaving_home": [
        HTNMethod(
            "leaving_home",
            "away_shutdown",
            ["ShutdownLoads", "SecurePerimeter"],
        )
    ],
    "ShutdownLoads": [
        HTNMethod(
            "ShutdownLoads",
            "lights_and_hvac",
            ["TurnOff(light_living)", "TurnOff(light_kitchen)", "TurnOff(ac_living)"],
        )
    ],
    "movie_night": [
        HTNMethod(
            "movie_night",
            "cinema_setup",
            ["CloseBlinds(blinds_living)", "Dim(light_living)", "TurnOn(tv_living)", "SetThermostatCool(ac_living)"],
        )
    ],
    "morning_routine": [
        HTNMethod(
            "morning_routine",
            "wake_up",
            ["DisarmAlarm(alarm_siren)", "OpenBlinds(blinds_living)", "TurnOff(light_hall)", "TurnOn(light_kitchen)", "SetThermostatCool(ac_living)"],
        )
    ],
    "prepare_for_guests": [
        HTNMethod(
            "prepare_for_guests",
            "welcome_mode",
            ["DisarmAlarm(alarm_siren)", "Unlock(front_door_lock)", "OpenBlinds(blinds_living)", "TurnOn(light_living)", "TurnOn(light_hall)", "SetThermostatCool(ac_living)"],
        )
    ],
}


def htn_plan(
    problem: PlanningProblem,
    root_task: str | None = None,
    methods: dict[str, list[HTNMethod]] | None = None,
) -> PlanResult:
    """Solve `problem` using hierarchical refinement from `root_task`."""
    t0 = time.perf_counter()
    task_root = root_task or problem.name
    method_table = methods or DEFAULT_HTN_METHODS
    actions_by_name = {a.name: a for a in problem.actions}
    nodes_expanded = 0

    def refine(
        tasks: list[str],
        state: frozenset[Literal],
        plan: list[GroundAction],
        tree: list[dict[str, Any]],
    ) -> tuple[list[GroundAction], list[dict[str, Any]]] | None:
        nonlocal nodes_expanded
        nodes_expanded += 1
        if not tasks:
            return (plan, tree) if problem.goal_satisfied(state) else None

        head, rest = tasks[0], tasks[1:]

        # Case 1: Primitive action in problem.actions
        if head in actions_by_name:
            act = actions_by_name[head]
            if not act.is_applicable(state):
                return None
            return refine(
                rest,
                act.apply(state),
                plan + [act],
                tree + [{"task": head, "type": "primitive"}],
            )

        # Case 2: High-Level Action (HLA) with refinement methods
        if head in method_table:
            for m in method_table[head]:
                # Filter subtasks to those valid/present when optional devices are absent (e.g. failed device)
                filtered_sub = [
                    st for st in m.subtasks
                    if (st in method_table) or (st in actions_by_name)
                ]
                sub_res = refine(
                    filtered_sub + rest,
                    state,
                    plan,
                    tree + [{"task": head, "type": "HLA", "method": m.method_name, "subtasks": filtered_sub}],
                )
                if sub_res is not None:
                    return sub_res
            return None

        # Unknown/skipped optional primitive not in problem (e.g. failed device removed)
        return refine(rest, state, plan, tree + [{"task": head, "type": "skipped_unavailable"}])

    out = refine([task_root], problem.initial_state, [], [])
    if out is None:
        return PlanResult(
            planner="HTN",
            found=False,
            nodes_expanded=nodes_expanded,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )
    actions, hierarchy_trace = out
    return PlanResult(
        planner="HTN",
        found=True,
        actions=actions,
        plan_length=len(actions),
        nodes_expanded=nodes_expanded,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        details={"hierarchy": hierarchy_trace},
    )
