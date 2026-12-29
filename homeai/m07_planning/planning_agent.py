"""
Module VII (State Space Planning) - Simple Planning Agent with Execution Monitoring & Replanning.

Implements:
  (a) Syllabus Module VII: A Simple Planning Agent (percept -> state -> goal -> plan -> execute
      -> monitor -> replan on failure).
  (b) Plain idea: The planning agent generates a routine plan using any Module VII planner
      (Forward, Backward, GraphPlan, POP, or HTN) and executes each step through the Safety
      Supervisor. If a device fails mid-plan or an action fails, the agent observes the failure,
      re-builds the planning problem excluding the failed device (routing around it with backups),
      and replans cleanly.
  (c) Complexity: O(|plan| + replanning cost upon unexpected failure).
"""

from __future__ import annotations

from typing import Any

from homeai.core.types import ActionStatus, CandidateAction
from homeai.m07_planning.backward_search import backward_regression_search
from homeai.m07_planning.forward_search import forward_state_space_search
from homeai.m07_planning.graphplan import graphplan_search
from homeai.m07_planning.htn import htn_plan
from homeai.m07_planning.pddl_parser import build_routine_planning_problem
from homeai.m07_planning.pop import partial_order_plan
from homeai.m07_planning.strips import GroundAction, PlanResult, PlanningProblem


def solve_with_planner(problem: PlanningProblem, method: str = "htn") -> PlanResult:
    m = method.lower().strip()
    if m == "forward":
        return forward_state_space_search(problem, heuristic="relaxed_plan")
    if m == "backward":
        return backward_regression_search(problem)
    if m == "graphplan":
        return graphplan_search(problem)
    if m == "pop":
        return partial_order_plan(problem)
    return htn_plan(problem)


def ground_action_to_candidate(act: GroundAction, user_confirmed: bool = False) -> CandidateAction:
    """Map a STRIPS GroundAction like 'Lock(front_door_lock)' to a HomeMind CandidateAction."""
    raw = act.name
    if "(" in raw and raw.endswith(")"):
        op, arg = raw.split("(", 1)
        target = arg[:-1].split(",")[0].strip()
    else:
        op, target = raw, ""

    op_map = {
        "TurnOn": ("turn_on", {}),
        "TurnOff": ("turn_off", {}),
        "Dim": ("dim", {"brightness": 20}),
        "Lock": ("lock", {}),
        "Unlock": ("unlock", {}),
        "CloseBlinds": ("close", {}),
        "OpenBlinds": ("open", {}),
        "SetThermostatCool": ("set_temp", {"setpoint_c": 23.0, "mode": "cool"}),
        "SetThermostatEco": ("set_temp", {"setpoint_c": 25.0, "mode": "cool"}),
        "ArmAlarm": ("arm", {}),
        "DisarmAlarm": ("disarm", {}),
        "StartAppliance": ("turn_on", {}),
    }
    cmd_name, params = op_map.get(op, ("turn_on", {}))
    return CandidateAction(
        device_id=target,
        action=cmd_name,
        params=dict(params),
        source_module="Module VII (PlanningAgent)",
        reason=f"Planned action {act.name}",
        user_confirmed=user_confirmed,
    )


class SimplePlanningAgent:
    """Executes plans in AgentCore with mid-plan failure detection and automatic replanning."""

    def __init__(self, planner_method: str = "htn") -> None:
        self.planner_method = planner_method

    def run_routine(
        self,
        routine_name: str,
        agent_core: Any,
        *,
        user_confirmed: bool = False,
        simulate_midplan_failure_on_device: str | None = None,
        failure_after_step: int = 1,
    ) -> dict[str, Any]:
        failed_devices: set[str] = set()
        problem = build_routine_planning_problem(routine_name, failed_devices=failed_devices)
        plan_res = solve_with_planner(problem, method=self.planner_method)

        executed_steps: list[dict[str, Any]] = []
        replanned = False
        replan_count = 0

        idx = 0
        actions = list(plan_res.actions)
        while idx < len(actions):
            if (
                simulate_midplan_failure_on_device
                and idx == failure_after_step
                and simulate_midplan_failure_on_device not in failed_devices
            ):
                dev = agent_core.simulator.registry.get(simulate_midplan_failure_on_device)
                if dev is not None:
                    dev.failed = True

            act = actions[idx]
            cand = ground_action_to_candidate(act, user_confirmed=user_confirmed)
            exec_results, trace = agent_core.evaluate_and_execute(
                [cand], trigger=f"plan:{routine_name}"
            )
            res = exec_results[0]
            executed_steps.append(
                {
                    "plan_action": act.name,
                    "device_id": cand.device_id,
                    "status": res.status.value,
                    "message": res.message,
                    "trace_id": trace.decision_id,
                }
            )

            # Monitor: if device failed mid-plan, replan excluding that device!
            if res.status == ActionStatus.FAILED:
                failed_devices.add(cand.device_id)
                replanned = True
                replan_count += 1
                new_prob = build_routine_planning_problem(routine_name, failed_devices=failed_devices)
                new_plan = solve_with_planner(new_prob, method=self.planner_method)
                # Keep only remaining actions not already executed
                done_names = {s["plan_action"] for s in executed_steps if s["status"] == "executed"}
                actions = [a for a in new_plan.actions if a.name not in done_names]
                idx = 0
                continue

            idx += 1

        return {
            "routine": routine_name,
            "planner": plan_res.planner,
            "initial_plan": plan_res.action_names,
            "executed_steps": executed_steps,
            "replanned": replanned,
            "replan_count": replan_count,
            "failed_devices": sorted(failed_devices),
        }


def benchmark_all_planners(routine_name: str = "good_night") -> list[dict[str, Any]]:
    """Run all 5 planners (Forward, Backward, GraphPlan, POP, HTN) on a benchmark routine."""
    prob = build_routine_planning_problem(routine_name)
    rows: list[dict[str, Any]] = []
    for method in ("forward", "backward", "graphplan", "pop", "htn"):
        res = solve_with_planner(prob, method=method)
        rows.append(
            {
                "Planner": res.planner,
                "Found": res.found,
                "Plan Length": res.plan_length,
                "Nodes Expanded": res.nodes_expanded,
                "Time (ms)": round(res.runtime_ms, 3),
                "Extra": (
                    f"levels={res.details.get('levels')}" if "levels" in res.details
                    else f"linearizations={len(res.details.get('linearizations', []))}" if "linearizations" in res.details
                    else ""
                ),
            }
        )
    return rows
