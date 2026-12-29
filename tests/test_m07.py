"""Acceptance and property tests for Module VII: State Space Planning."""

from homeai.core.agent_core import AgentCore
from homeai.m07_planning import (
    PlanningGraph,
    SimplePlanningAgent,
    benchmark_all_planners,
    build_routine_planning_problem,
    compare_blind_vs_informed_planning,
    graphplan_search,
    htn_plan,
    parse_pddl_domain,
    partial_order_plan,
    solve_with_planner,
    verify_plan_in_strips,
)


def test_pddl_parser_and_all_planners_solve_benchmark_routines():
    domain = parse_pddl_domain()
    assert domain["name"] == "homemind"
    assert "Lock" in domain["schemas"]
    assert "ArmAlarm" in domain["schemas"]

    routines = ("good_night", "leaving_home", "movie_night", "morning_routine", "prepare_for_guests")
    for routine in routines:
        prob = build_routine_planning_problem(routine)
        for method in ("forward", "backward", "graphplan", "pop", "htn"):
            res = solve_with_planner(prob, method=method)
            assert res.found, f"{method} failed on {routine}"
            ok, msg = verify_plan_in_strips(prob, res.actions)
            assert ok, f"{method} plan invalid on {routine}: {msg}"


def test_graphplan_minimum_levels_and_level_off():
    # movie_night goals are mutually independent -> 1 parallel level
    movie = build_routine_planning_problem("movie_night")
    gp_movie = graphplan_search(movie)
    assert gp_movie.found
    assert gp_movie.details["levels"] == 1

    # good_night needs Lock(front_door_lock) before ArmAlarm(alarm_siren) -> minimum 2 levels
    night = build_routine_planning_problem("good_night")
    gp_night = graphplan_search(night)
    assert gp_night.found
    assert gp_night.details["levels"] == 2

    pg = PlanningGraph(night)
    assert pg.level_sum_heuristic() >= 2.0


def test_pop_threats_resolved_and_all_linearizations_valid():
    prob = build_routine_planning_problem("good_night")
    pop_res = partial_order_plan(prob)
    assert pop_res.found
    assert pop_res.details["unresolved_threats"] == []

    pop_plan = pop_res.details["pop_plan"]
    linearizations = pop_plan.linearizations(limit=8)
    assert len(linearizations) >= 2
    for lin in linearizations:
        ok, msg = verify_plan_in_strips(prob, lin)
        assert ok, msg
        names = [a.name for a in lin]
        assert names.index("Lock(front_door_lock)") < names.index("ArmAlarm(alarm_siren)")


def test_htn_vs_flat_and_replanning_on_device_failure():
    prob = build_routine_planning_problem("good_night")
    cmp_rows = compare_blind_vs_informed_planning(prob)
    assert all(r["Found"] for r in cmp_rows)
    htn_res = htn_plan(prob)
    assert htn_res.found
    assert verify_plan_in_strips(prob, htn_res.actions)[0]

    bench = benchmark_all_planners("good_night")
    assert len(bench) == 5

    # Execution monitoring + replanning when a device fails mid-plan
    core = AgentCore(seed=42)
    agent = SimplePlanningAgent(planner_method="htn")
    run = agent.run_routine(
        "good_night",
        core,
        user_confirmed=True,
        simulate_midplan_failure_on_device="light_kitchen",
        failure_after_step=1,
    )
    assert run["replanned"] is True
    assert run["replan_count"] >= 1
    assert "light_kitchen" in run["failed_devices"]
    assert any(s["device_id"] == "alarm_siren" and s["status"] == "executed" for s in run["executed_steps"])
