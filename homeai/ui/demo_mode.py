"""8-Step Guided 5-Minute Demo Mode (Section 16)."""

from __future__ import annotations

from typing import Any

from homeai.core.orchestrator import HomeMindOrchestrator
from homeai.m01_agents.agents import compare_agents
from homeai.m02_uninformed.bfs import breadth_first_search
from homeai.m02_uninformed.problem import EvacuationProblem
from homeai.m02_uninformed.ucs import uniform_cost_search
from homeai.m03_informed.astar import astar_search
from homeai.m03_informed.heuristics import make_grid_heuristic
from homeai.m04_games_csp.appliance_csp import solve_optimal_appliance_schedule
from homeai.m04_games_csp.connect4 import ConnectFourGame
from homeai.m04_games_csp.mcts import mcts_search
from homeai.m06_knowledge.wumpus_agent import HybridWumpusAgent
from homeai.m06_knowledge.wumpus_world import WumpusWorld
from homeai.m07_planning.pddl_parser import build_routine_planning_problem
from homeai.m07_planning.planning_agent import SimplePlanningAgent
from homeai.m08_uncertainty.decision_utility import decide_hazard_escalation
from homeai.m08_uncertainty.variable_elimination import variable_elimination_ask
from homeai.m10_applications import (
    run_agriculture_scenario,
    run_finance_30day_scenario,
    run_governance_scenario,
    run_healthcare_scenario,
)


DEMO_STEPS = [
    ("Step 1 (M1)", "PEAS, AI Map & Five Agent Types Comparison"),
    ("Step 2 (M2/M3)", "Gas Leak Evacuation: BFS vs UCS vs A*"),
    ("Step 3 (M4)", "Connect-Four vs MCTS & Appliance Scheduling CSP"),
    ("Step 4 (M5/M6)", "Kitchen Safety Proof Tree, Wumpus Explorer & Ontology"),
    ("Step 5 (M7)", "Good Night HTN/POP Planning & Mid-Plan Device Failure Replanning"),
    ("Step 6 (M8)", "Bayesian Sensor Belief Updates & Expected-Utility Decision"),
    ("Step 7 (M9)", "Learned Decision Tree Rules, EM Routines & RL Thermostat Savings"),
    ("Step 8 (M10 & Audit)", "4 Domain Pack KPIs, Ethics & Append-Only Audit Trail"),
]


def run_demo_step(step_index: int, orch: HomeMindOrchestrator) -> dict[str, Any]:
    """Execute one step of the Section 16 5-minute demo script deterministically."""
    if step_index == 0:
        rows = compare_agents(seed=42, days=1)
        return {"title": DEMO_STEPS[0][1], "module": "Module I", "agent_comparison": rows}

    if step_index == 1:
        sim = orch.core.simulator
        sim.trigger_event("gas_leak", "Kitchen", cell=(8, 4))
        evac = EvacuationProblem.from_simulator(sim, start=(2, 2))
        bfs_r = breadth_first_search(evac)
        ucs_r = uniform_cost_search(evac)
        ast_r = astar_search(evac, make_grid_heuristic("evacuation", goals=evac.exits))
        sim.clear_event("gas_leak")
        return {
            "title": DEMO_STEPS[1][1],
            "module": "Modules II & III",
            "results": [
                {"Algo": "BFS", "Cost": bfs_r.path_cost, "Expanded": bfs_r.nodes_expanded, "Exit": bfs_r.states[-1]},
                {"Algo": "UCS", "Cost": ucs_r.path_cost, "Expanded": ucs_r.nodes_expanded, "Exit": ucs_r.states[-1]},
                {"Algo": "A*", "Cost": ast_r.path_cost, "Expanded": ast_r.nodes_expanded, "Exit": ast_r.states[-1]},
            ],
        }

    if step_index == 2:
        c4 = ConnectFourGame()
        mcts_r = mcts_search(c4, c4.initial_state, iterations=120, seed=42)
        csp_opt = solve_optimal_appliance_schedule()
        return {
            "title": DEMO_STEPS[2][1],
            "module": "Module IV",
            "mcts_move": f"Column {mcts_r.best_action} (win_est={mcts_r.value}, nodes={mcts_r.nodes_expanded})",
            "appliance_schedule": csp_opt["result"].assignment,
            "total_cost_rs": csp_opt["total_cost_rs"],
        }

    if step_index == 3:
        safety_q = orch.core.safety_supervisor.answer_natural_query("Is the kitchen safe?", orch.core.current_percept)
        w = WumpusWorld(pits={(3, 1), (3, 3), (4, 4)}, wumpus=(1, 3), gold=(2, 3), skin="home")
        w_res = HybridWumpusAgent().run_episode(w)
        kitchen_devs = orch.ontology.query_devices(room="Kitchen", min_watts=1000.0)
        return {
            "title": DEMO_STEPS[3][1],
            "module": "Modules V & VI",
            "safety_query": safety_q,
            "wumpus_result": {"won": w_res["won"], "score": w_res["score"], "steps": w_res["steps"]},
            "kitchen_heavy_devices": kitchen_devs,
        }

    if step_index == 4:
        run = SimplePlanningAgent("htn").run_routine(
            "good_night",
            orch.core,
            user_confirmed=True,
            simulate_midplan_failure_on_device="light_kitchen",
            failure_after_step=1,
        )
        # Restore device after demo
        dev = orch.core.simulator.registry.get("light_kitchen")
        if dev:
            dev.failed = False
        return {
            "title": DEMO_STEPS[4][1],
            "module": "Module VII",
            "initial_plan": run["initial_plan"],
            "replanned": run["replanned"],
            "failed_devices": run["failed_devices"],
            "steps_executed": len(run["executed_steps"]),
        }

    if step_index == 5:
        p_occ = variable_elimination_ask(orch.occ_bn, "Occupied", {"TimeOfDay": "evening", "Motion": False, "PhoneWiFi": True})[True]
        p_fire = variable_elimination_ask(orch.haz_bn, "FireStart", {"Smoke": True, "CO": True})[True]
        eu = decide_hazard_escalation(p_fire)
        return {
            "title": DEMO_STEPS[5][1],
            "module": "Module VIII",
            "p_occupied": round(p_occ, 4),
            "p_fire_given_smoke_co": round(p_fire, 4),
            "escalation_decision": eu,
        }

    if step_index == 6:
        m = orch.learning.metrics_summary
        return {
            "title": DEMO_STEPS[6][1],
            "module": "Module IX",
            "dt_accuracy": m["decision_tree_light"]["accuracy"],
            "sample_rules": orch.learned_rules[:4],
            "em_clusters": m["em_clusters"],
            "rl_savings_pct": m["rl_thermostat"]["cost_savings_vs_fixed_pct"],
            "rl_vs_fixed": m["rl_thermostat"],
        }

    return {
        "title": DEMO_STEPS[7][1],
        "module": "Module X & Audit",
        "healthcare_kpis": run_healthcare_scenario()["kpis"],
        "finance_kpis": run_finance_30day_scenario()["kpis"],
        "agriculture_kpis": run_agriculture_scenario()["kpis"],
        "governance_kpis": run_governance_scenario()["kpis"],
        "audit_entries": len(orch.core.audit_log.entries()),
    }
