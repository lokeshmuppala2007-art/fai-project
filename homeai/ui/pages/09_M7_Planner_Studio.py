"""Page 9: M7 Planner Studio."""

import pandas as pd
import streamlit as st

from homeai.m07_planning import (
    SimplePlanningAgent,
    benchmark_all_planners,
    build_routine_planning_problem,
    graphplan_search,
    partial_order_plan,
    render_planning_graph_figure,
    solve_with_planner,
)
from homeai.ui.components import get_orchestrator, module_badge

orch = get_orchestrator()
st.header("Module VII: State-Space Planner Studio")
module_badge("Module VII", "STRIPS, Forward/Backward, Planning Graph, GraphPlan, POP & HTN")

routine = st.selectbox("Choose Routine Goal", ["good_night", "leaving_home", "movie_night", "morning_routine", "prepare_for_guests"])
planner_method = st.selectbox("Choose Planner", ["htn", "pop", "graphplan", "forward", "backward"])

prob = build_routine_planning_problem(routine)
res = solve_with_planner(prob, method=planner_method)

c1, c2, c3 = st.columns(3)
c1.metric("Plan Found", str(res.found))
c2.metric("Plan Length", res.plan_length)
c3.metric("Nodes Expanded", res.nodes_expanded)

st.subheader("Generated Action Plan")
st.write(res.action_names)

if planner_method == "graphplan" and "planning_graph" in res.details:
    st.pyplot(render_planning_graph_figure(res.details["planning_graph"], max_levels=2))
elif planner_method == "pop":
    st.write("Causal Links:", res.details.get("causal_links", []))
    st.write("Valid Topological Linearizations (sample):", res.details.get("linearizations", [])[:4])
elif planner_method == "htn":
    st.json(res.details.get("hierarchy", []))

st.subheader("Benchmark Across All 5 Planners")
st.dataframe(pd.DataFrame(benchmark_all_planners(routine)), use_container_width=True)

st.subheader("Execute in Simulator (with Optional Mid-Plan Failure & Replanning)")
fail_mid = st.checkbox("Simulate mid-plan failure on `light_kitchen`", value=False)
if st.button("Execute Plan in Simulator"):
    run = SimplePlanningAgent(planner_method).run_routine(
        routine,
        orch.core,
        user_confirmed=True,
        simulate_midplan_failure_on_device="light_kitchen" if fail_mid else None,
        failure_after_step=1,
    )
    if fail_mid:
        dev = orch.core.simulator.registry.get("light_kitchen")
        if dev:
            dev.failed = False
    st.write("Replanned:", run["replanned"], "| Replan Count:", run["replan_count"])
    st.dataframe(pd.DataFrame(run["executed_steps"]), use_container_width=True)
