"""Page 5: M3 Informed & Local Search Lab."""

import numpy as np
import pandas as pd
import streamlit as st

from homeai.m02_uninformed import GridNavigationProblem, breadth_first_search, render_grid_search_figure, results_to_table_rows, uniform_cost_search
from homeai.m03_informed import (
    HEURISTIC_METADATA,
    ThermostatScheduleProblem,
    astar_search,
    compare_beam_widths,
    greedy_best_first_search,
    make_grid_heuristic,
    random_restart_hill_climbing,
    steepest_ascent_hill_climbing,
)
from homeai.ui.components import get_orchestrator, module_badge

orch = get_orchestrator()
sim = orch.core.simulator

st.header("Module III: Informed Search & Local Search Lab")
module_badge("Module III", "Greedy Best-First, A*, Hill-Climbing & Beam Search")

tab1, tab2 = st.tabs(["A* & Greedy Pathfinding", "Hill-Climbing & Beam Thermostat Schedule"])

with tab1:
    h_choice = st.selectbox("A* Heuristic", ["manhattan", "euclidean", "room_graph", "inadmissible_3x"])
    goal = (10, 8)
    prob = GridNavigationProblem.from_simulator(sim, start=(1, 2), goal=goal, use_uniform_cost=False)
    res_all = [
        breadth_first_search(prob, record_history=True),
        uniform_cost_search(prob, record_history=True),
        greedy_best_first_search(prob, make_grid_heuristic("manhattan", goal=goal), record_history=True),
        astar_search(prob, make_grid_heuristic(h_choice, goal=goal, sim=sim), record_history=True, algorithm_name=f"A* ({h_choice})"),
    ]
    st.dataframe(pd.DataFrame(results_to_table_rows(res_all)), use_container_width=True)
    st.pyplot(render_grid_search_figure(width=sim.width, height=sim.height, walls=sim.walls, obstacles=sim.obstacles, blocked=prob.blocked, exits=[tuple(e["pos"]) for e in sim.exits], start=(1, 2), goal=goal, result=res_all[-1]))
    st.table(pd.DataFrame(HEURISTIC_METADATA))

with tab2:
    pref = st.slider("Preferred Occupied Temp (C)", 20.0, 26.0, 23.0, 0.5)
    if st.button("Optimize 24-Hour Thermostat Schedule"):
        sp = ThermostatScheduleProblem(preferred_temp_c=pref)
        init = sp.random_state(np.random.default_rng(42))
        hc = steepest_ascent_hill_climbing(sp, init, max_steps=100)
        rr = random_restart_hill_climbing(sp, n_restarts=8, seed=42, max_steps=100)
        beams = compare_beam_widths(sp, widths=(1, 3, 5, 10), seed=42)
        st.write("Plain HC Score:", hc.best_score, "| Random-Restart HC Score:", rr.best_score)
        st.line_chart(pd.DataFrame({"Setpoint (C)": list(rr.best_state)}))
        st.dataframe(pd.DataFrame(beams), use_container_width=True)
