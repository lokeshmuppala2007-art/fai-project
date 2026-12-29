"""Page 4: M2 Uninformed Search Visualizer."""

import pandas as pd
import streamlit as st

from homeai.m02_uninformed import (
    ALGORITHM_PROPERTIES,
    EvacuationProblem,
    GridNavigationProblem,
    breadth_first_search,
    compare_uninformed_algorithms,
    depth_first_search,
    depth_limited_search,
    iterative_deepening_dfs,
    render_grid_search_figure,
    results_to_table_rows,
    uniform_cost_search,
)
from homeai.ui.components import get_orchestrator, module_badge

orch = get_orchestrator()
sim = orch.core.simulator

st.header("Module II: Uninformed Search Visualizer")
module_badge("Module II", "BFS, DFS, UCS, DLS, IDDFS Step-by-Step Grid Visualizer")

c1, c2, c3 = st.columns(3)
algo1 = c1.selectbox("Algorithm 1", ["BFS", "DFS", "UCS", "DLS", "IDDFS"], index=0)
algo2 = c2.selectbox("Algorithm 2 (Side-by-Side)", ["UCS", "BFS", "DFS", "DLS", "IDDFS"], index=0)
mode = c3.selectbox("Problem Mode", ["Grid Navigation (Weighted)", "Emergency Evacuation (Exits)"])

block_hall_door = st.checkbox("Block Living->Hallway Door (2,4) with Fire", value=False)
extra_blocked = {(2, 4)} if block_hall_door else set()

if mode.startswith("Grid"):
    gx = st.slider("Goal X", 0, 11, 10)
    gy = st.slider("Goal Y", 0, 9, 8)
    goal = (gx, gy)
    prob = GridNavigationProblem.from_simulator(sim, start=sim.registry.get("patrol_robot").pos, goal=goal, extra_blocked=extra_blocked)
    exits = [tuple(e["pos"]) for e in sim.exits]
else:
    goal = None
    prob = EvacuationProblem.from_simulator(sim, start=sim.registry.get("patrol_robot").pos, extra_blocked=extra_blocked)
    exits = list(prob.exits)

def _run(name: str):
    if name == "BFS":
        return breadth_first_search(prob, record_history=True)
    if name == "DFS":
        return depth_first_search(prob, record_history=True)
    if name == "UCS":
        return uniform_cost_search(prob, record_history=True)
    if name == "DLS":
        return depth_limited_search(prob, limit=12, record_history=True)
    return iterative_deepening_dfs(prob, max_depth=22, record_history=True)

r1 = _run(algo1)
r2 = _run(algo2)

max_frames = max(1, len(r1.history), len(r2.history))
frame_idx = st.slider("Animation Step (None = Final Path)", 0, max_frames, max_frames)
step_arg = None if frame_idx == max_frames else frame_idx

col_a, col_b = st.columns(2)
with col_a:
    st.pyplot(render_grid_search_figure(width=sim.width, height=sim.height, walls=sim.walls, obstacles=sim.obstacles, blocked=prob.blocked, exits=exits, start=prob.initial_state, goal=goal, result=r1, step_index=step_arg))
with col_b:
    st.pyplot(render_grid_search_figure(width=sim.width, height=sim.height, walls=sim.walls, obstacles=sim.obstacles, blocked=prob.blocked, exits=exits, start=prob.initial_state, goal=goal, result=r2, step_index=step_arg))

st.subheader("All 5 Uninformed Algorithms Comparison")
st.dataframe(pd.DataFrame(results_to_table_rows(compare_uninformed_algorithms(prob))), use_container_width=True)
st.subheader("Theoretical Properties")
st.table(pd.DataFrame(ALGORITHM_PROPERTIES))
