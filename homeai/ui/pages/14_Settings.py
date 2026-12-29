"""Page 14: Settings, Layout Editor & Guided 5-Minute Demo Mode."""

import streamlit as st

from homeai.core.config import AppSettings
from homeai.llm.llm_client import LLMClient
from homeai.ui.components import get_orchestrator, module_badge
from homeai.ui.demo_mode import DEMO_STEPS, run_demo_step

orch = get_orchestrator()
st.header("Settings, Floor-Plan Editor & 5-Minute Guided Demo")
module_badge("Core & All Modules", "Provider Settings, Reproducibility Seed, Layout Editor & Guided Demo")

tab1, tab2, tab3 = st.tabs(["5-Minute Guided Demo Mode", "LLM & Seed Settings", "Floor-Plan Wall/Obstacle Editor"])

with tab1:
    st.subheader("Interactive 8-Step Viva / 5-Minute Demo Runner (Section 16)")
    if "demo_step" not in st.session_state:
        st.session_state["demo_step"] = 0

    col_prev, col_next, col_run_all = st.columns(3)
    if col_prev.button("Previous Step"):
        st.session_state["demo_step"] = max(0, st.session_state["demo_step"] - 1)
    if col_next.button("Next Step"):
        st.session_state["demo_step"] = min(len(DEMO_STEPS) - 1, st.session_state["demo_step"] + 1)

    cur_idx = st.selectbox("Jump to Demo Step", range(len(DEMO_STEPS)), index=st.session_state["demo_step"], format_func=lambda i: f"{DEMO_STEPS[i][0]}: {DEMO_STEPS[i][1]}")
    st.session_state["demo_step"] = cur_idx

    if st.button("Execute Current Demo Step", type="primary"):
        out = run_demo_step(cur_idx, orch)
        st.success(f"Completed {out['title']} ({out['module']})")
        st.json(out)

with tab2:
    prov = st.selectbox("LLM Provider", ["offline", "gemini", "openai"], index=["offline", "gemini", "openai"].index(orch.settings.llm_provider))
    seed_val = st.number_input("Random Seed", min_value=0, max_value=99999, value=orch.seed)
    if st.button("Apply Settings & Reset"):
        orch.settings = AppSettings(
            llm_provider=prov,
            google_api_key=orch.settings.google_api_key,
            openai_api_key=orch.settings.openai_api_key,
            seed=int(seed_val),
        )
        orch.llm_client = LLMClient(orch.settings)
        orch.seed = int(seed_val)
        orch.core.reset(seed=int(seed_val))
        st.success(f"Applied provider={prov} (effective={orch.llm_client.active_provider}), seed={seed_val}.")

with tab3:
    sim = orch.core.simulator
    st.write(f"Current Grid: {sim.width}x{sim.height} | Obstacles: {sorted(sim.obstacles)}")
    ox = st.number_input("Cell X (0-11)", 0, 11, 3)
    oy = st.number_input("Cell Y (0-9)", 0, 9, 2)
    c_add, c_rem = st.columns(2)
    if c_add.button("Add Obstacle at (X, Y)"):
        sim.obstacles.add((int(ox), int(oy)))
        st.success(f"Added obstacle at ({ox}, {oy}).")
    if c_rem.button("Remove Obstacle at (X, Y)"):
        sim.obstacles.discard((int(ox), int(oy)))
        st.info(f"Removed obstacle at ({ox}, {oy}).")
