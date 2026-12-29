"""Page 3: M1 Agents & Ethics."""

import pandas as pd
import streamlit as st

from homeai.m01_agents import (
    AI_DEFINITION,
    HOMEMIND_AI_MAP,
    INDUSTRY_APPLICATIONS,
    RECENT_ADVANCEMENTS,
    TYPES_OF_AI,
    FairnessConflictResolver,
    compare_agents,
    get_environment_classification,
    peas_as_table_rows,
)
from homeai.ui.components import get_orchestrator, module_badge

orch = get_orchestrator()
st.header("Module I: Intelligent Agents, PEAS, AI Map & Ethics")
module_badge("Module I", "PEAS, 5 Agent Types, AI Landscape & Ethics")

st.info(AI_DEFINITION)

tab1, tab2, tab3, tab4 = st.tabs(["PEAS & Environment", "5 Agent Types Benchmark", "AI Map & Advancements", "Ethics & Fairness"])

with tab1:
    st.subheader("PEAS Specification")
    st.table(pd.DataFrame(peas_as_table_rows()))
    st.subheader("Task Environment Classification")
    st.table(pd.DataFrame(get_environment_classification()))

with tab2:
    days = st.slider("Simulation Days", 1, 5, 2)
    if st.button("Run 5-Agent Comparison"):
        df = pd.DataFrame(compare_agents(seed=42, days=days))
        st.dataframe(df, use_container_width=True)
        st.bar_chart(df.set_index("Agent")[["Energy Cost (Rs.)", "Comfort Score (/100)"]])

with tab3:
    st.subheader("HomeMind AI Map (Narrow AI)")
    st.dataframe(pd.DataFrame(HOMEMIND_AI_MAP), use_container_width=True)
    st.subheader("Types of AI")
    st.dataframe(pd.DataFrame(TYPES_OF_AI), use_container_width=True)
    st.subheader("Industry Applications & Recent Advancements")
    st.dataframe(pd.DataFrame(INDUSTRY_APPLICATIONS), use_container_width=True)
    st.dataframe(pd.DataFrame(RECENT_ADVANCEMENTS), use_container_width=True)

with tab4:
    st.subheader("Fairness Conflict Resolver")
    t_asha = st.slider("Asha Preferred Temp (C)", 19.0, 27.0, 23.0, 0.5)
    t_ravi = st.slider("Ravi Preferred Temp (C)", 19.0, 27.0, 21.5, 0.5)
    t_meera = st.slider("Meera (Elderly) Preferred Temp (C)", 19.0, 27.0, 24.5, 0.5)
    target, rule_txt = FairnessConflictResolver().resolve_temperature([
        {"id": "asha", "name": "Asha", "role": "adult", "preferred_temp_c": t_asha},
        {"id": "ravi", "name": "Ravi", "role": "adult", "preferred_temp_c": t_ravi},
        {"id": "meera", "name": "Meera", "role": "elderly", "preferred_temp_c": t_meera},
    ])
    st.metric("Fair Target Setpoint", f"{target} C")
    st.caption(rule_txt)
