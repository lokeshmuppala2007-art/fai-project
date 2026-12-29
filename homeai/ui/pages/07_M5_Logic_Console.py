"""Page 7: M5 Logic Console."""

import streamlit as st

from homeai.m05_logic import (
    BASE_SAFETY_RULES_AND_FACTS,
    expr,
    fol_bc_ask,
    fol_fc_ask,
    fol_resolution,
    pl_resolution,
    tt_entails,
    unify_with_trace,
)
from homeai.ui.components import get_orchestrator, module_badge

orch = get_orchestrator()
st.header("Module V: Logic Console & Safety Supervisor")
module_badge("Module V", "Propositional & First-Order Logic, Unification, Chaining & Resolution")

tab1, tab2, tab3 = st.tabs(["Interactive Inference Console", "Home Safety Queries", "Unification & Rule Base"])

with tab1:
    default_kb = "GasLeak(Kitchen)\nDevice(oven_stove)\nIn(oven_stove, Kitchen)\nIgnition(oven_stove)\nGasLeak(r) & Device(d) & In(d, r) & Ignition(d) ==> ForbiddenTurnOn(d)"
    kb_text = st.text_area("Knowledge Base (one sentence per line):", value=default_kb, height=150)
    query_text = st.text_input("Query:", value="ForbiddenTurnOn(oven_stove)")
    method = st.selectbox("Inference Method", ["FOL Forward Chaining", "FOL Backward Chaining", "FOL Resolution", "PL TT-Entails", "PL Resolution"])

    if st.button("Run Inference"):
        lines = [ln.strip() for ln in kb_text.splitlines() if ln.strip()]
        if method == "FOL Forward Chaining":
            ans, trace, _ = fol_fc_ask(lines, query_text)
            st.write("Substitutions:", ans)
            st.code("\n".join(trace))
        elif method == "FOL Backward Chaining":
            ans, trace = fol_bc_ask(lines, query_text)
            st.write("Substitutions:", ans)
            st.code("\n".join(trace))
        elif method == "FOL Resolution":
            ok, trace = fol_resolution(lines, query_text)
            st.write("Entailed:", ok)
            st.code("\n".join(trace))
        elif method == "PL TT-Entails":
            st.write("Entailed:", tt_entails(lines, query_text))
        else:
            ok, trace = pl_resolution(lines, query_text)
            st.write("Entailed:", ok)
            st.code("\n".join(trace))

with tab2:
    q = st.selectbox("Safety Question", ["Is the kitchen safe?", "Which devices must be off when nobody is home?", "Why is the heater off?"])
    if st.button("Ask Safety Supervisor"):
        res = orch.core.safety_supervisor.answer_natural_query(q, orch.core.current_percept)
        st.info(res["answer"])
        st.code("\n".join(res["proof"]))

with tab3:
    t1 = st.text_input("Expr 1", value="In(d, Kitchen)")
    t2 = st.text_input("Expr 2", value="In(oven_stove, r)")
    if st.button("Unify"):
        mgu, steps = unify_with_trace(expr(t1), expr(t2))
        st.code("\n".join(steps))
    with st.expander(f"Safety Rule Base ({len(BASE_SAFETY_RULES_AND_FACTS)} rules/facts)"):
        st.code("\n".join(BASE_SAFETY_RULES_AND_FACTS))
