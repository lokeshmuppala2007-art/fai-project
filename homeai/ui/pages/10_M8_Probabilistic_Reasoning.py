"""Page 10: M8 Probabilistic Reasoning."""

import pandas as pd
import streamlit as st

from homeai.m08_uncertainty import (
    compare_approximate_vs_exact,
    decide_hazard_escalation,
    decide_preheat,
    diagnose_motion_sensor_fault,
    enumeration_ask,
    gibbs_ask,
    is_d_separated,
    likelihood_weighting_ask,
    render_bayes_net_figure,
    value_of_information_ask_user,
    variable_elimination_ask,
)
from homeai.ui.components import get_orchestrator, module_badge

orch = get_orchestrator()
st.header("Module VIII: Bayesian Networks & Probabilistic Reasoning")
module_badge("Module VIII", "Exact VE/Enum, Approximate Sampling, D-Separation & Expected Utility")

net_choice = st.selectbox("Select Bayesian Network", ["Occupancy BN", "Hazard (Noisy-OR) BN"])

if net_choice == "Occupancy BN":
    bn = orch.occ_bn
    st.pyplot(render_bayes_net_figure(bn, "Household Occupancy Bayesian Network"))
    c1, c2, c3, c4 = st.columns(4)
    tod = c1.selectbox("TimeOfDay", ["night", "morning", "workday", "evening"], index=2)
    motion = c2.selectbox("Motion", [True, False], index=1)
    wifi = c3.selectbox("PhoneWiFi", [True, False], index=0)
    pwr = c4.selectbox("PowerUse", ["high", "low"], index=0)
    ev = {"TimeOfDay": tod, "Motion": motion, "PhoneWiFi": wifi, "PowerUse": pwr}
    query_var = "Occupied"
else:
    bn = orch.haz_bn
    st.pyplot(render_bayes_net_figure(bn, "Smart-Home Hazard (Noisy-OR) Network"))
    c1, c2, c3 = st.columns(3)
    smoke = c1.checkbox("Smoke", value=True)
    co = c2.checkbox("CO / Gas", value=True)
    temp_sp = c3.checkbox("TempSpike", value=False)
    ev = {"Smoke": smoke, "CO": co, "TempSpike": temp_sp}
    query_var = st.selectbox("Query Variable", ["FireStart", "GasLeak", "Cooking"])

method = st.selectbox("Inference Method", ["Variable Elimination", "Enumeration", "Likelihood Weighting (5000)", "Gibbs MCMC (5000)"])
if method == "Variable Elimination":
    post = variable_elimination_ask(bn, query_var, ev)
elif method == "Enumeration":
    post = enumeration_ask(bn, query_var, ev)
elif method.startswith("Likelihood"):
    post = likelihood_weighting_ask(bn, query_var, ev, n_samples=5000, seed=42)
else:
    post = gibbs_ask(bn, query_var, ev, n_samples=5000, burn_in=400, seed=42)

st.subheader(f"Posterior P({query_var} | evidence)")
st.bar_chart(pd.DataFrame({"Probability": post}))

if net_choice == "Occupancy BN":
    p_occ = post[True]
    st.subheader("Expected Utility & Fault Diagnosis")
    st.json({
        "preheat_decision": decide_preheat(p_occ),
        "voi_ask_user": value_of_information_ask_user(p_occ),
        "sensor_fault_diagnosis": diagnose_motion_sensor_fault(bn, ev),
        "d_sep(PhoneWiFi, PowerUse | Occupied)": is_d_separated(bn, "PhoneWiFi", "PowerUse", {"Occupied"}),
    })
else:
    p_fire = variable_elimination_ask(bn, "FireStart", ev)[True]
    p_gas = variable_elimination_ask(bn, "GasLeak", ev)[True]
    st.json(decide_hazard_escalation(p_fire, p_gas))

if st.button("Compare Approximate Convergence vs Exact VE"):
    st.dataframe(pd.DataFrame(compare_approximate_vs_exact(bn, query_var, ev, sample_sizes=(100, 500, 2000, 5000))), use_container_width=True)
