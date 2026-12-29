"""Page 11: M9 Machine Learning Lab."""

import pandas as pd
import streamlit as st

from homeai.data.loaders import load_sensors_log
from homeai.m01_agents.agents import LearningAgent
from homeai.m09_learning import compare_classifiers, train_val_test_split
from homeai.ui.components import get_orchestrator, module_badge

orch = get_orchestrator()
suite = orch.learning

st.header("Module IX: Machine Learning & Reinforcement Learning Lab")
module_badge("Module IX", "Decision Trees, Naive Bayes/MLE, EM, k-NN & Q-Learning Thermostat")

if st.button("Retrain All Module IX Models on Latest Logs"):
    suite.train_all(save_artifacts=True)
    st.success("Retrained and saved all Module IX models!")

m = suite.metrics_summary
t1, t2, t3, t4, t5 = st.tabs(["Decision Tree", "Naive Bayes & MLE", "EM Clusters", "k-NN Scene Recommender", "RL Thermostat"])

with t1:
    st.metric("Light Preference Test Accuracy", f"{m['decision_tree_light']['accuracy']:.2%}")
    st.metric("AC Preference Test Accuracy", f"{m['decision_tree_ac']['accuracy']:.2%}")
    st.subheader("Exported IF-THEN Rules (Integrated with Module V/VI KB)")
    st.code("\n".join(orch.learned_rules[:10]))

with t2:
    st.metric("Activity Recognition Accuracy", f"{m['naive_bayes_activity']['accuracy']:.2%}")
    st.metric("Linear Regression Bill R2", f"{m['linear_regression_bill']['r2']:.3f}")
    st.metric("Occupancy BN MLE KL-Divergence", f"{m['mle_occ_kl']:.4f}")

with t3:
    st.write("Monotone Log-Likelihood Verified:", m["em_log_likelihood_monotone"])
    st.write("Discovered Latent Household Routines:", m["em_clusters"])
    st.line_chart(pd.DataFrame({"EM Log-Likelihood": suite.routine_em.log_likelihoods_}))

with t4:
    st.metric("Best Cross-Validated k", m["knn_scene"]["best_k"])
    st.metric("Scene Recommender Accuracy", f"{m['knn_scene']['accuracy']:.2%}")
    if st.button("Run Classifier Comparison (DT vs NB vs k-NN)"):
        df = load_sensors_log()
        feats = ["hour", "motion", "kitchen_motion", "lux", "power_watts", "co2_ppm"]
        X_tr, _, X_te, y_tr, _, y_te = train_val_test_split(df[feats].values[:1200], df["true_activity"].values[:1200], train_frac=0.7, val_frac=0.0, seed=42)
        st.dataframe(pd.DataFrame(compare_classifiers(X_tr, y_tr, X_te, y_te, feats)), use_container_width=True)

with t5:
    rl = m["rl_thermostat"]
    st.metric("Q-Learning Daily Savings vs Fixed Schedule", f"{rl['cost_savings_vs_fixed_pct']}%")
    rl_table = pd.DataFrame([
        {"Policy": name, **rl[key]}
        for name, key in [("Q-Learning (RL)", "q_learning"), ("Fixed Schedule", "fixed_schedule"), ("Always On", "always_on"), ("Module I Reflex", "reflex_rule")]
    ])
    st.dataframe(rl_table, use_container_width=True)
    st.line_chart(pd.Series(suite.q_thermostat.episode_rewards).rolling(25, min_periods=1).mean())
    if st.button("Deploy Learned Policy into AgentCore"):
        orch.core.agent = LearningAgent(seed=orch.seed)
        suite.wire_into_learning_agent(orch.core.agent)
        st.success("Deployed trained Q-Learning + Decision Tree policy into LearningAgent!")
