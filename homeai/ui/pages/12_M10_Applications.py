"""Page 12: M10 Applications (Healthcare / Finance / Agriculture / Governance)."""

from pathlib import Path
import pandas as pd
import streamlit as st

from homeai.m10_applications import (
    run_agriculture_scenario,
    run_finance_30day_scenario,
    run_governance_scenario,
    run_healthcare_scenario,
)
from homeai.ui.components import module_badge

st.header("Module X: Real-World AI Domain Packs")
module_badge("Module X", "Healthcare, Finance (Flagship 30-Day), Agriculture & Governance")

domain = st.selectbox("Select Domain Pack", ["Finance (Flagship 30-Day)", "Healthcare (Elderly Care)", "Agriculture (Smart Irrigation)", "Governance (DPDP & Compliance)"])
docs_dir = Path(__file__).resolve().parents[3] / "docs" / "case_studies"

if domain.startswith("Finance"):
    out = run_finance_30day_scenario(seed=42)
    cols = st.columns(4)
    for idx, (k, v) in enumerate(list(out["kpis"].items())[:4]):
        cols[idx].metric(k, str(v))
    st.line_chart(pd.DataFrame({
        "Baseline Cumulative (Rs.)": pd.Series(out["daily_baseline_costs"]).cumsum(),
        "HomeMind Cumulative (Rs.)": pd.Series(out["daily_optimized_costs"]).cumsum(),
    }))
    st.json(out["kpis"])
    with st.expander("Case Study: Finance"):
        st.markdown((docs_dir / "finance.md").read_text(encoding="utf-8"))

elif domain.startswith("Healthcare"):
    fall = st.checkbox("Simulate Elderly Fall Event", value=True)
    preauth = st.checkbox("Pre-authorized Paramedic Door Unlock", value=False)
    out = run_healthcare_scenario(fall_triggered=fall, pre_authorized_paramedics=preauth)
    st.json(out["kpis"])
    st.write("Medication Schedule (CSP):", out["med_schedule"])
    st.write("FOL Care Actions:", out["care_rules"])
    with st.expander("Case Study: Healthcare"):
        st.markdown((docs_dir / "healthcare.md").read_text(encoding="utf-8"))

elif domain.startswith("Agriculture"):
    out = run_agriculture_scenario(seed=42)
    st.json(out["kpis"])
    st.write("STRIPS Irrigation Plan:", out["irrigation_plan"])
    with st.expander("Case Study: Agriculture"):
        st.markdown((docs_dir / "agriculture.md").read_text(encoding="utf-8"))

else:
    out = run_governance_scenario()
    st.json(out["kpis"])
    st.subheader("Compliant Config Audit")
    st.dataframe(pd.DataFrame(out["compliant_audit"]["details"]), use_container_width=True)
    st.subheader("Deliberately Non-Compliant Config Audit")
    st.dataframe(pd.DataFrame(out["non_compliant_audit"]["details"]), use_container_width=True)
    with st.expander("Case Study: Governance"):
        st.markdown((docs_dir / "governance.md").read_text(encoding="utf-8"))
