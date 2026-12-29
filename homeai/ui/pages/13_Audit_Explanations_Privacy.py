"""Page 13: Audit Log, Explanations & Privacy Controls."""

import pandas as pd
import streamlit as st

from homeai.ui.components import get_orchestrator, module_badge

orch = get_orchestrator()
st.header("Audit Log, Reasoning Traces & Privacy Controls")
module_badge("Modules I, V, X", "Accountability, Explainability ('Why?') & DPDP Privacy Controls")

tab1, tab2, tab3 = st.tabs(["Append-Only Audit Log", "Reasoning Trace Explorer ('Why?')", "Privacy & Consent Controls"])

with tab1:
    entries = orch.core.audit_log.entries()
    if entries:
        df = pd.DataFrame([
            {
                "Timestamp": e.timestamp,
                "Trigger": e.trigger,
                "Module": e.module,
                "Device": e.device_id,
                "Action": e.action,
                "Status": e.status,
                "Safety": e.safety_verdict,
                "Occupant": e.occupant_id,
                "Reason": e.reason,
            }
            for e in entries
        ])
        st.dataframe(df, use_container_width=True)
        st.download_button("Export Audit JSON", orch.core.audit_log.export_json(), file_name="homemind_audit.json")
    else:
        st.info("No audit entries recorded yet. Trigger an assistant action or simulation step.")

with tab2:
    traces = orch.core.explanations.all_traces()
    if traces:
        selected = st.selectbox("Select Decision Trace", [f"{t.decision_id} | {t.trigger} | {t.summary}" for t in reversed(traces)])
        tid = selected.split(" | ")[0]
        tr = orch.core.explanations.get(tid)
        if tr:
            st.text(tr.to_plain_text())
    else:
        st.info("No reasoning traces recorded yet.")

with tab3:
    occ_id = st.selectbox("Select Occupant", list(orch.core.privacy.consent.keys()))
    cur = orch.core.privacy.consent[occ_id]
    c_track = st.checkbox("Consent: Presence & Wearable Tracking", value=cur["tracking"])
    c_ana = st.checkbox("Consent: Habit Analytics", value=cur["analytics"])
    if st.button("Update Consent"):
        orch.core.privacy.set_consent(occ_id, c_track, c_ana)
        st.success(f"Updated consent for {occ_id}.")
    if st.button("Forget My Data (Anonymize Audit Records)"):
        res = orch.core.privacy.forget_my_data(occ_id, audit_log=orch.core.audit_log)
        st.warning(f"Anonymized {res['audit_entries_anonymized']} audit entries and revoked consent for {occ_id}.")
