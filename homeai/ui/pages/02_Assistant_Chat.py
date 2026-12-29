"""Page 2: Assistant Chat."""

import streamlit as st

from homeai.ui.components import get_orchestrator, module_badge

orch = get_orchestrator()
st.header("HomeMind Assistant Chat")
module_badge("LLM / Offline Parser + Full Orchestrator", "Natural Language -> Syllabus Modules -> Safety Supervisor")

presets = [
    "I'm going to bed, get the house ready and keep the bill low.",
    "Get to the kitchen fast, I think I smell gas.",
    "Why is the heater off?",
    "Schedule washing machine and EV charger tonight",
    "Unlock the front door",
    "Show monthly energy bill report",
]

chosen_preset = st.selectbox("Quick Prompts (Scenarios A-C & Tests)", ["Custom"] + presets)
user_text = st.text_input("Ask HomeMind:", value="" if chosen_preset == "Custom" else chosen_preset)
confirm_high = st.checkbox("Explicitly confirm HIGH-risk actions", value=False)

if st.button("Send Request") and user_text.strip():
    res = orch.handle_user_request(user_text.strip(), user_confirmed=confirm_high)
    st.session_state["last_chat_result"] = res

last = st.session_state.get("last_chat_result")
if last:
    st.success(last["explanation"])
    st.json({"Parsed HomeCommand": last["command"], "Status": last.get("status")})
    if last.get("pending_confirmations"):
        st.warning(f"Confirmation needed for HIGH-risk device(s): {last['pending_confirmations']}. Check the confirmation box and resend.")
    with st.expander("Why? (Reasoning Trace & Safety Proof)", expanded=True):
        st.text(last["trace"].to_plain_text())
