"""HomeMind Streamlit Multi-Page Entry Point."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from homeai.ui.components import get_orchestrator

st.set_page_config(page_title="HomeMind AI Assistant", page_icon="H", layout="wide")

orch = get_orchestrator()

pages_dir = Path(__file__).resolve().parent / "pages"
pages = [
    st.Page(str(pages_dir / "01_Home_Dashboard.py"), title="1. Home Dashboard"),
    st.Page(str(pages_dir / "02_Assistant_Chat.py"), title="2. Assistant Chat"),
    st.Page(str(pages_dir / "03_M1_Agents_Ethics.py"), title="3. M1 Agents & Ethics"),
    st.Page(str(pages_dir / "04_M2_Uninformed_Search.py"), title="4. M2 Uninformed Search"),
    st.Page(str(pages_dir / "05_M3_Informed_Local_Search.py"), title="5. M3 Informed & Local"),
    st.Page(str(pages_dir / "06_M4_Games_CSP.py"), title="6. M4 Games & CSP"),
    st.Page(str(pages_dir / "07_M5_Logic_Console.py"), title="7. M5 Logic Console"),
    st.Page(str(pages_dir / "08_M6_KB_Wumpus_Ontology.py"), title="8. M6 KB, Wumpus & Ontology"),
    st.Page(str(pages_dir / "09_M7_Planner_Studio.py"), title="9. M7 Planner Studio"),
    st.Page(str(pages_dir / "10_M8_Probabilistic_Reasoning.py"), title="10. M8 Bayesian Reasoning"),
    st.Page(str(pages_dir / "11_M9_Machine_Learning_Lab.py"), title="11. M9 ML & RL Lab"),
    st.Page(str(pages_dir / "12_M10_Applications.py"), title="12. M10 Domain Packs"),
    st.Page(str(pages_dir / "13_Audit_Explanations_Privacy.py"), title="13. Audit & Privacy"),
    st.Page(str(pages_dir / "14_Settings.py"), title="14. Settings & 5-Min Demo"),
]

with st.sidebar:
    st.title("HomeMind AI")
    st.caption(f"Clock: {orch.core.current_percept.sim_time_str}")
    st.caption(f"LLM Mode: {orch.llm_client.active_provider}")
    st.caption(f"Tariff: {orch.core.current_percept.tariff_band} (Rs.{orch.core.current_percept.tariff_rate}/kWh)")

nav = st.navigation(pages)
nav.run()
