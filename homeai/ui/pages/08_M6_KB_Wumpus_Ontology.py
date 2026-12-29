"""Page 8: M6 KB Agent, Wumpus World, Frames & Ontology Browser."""

import pandas as pd
import streamlit as st

from homeai.m06_knowledge import (
    ENVIRONMENT_AND_SEMANTICS,
    WUMPUS_PEAS,
    HomeTroubleshooter,
    HybridWumpusAgent,
    WumpusWorld,
    parse_hhmm,
)
from homeai.ui.components import get_orchestrator, module_badge

orch = get_orchestrator()
st.header("Module VI: KB Agent, Wumpus World, Frames & Ontology")
module_badge("Module VI", "TELL/ASK Agent, Wumpus World, Frames, Ontology, Events & Troubleshooter")

t1, t2, t3, t4, t5 = st.tabs(["Wumpus & Hazard Explorer", "Frames Browser", "Ontology & Queries", "Event Calculus", "Troubleshooter & Case Studies"])

with t1:
    skin = st.radio("Environment Skin", ["home", "classic"], horizontal=True)
    seed_w = st.number_input("Cave Seed", min_value=1, max_value=500, value=42)
    if st.button("Run KB Wumpus Agent"):
        w = WumpusWorld(seed=int(seed_w), pit_prob=0.18, skin=skin)
        res = HybridWumpusAgent().run_episode(w)
        st.metric("Score", res["score"])
        st.write(f"Won={res['won']} | Safe Climb Out={res['safe_climb_out']} | Alive={res['alive']} | Steps={res['steps']} | Unsafe Moves={res['entered_unsafe']}")
        st.dataframe(pd.DataFrame(res["history"]), use_container_width=True)
    st.json(WUMPUS_PEAS)
    st.json(ENVIRONMENT_AND_SEMANTICS)

with t2:
    frame_names = sorted(orch.frames.frames.keys())
    selected = st.selectbox("Inspect Frame", frame_names, index=frame_names.index("light_living"))
    st.write("Inherited / Overridden Slots:")
    slot_vals = {}
    for s_name in ("room", "power_watts", "risk_level", "state", "brightness", "setpoint_c", "hourly_cost_rs", "allowed_actions"):
        v = orch.frames.get_value(selected, s_name)
        if v is not None:
            slot_vals[s_name] = v
    st.json(slot_vals)

with t3:
    ent = st.text_input("Check Is-A (Entity or Category)", value="SmartBulb")
    cat = st.text_input("Target Category", value="ElectricalDevice")
    st.write(f"`is_a({ent}, {cat})` =", orch.ontology.is_a(ent, cat))
    min_w = st.slider("Query Kitchen Devices Drawing > Watts", 0, 2000, 1000, 100)
    st.dataframe(pd.DataFrame(orch.ontology.query_devices(room="Kitchen", min_watts=float(min_w))), use_container_width=True)
    st.subheader("Mental Beliefs")
    st.write([{"agent": b.agent, "prop": b.proposition, "val": str(b.value)} for b in orch.ontology.beliefs])

with t4:
    q_fluent = st.selectbox("Fluent", ["On(oven_stove)", "GridPower(house)", "On(tv_living)", "Open(front_door)"])
    q_time = st.text_input("Time (HH:MM)", value="18:05")
    try:
        holds, tr = orch.event_calculus.holds_at(q_fluent, parse_hhmm(q_time))
        st.write(f"Holds({q_fluent}, {q_time}) = **{holds}**")
        st.code("\n".join(tr))
    except Exception as exc:
        st.error(str(exc))

with t5:
    symp = st.selectbox("Symptom", ["AC not cooling", "High electricity bill", "Gas smell", "Device unresponsive"])
    dx = HomeTroubleshooter().diagnose(symp, {"window_open": True, "tariff_band": orch.core.current_percept.tariff_band})
    st.json(dx)
