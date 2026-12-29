"""Page 1: Home Dashboard."""

import pandas as pd
import streamlit as st

from homeai.ui.components import get_orchestrator, module_badge, render_live_floorplan

orch = get_orchestrator()
sim = orch.core.simulator

st.header("Home Dashboard")
module_badge("Simulator & Module I/VIII", "Live Floor Plan, Sensors, Tariff & Hazards")

col_ctrl1, col_ctrl2, col_ctrl3, col_ctrl4 = st.columns(4)
if col_ctrl1.button("Step +1 Tick (5 min)"):
    orch.core.step_tick()
    st.rerun()
if col_ctrl2.button("Step +12 Ticks (1 hr)"):
    for _ in range(12):
        orch.core.step_tick()
    st.rerun()
if col_ctrl3.button("Reset Home"):
    orch.core.reset(seed=orch.seed)
    st.rerun()

trig = col_ctrl4.selectbox("Trigger Event", ["None", "gas_leak", "smoke", "fire", "intruder", "power_outage", "elderly_fall", "heat_wave"])
if trig != "None" and st.button(f"Inject {trig}"):
    sim.trigger_event(trig, "Kitchen")
    orch.core.current_percept = sim.refresh_percept()
    st.rerun()
if st.button("Clear All Hazards"):
    sim.clear_event(None)
    orch.core.current_percept = sim.refresh_percept()
    st.rerun()

ev_state = sim.events.active
active_list = []
if ev_state.gas_leak_rooms:
    active_list.append(f"Gas Leak: {', '.join(sorted(ev_state.gas_leak_rooms))}")
if ev_state.smoke_rooms:
    active_list.append(f"Smoke: {', '.join(sorted(ev_state.smoke_rooms))}")
if ev_state.fire_rooms:
    active_list.append(f"Fire: {', '.join(sorted(ev_state.fire_rooms))}")
if ev_state.intruder_detected:
    active_list.append("Intruder Detected")
if ev_state.power_outage:
    active_list.append("Power Outage")
if ev_state.elderly_fall_id:
    active_list.append(f"Elderly Fall: {ev_state.elderly_fall_id}")
if ev_state.heat_wave:
    active_list.append("Heat Wave")
if active_list:
    st.warning("Active Hazards / Events: " + " | ".join(active_list))

p = orch.core.current_percept
m1, m2, m3, m4 = st.columns(4)
m1.metric("Outdoor Temp", f"{p.outdoor_temp_c:.1f} C")
m2.metric("Living Temp", f"{p.room_sensors['Living Room']['temp_c']:.1f} C")
m3.metric("Total Power", f"{sim.registry.total_power_watts():.0f} W")
m4.metric("Cumulative Bill", f"Rs.{sim.cumulative_cost_rs:.2f}")

c_left, c_right = st.columns([1.2, 1.0])
with c_left:
    fig = render_live_floorplan(orch)
    st.pyplot(fig)
with c_right:
    st.subheader("Room Sensors")
    sensor_rows = [{"Room": r, **vals} for r, vals in p.room_sensors.items()]
    st.dataframe(pd.DataFrame(sensor_rows), use_container_width=True)
    st.subheader("Device States")
    dev_rows = [
        {"Device": d["id"], "Room": d["room"], "State": d["state"], "Watts": d["power_watts"], "Risk": d["risk_level"]}
        for d in p.device_states.values()
    ]
    st.dataframe(pd.DataFrame(dev_rows), use_container_width=True, height=260)
