"""Shared UI helpers, session bootstrap, module badges, and floor-plan rendering."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import streamlit as st

from homeai.core.orchestrator import HomeMindOrchestrator


def get_orchestrator() -> HomeMindOrchestrator:
    if "orch" not in st.session_state:
        st.session_state["orch"] = HomeMindOrchestrator(seed=42)
    return st.session_state["orch"]


def module_badge(module_label: str, topic: str = "") -> None:
    text = f"Powered by **{module_label}**" + (f" — {topic}" if topic else "")
    st.caption(f"Badge: {text}")


def render_live_floorplan(orch: HomeMindOrchestrator) -> plt.Figure:
    """Render the 12x10 smart-home floor plan with rooms, walls, devices, hazards, and robot."""
    sim = orch.core.simulator
    grid = np.zeros((sim.height, sim.width), dtype=float)

    # Shade rooms lightly
    room_palette = {
        "Living Room": 1.0,
        "Kitchen": 2.0,
        "Hallway": 3.0,
        "Bedroom 1": 4.0,
        "Bathroom": 5.0,
        "Bedroom 2": 6.0,
        "Balcony/Garden": 7.0,
    }
    for (x, y), rname in sim.cell_room.items():
        grid[y, x] = room_palette.get(rname, 0.0)

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.imshow(grid, cmap="Pastel2", alpha=0.55, origin="upper")

    for wx, wy in sim.walls:
        ax.add_patch(mpatches.Rectangle((wx - 0.5, wy - 0.5), 1, 1, color="#1e293b"))
    for ox, oy in sim.obstacles:
        ax.add_patch(mpatches.Rectangle((ox - 0.5, oy - 0.5), 1, 1, color="#94a3b8", alpha=0.85))
    for (hx, hy), htype in sim.events.active.blocked_cells.items():
        ax.add_patch(mpatches.Rectangle((hx - 0.5, hy - 0.5), 1, 1, color="#ef4444", alpha=0.85))
        ax.text(hx, hy, htype[:3].upper(), ha="center", va="center", color="white", fontsize=7, fontweight="bold")

    # Doors & Exits
    for door in sim.doors.values():
        dx, dy = door["pos"]
        col = "#22c55e" if door["state"] == "open" else ("#f59e0b" if door["state"] == "closed" else "#dc2626")
        ax.scatter([dx], [dy], marker="s", s=95, color=col, edgecolors="black", zorder=3)
    for ex in sim.exits:
        ex_x, ex_y = ex["pos"]
        ax.text(ex_x, ex_y, "EXIT", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#14532d", bbox=dict(boxstyle="round,pad=0.15", fc="#bbf7d0", ec="#16a34a"))

    # Active devices
    for dev in sim.registry.all_devices():
        dx, dy = dev.pos
        if dev.device_id == "patrol_robot":
            ax.scatter([dx], [dy], marker="o", s=150, color="#2563eb", edgecolors="white", zorder=5)
            ax.text(dx, dy - 0.32, "BOT", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#1d4ed8")
        elif dev.is_active:
            ax.scatter([dx], [dy], marker="^", s=70, color="#f59e0b", edgecolors="#78350f", zorder=4)

    # Room labels
    ev_act = sim.events.active
    for rname, spec in sim.layout["rooms"].items():
        cx = (spec["x_range"][0] + spec["x_range"][1]) / 2.0
        cy = (spec["y_range"][0] + spec["y_range"][1]) / 2.0
        t = sim.thermal.room_temps.get(rname, 24.0)
        tags = []
        if rname in ev_act.fire_rooms:
            tags.append("FIRE")
        if rname in ev_act.gas_leak_rooms:
            tags.append("GAS")
        if rname in ev_act.smoke_rooms:
            tags.append("SMOKE")
        label = f"{rname}\n{t:.1f}C" + (f"\n[{'/'.join(tags)}]" if tags else "")
        col = "#991b1b" if tags else "#0f172a"
        ax.text(cx, cy, label, ha="center", va="center", fontsize=7, fontweight="bold", color=col, alpha=0.9 if tags else 0.8)

    ax.set_xticks(range(sim.width))
    ax.set_yticks(range(sim.height))
    ax.set_title(f"HomeMind Floor Plan (12x10) | {orch.core.current_percept.sim_time_str}")
    plt.tight_layout()
    return fig
