"""Hazard and fault event manager for the simulated smart home."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ActiveEvents:
    gas_leak_rooms: set[str] = field(default_factory=set)
    smoke_rooms: set[str] = field(default_factory=set)
    fire_rooms: set[str] = field(default_factory=set)
    blocked_cells: dict[tuple[int, int], str] = field(default_factory=dict)
    intruder_detected: bool = False
    power_outage: bool = False
    elderly_fall_id: str | None = None
    heat_wave: bool = False


class EventManager:
    """Manages deterministic/stochastic home hazards and abnormal events."""

    def __init__(self, room_bounds: dict[str, dict[str, Any]]) -> None:
        self.room_bounds = room_bounds
        self.active = ActiveEvents()

    def reset(self) -> None:
        self.active = ActiveEvents()

    def trigger(self, event_type: str, target: str = "Kitchen", cell: tuple[int, int] | None = None) -> str:
        ev = event_type.lower().strip()
        if ev == "gas_leak":
            self.active.gas_leak_rooms.add(target)
            if cell:
                self.active.blocked_cells[cell] = "gas"
            return f"Triggered gas leak in {target}."
        if ev == "smoke":
            self.active.smoke_rooms.add(target)
            if cell:
                self.active.blocked_cells[cell] = "smoke"
            return f"Triggered smoke event in {target}."
        if ev == "fire":
            self.active.fire_rooms.add(target)
            self.active.smoke_rooms.add(target)
            if cell:
                self.active.blocked_cells[cell] = "fire"
            elif target in self.room_bounds:
                xr = self.room_bounds[target]["x_range"]
                yr = self.room_bounds[target]["y_range"]
                mid = ((xr[0] + xr[1]) // 2, (yr[0] + yr[1]) // 2)
                self.active.blocked_cells[mid] = "fire"
            return f"Triggered fire event in {target}."
        if ev == "intruder":
            self.active.intruder_detected = True
            return "Triggered intruder event."
        if ev == "power_outage":
            self.active.power_outage = True
            return "Triggered power outage."
        if ev == "elderly_fall":
            self.active.elderly_fall_id = target if target != "Kitchen" else "meera"
            return f"Triggered fall event for occupant '{self.active.elderly_fall_id}'."
        if ev == "heat_wave":
            self.active.heat_wave = True
            return "Triggered heat-wave weather event."
        return f"Unknown event type '{event_type}'."

    def clear(self, event_type: str | None = None) -> str:
        if event_type is None:
            self.reset()
            return "Cleared all active events."
        ev = event_type.lower().strip()
        if ev == "gas_leak":
            self.active.gas_leak_rooms.clear()
            self.active.blocked_cells = {k: v for k, v in self.active.blocked_cells.items() if v != "gas"}
        elif ev == "smoke":
            self.active.smoke_rooms.clear()
            self.active.blocked_cells = {k: v for k, v in self.active.blocked_cells.items() if v != "smoke"}
        elif ev == "fire":
            self.active.fire_rooms.clear()
            self.active.smoke_rooms.clear()
            self.active.blocked_cells = {k: v for k, v in self.active.blocked_cells.items() if v not in {"fire", "smoke"}}
        elif ev == "intruder":
            self.active.intruder_detected = False
        elif ev == "power_outage":
            self.active.power_outage = False
        elif ev == "elderly_fall":
            self.active.elderly_fall_id = None
        elif ev == "heat_wave":
            self.active.heat_wave = False
        return f"Cleared event '{event_type}'."

    def step_random(self, rng: np.random.Generator, enable_random_hazards: bool = False) -> list[str]:
        """Optionally trigger low-probability random events (for synthetic dataset generation)."""
        triggered: list[str] = []
        if not enable_random_hazards:
            return triggered
        if not self.active.gas_leak_rooms and rng.random() < 0.002:
            self.trigger("gas_leak", "Kitchen")
            triggered.append("gas_leak:Kitchen")
        if not self.active.fire_rooms and rng.random() < 0.001:
            self.trigger("fire", "Kitchen")
            triggered.append("fire:Kitchen")
        if not self.active.intruder_detected and rng.random() < 0.001:
            self.trigger("intruder")
            triggered.append("intruder")
        return triggered
