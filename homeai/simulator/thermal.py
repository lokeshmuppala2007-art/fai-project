"""First-order thermal and outdoor weather model for the simulated house."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class ThermalModel:
    """Simulates outdoor temperature curve, weather, and per-room indoor thermal dynamics."""

    def __init__(
        self,
        rooms: list[str],
        base_outdoor_mean_c: float = 29.0,
        diurnal_amp_c: float = 6.0,
        initial_indoor_c: float = 25.0,
    ) -> None:
        self.rooms = list(rooms)
        self.base_outdoor_mean_c = base_outdoor_mean_c
        self.diurnal_amp_c = diurnal_amp_c
        self.initial_indoor_c = initial_indoor_c
        self.room_temps: dict[str, float] = {r: initial_indoor_c for r in self.rooms}
        self.outdoor_temp_c: float = initial_indoor_c
        self.raining: bool = False
        self.heat_wave_offset_c: float = 0.0
        self.soil_moisture_pct: float = 55.0

    def reset(self, initial_indoor_c: float = 25.0) -> None:
        self.room_temps = {r: initial_indoor_c for r in self.rooms}
        self.outdoor_temp_c = initial_indoor_c
        self.raining = False
        self.heat_wave_offset_c = 0.0
        self.soil_moisture_pct = 55.0

    def step(
        self,
        tick: int,
        rng: np.random.Generator,
        ac_state: dict[str, Any],
        fans_on_by_room: dict[str, bool],
        windows_open_by_room: dict[str, bool],
        irrigation_open: bool,
        fire_rooms: set[str],
    ) -> None:
        """Advance weather and indoor room temperatures by one 5-minute tick."""
        hour_of_day = ((tick * 5) / 60.0) % 24.0
        # Peak outdoor heat around 15:00 (hour=15), coolest around 04:00 (hour=4)
        phase = 2.0 * math.pi * (hour_of_day - 9.0) / 24.0
        noise = float(rng.normal(0.0, 0.25))
        self.outdoor_temp_c = round(
            self.base_outdoor_mean_c
            + self.diurnal_amp_c * math.sin(phase)
            + self.heat_wave_offset_c
            + noise,
            2,
        )

        # Stochastic rain transition (more likely during warmer humid afternoons)
        if not self.raining and rng.random() < 0.015:
            self.raining = True
        elif self.raining and rng.random() < 0.12:
            self.raining = False

        if self.raining:
            self.outdoor_temp_c = round(self.outdoor_temp_c - 1.8, 2)

        ac_active = ac_state.get("state") == "on" and not ac_state.get("failed", False)
        ac_mode = str(ac_state.get("mode", "cool")).lower()
        ac_setpoint = float(ac_state.get("setpoint_c", 24.0))

        for room in self.rooms:
            t_in = self.room_temps[room]
            if room == "Balcony/Garden":
                # Outdoor-adjacent zone tracks outdoor temperature closely
                t_in = 0.75 * self.outdoor_temp_c + 0.25 * t_in
                self.room_temps[room] = round(t_in, 2)
                continue

            # Envelope thermal coupling (stronger when blinds/windows are open)
            k_env = 0.06 if windows_open_by_room.get(room, False) else 0.025
            delta = k_env * (self.outdoor_temp_c - t_in)

            # HVAC effect (strongest in Living Room, spreads moderately to adjacent rooms)
            if ac_active:
                hvac_gain = 0.22 if room == "Living Room" else 0.10
                if ac_mode == "cool" and t_in > ac_setpoint:
                    delta -= hvac_gain * min(4.0, t_in - ac_setpoint)
                elif ac_mode == "heat" and t_in < ac_setpoint:
                    delta += hvac_gain * min(4.0, ac_setpoint - t_in)
                elif ac_mode == "auto":
                    delta += hvac_gain * max(-2.5, min(2.5, ac_setpoint - t_in))

            # Ceiling fan gives minor perceived cooling / mixing
            if fans_on_by_room.get(room, False):
                delta -= 0.05

            if room in fire_rooms:
                delta += 4.5

            self.room_temps[room] = round(t_in + delta + float(rng.normal(0.0, 0.05)), 2)

        # Garden soil moisture update
        evap = 0.18 if not self.raining else 0.02
        if self.outdoor_temp_c > 32.0:
            evap += 0.10
        gain = (1.8 if self.raining else 0.0) + (3.2 if irrigation_open else 0.0)
        self.soil_moisture_pct = round(
            max(5.0, min(98.0, self.soil_moisture_pct - evap + gain)), 2
        )
