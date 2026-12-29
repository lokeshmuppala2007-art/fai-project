"""Noisy sensor simulation with configurable failure probability."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class SensorSuite:
    """Generates noisy sensor readings from true world state and tracks sensor faults."""

    def __init__(self, rooms: list[str], failure_prob: float = 0.01) -> None:
        self.rooms = list(rooms)
        self.failure_prob = failure_prob
        self.faulty_sensors: set[tuple[str, str]] = set()  # (room, sensor_type)

    def reset(self) -> None:
        self.faulty_sensors.clear()

    def inject_fault(self, room: str, sensor_type: str) -> None:
        self.faulty_sensors.add((room, sensor_type))

    def clear_fault(self, room: str, sensor_type: str) -> None:
        self.faulty_sensors.discard((room, sensor_type))

    def read_room_sensors(
        self,
        *,
        rng: np.random.Generator,
        hour: int,
        room_occupied: dict[str, bool],
        room_activities: dict[str, set[str]],
        room_temps: dict[str, float],
        lights_on: dict[str, bool],
        light_brightness: dict[str, int],
        blinds_open: dict[str, bool],
        smoke_rooms: set[str],
        gas_rooms: set[str],
        fire_rooms: set[str],
        air_purifier_on: bool,
        soil_moisture_pct: float,
    ) -> dict[str, dict[str, Any]]:
        """Return noisy per-room sensor readings."""
        daylight = max(0.0, math.sin(math.pi * max(0.0, min(12.0, hour - 6.0)) / 12.0))
        readings: dict[str, dict[str, Any]] = {}

        for room in self.rooms:
            occ = room_occupied.get(room, False)
            acts = room_activities.get(room, set())
            sleeping_only = occ and acts == {"sleeping"}

            # Motion sensor (false negatives if sleeping, occasional false positives, or stuck fault)
            if (room, "motion") in self.faulty_sensors:
                motion = False
            else:
                if occ and not sleeping_only:
                    motion = bool(rng.random() < 0.90)
                elif sleeping_only:
                    motion = bool(rng.random() < 0.10)
                else:
                    motion = bool(rng.random() < 0.03)
                if rng.random() < self.failure_prob:
                    motion = not motion

            # Temperature sensor (Gaussian noise +-0.4 C)
            true_temp = room_temps.get(room, 24.0)
            temp_c = round(true_temp + float(rng.normal(0.0, 0.35)), 2)

            # Humidity (%)
            base_hum = 58.0 if room == "Bathroom" else (62.0 if room == "Balcony/Garden" else 48.0)
            humidity = round(max(20.0, min(95.0, base_hum + float(rng.normal(0.0, 2.5)))), 1)

            # Ambient light level (lux)
            nat_lux = 450.0 * daylight if (room == "Balcony/Garden" or blinds_open.get(room, True)) else 60.0 * daylight
            art_lux = 260.0 * (light_brightness.get(room, 80) / 100.0) if lights_on.get(room, False) else 0.0
            lux = round(max(0.0, nat_lux + art_lux + float(rng.normal(0.0, 12.0))), 1)

            # CO2 ppm
            base_co2 = 420.0 + (180.0 if occ else 0.0) - (90.0 if air_purifier_on and room == "Bedroom 1" else 0.0)
            co2_ppm = round(max(380.0, base_co2 + float(rng.normal(0.0, 22.0))), 1)

            # Smoke & gas readings (0..1 normalized concentration)
            cooking_in_room = "cooking" in acts
            smoke = 0.02 + (0.22 if cooking_in_room else 0.0) + (0.78 if (room in smoke_rooms or room in fire_rooms) else 0.0)
            smoke = round(max(0.0, min(1.0, smoke + float(rng.normal(0.0, 0.03)))), 3)

            gas = 0.01 + (0.82 if room in gas_rooms else 0.0)
            gas = round(max(0.0, min(1.0, gas + float(rng.normal(0.0, 0.02)))), 3)

            # Door / window contact
            door_contact = "open" if blinds_open.get(room, True) else "closed"

            entry: dict[str, Any] = {
                "motion": motion,
                "temp_c": temp_c,
                "humidity_pct": humidity,
                "lux": lux,
                "co2_ppm": co2_ppm,
                "smoke_level": smoke,
                "gas_level": gas,
                "window_contact": door_contact,
            }
            if room == "Balcony/Garden":
                entry["soil_moisture_pct"] = round(
                    max(0.0, min(100.0, soil_moisture_pct + float(rng.normal(0.0, 1.5)))), 1
                )
            readings[room] = entry

        return readings
