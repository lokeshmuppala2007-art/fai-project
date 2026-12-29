"""Gym-like Smart Home Simulator combining layout, devices, sensors, thermal, occupants, and events."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np

from homeai.core.config import load_all_configs
from homeai.core.types import CandidateAction, Percept
from homeai.simulator.devices import DeviceRegistry
from homeai.simulator.events import EventManager
from homeai.simulator.occupants import OccupantSimulator
from homeai.simulator.sensors import SensorSuite
from homeai.simulator.thermal import ThermalModel


class SmartHomeSimulator:
    """Shared smart-home world used across all HomeMind modules."""

    def __init__(
        self,
        configs: dict[str, dict[str, Any]] | None = None,
        seed: int = 42,
        enable_random_hazards: bool = False,
        sensor_failure_prob: float = 0.01,
    ) -> None:
        self.configs = configs or load_all_configs()
        self.layout = self.configs["house_layout"]
        self.tariff_cfg = self.configs["tariff"]
        self.routines_cfg = self.configs["routines"]

        self.width: int = int(self.layout["grid"]["width"])
        self.height: int = int(self.layout["grid"]["height"])
        self.rooms: list[str] = list(self.layout["rooms"].keys())
        self.walls: set[tuple[int, int]] = {tuple(p) for p in self.layout["walls"]}
        self.obstacles: set[tuple[int, int]] = {tuple(p) for p in self.layout.get("obstacles", [])}
        self.doors: dict[str, dict[str, Any]] = deepcopy(self.layout["doors"])
        self.exits: list[dict[str, Any]] = deepcopy(self.layout["exits"])

        # Precompute cell -> room lookup and per-cell floor traversal cost
        self.cell_room: dict[tuple[int, int], str] = {}
        self.cell_cost: dict[tuple[int, int], float] = {}
        for room_name, spec in self.layout["rooms"].items():
            x0, x1 = spec["x_range"]
            y0, y1 = spec["y_range"]
            cost = float(spec.get("floor_cost", 1.0))
            for x in range(x0, x1 + 1):
                for y in range(y0, y1 + 1):
                    self.cell_room[(x, y)] = room_name
                    self.cell_cost[(x, y)] = cost
        for door in self.doors.values():
            pos = tuple(door["pos"])
            self.cell_room[pos] = "Doorway"
            self.cell_cost[pos] = 1.0

        self.hour_tariff_map: dict[int, tuple[str, float]] = {}
        for band_name, band in self.tariff_cfg["bands"].items():
            rate = float(band["rate_per_kwh"])
            for h in band["hours"]:
                self.hour_tariff_map[int(h)] = (band_name, rate)

        self.seed = seed
        self.enable_random_hazards = enable_random_hazards
        self.rng = np.random.default_rng(seed)
        self.tick_count: int = 0
        self.cumulative_energy_kwh: float = 0.0
        self.cumulative_cost_rs: float = 0.0
        self.total_discomfort_penalty: float = 0.0
        self.safety_violations: int = 0

        self.registry = DeviceRegistry(self.configs["devices"]["devices"])
        self.thermal = ThermalModel(self.rooms)
        self.occupants = OccupantSimulator(self.routines_cfg["occupants"])
        self.sensors = SensorSuite(self.rooms, failure_prob=sensor_failure_prob)
        self.events = EventManager(self.layout["rooms"])

        self._last_percept: Percept | None = None

    def reset(self, seed: int | None = None) -> Percept:
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self.tick_count = 0
        self.cumulative_energy_kwh = 0.0
        self.cumulative_cost_rs = 0.0
        self.total_discomfort_penalty = 0.0
        self.safety_violations = 0

        self.doors = deepcopy(self.layout["doors"])
        self.registry = DeviceRegistry(self.configs["devices"]["devices"])
        self.thermal.reset()
        self.occupants.reset()
        self.sensors.reset()
        self.events.reset()
        self._last_percept = self._build_percept(messages=["Simulation reset."])
        return self._last_percept

    def _current_clock(self) -> tuple[int, int, int, bool, str]:
        total_minutes = self.tick_count * 5
        day_index = total_minutes // (24 * 60)
        day_of_week = day_index % 7
        is_weekend = day_of_week >= 5
        minute_of_day = total_minutes % (24 * 60)
        hour = minute_of_day // 60
        minute = minute_of_day % 60
        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        time_str = f"Day {day_index + 1} ({day_names[day_of_week]}) {hour:02d}:{minute:02d}"
        return day_index, hour, day_of_week, is_weekend, time_str

    def _build_percept(self, messages: list[str] | None = None) -> Percept:
        _, hour, day_of_week, is_weekend, time_str = self._current_clock()
        band, rate = self.hour_tariff_map.get(hour, ("normal", 7.0))

        room_occ = self.occupants.room_occupancy(self.rooms)
        room_acts: dict[str, set[str]] = {r: set() for r in self.rooms}
        for occ in self.occupants.occupants.values():
            if occ.at_home and occ.room in room_acts:
                room_acts[occ.room].add(occ.activity)

        dev_snap = self.registry.snapshot()
        lights_on: dict[str, bool] = {}
        light_brightness: dict[str, int] = {}
        blinds_open: dict[str, bool] = {r: True for r in self.rooms}
        for d in dev_snap.values():
            if d["type"] == "light":
                lights_on[d["room"]] = d["state"] == "on"
                light_brightness[d["room"]] = int(d.get("brightness", 80))
            elif d["type"] == "window_blinds":
                blinds_open[d["room"]] = d["state"] == "open"

        purifier = dev_snap.get("air_purifier", {})
        room_sensors = self.sensors.read_room_sensors(
            rng=self.rng,
            hour=hour,
            room_occupied=room_occ,
            room_activities=room_acts,
            room_temps=self.thermal.room_temps,
            lights_on=lights_on,
            light_brightness=light_brightness,
            blinds_open=blinds_open,
            smoke_rooms=self.events.active.smoke_rooms,
            gas_rooms=self.events.active.gas_leak_rooms,
            fire_rooms=self.events.active.fire_rooms,
            air_purifier_on=purifier.get("state") == "on",
            soil_moisture_pct=self.thermal.soil_moisture_pct,
        )

        # Wi-Fi phone presence per consenting occupant (noisy)
        wifi_presence: dict[str, bool] = {}
        for occ_id, occ in self.occupants.occupants.items():
            if not occ.consent_tracking:
                wifi_presence[occ_id] = False
            else:
                detected = occ.at_home if self.rng.random() < 0.94 else (not occ.at_home)
                wifi_presence[occ_id] = bool(detected)

        # Wearable telemetry for elderly occupant
        wearable: dict[str, Any] = {}
        for occ_id, occ in self.occupants.occupants.items():
            if occ.wearable_equipped and occ.consent_tracking:
                wearable[occ_id] = {
                    "heart_rate_bpm": occ.heart_rate_bpm,
                    "fall_detected": occ.fall_detected,
                    "inactivity_ticks": occ.inactivity_ticks,
                    "room_hint": occ.room,
                }

        # House-wide power meter reading
        total_w = 0.0 if self.events.active.power_outage else self.registry.total_power_watts()
        noisy_power = max(0.0, round(total_w + float(self.rng.normal(0.0, 8.0)), 1))

        robot = self.registry.get("patrol_robot")
        robot_pos = robot.pos if robot else (2, 2)

        all_messages = list(messages or [])
        all_messages.append(f"meter_watts={noisy_power}")

        return Percept(
            tick=self.tick_count,
            sim_time_str=time_str,
            hour=hour,
            day_of_week=day_of_week,
            is_weekend=is_weekend,
            outdoor_temp_c=self.thermal.outdoor_temp_c,
            raining=self.thermal.raining,
            tariff_band=band,
            tariff_rate=rate,
            room_sensors=room_sensors,
            device_states=dev_snap,
            wearable=wearable,
            robot_pos=robot_pos,
            grid_hazards=dict(self.events.active.blocked_cells),
            messages=all_messages + [f"wifi:{wifi_presence}"],
        )

    def apply_raw_action(self, device_id: str, action: str, params: dict[str, Any] | None = None) -> tuple[bool, str]:
        """Apply a device action directly inside the simulator (called via DeviceAdapter)."""
        dev = self.registry.get(device_id)
        if dev is None:
            return False, f"Unknown device '{device_id}'."
        if self.events.active.power_outage and dev.device_type not in {"lock", "alarm"}:
            return False, f"Cannot operate '{device_id}' during a power outage."
        return dev.apply_action(action, params)

    def step(self, action: CandidateAction | list[CandidateAction] | None = None) -> tuple[Percept, float, bool, dict[str, Any]]:
        """Advance the simulation by one 5-minute tick."""
        msgs: list[str] = []
        actions_list: list[CandidateAction] = []
        if isinstance(action, CandidateAction):
            actions_list = [action]
        elif isinstance(action, list):
            actions_list = action

        for act in actions_list:
            ok, msg = self.apply_raw_action(act.device_id, act.action, act.params)
            msgs.append(msg)

        self.registry.tick_all()
        self.tick_count += 1
        _, hour, _, is_weekend, _ = self._current_clock()

        rand_msgs = self.events.step_random(self.rng, enable_random_hazards=self.enable_random_hazards)
        msgs.extend(rand_msgs)

        self.thermal.heat_wave_offset_c = 6.5 if self.events.active.heat_wave else 0.0
        self.occupants.step(
            hour=hour,
            is_weekend=is_weekend,
            rng=self.rng,
            forced_fall_id=self.events.active.elderly_fall_id,
        )

        dev_snap = self.registry.snapshot()
        fans_on: dict[str, bool] = {}
        windows_open: dict[str, bool] = {}
        for d in dev_snap.values():
            if d["type"] == "fan":
                fans_on[d["room"]] = d["state"] == "on"
            elif d["type"] == "window_blinds":
                windows_open[d["room"]] = d["state"] == "open"

        irrigation_open = dev_snap.get("irrigation_valve", {}).get("state") == "open"
        self.thermal.step(
            tick=self.tick_count,
            rng=self.rng,
            ac_state=dev_snap.get("ac_living", {}),
            fans_on_by_room=fans_on,
            windows_open_by_room=windows_open,
            irrigation_open=irrigation_open,
            fire_rooms=self.events.active.fire_rooms,
        )

        # Compute energy, cost, comfort, safety reward
        power_w = 0.0 if self.events.active.power_outage else self.registry.total_power_watts()
        kwh_step = (power_w / 1000.0) * (5.0 / 60.0)
        _, tariff_rate = self.hour_tariff_map.get(hour, ("normal", 7.0))
        cost_step = kwh_step * tariff_rate
        self.cumulative_energy_kwh += kwh_step
        self.cumulative_cost_rs += cost_step

        discomfort = 0.0
        for occ in self.occupants.present_occupants():
            if occ.room in self.thermal.room_temps:
                temp_err = abs(self.thermal.room_temps[occ.room] - occ.preferred_temp_c)
                if temp_err > 1.0:
                    discomfort += (temp_err - 1.0) * 0.5
        self.total_discomfort_penalty += discomfort

        # Safety check: ignition device on while gas leak active
        safety_pen = 0.0
        if self.events.active.gas_leak_rooms:
            for d in self.registry.all_devices():
                if d.ignition_capable and d.state == "on" and d.room in self.events.active.gas_leak_rooms:
                    safety_pen += 20.0
                    self.safety_violations += 1

        reward = round(-(cost_step * 0.6 + discomfort + safety_pen), 4)
        percept = self._build_percept(messages=msgs)
        self._last_percept = percept

        info = {
            "power_watts": power_w,
            "kwh_step": round(kwh_step, 5),
            "cost_step_rs": round(cost_step, 4),
            "discomfort": round(discomfort, 3),
            "safety_penalty": safety_pen,
            "cumulative_energy_kwh": round(self.cumulative_energy_kwh, 4),
            "cumulative_cost_rs": round(self.cumulative_cost_rs, 3),
        }
        return percept, reward, False, info

    def trigger_event(self, event_type: str, target: str = "Kitchen", cell: tuple[int, int] | None = None) -> str:
        return self.events.trigger(event_type, target=target, cell=cell)

    def clear_event(self, event_type: str | None = None) -> str:
        if event_type in {None, "elderly_fall"}:
            for occ in self.occupants.occupants.values():
                occ.fall_detected = False
        if event_type in {None, "heat_wave"}:
            self.thermal.heat_wave_offset_c = 0.0
        return self.events.clear(event_type)

    def refresh_percept(self, messages: list[str] | None = None) -> Percept:
        """Rebuild the current Percept without advancing the simulation clock."""
        percept = self._build_percept(messages=messages)
        self._last_percept = percept
        return percept

    def set_door_state(self, door_id: str, state: str) -> bool:
        if door_id not in self.doors:
            return False
        self.doors[door_id]["state"] = state
        return True

    def is_walkable(self, pos: tuple[int, int], allow_closed_doors: bool = True) -> bool:
        x, y = pos
        if not (0 <= x < self.width and 0 <= y < self.height):
            return False
        if pos in self.walls or pos in self.obstacles or pos in self.events.active.blocked_cells:
            return False
        for door in self.doors.values():
            if tuple(door["pos"]) == pos:
                if door["state"] == "locked":
                    return False
                if door["state"] == "closed" and not allow_closed_doors:
                    return False
        return True

    def get_ground_truth(self) -> dict[str, Any]:
        """Evaluation-only ground truth. Agents must NEVER call this method."""
        return {
            "tick": self.tick_count,
            "room_temps": dict(self.thermal.room_temps),
            "outdoor_temp_c": self.thermal.outdoor_temp_c,
            "raining": self.thermal.raining,
            "soil_moisture_pct": self.thermal.soil_moisture_pct,
            "occupants": self.occupants.summary(),
            "any_home": self.occupants.any_home(),
            "room_occupied": self.occupants.room_occupancy(self.rooms),
            "events": {
                "gas_leak_rooms": sorted(self.events.active.gas_leak_rooms),
                "smoke_rooms": sorted(self.events.active.smoke_rooms),
                "fire_rooms": sorted(self.events.active.fire_rooms),
                "intruder": self.events.active.intruder_detected,
                "power_outage": self.events.active.power_outage,
                "elderly_fall_id": self.events.active.elderly_fall_id,
                "heat_wave": self.events.active.heat_wave,
            },
            "cumulative_energy_kwh": round(self.cumulative_energy_kwh, 4),
            "cumulative_cost_rs": round(self.cumulative_cost_rs, 3),
            "safety_violations": self.safety_violations,
        }
