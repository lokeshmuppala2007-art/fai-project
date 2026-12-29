"""Simulated smart home devices and registry."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from homeai.core.types import DeviceState, RiskLevel


class SmartDevice:
    """Represents a single controllable smart-home device."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self.device_id: str = spec["id"]
        self.name: str = spec["name"]
        self.device_type: str = spec["type"]
        self.room: str = spec["room"]
        self.power_watts: float = float(spec.get("power_watts", 0.0))
        self.risk_level: RiskLevel = RiskLevel(spec.get("risk_level", "low"))
        self.pos: tuple[int, int] = (int(spec["pos"][0]), int(spec["pos"][1]))
        self.state: str = str(spec.get("initial_state", "off"))
        self.failed: bool = False
        self.cannot_disable: bool = bool(spec.get("cannot_disable", False))
        self.ignition_capable: bool = bool(spec.get("ignition_capable", False))
        self.radio_neighbors: list[str] = list(spec.get("radio_neighbors", []))
        self.attributes: dict[str, Any] = {}
        for key in ("dimmable", "brightness", "mode", "setpoint_c", "speed", "cycle_hours"):
            if key in spec:
                self.attributes[key] = spec[key]
        self.remaining_cycle_ticks: int = 0

    @property
    def is_active(self) -> bool:
        return self.state in {"on", "open", "armed", "moving", "running"}

    def current_power_watts(self) -> float:
        if self.failed:
            return 0.0
        if self.state in {"off", "closed", "locked", "disarmed", "docked"}:
            return 2.0 if self.device_type in {"lock", "alarm", "security_alarm"} else 0.0
        if self.device_type == "light" and "brightness" in self.attributes:
            factor = max(0.1, float(self.attributes["brightness"]) / 100.0)
            return round(self.power_watts * factor, 2)
        if self.device_type == "fan" and "speed" in self.attributes:
            factor = max(0.25, float(self.attributes["speed"]) / 3.0)
            return round(self.power_watts * factor, 2)
        return self.power_watts

    def apply_action(self, action: str, params: dict[str, Any] | None = None) -> tuple[bool, str]:
        """Apply a low-level state change to the device."""
        if self.failed and action != "repair":
            return False, f"Device '{self.device_id}' has a hardware fault and cannot execute '{action}'."

        params = params or {}
        act = action.lower().strip()

        if act == "repair":
            self.failed = False
            return True, f"Repaired '{self.device_id}'."

        if act in {"turn_on", "on", "start"}:
            if self.device_type in {"lock"}:
                return False, f"Invalid action '{act}' for lock '{self.device_id}'."
            self.state = "on"
            if self.device_type == "appliance":
                hours = int(self.attributes.get("cycle_hours", 1))
                self.remaining_cycle_ticks = max(1, hours * 12)
            return True, f"Turned on '{self.device_id}'."

        if act in {"turn_off", "off", "stop"}:
            if self.cannot_disable:
                return False, f"Device '{self.device_id}' is safety-critical and cannot be disabled."
            self.state = "off"
            self.remaining_cycle_ticks = 0
            return True, f"Turned off '{self.device_id}'."

        if act == "dim":
            if self.device_type != "light":
                return False, f"Device '{self.device_id}' cannot be dimmed."
            brightness = int(params.get("brightness", 30))
            brightness = max(5, min(100, brightness))
            self.state = "on"
            self.attributes["brightness"] = brightness
            return True, f"Dimmed '{self.device_id}' to {brightness}%."

        if act == "set_temp":
            if self.device_type != "thermostat":
                return False, f"Device '{self.device_id}' does not have a thermostat."
            setpoint = float(params.get("setpoint_c", 23.0))
            setpoint = max(16.0, min(30.0, setpoint))
            self.state = "on"
            self.attributes["setpoint_c"] = setpoint
            if "mode" in params:
                self.attributes["mode"] = str(params["mode"])
            return True, f"Set '{self.device_id}' setpoint to {setpoint:.1f} C."

        if act == "set_mode":
            if self.device_type != "thermostat":
                return False, f"Device '{self.device_id}' does not support modes."
            mode = str(params.get("mode", "cool")).lower()
            if mode == "off":
                self.state = "off"
            else:
                self.state = "on"
                self.attributes["mode"] = mode
            return True, f"Set '{self.device_id}' mode to '{mode}'."

        if act == "set_speed":
            if self.device_type != "fan":
                return False, f"Device '{self.device_id}' is not a fan."
            speed = max(0, min(3, int(params.get("speed", 2))))
            self.state = "off" if speed == 0 else "on"
            self.attributes["speed"] = speed
            return True, f"Set '{self.device_id}' fan speed to {speed}."

        if act == "lock":
            if self.device_type != "lock":
                return False, f"Device '{self.device_id}' is not a lock."
            self.state = "locked"
            return True, f"Locked '{self.device_id}'."

        if act == "unlock":
            if self.device_type != "lock":
                return False, f"Device '{self.device_id}' is not a lock."
            self.state = "unlocked"
            return True, f"Unlocked '{self.device_id}'."

        if act in {"open", "close"}:
            if self.device_type not in {"window_blinds", "gas_valve", "irrigation"}:
                return False, f"Device '{self.device_id}' cannot be {act}ed."
            self.state = "open" if act == "open" else "closed"
            return True, f"Set '{self.device_id}' to {self.state}."

        if act in {"arm", "disarm"}:
            if self.device_type not in {"alarm", "security_alarm"}:
                return False, f"Device '{self.device_id}' is not an alarm."
            if act == "disarm" and self.cannot_disable:
                return False, f"Smoke/life-safety alarm '{self.device_id}' cannot be disarmed."
            self.state = "armed" if act == "arm" else "disarmed"
            return True, f"{act.capitalize()}ed '{self.device_id}'."

        if act == "move":
            if self.device_type != "robot":
                return False, f"Device '{self.device_id}' is not mobile."
            target = params.get("pos")
            if target and len(target) == 2:
                self.pos = (int(target[0]), int(target[1]))
                self.state = "moving"
                return True, f"Moved '{self.device_id}' to {self.pos}."
            return False, "Missing target 'pos' for robot movement."

        if act == "dock":
            if self.device_type != "robot":
                return False, f"Device '{self.device_id}' cannot dock."
            self.state = "docked"
            return True, f"Docked '{self.device_id}'."

        return False, f"Unsupported action '{action}' on '{self.device_id}'."

    def tick(self) -> None:
        """Advance internal appliance timers by one 5-minute tick."""
        if self.remaining_cycle_ticks > 0:
            self.remaining_cycle_ticks -= 1
            if self.remaining_cycle_ticks == 0 and self.device_type == "appliance":
                self.state = "off"

    def to_device_state(self) -> DeviceState:
        return DeviceState(
            device_id=self.device_id,
            name=self.name,
            device_type=self.device_type,
            room=self.room,
            state=self.state,
            power_watts=self.current_power_watts(),
            risk_level=self.risk_level,
            pos=self.pos,
            attributes={**deepcopy(self.attributes), "failed": self.failed},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.device_id,
            "name": self.name,
            "type": self.device_type,
            "room": self.room,
            "state": self.state,
            "power_watts": self.current_power_watts(),
            "risk_level": self.risk_level.value,
            "pos": list(self.pos),
            "failed": self.failed,
            "cannot_disable": self.cannot_disable,
            "ignition_capable": self.ignition_capable,
            **deepcopy(self.attributes),
        }


class DeviceRegistry:
    """Collection of all SmartDevice instances in the simulated house."""

    def __init__(self, specs: list[dict[str, Any]]) -> None:
        self._devices: dict[str, SmartDevice] = {
            spec["id"]: SmartDevice(spec) for spec in specs
        }

    def get(self, device_id: str) -> SmartDevice | None:
        return self._devices.get(device_id)

    def all_devices(self) -> list[SmartDevice]:
        return list(self._devices.values())

    def by_room(self, room: str) -> list[SmartDevice]:
        return [d for d in self._devices.values() if d.room == room]

    def by_type(self, device_type: str) -> list[SmartDevice]:
        return [d for d in self._devices.values() if d.device_type == device_type]

    def total_power_watts(self) -> float:
        return round(sum(d.current_power_watts() for d in self._devices.values()), 2)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        return {dev_id: dev.to_dict() for dev_id, dev in self._devices.items()}

    def tick_all(self) -> None:
        for dev in self._devices.values():
            dev.tick()
