"""
Module VI (Knowledge Representation & Reasoning) - Frames with Inheritance & Procedural Attachments.

Implements:
  (a) Syllabus Module VI: Frames (slots, facets, default values, range constraints, IS-A /
      INSTANCE-OF inheritance, default overriding, IF-NEEDED and IF-ADDED procedural attachments).
  (b) Plain idea: Structured frame objects represent Device -> Light -> SmartBulb, Thermostat,
      Lock, Room, Person, and Scene hierarchies. Slots inherit defaults down IS-A links unless
      explicitly overridden, IF-NEEDED computes derived slots (e.g. hourly energy cost), and
      IF-ADDED triggers side-effect hooks (e.g. safety/tariff check) whenever a slot is written.
  (c) Complexity: O(depth) inheritance chain lookup (typically depth <= 5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Slot:
    name: str
    value: Any = None
    has_value: bool = False
    default: Any = None
    has_default: bool = False
    value_range: tuple[float, float] | set[Any] | None = None
    if_needed: Callable[[FrameSystem, str], Any] | None = None
    if_added: Callable[[FrameSystem, str, Any], None] | None = None


@dataclass
class Frame:
    name: str
    is_a: list[str] = field(default_factory=list)         # class -> superclass
    instance_of: list[str] = field(default_factory=list)  # instance -> class
    slots: dict[str, Slot] = field(default_factory=dict)


class FrameSystem:
    """Frame knowledge base supporting inheritance, overrides, ranges, IF-NEEDED, and IF-ADDED."""

    def __init__(self) -> None:
        self.frames: dict[str, Frame] = {}
        self.notifications: list[str] = []

    def define_frame(
        self,
        name: str,
        *,
        is_a: list[str] | None = None,
        instance_of: list[str] | None = None,
    ) -> Frame:
        f = Frame(name=name, is_a=list(is_a or []), instance_of=list(instance_of or []))
        self.frames[name] = f
        return f

    def set_slot_spec(
        self,
        frame_name: str,
        slot_name: str,
        *,
        value: Any = None,
        has_value: bool = False,
        default: Any = None,
        has_default: bool = False,
        value_range: tuple[float, float] | set[Any] | None = None,
        if_needed: Callable[[FrameSystem, str], Any] | None = None,
        if_added: Callable[[FrameSystem, str, Any], None] | None = None,
    ) -> None:
        frame = self.frames[frame_name]
        slot = frame.slots.get(slot_name, Slot(name=slot_name))
        if has_value:
            self._validate_range(slot_name, value, value_range or self._find_range(frame_name, slot_name))
            slot.value = value
            slot.has_value = True
        if has_default:
            slot.default = default
            slot.has_default = True
        if value_range is not None:
            slot.value_range = value_range
        if if_needed is not None:
            slot.if_needed = if_needed
        if if_added is not None:
            slot.if_added = if_added
        frame.slots[slot_name] = slot

        if has_value:
            self._run_if_added(frame_name, slot_name, value)

    def _parents(self, frame_name: str) -> list[str]:
        f = self.frames[frame_name]
        return f.instance_of + f.is_a

    def _ancestors_bfs(self, frame_name: str) -> list[str]:
        order: list[str] = [frame_name]
        seen = {frame_name}
        i = 0
        while i < len(order):
            cur = order[i]
            i += 1
            for p in self._parents(cur):
                if p in self.frames and p not in seen:
                    seen.add(p)
                    order.append(p)
        return order

    def _find_range(self, frame_name: str, slot_name: str) -> tuple[float, float] | set[Any] | None:
        for anc in self._ancestors_bfs(frame_name):
            sl = self.frames[anc].slots.get(slot_name)
            if sl and sl.value_range is not None:
                return sl.value_range
        return None

    @staticmethod
    def _validate_range(slot_name: str, val: Any, vrange: Any) -> None:
        if vrange is None:
            return
        if isinstance(vrange, tuple) and len(vrange) == 2 and isinstance(val, (int, float)):
            lo, hi = vrange
            if not (lo <= val <= hi):
                raise ValueError(f"Slot '{slot_name}' value {val} outside range [{lo}, {hi}].")
        elif isinstance(vrange, set) and val not in vrange:
            raise ValueError(f"Slot '{slot_name}' value {val!r} not in allowed set {vrange}.")

    def _run_if_added(self, frame_name: str, slot_name: str, val: Any) -> None:
        for anc in self._ancestors_bfs(frame_name):
            sl = self.frames[anc].slots.get(slot_name)
            if sl and sl.if_added is not None:
                sl.if_added(self, frame_name, val)

    def set_value(self, frame_name: str, slot_name: str, value: Any) -> None:
        vrange = self._find_range(frame_name, slot_name)
        self._validate_range(slot_name, value, vrange)
        frame = self.frames[frame_name]
        slot = frame.slots.get(slot_name, Slot(name=slot_name))
        slot.value = value
        slot.has_value = True
        frame.slots[slot_name] = slot
        self._run_if_added(frame_name, slot_name, value)

    def get_value(self, frame_name: str, slot_name: str) -> Any:
        chain = self._ancestors_bfs(frame_name)
        # 1. Explicit value along inheritance chain (closest wins -> override!)
        for anc in chain:
            sl = self.frames[anc].slots.get(slot_name)
            if sl and sl.has_value:
                return sl.value
        # 2. Default value along inheritance chain
        for anc in chain:
            sl = self.frames[anc].slots.get(slot_name)
            if sl and sl.has_default:
                return sl.default
        # 3. IF-NEEDED procedural attachment
        for anc in chain:
            sl = self.frames[anc].slots.get(slot_name)
            if sl and sl.if_needed is not None:
                return sl.if_needed(self, frame_name)
        return None


def build_home_frame_system() -> FrameSystem:
    """Create HomeMind's structured frame hierarchy for devices, rooms, persons, and scenes."""
    fs = FrameSystem()

    def compute_hourly_cost(system: FrameSystem, fname: str) -> float:
        state = system.get_value(fname, "state")
        if state in {"off", "locked", "closed", "disarmed"}:
            return 0.0
        watts = float(system.get_value(fname, "power_watts") or 0.0)
        rate = float(system.get_value(fname, "tariff_rate") or 7.0)
        return round((watts / 1000.0) * rate, 3)

    def on_state_changed(system: FrameSystem, fname: str, new_val: Any) -> None:
        risk = system.get_value(fname, "risk_level")
        system.notifications.append(
            f"IF-ADDED check: {fname}.state -> {new_val} (risk_level={risk})"
        )

    # Top classes
    fs.define_frame("Thing")
    fs.define_frame("Device", is_a=["Thing"])
    fs.set_slot_spec("Device", "power_watts", default=10.0, has_default=True, value_range=(0.0, 5000.0))
    fs.set_slot_spec("Device", "risk_level", default="low", has_default=True, value_range={"low", "medium", "high"})
    fs.set_slot_spec("Device", "state", default="off", has_default=True, if_added=on_state_changed)
    fs.set_slot_spec("Device", "tariff_rate", default=7.0, has_default=True)
    fs.set_slot_spec("Device", "hourly_cost_rs", if_needed=compute_hourly_cost)

    fs.define_frame("Light", is_a=["Device"])
    fs.set_slot_spec("Light", "power_watts", default=18.0, has_default=True)
    fs.set_slot_spec("Light", "allowed_actions", default=["turn_on", "turn_off", "dim"], has_default=True)

    fs.define_frame("SmartBulb", is_a=["Light"])
    fs.set_slot_spec("SmartBulb", "brightness", default=80, has_default=True, value_range=(0, 100))

    fs.define_frame("Thermostat", is_a=["Device"])
    fs.set_slot_spec("Thermostat", "power_watts", default=1500.0, has_default=True)
    fs.set_slot_spec("Thermostat", "risk_level", default="medium", has_default=True)
    fs.set_slot_spec("Thermostat", "setpoint_c", default=23.5, has_default=True, value_range=(16.0, 30.0))
    fs.set_slot_spec("Thermostat", "allowed_actions", default=["set_temp", "set_mode", "turn_off"], has_default=True)

    fs.define_frame("Lock", is_a=["Device"])
    fs.set_slot_spec("Lock", "power_watts", default=5.0, has_default=True)
    fs.set_slot_spec("Lock", "risk_level", default="high", has_default=True)
    fs.set_slot_spec("Lock", "state", default="locked", has_default=True)
    fs.set_slot_spec("Lock", "allowed_actions", default=["lock", "unlock"], has_default=True)

    fs.define_frame("Appliance", is_a=["Device"])
    fs.set_slot_spec("Appliance", "power_watts", default=1500.0, has_default=True)
    fs.set_slot_spec("Appliance", "risk_level", default="medium", has_default=True)

    fs.define_frame("Room", is_a=["Thing"])
    fs.set_slot_spec("Room", "occupied", default=False, has_default=True)

    fs.define_frame("Person", is_a=["Thing"])
    fs.set_slot_spec("Person", "preferred_temp_c", default=23.0, has_default=True, value_range=(18.0, 28.0))

    fs.define_frame("Scene", is_a=["Thing"])

    # Concrete instances (with default overrides!)
    fs.define_frame("light_living", instance_of=["SmartBulb"])
    fs.set_slot_spec("light_living", "room", value="Living Room", has_value=True)
    fs.set_slot_spec("light_living", "state", value="on", has_value=True)

    fs.define_frame("light_kitchen", instance_of=["SmartBulb"])
    fs.set_slot_spec("light_kitchen", "power_watts", value=20.0, has_value=True)  # overrides 18.0 default!
    fs.set_slot_spec("light_kitchen", "room", value="Kitchen", has_value=True)

    fs.define_frame("ac_living", instance_of=["Thermostat"])
    fs.set_slot_spec("ac_living", "room", value="Living Room", has_value=True)
    fs.set_slot_spec("ac_living", "state", value="on", has_value=True)

    fs.define_frame("front_door_lock", instance_of=["Lock"])
    fs.set_slot_spec("front_door_lock", "room", value="Hallway", has_value=True)

    fs.define_frame("ev_charger", instance_of=["Appliance"])
    fs.set_slot_spec("ev_charger", "power_watts", value=3300.0, has_value=True)

    fs.define_frame("asha", instance_of=["Person"])
    fs.set_slot_spec("asha", "preferred_temp_c", value=23.0, has_value=True)

    fs.define_frame("good_night_scene", instance_of=["Scene"])
    fs.set_slot_spec("good_night_scene", "target_temp_c", value=25.0, has_value=True)

    return fs
