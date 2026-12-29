"""
Module VI (Knowledge Representation & Reasoning) - Ontological Engineering & Categories.

Implements:
  (a) Syllabus Module VI: Ontological Engineering, Categories and Objects (membership vs
      subcategory, disjoint & exhaustive partitions, PartOf composition, measurements/units,
      things vs. substances, and mental objects / beliefs).
  (b) Plain idea: Organizes the smart home under an explicit upper ontology (`Thing` ->
      `PhysicalObject`, `Event`, `Agent`, `Place`, `AbstractThing`) so HomeMind can answer
      semantic queries such as "Is a SmartBulb an ElectricalDevice?" or "Find all devices in
      the Kitchen drawing > 1 kW".
  (c) Complexity: Transitive `is_a` and `part_of` checks run in O(|categories|) = O(1) on ~40 nodes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from homeai.core.config import load_devices_config


@dataclass(frozen=True)
class Measurement:
    value: float
    unit: str


@dataclass(frozen=True)
class Belief:
    agent: str
    proposition: str
    value: Any


class HomeOntology:
    """Smart-home ontology supporting categories, partitions, PartOf, substances, units, and beliefs."""

    def __init__(self) -> None:
        self.parents: dict[str, set[str]] = {}
        self.instances: dict[str, set[str]] = {}       # entity -> direct categories
        self.partitions: list[tuple[str, set[str]]] = []  # (parent, disjoint exhaustive children)
        self.disjoint_pairs: set[tuple[str, str]] = set()
        self.part_of: dict[str, set[str]] = {}         # part -> wholes
        self.substances: set[str] = set()
        self.entity_attrs: dict[str, dict[str, Any]] = {}
        self.beliefs: list[Belief] = []

    def add_category(self, name: str, parent: str | None = None) -> None:
        self.parents.setdefault(name, set())
        if parent is not None:
            self.parents.setdefault(parent, set())
            self.parents[name].add(parent)

    def add_partition(self, parent: str, children: list[str]) -> None:
        """Declare `children` as a disjoint and exhaustive partition of `parent`."""
        for c in children:
            self.add_category(c, parent=parent)
        for i in range(len(children)):
            for j in range(i + 1, len(children)):
                u, v = children[i], children[j]
                self.disjoint_pairs.add((min(u, v), max(u, v)))
        self.partitions.append((parent, set(children)))

    def add_instance(self, entity: str, category: str, **attrs: Any) -> None:
        self.instances.setdefault(entity, set()).add(category)
        if attrs:
            self.entity_attrs.setdefault(entity, {}).update(attrs)

    def add_part_of(self, part: str, whole: str) -> None:
        self.part_of.setdefault(part, set()).add(whole)

    def add_substance(self, name: str, unit: str) -> None:
        self.add_instance(name, "Substance", default_unit=unit, countable=False)
        self.substances.add(name)

    def add_belief(self, agent: str, proposition: str, value: Any) -> None:
        self.beliefs.append(Belief(agent=agent, proposition=proposition, value=value))

    def all_ancestors(self, category: str) -> set[str]:
        visited = {category}
        stack = [category]
        while stack:
            cur = stack.pop()
            for p in self.parents.get(cur, set()):
                if p not in visited:
                    visited.add(p)
                    stack.append(p)
        return visited

    def is_a(self, entity_or_cat: str, target_category: str) -> bool:
        """Check transitive category membership (`instance_of` + `subclass_of`)."""
        if entity_or_cat == target_category:
            return True
        if entity_or_cat in self.parents:
            return target_category in self.all_ancestors(entity_or_cat)
        for direct_cat in self.instances.get(entity_or_cat, set()):
            if target_category in self.all_ancestors(direct_cat):
                return True
        return False

    def is_part_of(self, part: str, whole: str) -> bool:
        """Transitive PartOf query (e.g. Sensor PartOf Device PartOf Room PartOf House)."""
        visited = {part}
        stack = [part]
        while stack:
            cur = stack.pop()
            for w in self.part_of.get(cur, set()):
                if w == whole:
                    return True
                if w not in visited:
                    visited.add(w)
                    stack.append(w)
        return False

    def are_disjoint(self, cat_a: str, cat_b: str) -> bool:
        pair = (min(cat_a, cat_b), max(cat_a, cat_b))
        return pair in self.disjoint_pairs

    def all_subcategories(self, parent_cat: str) -> list[str]:
        return sorted(
            cat for cat in self.parents
            if cat != parent_cat and parent_cat in self.all_ancestors(cat)
        )

    def query_devices(self, *, room: str | None = None, min_watts: float = 0.0, category: str = "ElectricalDevice") -> list[dict[str, Any]]:
        """Query devices matching category, room (PartOf), and power threshold."""
        results: list[dict[str, Any]] = []
        for ent, attrs in self.entity_attrs.items():
            if not self.is_a(ent, category):
                continue
            power_m = attrs.get("power")
            watts = power_m.value if isinstance(power_m, Measurement) else float(attrs.get("power_watts", 0.0))
            ent_room = attrs.get("room")
            if room is not None and ent_room != room:
                continue
            if watts <= min_watts:
                continue
            results.append({"id": ent, "room": ent_room, "watts": watts, "type": attrs.get("device_type", "")})
        return sorted(results, key=lambda r: r["watts"], reverse=True)

    def get_taxonomy_edges(self) -> list[tuple[str, str]]:
        edges: list[tuple[str, str]] = []
        for child, parents in self.parents.items():
            for p in parents:
                edges.append((p, child))
        return sorted(edges)


def build_home_ontology() -> HomeOntology:
    """Build HomeMind's full smart-home domain ontology from configs/devices.yaml."""
    ont = HomeOntology()
    ont.add_category("Thing")
    ont.add_partition("Thing", ["PhysicalObject", "Event", "Agent", "Place", "AbstractThing"])

    # Physical objects: countable devices vs substances ("stuff")
    ont.add_partition("PhysicalObject", ["CountableObject", "Substance"])
    ont.add_category("ElectricalDevice", parent="CountableObject")
    ont.add_partition("ElectricalDevice", ["LightingDevice", "ClimateDevice", "HeavyAppliance", "SafetySecurityDevice", "SensorComponent"])
    ont.add_category("SmartBulb", parent="LightingDevice")
    ont.add_category("Thermostat", parent="ClimateDevice")
    ont.add_category("Fan", parent="ClimateDevice")
    ont.add_category("AirPurifier", parent="ClimateDevice")
    ont.add_category("DoorLock", parent="SafetySecurityDevice")
    ont.add_category("AlarmDevice", parent="SafetySecurityDevice")
    ont.add_category("ValveActuator", parent="SafetySecurityDevice")
    ont.add_category("MobileRobot", parent="CountableObject")

    # Places & Agents & Abstract concepts
    ont.add_category("House", parent="Place")
    ont.add_category("Room", parent="Place")
    ont.add_category("HumanOccupant", parent="Agent")
    ont.add_category("SoftwareAgent", parent="Agent")
    ont.add_category("MeasurementUnit", parent="AbstractThing")
    ont.add_category("MentalBelief", parent="AbstractThing")

    # Substances (non-countable stuff)
    ont.add_substance("Electricity", unit="kWh")
    ont.add_substance("Water", unit="litres")
    ont.add_substance("NaturalGas", unit="m3")
    ont.add_substance("IndoorAir", unit="ppm_CO2")

    # PartOf hierarchy: House <- Room <- Device <- SensorComponent
    ont.add_instance("HomeMindHouse", "House")
    type_map = {
        "light": "SmartBulb",
        "thermostat": "Thermostat",
        "fan": "Fan",
        "air_purifier": "AirPurifier",
        "lock": "DoorLock",
        "alarm": "AlarmDevice",
        "security_alarm": "AlarmDevice",
        "gas_valve": "ValveActuator",
        "irrigation": "ValveActuator",
        "window_blinds": "ElectricalDevice",
        "entertainment": "ElectricalDevice",
        "appliance": "HeavyAppliance",
        "stove": "HeavyAppliance",
        "robot": "MobileRobot",
    }

    devices = load_devices_config()["devices"]
    rooms_seen: set[str] = set()
    for d in devices:
        dev_id = d["id"]
        room = d["room"]
        if room not in rooms_seen:
            rooms_seen.add(room)
            ont.add_instance(room, "Room")
            ont.add_part_of(room, "HomeMindHouse")
        cat = type_map.get(d["type"], "ElectricalDevice")
        ont.add_instance(
            dev_id,
            cat,
            room=room,
            device_type=d["type"],
            power=Measurement(float(d["power_watts"]), "W"),
        )
        ont.add_part_of(dev_id, room)

    # Example physical composition: thermostat sensor part-of ac_living
    ont.add_instance("ac_temp_sensor", "SensorComponent", unit="degC")
    ont.add_part_of("ac_temp_sensor", "ac_living")

    # Mental objects / beliefs
    ont.add_belief("Asha", "ComfortableTemp", Measurement(23.0, "degC"))
    ont.add_belief("Ravi", "ComfortableTemp", Measurement(21.5, "degC"))
    ont.add_belief("Meera", "ComfortableTemp", Measurement(24.5, "degC"))

    return ont
