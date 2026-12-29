"""
Module I (Introduction to AI) - Intelligent Agents: PEAS & Environment Classification.

Implements:
  (a) Syllabus Module I: Intelligent Agents, PEAS specification, and Task Environment properties.
  (b) Plain idea: An intelligent agent is characterized by its Performance measure, Environment,
      Actuators, and Sensors (PEAS). Classifying the environment along six standard AIMA axes
      guides which algorithms (memory, search, probability, planning) HomeMind needs.
  (c) Complexity: O(1) static specification and classification lookup.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PEASSpec:
    agent_name: str
    performance_measure: list[str]
    environment: list[str]
    actuators: list[str]
    sensors: list[str]


HOMEMIND_PEAS = PEASSpec(
    agent_name="HomeMind Smart-Home Assistant",
    performance_measure=[
        "Thermal & visual comfort of consenting occupants (minimizing temperature/light deviation)",
        "Energy cost savings under time-of-use electricity tariffs (INR/day)",
        "Life-safety & security compliance (zero unconfirmed high-risk actions, fast hazard response)",
        "User satisfaction and explainability (clear reasoning traces, low false-alarm rate)",
    ],
    environment=[
        "12x10 smart-home floor plan across 7 rooms (Living Room, Kitchen, Hallway, Bedrooms 1 & 2, Bathroom, Balcony/Garden)",
        "1-4 stochastic occupants with daily routines and differing comfort preferences",
        "Dynamic outdoor weather, diurnal temperature curve, and time-of-use electricity tariffs",
        "Physical appliances, doors/locks, and occasional hazard events (gas leak, smoke, fire, fall, outage)",
    ],
    actuators=[
        "Dimmable room lights and motorized window blinds",
        "Living room HVAC / thermostat (cool/heat/off, setpoint) and ceiling fans",
        "Smart door locks (front, garden), security alarm, main gas valve, irrigation valve",
        "Heavy appliances (washer, dryer, dishwasher, water heater, EV charger), TV, air purifier",
        "Mobile patrol/vacuum robot and user alert/explanation interface",
    ],
    sensors=[
        "Per-room motion, temperature, humidity, ambient light (lux), CO2/air quality",
        "Smoke and gas concentration detectors, door/window contact sensors",
        "Smart power meter (watts), garden soil moisture sensor",
        "Wi-Fi phone presence detection and elderly wearable vitals (heart rate, fall flag)",
    ],
)


ENVIRONMENT_CLASSIFICATION: list[dict[str, str]] = [
    {
        "dimension": "Observability",
        "classification": "Partially Observable",
        "justification": (
            "Sensors are noisy and have blind spots (e.g., sleeping occupants trigger low motion; "
            "sensors can fail), so HomeMind maintains Bayesian beliefs (Module VIII) and internal state."
        ),
    },
    {
        "dimension": "Determinism",
        "classification": "Stochastic",
        "justification": (
            "Weather, occupant arrivals/activities, sensor noise, and sudden faults or hazards cannot "
            "be predicted with 100% certainty."
        ),
    },
    {
        "dimension": "Episodic vs. Sequential",
        "classification": "Sequential",
        "justification": (
            "Turning on/off HVAC, starting appliances, or leaving doors unlocked affects future thermal "
            "states, peak loads, and safety across subsequent 5-minute ticks."
        ),
    },
    {
        "dimension": "Static vs. Dynamic",
        "classification": "Dynamic",
        "justification": (
            "Temperatures drift, occupants move, and hazards evolve even while the agent deliberates."
        ),
    },
    {
        "dimension": "Discrete vs. Continuous",
        "classification": "Hybrid (Discrete + Continuous)",
        "justification": (
            "Device states, grid cells, and hours are discrete; temperatures, lux, power, and soil "
            "moisture are continuous."
        ),
    },
    {
        "dimension": "Single vs. Multi-Agent",
        "classification": "Multi-Agent",
        "justification": (
            "Multiple household occupants act independently with distinct goals and preferences, "
            "requiring cooperative fairness and safety coordination."
        ),
    },
]


def peas_as_table_rows() -> list[dict[str, str]]:
    """Return PEAS rows suitable for Markdown tables and Streamlit UI."""
    return [
        {"Component": "Performance Measure (P)", "Details": "; ".join(HOMEMIND_PEAS.performance_measure)},
        {"Component": "Environment (E)", "Details": "; ".join(HOMEMIND_PEAS.environment)},
        {"Component": "Actuators (A)", "Details": "; ".join(HOMEMIND_PEAS.actuators)},
        {"Component": "Sensors (S)", "Details": "; ".join(HOMEMIND_PEAS.sensors)},
    ]


def get_environment_classification() -> list[dict[str, str]]:
    """Return the six-axis AIMA environment classification."""
    return [dict(item) for item in ENVIRONMENT_CLASSIFICATION]
