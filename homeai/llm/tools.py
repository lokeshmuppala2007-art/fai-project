"""LangChain tool wrappers exposing HomeMind's syllabus decision modules safely.

IMPORTANT: No tool ever calls DeviceAdapter directly. Every actuation request flows
through the Orchestrator / AgentCore Safety Supervisor (Modules V/VI).
"""

from __future__ import annotations

from typing import Any, Callable


def build_homemind_tools(orchestrator: Any) -> list[Any]:
    """Bind LangChain @tool functions to a live Orchestrator or AgentCore instance."""
    from langchain_core.tools import tool

    @tool
    def check_safety(device_id: str, action: str) -> dict[str, Any]:
        """Check whether a proposed device action is approved, requires confirmation, or vetoed (Modules I/V)."""
        return orchestrator.tool_check_safety(device_id, action)

    @tool
    def estimate_occupancy() -> dict[str, Any]:
        """Estimate household and per-room occupancy probabilities using Bayesian inference (Module VIII)."""
        return orchestrator.tool_estimate_occupancy()

    @tool
    def hazard_probability() -> dict[str, Any]:
        """Compute fire and gas-leak posterior probabilities from noisy kitchen sensors (Module VIII)."""
        return orchestrator.tool_hazard_probability()

    @tool
    def find_path(target_room: str, mode: str = "astar") -> dict[str, Any]:
        """Find a robot navigation or evacuation route across the 12x10 floor plan (Modules II/III)."""
        return orchestrator.tool_find_path(target_room, mode=mode)

    @tool
    def schedule_appliances(constraints: str = "low_cost") -> dict[str, Any]:
        """Solve the 24-hour appliance scheduling CSP under time-of-use tariff constraints (Module IV)."""
        return orchestrator.tool_schedule_appliances(constraints=constraints)

    @tool
    def plan_routine(routine_name: str) -> dict[str, Any]:
        """Generate an executable smart-home plan for a routine like good_night or leaving_home (Module VII)."""
        return orchestrator.tool_plan_routine(routine_name)

    @tool
    def predict_preference() -> dict[str, Any]:
        """Predict user lighting/AC preference and scene recommendation from learned models (Module IX)."""
        return orchestrator.tool_predict_preference()

    @tool
    def energy_report() -> dict[str, Any]:
        """Generate energy consumption, tariff cost, and savings forecast report (Module X Finance)."""
        return orchestrator.tool_energy_report()

    return [
        check_safety,
        estimate_occupancy,
        hazard_probability,
        find_path,
        schedule_appliances,
        plan_routine,
        predict_preference,
        energy_report,
    ]
