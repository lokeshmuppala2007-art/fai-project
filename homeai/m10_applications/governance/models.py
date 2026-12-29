"""Module X (Applications of AI) - Governance Models: Demand-Response Fairness & Anonymized Reporting."""

from __future__ import annotations

from typing import Any

import numpy as np


def decide_demand_response_compliance(
    *,
    grid_stress_high: bool,
    elderly_present: bool,
    indoor_temp_c: float,
    incentive_rs: float = 15.0,
) -> dict[str, Any]:
    """Expected-utility + fairness decision on utility demand-response (DR) curtailment request."""
    if not grid_stress_high:
        return {"comply": False, "mode": "normal", "reason": "No grid emergency active."}

    # Fairness guardrail: never sacrifice vulnerable elderly comfort if room > 26 C
    if elderly_present and indoor_temp_c >= 26.0:
        return {
            "comply": False,
            "mode": "protected_exemption",
            "reason": "Fairness exemption: elderly occupant comfort & health prioritized (temp >= 26 C); only defer non-HVAC appliances.",
        }

    # Expected utility of shedding non-essential appliances + eco +1.5C
    eu_comply = incentive_rs - 2.5
    eu_refuse = 0.0
    return {
        "comply": eu_comply > eu_refuse,
        "mode": "eco_curtailment" if eu_comply > eu_refuse else "normal",
        "eu_comply": round(eu_comply, 2),
        "reason": "Deferred heavy appliances & shifted HVAC +1.5C for grid stability reward.",
    }


def anonymize_aggregate_report(household_watts: list[float], bin_round_w: int = 50) -> dict[str, Any]:
    """Produce privacy-preserving aggregate grid telemetry without personal identifiers."""
    arr = np.asarray(household_watts, dtype=float)
    rounded_mean = float(round(np.mean(arr) / bin_round_w) * bin_round_w)
    return {
        "house_id": "anonymized_zone_aggregate",
        "sample_count": int(len(arr)),
        "avg_load_watts_binned": rounded_mean,
        "peak_load_watts_binned": float(round(np.max(arr) / bin_round_w) * bin_round_w),
        "pii_included": False,
    }
