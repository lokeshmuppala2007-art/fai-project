"""
Module VI (Knowledge Representation & Reasoning) - Rule-Based Home Troubleshooter Expert System.

Implements:
  (a) Syllabus Module VI: Case Studies of Knowledge-Based Systems (live diagnostic expert system).
  (b) Plain idea: Uses forward/backward diagnostic rules over observable symptoms (e.g., "AC not
      cooling", "High bill", "Gas smell", "Device offline") to pinpoint likely causes and print
      an explainable check-list for the homeowner.
  (c) Complexity: O(|rules|) per diagnostic run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DiagnosticRule:
    rule_id: str
    symptom_key: str
    condition_desc: str
    diagnosis: str
    recommended_checks: list[str]
    confidence: float


DIAGNOSTIC_RULES: list[DiagnosticRule] = [
    DiagnosticRule(
        rule_id="DX_AC_01",
        symptom_key="ac_not_cooling",
        condition_desc="AC is running or commanded ON, yet room temperature fails to drop.",
        diagnosis="Thermal loss or incorrect thermostat mode / dirty filter",
        recommended_checks=[
            "Check whether living-room windows/blinds are open (rapid heat ingress).",
            "Verify thermostat mode is 'cool' (not 'fan' or 'heat') and setpoint < room temperature.",
            "Inspect air filter and outdoor compressor power supply.",
        ],
        confidence=0.88,
    ),
    DiagnosticRule(
        rule_id="DX_BILL_01",
        symptom_key="high_electricity_bill",
        condition_desc="Daily energy cost exceeded expected budget.",
        diagnosis="Heavy appliances or HVAC ran during Peak Tariff hours (17:00-20:00, Rs.11/kWh)",
        recommended_checks=[
            "Run Module IV Appliance CSP scheduler to shift EV charger, dryer, and water heater to off-peak hours.",
            "Check if AC ran while house was unoccupied (review Module VIII occupancy beliefs).",
        ],
        confidence=0.92,
    ),
    DiagnosticRule(
        rule_id="DX_GAS_01",
        symptom_key="gas_smell",
        condition_desc="Elevated gas concentration or odor detected in Kitchen.",
        diagnosis="Active gas leak or unignited stove burner",
        recommended_checks=[
            "Safety Supervisor immediately vetoes oven/spark devices.",
            "Confirm closing Main Gas Shutoff Valve (`gas_valve`).",
            "Evacuate via shortest clear exit (Module II/III) and ventilate kitchen.",
        ],
        confidence=0.97,
    ),
    DiagnosticRule(
        rule_id="DX_DEV_01",
        symptom_key="device_unresponsive",
        condition_desc="Device fails to respond to commands.",
        diagnosis="Hardware fault, power outage, or Zigbee/Wi-Fi channel interference",
        recommended_checks=[
            "Check `power_outage` status and device `failed` flag.",
            "Re-run Module IV Channel Coloring CSP if radio neighbors share a channel.",
            "Use Module VII Planning Agent to replan around the failed device.",
        ],
        confidence=0.84,
    ),
]


class HomeTroubleshooter:
    """Expert system diagnosing smart-home faults from symptom keys or free-text complaints."""

    def diagnose(self, symptom: str, percept_context: dict[str, Any] | None = None) -> dict[str, Any]:
        s = symptom.lower().strip()
        matched: list[DiagnosticRule] = []
        for rule in DIAGNOSTIC_RULES:
            if rule.symptom_key in s or (
                rule.symptom_key == "ac_not_cooling" and ("ac" in s or "cool" in s or "hot" in s)
            ) or (
                rule.symptom_key == "high_electricity_bill" and ("bill" in s or "cost" in s or "expensive" in s)
            ) or (
                rule.symptom_key == "gas_smell" and ("gas" in s or "smell" in s or "leak" in s)
            ) or (
                rule.symptom_key == "device_unresponsive" and ("offline" in s or "unresponsive" in s or "not working" in s)
            ):
                matched.append(rule)

        if not matched:
            matched = [DIAGNOSTIC_RULES[0]]

        top = matched[0]
        ctx_notes: list[str] = []
        if percept_context:
            if percept_context.get("window_open"):
                ctx_notes.append("Observed: Living Room window/blinds are OPEN -> increases thermal gain.")
            if percept_context.get("tariff_band") == "peak":
                ctx_notes.append("Observed: Current tariff band is PEAK (Rs.11.0/kWh).")

        return {
            "symptom": symptom,
            "rule_id": top.rule_id,
            "diagnosis": top.diagnosis,
            "confidence": top.confidence,
            "recommended_checks": top.recommended_checks,
            "context_observations": ctx_notes,
        }
