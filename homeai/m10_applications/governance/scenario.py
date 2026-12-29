"""Module X - Governance Pack: Compliance Auditing & Demand-Response Scenario."""

from __future__ import annotations

from typing import Any

from homeai.m10_applications.governance.models import (
    anonymize_aggregate_report,
    decide_demand_response_compliance,
)
from homeai.m10_applications.governance.rules import check_governance_compliance


def compute_governance_kpis(sim_out: dict[str, Any]) -> dict[str, Any]:
    return {
        "Compliant Config Score": f"{sim_out['compliant_audit']['passed_count']}/{sim_out['compliant_audit']['total_checks']}",
        "Non-Compliant Flags Caught": len(sim_out["non_compliant_audit"]["violations"]),
        "DR Decision": sim_out["dr_decision"]["mode"],
        "Aggregate PII Included": sim_out["anon_report"]["pii_included"],
    }


def run_governance_scenario() -> dict[str, Any]:
    compliant_cfg = {
        "consent_granted": True,
        "raw_audio_video_enabled": False,
        "retention_days": 30,
        "purpose_limited": True,
        "smoke_alarm_enabled": True,
        "max_grid_watts": 4500.0,
        "audit_log_enabled": True,
    }
    bad_cfg = {
        "consent_granted": False,
        "raw_audio_video_enabled": True,
        "retention_days": 365,
        "purpose_limited": False,
        "smoke_alarm_enabled": False,
        "max_grid_watts": 8000.0,
        "audit_log_enabled": False,
    }

    good_audit = check_governance_compliance(compliant_cfg)
    bad_audit = check_governance_compliance(bad_cfg)
    dr = decide_demand_response_compliance(grid_stress_high=True, elderly_present=True, indoor_temp_c=24.0)
    anon = anonymize_aggregate_report([420.0, 1650.0, 980.0, 510.0])

    out = {
        "domain": "governance",
        "compliant_audit": good_audit,
        "non_compliant_audit": bad_audit,
        "dr_decision": dr,
        "anon_report": anon,
    }
    out["kpis"] = compute_governance_kpis(out)
    return out
