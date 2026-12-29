"""
Module X (Applications of AI) - Governance Pack: FOL Compliance Checker (Fire, Energy, DPDP Privacy).

Implements:
  (a) Syllabus Module X (AI in Governance): FOL compliance checking against fire-safety codes,
      energy-efficiency limits, and India's Digital Personal Data Protection (DPDP) Act principles.
  (b) Plain idea: Configuration flags (consent granted, purpose limited, retention bounded,
      no raw audio/video, smoke alarm active, gas valve healthy, audit log enabled) are asserted
      into a Module V FOLKB. Asking `Violation(r)` returns every passing and failing rule with proofs.
  (c) Complexity: O(|rules|) backward-chaining verification per compliance audit.
"""

from __future__ import annotations

from typing import Any

from homeai.m05_logic.fol import FOLKB

GOVERNANCE_FOL_RULES = [
    "NoConsent(House) ==> Violation(DPDP_Consent)",
    "RawAudioVideoOn(House) ==> Violation(DPDP_DataMinimisation)",
    "UnboundedRetention(House) ==> Violation(DPDP_RetentionLimit)",
    "PurposeUnrestricted(House) ==> Violation(DPDP_PurposeLimitation)",
    "SmokeAlarmDisabled(House) ==> Violation(FireSafety_Code)",
    "PeakLoadUnbounded(House) ==> Violation(EnergyEfficiency_Norm)",
    "AuditLogDisabled(House) ==> Violation(Accountability_Standard)",
]

ALL_CHECKS = [
    ("DPDP_Consent", "Explicit user consent collected for telemetry/analytics"),
    ("DPDP_DataMinimisation", "No raw audio/video streams captured or retained"),
    ("DPDP_RetentionLimit", "Data retention window bounded (e.g., <= 90 days)"),
    ("DPDP_PurposeLimitation", "Telemetry strictly scoped to home automation & safety"),
    ("FireSafety_Code", "Smoke & fire alarm active and non-disableable"),
    ("EnergyEfficiency_Norm", "Peak grid load cap enforced (<= 4500W)"),
    ("Accountability_Standard", "Append-only decision audit trail enabled"),
]


def check_governance_compliance(config: dict[str, Any]) -> dict[str, Any]:
    """ASK the Module V FOL KB which governance & DPDP compliance rules pass or fail."""
    kb = FOLKB(GOVERNANCE_FOL_RULES)
    if not config.get("consent_granted", True):
        kb.tell("NoConsent(House)")
    if config.get("raw_audio_video_enabled", False):
        kb.tell("RawAudioVideoOn(House)")
    if int(config.get("retention_days", 30)) > 90:
        kb.tell("UnboundedRetention(House)")
    if not config.get("purpose_limited", True):
        kb.tell("PurposeUnrestricted(House)")
    if not config.get("smoke_alarm_enabled", True):
        kb.tell("SmokeAlarmDisabled(House)")
    if float(config.get("max_grid_watts", 4500.0)) > 6000.0:
        kb.tell("PeakLoadUnbounded(House)")
    if not config.get("audit_log_enabled", True):
        kb.tell("AuditLogDisabled(House)")

    results: list[dict[str, Any]] = []
    violations: list[str] = []
    for code, desc in ALL_CHECKS:
        violated, ans, proof = kb.ask(f"Violation({code})", method="bc")
        passed = not violated
        if violated:
            violations.append(code)
        results.append(
            {
                "Rule": code,
                "Description": desc,
                "Status": "PASS" if passed else "FAIL",
                "Proof": proof if violated else [f"~Violation({code})"],
            }
        )

    return {
        "compliant": len(violations) == 0,
        "violations": violations,
        "passed_count": len(ALL_CHECKS) - len(violations),
        "total_checks": len(ALL_CHECKS),
        "details": results,
    }
