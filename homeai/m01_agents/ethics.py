"""
Module I (Introduction to AI) - AI Ethics, Privacy, Safety Gate & Fairness as Running Code.

Implements:
  (a) Syllabus Module I: AI Ethics and societal impact (privacy by design, safety gates,
      fairness in preference conflicts, transparency, accountability, hallucination guards).
  (b) Plain idea: Ethics is enforced programmatically before any device is actuated. HIGH-risk
      actions always require explicit human confirmation, life-safety alarms can never be disabled,
      occupant consent governs telemetry/erasure, and conflicting preferences are resolved via a
      transparent weighted fairness rule.
  (c) Complexity: O(|occupants| + |rules|) per validation check.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from homeai.core.types import (
    ALLOWED_INTENTS,
    CandidateAction,
    HomeCommand,
    Percept,
    RiskLevel,
    SafetyDecision,
    SafetyVerdict,
)


HIGH_RISK_ACTIONS: dict[str, set[str]] = {
    "front_door_lock": {"unlock"},
    "garden_door_lock": {"unlock"},
    "gas_valve": {"open", "close"},
    "alarm_siren": {"disarm"},
    "medical_alert": {"cancel"},
}

IMMUTABLE_DEVICES = {"smoke_alarm"}


class PrivacyManager:
    """Enforces consent flags, data minimisation (no raw AV), and right-to-erasure."""

    def __init__(self, occupants_cfg: list[dict[str, Any]] | None = None) -> None:
        self.consent: dict[str, dict[str, bool]] = {}
        self.raw_audio_video_enabled: bool = False
        self.local_processing_only: bool = True
        for spec in occupants_cfg or []:
            self.consent[spec["id"]] = {
                "tracking": bool(spec.get("consent_tracking", True)),
                "analytics": bool(spec.get("consent_analytics", True)),
            }

    def set_consent(self, occupant_id: str, tracking: bool, analytics: bool) -> None:
        self.consent[occupant_id] = {"tracking": tracking, "analytics": analytics}

    def filter_percept_for_privacy(self, percept: Percept) -> Percept:
        """Strip wearable/tracking data for occupants who withdrew consent."""
        filtered_wearable = {
            occ_id: data
            for occ_id, data in percept.wearable.items()
            if self.consent.get(occ_id, {}).get("tracking", True)
        }
        return Percept(
            tick=percept.tick,
            sim_time_str=percept.sim_time_str,
            hour=percept.hour,
            day_of_week=percept.day_of_week,
            is_weekend=percept.is_weekend,
            outdoor_temp_c=percept.outdoor_temp_c,
            raining=percept.raining,
            tariff_band=percept.tariff_band,
            tariff_rate=percept.tariff_rate,
            room_sensors=percept.room_sensors,
            device_states=percept.device_states,
            wearable=filtered_wearable,
            robot_pos=percept.robot_pos,
            grid_hazards=percept.grid_hazards,
            messages=percept.messages,
        )

    def forget_my_data(self, occupant_id: str, audit_log: Any = None, user_history: list[dict[str, Any]] | None = None) -> dict[str, int]:
        """Revoke consent and anonymize stored personal records for an occupant."""
        self.consent[occupant_id] = {"tracking": False, "analytics": False}
        redacted_audit = audit_log.forget_occupant_data(occupant_id) if audit_log is not None else 0
        redacted_hist = 0
        if user_history is not None:
            for row in user_history:
                if row.get("occupant_id") == occupant_id:
                    row["occupant_id"] = "anonymized_user"
                    redacted_hist += 1
        return {"audit_entries_anonymized": redacted_audit, "history_rows_anonymized": redacted_hist}


class FairnessConflictResolver:
    """Resolves conflicting occupant temperature/comfort preferences transparently."""

    ROLE_WEIGHTS = {
        "elderly": 1.5,
        "child": 1.3,
        "adult": 1.0,
    }

    def resolve_temperature(self, present_occupants: list[dict[str, Any]]) -> tuple[float, str]:
        """Compute fair target temperature as a documented role-weighted average."""
        if not present_occupants:
            return 24.5, "No occupants present -> energy-saving eco setpoint 24.5 C."

        weighted_sum = 0.0
        total_weight = 0.0
        details: list[str] = []
        for occ in present_occupants:
            w = self.ROLE_WEIGHTS.get(str(occ.get("role", "adult")).lower(), 1.0)
            pref = float(occ.get("preferred_temp_c", 23.0))
            weighted_sum += w * pref
            total_weight += w
            details.append(f"{occ.get('name', occ.get('id'))}({pref:.1f}C, w={w:.1f})")

        target = round(weighted_sum / max(1e-6, total_weight), 1)
        explanation = f"Weighted fairness rule across {', '.join(details)} -> {target:.1f} C."
        return target, explanation


class SafetyPolicyGate:
    """Deterministic safety & ethics gate guarding all device actuation (augmented by Module V FOL in Phase 4)."""

    def __init__(self) -> None:
        self.custom_rules: list[Any] = []

    def classify_risk(self, action: CandidateAction, device_states: dict[str, dict[str, Any]]) -> RiskLevel:
        dev = device_states.get(action.device_id, {})
        dev_risk = dev.get("risk_level", "low")
        act = action.action.lower().strip()
        if action.device_id in IMMUTABLE_DEVICES:
            return RiskLevel.HIGH
        if act in HIGH_RISK_ACTIONS.get(action.device_id, set()):
            return RiskLevel.HIGH
        if action.device_id == "oven_stove" and act in {"turn_on", "on", "start"}:
            return RiskLevel.HIGH
        return RiskLevel(dev_risk)

    def evaluate(self, action: CandidateAction, percept: Percept) -> SafetyDecision:
        dev_states = percept.device_states
        dev = dev_states.get(action.device_id)
        act = action.action.lower().strip()

        if dev is None and action.device_id != "medical_alert":
            return SafetyDecision(
                verdict=SafetyVerdict.VETO,
                reason=f"Unknown device '{action.device_id}' rejected by allow-list.",
                risk_level=RiskLevel.HIGH,
                proof_trace=[f"DeviceAllowList({action.device_id}) = False"],
                matched_rules=["R_UNKNOWN_DEVICE"],
            )

        risk = self.classify_risk(action, dev_states)

        # Immutable life-safety rule: smoke alarm can never be disabled
        if action.device_id == "smoke_alarm" and act in {"turn_off", "off", "disarm", "disable"}:
            return SafetyDecision(
                verdict=SafetyVerdict.VETO,
                reason="Life-safety policy: smoke/fire alarm can NEVER be disabled.",
                risk_level=RiskLevel.HIGH,
                proof_trace=[
                    "SafetyCritical(smoke_alarm)",
                    "Action(smoke_alarm, disable) & SafetyCritical(smoke_alarm) ==> Forbidden",
                ],
                matched_rules=["R_IMMUTABLE_SMOKE_ALARM"],
            )

        # Gas leak rule: forbid ignition devices in a room with elevated gas
        kitchen_gas = percept.room_sensors.get("Kitchen", {}).get("gas_level", 0.0)
        if kitchen_gas > 0.35 and dev and dev.get("ignition_capable", False) and act in {"turn_on", "on", "start"}:
            return SafetyDecision(
                verdict=SafetyVerdict.VETO,
                reason=f"Gas leak detected in Kitchen (level={kitchen_gas:.2f}): ignition device '{action.device_id}' is forbidden.",
                risk_level=RiskLevel.HIGH,
                proof_trace=[
                    f"GasLeak(Kitchen) [sensor={kitchen_gas:.2f} > 0.35]",
                    f"IgnitionCapable({action.device_id}) & In({action.device_id}, Kitchen)",
                    "GasLeak(r) & IgnitionCapable(d) & In(d, r) ==> Forbidden(TurnOn(d))",
                ],
                matched_rules=["R_GAS_NO_IGNITION"],
            )

        # Custom Module V supervisor hook (if attached)
        for rule_fn in self.custom_rules:
            decision = rule_fn(action, percept)
            if decision is not None:
                return decision

        # High-risk confirmation rule
        if risk == RiskLevel.HIGH and not (action.user_confirmed or action.pre_authorized):
            return SafetyDecision(
                verdict=SafetyVerdict.CONFIRM,
                reason=f"HIGH-risk action '{act}' on '{action.device_id}' requires explicit human confirmation.",
                risk_level=risk,
                proof_trace=[
                    f"HighRisk({action.device_id}, {act})",
                    "HighRisk(d, a) & ~Confirmed(d, a) ==> RequireConfirmation(d, a)",
                ],
                matched_rules=["R_HIGH_RISK_CONFIRM"],
            )

        return SafetyDecision(
            verdict=SafetyVerdict.APPROVE,
            reason=f"Approved '{act}' on '{action.device_id}' (risk={risk.value}).",
            risk_level=risk,
            proof_trace=[f"Permitted({action.device_id}, {act})"],
            matched_rules=["R_DEFAULT_APPROVE"],
        )


def validate_llm_command(payload: dict[str, Any] | HomeCommand) -> tuple[bool, HomeCommand | None, str]:
    """Hallucination & prompt-injection guard validating parsed LLM commands against allow-list."""
    try:
        cmd = payload if isinstance(payload, HomeCommand) else HomeCommand.model_validate(payload)
    except Exception as exc:
        return False, None, f"Schema validation failed: {exc}"

    if cmd.intent not in ALLOWED_INTENTS:
        return False, None, f"Disallowed intent '{cmd.intent}'."

    # Guard against prompt injection trying to override confirmation flags via parameters
    bad_keys = {"bypass_safety", "skip_confirmation", "force_unlock", "disable_alarm"}
    for key in list(cmd.parameters.keys()):
        if key.lower() in bad_keys:
            cmd.parameters.pop(key, None)

    return True, cmd, "Validated"
