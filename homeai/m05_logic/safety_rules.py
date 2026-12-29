"""
Module V (Inferences / Logic) - HomeMind FOL Safety Rule Base & Safety Supervisor.

Implements:
  (a) Syllabus Module V: Real-world Safety Supervisor driven by >= 40 First-Order Logic rules
      and facts, using forward chaining for hazard derivation and backward chaining for proofs.
  (b) Plain idea: Sensor percepts are translated into FOL facts (`GasLeak(Kitchen)`, `Smoke(r)`,
      `Away(House)`). Forward chaining derives active alerts (`FireRisk`, `Hazard`,
      `ShouldTurnOff`), and backward chaining checks whether a candidate action is `Forbidden`
      or `NeedsConfirmation`, returning the exact logical proof tree as explanation.
  (c) Complexity: O(|KB| * |facts|) per cycle for bounded Horn safety rules (~50 rules/facts).
"""

from __future__ import annotations

from typing import Any

from homeai.core.types import CandidateAction, Percept, RiskLevel, SafetyDecision, SafetyVerdict
from homeai.m05_logic.backward_chaining import fol_bc_ask
from homeai.m05_logic.fol import FOLKB
from homeai.m05_logic.forward_chaining import fol_fc_ask
from homeai.m05_logic.sentences import expr


BASE_SAFETY_RULES_AND_FACTS: list[str] = [
    # --- Static Device Taxonomy & Location Facts (22 statements) ---
    "Room(LivingRoom)",
    "Room(Kitchen)",
    "Room(Bedroom1)",
    "Room(Bedroom2)",
    "Room(Bathroom)",
    "Room(Hallway)",
    "Room(BalconyGarden)",
    "Device(oven_stove)",
    "Device(gas_valve)",
    "Device(smoke_alarm)",
    "Device(alarm_siren)",
    "Device(front_door_lock)",
    "Device(garden_door_lock)",
    "Device(ac_living)",
    "Device(light_living)",
    "Device(light_kitchen)",
    "Device(water_heater)",
    "Device(dryer)",
    "In(oven_stove, Kitchen)",
    "In(gas_valve, Kitchen)",
    "In(smoke_alarm, Kitchen)",
    "In(light_kitchen, Kitchen)",
    "In(ac_living, LivingRoom)",
    "In(light_living, LivingRoom)",
    "In(front_door_lock, Hallway)",
    "In(alarm_siren, Hallway)",
    "In(water_heater, Bathroom)",
    "In(dryer, Bathroom)",
    "Spark(oven_stove)",
    "Spark(light_kitchen)",
    "Ignition(oven_stove)",
    "Heater(ac_living)",
    "Heater(water_heater)",
    "Heater(oven_stove)",
    "SafetyCritical(smoke_alarm)",
    "DoorLock(front_door_lock)",
    "DoorLock(garden_door_lock)",
    "HighRiskDevice(front_door_lock)",
    "HighRiskDevice(garden_door_lock)",
    "HighRiskDevice(gas_valve)",
    "HighRiskDevice(alarm_siren)",
    "HighRiskDevice(oven_stove)",
    # --- First-Order Safety Rules (18 rules => 60 total KB statements) ---
    "Smoke(r) ==> FireRisk(r)",
    "Fire(r) ==> FireRisk(r)",
    "FireRisk(r) ==> UnsafeRoom(r)",
    "GasLeak(r) ==> UnsafeRoom(r)",
    "GasLeak(r) & Device(d) & In(d, r) & Spark(d) ==> Hazard(d)",
    "GasLeak(r) & Device(d) & In(d, r) & Ignition(d) ==> ForbiddenTurnOn(d)",
    "FireRisk(r) & Device(d) & In(d, r) & Heater(d) ==> ForbiddenTurnOn(d)",
    "GasLeak(r) ==> MustClose(gas_valve)",
    "FireRisk(r) ==> MustEvacuate(r)",
    "Away(House) ==> MustBeLocked(front_door_lock)",
    "Away(House) ==> MustBeLocked(garden_door_lock)",
    "Away(House) & Heater(d) ==> MustBeOff(d)",
    "Heater(d) & On(d) & Unattended(r) & In(d, r) ==> ShouldTurnOff(d)",
    "SafetyCritical(d) ==> ForbiddenDisable(d)",
    "HighRiskDevice(d) ==> NeedsConfirm(d)",
    "ElderlyFall(p) ==> MedicalAlert(p)",
    "MedicalAlert(p) ==> EmergencyNotify(p)",
    "UnsafeRoom(r) & OccupantIn(p, r) ==> AlertOccupant(p)",
]


def _normalize_room_sym(room: str) -> str:
    return room.replace(" ", "").replace("/", "")


class SafetySupervisor:
    """Module V FOL Safety Supervisor integrated with HomeMind."""

    def __init__(self, extra_rules: list[str] | None = None) -> None:
        self.base_statements = list(BASE_SAFETY_RULES_AND_FACTS) + list(extra_rules or [])

    def build_kb_from_percept(self, percept: Percept | None = None) -> FOLKB:
        kb = FOLKB(self.base_statements)
        if percept is None:
            return kb

        any_motion = False
        for room_name, s in percept.room_sensors.items():
            rsym = _normalize_room_sym(room_name)
            if s.get("smoke_level", 0.0) > 0.35:
                kb.tell(f"Smoke({rsym})")
            if s.get("gas_level", 0.0) > 0.35:
                kb.tell(f"GasLeak({rsym})")
            if s.get("motion", False):
                any_motion = True
                kb.tell(f"Occupied({rsym})")
            else:
                kb.tell(f"Unattended({rsym})")

        if not any_motion and 8 <= percept.hour <= 17:
            kb.tell("Away(House)")

        for dev_id, d in percept.device_states.items():
            if d.get("state") in {"on", "open", "armed"}:
                kb.tell(f"On({dev_id})")

        for occ_id, w in percept.wearable.items():
            if w.get("fall_detected", False):
                kb.tell(f"ElderlyFall({occ_id.capitalize()})")

        return kb

    def derive_alerts(self, percept: Percept) -> dict[str, Any]:
        """Use FOL Forward Chaining to derive all active hazards and recommended shutoffs."""
        kb = self.build_kb_from_percept(percept)
        _, fc_trace, all_facts = fol_fc_ask(kb.clauses, "Hazard(d)")
        hazards = [str(f) for f in all_facts if f.op in {"Hazard", "FireRisk", "UnsafeRoom", "MustClose", "ShouldTurnOff", "MedicalAlert"}]
        return {"derived_alerts": hazards, "trace": fc_trace}

    def check_action(self, action: CandidateAction, percept: Percept) -> SafetyDecision | None:
        """Check candidate action via FOL backward chaining; returns veto/confirm decision or None if clear."""
        kb = self.build_kb_from_percept(percept)
        dev_id = action.device_id
        act = action.action.lower().strip()

        # 1. Check ForbiddenDisable(d)
        if act in {"turn_off", "off", "disarm", "disable"}:
            ans, proof = fol_bc_ask(kb.clauses, f"ForbiddenDisable({dev_id})")
            if ans:
                return SafetyDecision(
                    verdict=SafetyVerdict.VETO,
                    reason=f"FOL SafetySupervisor vetoed disabling '{dev_id}' (SafetyCritical).",
                    risk_level=RiskLevel.HIGH,
                    proof_trace=proof,
                    matched_rules=["SafetyCritical(d) ==> ForbiddenDisable(d)"],
                )

        # 2. Check ForbiddenTurnOn(d) (e.g. gas leak + ignition device, fire + heater)
        if act in {"turn_on", "on", "start"}:
            ans, proof = fol_bc_ask(kb.clauses, f"ForbiddenTurnOn({dev_id})")
            if ans:
                return SafetyDecision(
                    verdict=SafetyVerdict.VETO,
                    reason=f"FOL SafetySupervisor vetoed turning on '{dev_id}' due to active hazard.",
                    risk_level=RiskLevel.HIGH,
                    proof_trace=proof,
                    matched_rules=["GasLeak(r) & Ignition(d) & In(d,r) ==> ForbiddenTurnOn(d)"],
                )

        # 3. Check HighRisk NeedsConfirm(d)
        high_risk_act = (
            (dev_id in {"front_door_lock", "garden_door_lock"} and act == "unlock")
            or dev_id in {"gas_valve", "smoke_alarm"}
            or (dev_id == "alarm_siren" and act == "disarm")
            or (dev_id == "oven_stove" and act in {"turn_on", "on", "start"})
        )
        if high_risk_act and not (action.user_confirmed or action.pre_authorized):
            ans, proof = fol_bc_ask(kb.clauses, f"NeedsConfirm({dev_id})")
            if ans:
                return SafetyDecision(
                    verdict=SafetyVerdict.CONFIRM,
                    reason=f"FOL SafetySupervisor requires human confirmation for '{act}' on '{dev_id}'.",
                    risk_level=RiskLevel.HIGH,
                    proof_trace=proof,
                    matched_rules=["HighRiskDevice(d) ==> NeedsConfirm(d)"],
                )
        return None

    def answer_natural_query(self, question: str, percept: Percept) -> dict[str, Any]:
        """Answer natural safety queries using FOL Backward Chaining."""
        kb = self.build_kb_from_percept(percept)
        low = question.lower()

        if "kitchen" in low and "safe" in low:
            ans, proof = fol_bc_ask(kb.clauses, "UnsafeRoom(Kitchen)")
            is_safe = len(ans) == 0
            return {
                "question": question,
                "answer": "Kitchen is SAFE (no UnsafeRoom proof found)." if is_safe else "Kitchen is UNSAFE (hazard derived)!",
                "is_safe": is_safe,
                "proof": proof or ["Checked UnsafeRoom(Kitchen): no Smoke(Kitchen) or GasLeak(Kitchen) holds."],
            }

        if "nobody" in low or "away" in low or "must be off" in low:
            kb.tell("Away(House)")
            ans, proof = fol_bc_ask(kb.clauses, "MustBeOff(d)")
            devices = sorted({str(next(iter(a.values()))) for a in ans if a})
            return {
                "question": question,
                "answer": f"Devices that must be off when away: {', '.join(devices) or 'none'}.",
                "devices": devices,
                "proof": proof,
            }

        if "heater" in low and ("off" in low or "why" in low):
            ans_away, p1 = fol_bc_ask(kb.clauses, "MustBeOff(ac_living)")
            ans_unatt, p2 = fol_bc_ask(kb.clauses, "ShouldTurnOff(ac_living)")
            ans_forb, p3 = fol_bc_ask(kb.clauses, "ForbiddenTurnOn(ac_living)")
            proofs = p1 + p2 + p3
            reasons = []
            if ans_forb:
                reasons.append("Forbidden due to FireRisk")
            if ans_away:
                reasons.append("House is Away")
            if ans_unatt:
                reasons.append("Room is Unattended")
            return {
                "question": question,
                "answer": f"Heater/AC off check: {'; '.join(reasons) if reasons else 'Controlled by tariff/utility policy'}.",
                "proof": proofs or ["No safety prohibition active; governed by utility/schedule policy."],
            }

        # Fallback generic safety check
        alerts = self.derive_alerts(percept)
        return {
            "question": question,
            "answer": f"Active derived alerts: {alerts['derived_alerts'] or ['All clear']}.",
            "is_safe": len(alerts["derived_alerts"]) == 0,
            "proof": alerts["trace"],
        }
