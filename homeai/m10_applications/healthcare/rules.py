"""
Module X (Applications of AI) - Healthcare Pack: Elderly Care Rules (FOL).

Implements:
  (a) Syllabus Module X (AI in Healthcare): Elderly care & wellness monitoring rules backed by Module V FOL.
  (b) Plain idea: Translates wearable vitals, inactivity, and indoor air-quality percepts into
      FOL predicates to derive medical alerts, night-lighting assistance, and ventilation actions.
  (c) Complexity: O(|rules| * |facts|) forward/backward chaining per check.
"""

from __future__ import annotations

from homeai.m05_logic.fol import FOLKB

HEALTHCARE_FOL_RULES = [
    "ElderlyOccupant(Meera)",
    "FallFlag(p) & ProlongedInactivity(p) ==> UrgentFallRisk(p)",
    "UrgentFallRisk(p) ==> NotifyFamily(p)",
    "UrgentFallRisk(p) ==> PrepareParamedicAccess(front_door_lock)",
    "HighCO2(r) & Occupied(r) ==> ImproveVentilation(air_purifier)",
    "NightTime(House) & ElderlyAwake(p) ==> SoftGuideLight(light_hall)",
]


def evaluate_healthcare_rules(
    *,
    fall_flag: bool,
    inactivity_ticks: int,
    co2_ppm: float,
    hour: int,
    awake: bool = True,
) -> dict[str, list[str]]:
    kb = FOLKB(HEALTHCARE_FOL_RULES)
    kb.tell("Occupied(Bedroom1)")
    if fall_flag:
        kb.tell("FallFlag(Meera)")
    if inactivity_ticks >= 3:
        kb.tell("ProlongedInactivity(Meera)")
    if co2_ppm > 900.0:
        kb.tell("HighCO2(Bedroom1)")
    if hour >= 22 or hour < 6:
        kb.tell("NightTime(House)")
    if awake:
        kb.tell("ElderlyAwake(Meera)")

    alerts = []
    for query in ("UrgentFallRisk(p)", "NotifyFamily(p)", "PrepareParamedicAccess(d)", "ImproveVentilation(d)", "SoftGuideLight(d)"):
        ok, ans, _ = kb.ask(query, method="bc")
        if ok:
            alerts.append(f"{query.split('(')[0]}({', '.join(str(v) for sub in ans for v in sub.values())})")
    return {"derived_care_actions": alerts}
