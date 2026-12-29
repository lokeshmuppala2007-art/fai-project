"""Module X (Applications of AI) - Agriculture Pack: Terrace-Garden Irrigation Rules (FOL)."""

from __future__ import annotations

from homeai.m05_logic.fol import FOLKB

AGRICULTURE_FOL_RULES = [
    "RainLikely(Garden) ==> SkipIrrigation(irrigation_valve)",
    "DrySoil(Garden) & ClearSky(Garden) ==> IrrigateNow(irrigation_valve)",
    "WaterloggedSoil(Garden) ==> CloseIrrigation(irrigation_valve)",
]


def evaluate_agriculture_rules(*, rain_likely: bool, soil_moisture_pct: float) -> list[str]:
    kb = FOLKB(AGRICULTURE_FOL_RULES)
    if rain_likely:
        kb.tell("RainLikely(Garden)")
    else:
        kb.tell("ClearSky(Garden)")
    if soil_moisture_pct < 38.0:
        kb.tell("DrySoil(Garden)")
    elif soil_moisture_pct > 78.0:
        kb.tell("WaterloggedSoil(Garden)")

    actions: list[str] = []
    for q in ("SkipIrrigation(d)", "IrrigateNow(d)", "CloseIrrigation(d)"):
        ok, ans, _ = kb.ask(q, method="bc")
        if ok:
            actions.append(f"{q.split('(')[0]}({', '.join(str(v) for s in ans for v in s.values())})")
    return actions
