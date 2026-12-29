"""Module X (Applications of AI) - Finance Pack Rules (Budget & Tariff Compliance)."""

from __future__ import annotations

from homeai.m05_logic.fol import FOLKB

FINANCE_FOL_RULES = [
    "PeakTariff(Now) & HeavyLoad(Appliance) ==> DeferToOffPeak(Appliance)",
    "ForecastOverBudget(Month) ==> EnableEcoSetpoint(ac_living)",
    "SolarSurplus(Day) ==> ChargeBatteryOrEV(ev_charger)",
]


def evaluate_finance_rules(*, peak_tariff: bool, over_budget: bool, solar_surplus: bool) -> list[str]:
    kb = FOLKB(FINANCE_FOL_RULES)
    if peak_tariff:
        kb.tell("PeakTariff(Now)")
        kb.tell("HeavyLoad(Appliance)")
    if over_budget:
        kb.tell("ForecastOverBudget(Month)")
    if solar_surplus:
        kb.tell("SolarSurplus(Day)")

    recs: list[str] = []
    for q in ("DeferToOffPeak(x)", "EnableEcoSetpoint(d)", "ChargeBatteryOrEV(d)"):
        ok, ans, _ = kb.ask(q, method="bc")
        if ok:
            recs.append(f"{q.split('(')[0]}({', '.join(str(v) for s in ans for v in s.values())})")
    return recs
