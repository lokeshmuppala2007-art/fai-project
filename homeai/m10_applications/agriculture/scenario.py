"""Module X - Agriculture Pack: 14-Day Terrace-Farm Irrigation Scenario & KPIs."""

from __future__ import annotations

from typing import Any

import numpy as np

from homeai.m08_uncertainty.variable_elimination import variable_elimination_ask
from homeai.m10_applications.agriculture.models import (
    build_crop_frame_system,
    build_rain_weather_bn,
    plan_irrigation_sequence,
    train_irrigation_q_policy,
)
from homeai.m10_applications.agriculture.rules import evaluate_agriculture_rules


def compute_agriculture_kpis(sim_out: dict[str, Any]) -> dict[str, Any]:
    return {
        "Baseline Water (Litres / 14d)": sim_out["litres_baseline"],
        "Smart Water (Litres / 14d)": sim_out["litres_smart"],
        "Water Saved (Litres)": sim_out["litres_saved"],
        "Water Saved (%)": sim_out["water_saved_pct"],
        "Plant Stress Hours": sim_out["plant_stress_hours"],
        "P(RainSoon | HighCloud, Humid)": sim_out["p_rain_cloudy_humid"],
    }


def run_agriculture_scenario(seed: int = 42) -> dict[str, Any]:
    crops = build_crop_frame_system()
    tomato_need = crops.get_value("Tomato", "water_need_litres")
    bn = build_rain_weather_bn()
    p_rain = variable_elimination_ask(bn, "RainSoon", {"CloudCover": "high", "HumidityHigh": True})[True]
    policy = train_irrigation_q_policy(episodes=350, seed=seed)
    plan_steps = plan_irrigation_sequence()

    rng = np.random.default_rng(seed)
    m_base = 50.0
    m_smart = 50.0
    litres_base = 0.0
    litres_smart = 0.0
    stress_hours_smart = 0

    for _day in range(14):
        cloudy = rng.random() < 0.35
        humid = rng.random() < 0.45
        p_r = variable_elimination_ask(
            bn,
            "RainSoon",
            {"CloudCover": "high" if cloudy else "low", "HumidityHigh": humid},
        )[True]
        rain_happens = rng.random() < p_r
        rain_gain = 18.0 if rain_happens else 0.0
        evap = float(rng.uniform(6.0, 9.5))

        # Baseline: waters fixed 8L every day regardless of rain or moisture
        litres_base += 8.0
        m_base = max(10.0, min(95.0, m_base - evap + rain_gain + 8.0 * 1.9))

        # Smart Q-learning + BN policy
        m_bin = 0 if m_smart < 40.0 else (1 if m_smart <= 65.0 else 2)
        act = policy[(m_bin, int(p_r > 0.5))]
        lit_s = 0.0 if act == 0 else (4.0 if act == 1 else 9.0)
        litres_smart += lit_s
        m_smart = max(10.0, min(95.0, m_smart - evap + rain_gain + lit_s * 1.9))
        if m_smart < 38.0:
            stress_hours_smart += 6

    saved = round(litres_base - litres_smart, 2)
    saved_pct = round(100.0 * saved / max(1.0, litres_base), 2)
    sample_rules = evaluate_agriculture_rules(rain_likely=True, soil_moisture_pct=45.0)

    out = {
        "domain": "agriculture",
        "tomato_water_need_l": tomato_need,
        "p_rain_cloudy_humid": round(p_rain, 4),
        "irrigation_plan": plan_steps,
        "rules_sample": sample_rules,
        "litres_baseline": round(litres_base, 2),
        "litres_smart": round(litres_smart, 2),
        "litres_saved": saved,
        "water_saved_pct": saved_pct,
        "plant_stress_hours": stress_hours_smart,
    }
    out["kpis"] = compute_agriculture_kpis(out)
    return out
