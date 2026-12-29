"""Module X (Applications of AI) - Finance Pack Models: Bill Forecasting, TOU CSP & Solar Payback."""

from __future__ import annotations

from typing import Any

import numpy as np

from homeai.m03_informed.hill_climbing import random_restart_hill_climbing
from homeai.m03_informed.schedule_problem import ThermostatScheduleProblem
from homeai.m04_games_csp.appliance_csp import solve_optimal_appliance_schedule
from homeai.m09_learning.linear_regression import LinearRegressionScratch


def forecast_monthly_bill(daily_costs_rs: list[float]) -> dict[str, Any]:
    """Forecast 30-day bill via Module IX Linear Regression over cumulative/recent daily costs."""
    days = np.arange(1, len(daily_costs_rs) + 1, dtype=float).reshape(-1, 1)
    y = np.asarray(daily_costs_rs, dtype=float)
    reg = LinearRegressionScratch(method="ols").fit(days, y)
    future_days = np.arange(1, 31, dtype=float).reshape(-1, 1)
    predicted_daily = np.maximum(0.0, reg.predict(future_days))
    return {
        "observed_mean_daily_rs": round(float(np.mean(y)), 2),
        "projected_30d_bill_rs": round(float(np.sum(predicted_daily)), 2),
    }


def solar_battery_payback_calculator(
    *,
    system_cost_rs: float = 160000.0,
    daily_solar_offset_kwh: float = 9.5,
    avg_tariff_rs: float = 7.5,
    csp_bonus_savings_daily_rs: float = 18.0,
) -> dict[str, Any]:
    """Compute simple payback period (years) combining solar generation and TOU scheduling."""
    daily_savings = daily_solar_offset_kwh * avg_tariff_rs + csp_bonus_savings_daily_rs
    annual_savings = daily_savings * 365.0
    payback_years = system_cost_rs / max(1.0, annual_savings)
    return {
        "system_cost_rs": system_cost_rs,
        "annual_savings_rs": round(annual_savings, 2),
        "payback_years": round(payback_years, 2),
    }
