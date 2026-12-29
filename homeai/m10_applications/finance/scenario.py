"""Module X (Applications of AI) - Finance Pack (Flagship 30-Day Evaluation Scenario)."""

from __future__ import annotations

from typing import Any

import numpy as np

from homeai.m03_informed.hill_climbing import random_restart_hill_climbing
from homeai.m03_informed.schedule_problem import ThermostatScheduleProblem
from homeai.m04_games_csp.appliance_csp import solve_optimal_appliance_schedule
from homeai.m09_learning.q_learning import QLearningAgent
from homeai.m09_learning.thermostat_env import (
    ThermostatEnv,
    baseline_always_on,
    baseline_fixed_schedule,
    evaluate_thermostat_policy,
)
from homeai.m10_applications.finance.models import forecast_monthly_bill, solar_battery_payback_calculator
from homeai.m10_applications.finance.rules import evaluate_finance_rules


def compute_finance_kpis(sim_out: dict[str, Any]) -> dict[str, Any]:
    return {
        "Baseline 30-Day Bill (Rs.)": sim_out["baseline_30d_cost_rs"],
        "HomeMind 30-Day Bill (Rs.)": sim_out["optimized_30d_cost_rs"],
        "30-Day Savings (Rs.)": sim_out["savings_30d_rs"],
        "Savings (%)": sim_out["savings_pct"],
        "Linear Reg 30-Day Forecast (Rs.)": sim_out["forecast"]["projected_30d_bill_rs"],
        "Budget Alert": sim_out["budget_alert"],
        "Solar+Battery Payback (yrs)": sim_out["payback"]["payback_years"],
    }


def run_finance_30day_scenario(
    *,
    monthly_budget_rs: float = 3500.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Flagship End-to-End 30-Day Energy Cost & Budget Optimization Evaluation."""
    # 1. Optimal appliance CSP schedule vs unscheduled peak-hour run
    opt_app = solve_optimal_appliance_schedule()
    opt_app_daily_cost = float(opt_app["total_cost_rs"] or 45.0)
    # Naive homeowner runs heavy appliances during peak evening hours (17-20, 11 Rs/kWh)
    peak_app_daily_cost = round(sum(opt_app["specs"][k]["watts"] / 1000.0 * opt_app["specs"][k]["duration"] * 11.0 for k in opt_app["specs"]), 2)

    # 2. 30-day HVAC comparison: Fixed Schedule vs Q-Learning Policy
    env = ThermostatEnv(seed=seed)
    ql = QLearningAgent(seed=seed).train(env, episodes=500)
    hvac_base = evaluate_thermostat_policy(baseline_fixed_schedule, episodes=30, seed=seed + 200)
    hvac_rl = evaluate_thermostat_policy(lambda s, e: ql.select_action(s, 0.0), episodes=30, seed=seed + 200)

    # Hill-climbing 24h setpoint breakdown for UI visualization
    sched_prob = ThermostatScheduleProblem()
    hc_res = random_restart_hill_climbing(sched_prob, n_restarts=5, seed=seed)

    rng = np.random.default_rng(seed)
    daily_base_costs = [
        round(hvac_base["Avg Daily Cost (Rs.)"] + peak_app_daily_cost + float(rng.normal(0, 4.0)), 2)
        for _ in range(30)
    ]
    daily_opt_costs = [
        round(hvac_rl["Avg Daily Cost (Rs.)"] + opt_app_daily_cost + float(rng.normal(0, 2.5)), 2)
        for _ in range(30)
    ]

    base_30d = round(float(sum(daily_base_costs)), 2)
    opt_30d = round(float(sum(daily_opt_costs)), 2)
    savings = round(base_30d - opt_30d, 2)
    savings_pct = round(100.0 * savings / max(1.0, base_30d), 2)

    forecast = forecast_monthly_bill(daily_opt_costs[:14])
    budget_alert = opt_30d > monthly_budget_rs
    rules = evaluate_finance_rules(peak_tariff=True, over_budget=budget_alert, solar_surplus=True)
    payback = solar_battery_payback_calculator(csp_bonus_savings_daily_rs=round(savings / 30.0, 2))

    out = {
        "domain": "finance",
        "baseline_30d_cost_rs": base_30d,
        "optimized_30d_cost_rs": opt_30d,
        "savings_30d_rs": savings,
        "savings_pct": savings_pct,
        "daily_baseline_costs": daily_base_costs,
        "daily_optimized_costs": daily_opt_costs,
        "optimal_appliance_schedule": opt_app["result"].assignment,
        "thermostat_hc_score": hc_res.best_score,
        "forecast": forecast,
        "budget_alert": budget_alert,
        "monthly_budget_rs": monthly_budget_rs,
        "rules_triggered": rules,
        "payback": payback,
    }
    out["kpis"] = compute_finance_kpis(out)
    return out
