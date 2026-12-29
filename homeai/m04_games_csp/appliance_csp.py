"""
Module IV (Optimal Decisions in Games & CSPs) - Smart-Home Appliance Scheduling CSP.

Implements:
  (a) Syllabus Module IV: Formulating and solving a real-world scheduling CSP with unary,
      binary, and global capacity constraints plus soft cost optimization.
  (b) Plain idea: Schedules five household appliances (washing machine, dryer, dishwasher,
      water heater, EV charger) across hours 0..23 while respecting max grid load (4500W),
      non-overlapping heavy loads, quiet hours, washer-before-dryer ordering, and EV ready
      by 7 AM—then minimizes cost under the time-of-use electricity tariff.
  (c) Complexity: 5 variables with domain size <= 24; solved in milliseconds via AC-3 + MAC.
"""

from __future__ import annotations

from typing import Any

from homeai.core.config import load_devices_config, load_tariff_config
from homeai.m04_games_csp.backtracking import backtracking_search, optimize_csp_min_cost
from homeai.m04_games_csp.csp import CSP, CSPResult


APPLIANCE_DEFAULTS = {
    "washing_machine": {"watts": 1200.0, "duration": 1, "noisy": True, "heavy": False},
    "dryer": {"watts": 2400.0, "duration": 1, "noisy": True, "heavy": True},
    "dishwasher": {"watts": 1500.0, "duration": 1, "noisy": False, "heavy": False},
    "water_heater": {"watts": 2000.0, "duration": 1, "noisy": False, "heavy": True},
    "ev_charger": {"watts": 3300.0, "duration": 2, "noisy": False, "heavy": True},
}


def _load_tariff_rates() -> tuple[list[float], set[int], float]:
    tariff_cfg = load_tariff_config()
    rates = [7.0] * 24
    for band in tariff_cfg["bands"].values():
        r = float(band["rate_per_kwh"])
        for h in band["hours"]:
            rates[int(h)] = r
    quiet = set(int(h) for h in tariff_cfg.get("quiet_hours", [23, 0, 1, 2, 3, 4, 5]))
    max_load = float(tariff_cfg.get("grid_max_load_watts", 4500.0))
    return rates, quiet, max_load


def build_appliance_csp(
    *,
    enforce_quiet_hours: bool = True,
    max_load_watts: float | None = None,
    ev_deadline_hour: int = 7,
) -> tuple[CSP, dict[str, dict[str, Any]], list[float]]:
    """Construct the smart-home appliance scheduling CSP."""
    rates, quiet_hours, cfg_max_load = _load_tariff_rates()
    limit_w = max_load_watts if max_load_watts is not None else cfg_max_load

    dev_cfg = {d["id"]: d for d in load_devices_config()["devices"]}
    specs: dict[str, dict[str, Any]] = {}
    for app_id, meta in APPLIANCE_DEFAULTS.items():
        d = dev_cfg.get(app_id, {})
        specs[app_id] = {
            "watts": float(d.get("power_watts", meta["watts"])),
            "duration": int(d.get("cycle_hours", meta["duration"])),
            "noisy": meta["noisy"],
            "heavy": float(d.get("power_watts", meta["watts"])) >= 2000.0,
        }

    variables = ["ev_charger", "washing_machine", "dryer", "water_heater", "dishwasher"]
    domains = {v: list(range(24)) for v in variables}
    csp = CSP(variables=variables, domains=domains)

    # Unary constraints:
    # 1) Appliance cycle must fit inside 0..23
    for v in variables:
        dur = specs[v]["duration"]
        csp.add_unary_constraint(v, lambda h, d=dur: 0 <= h <= 24 - d)

    # 2) EV charged before 7 AM (starts in 0..ev_deadline - dur)
    ev_dur = specs["ev_charger"]["duration"]
    csp.add_unary_constraint("ev_charger", lambda h, ed=ev_dur, dl=ev_deadline_hour: h + ed <= dl)

    # 3) Quiet hours forbid noisy washing_machine & dryer
    if enforce_quiet_hours:
        for v in ("washing_machine", "dryer"):
            dur = specs[v]["duration"]
            csp.add_unary_constraint(
                v,
                lambda h, d=dur: all((h + dt) not in quiet_hours for dt in range(d)),
            )

    # Binary constraints:
    # 4) Dryer must run strictly after washing machine finishes
    w_dur = specs["washing_machine"]["duration"]
    csp.add_binary_constraint("washing_machine", "dryer", lambda hw, hd, wd=w_dur: hd >= hw + wd)

    # 5) No heavy appliances (>=2000W) overlapping at any hour
    heavy_vars = [v for v in variables if specs[v]["heavy"]]
    for i in range(len(heavy_vars)):
        for j in range(i + 1, len(heavy_vars)):
            u, v = heavy_vars[i], heavy_vars[j]
            du, dv = specs[u]["duration"], specs[v]["duration"]
            csp.add_binary_constraint(
                u,
                v,
                lambda hu, hv, du=du, dv=dv: (hu + du <= hv) or (hv + dv <= hu),
            )

    # 6) Global capacity constraint: total load per hour <= limit_w
    def load_under_limit(assignment: dict[str, Any]) -> bool:
        hourly_load = [0.0] * 24
        for var, start_h in assignment.items():
            w = specs[var]["watts"]
            dur = specs[var]["duration"]
            for dt in range(dur):
                hr = int(start_h) + dt
                hourly_load[hr] += w
                if hourly_load[hr] > limit_w:
                    return False
        return True

    csp.add_global_constraint(load_under_limit)
    return csp, specs, rates


def schedule_cost(assignment: dict[str, Any], specs: dict[str, dict[str, Any]], rates: list[float]) -> float:
    """Compute total electricity cost (Rs.) for a partial or complete schedule."""
    total = 0.0
    for var, start_h in assignment.items():
        kw = specs[var]["watts"] / 1000.0
        dur = specs[var]["duration"]
        for dt in range(dur):
            total += kw * rates[int(start_h) + dt]
    return round(total, 3)


def verify_appliance_schedule(
    assignment: dict[str, Any],
    *,
    enforce_quiet_hours: bool = True,
    max_load_watts: float = 4500.0,
    ev_deadline_hour: int = 7,
) -> tuple[bool, list[str]]:
    """Verify every hard constraint on a candidate appliance schedule."""
    csp, specs, _ = build_appliance_csp(
        enforce_quiet_hours=enforce_quiet_hours,
        max_load_watts=max_load_watts,
        ev_deadline_hour=ev_deadline_hour,
    )
    errors: list[str] = []
    if set(assignment.keys()) != set(csp.variables):
        errors.append("Missing appliance assignments.")
        return False, errors

    for v, val in assignment.items():
        if not csp.satisfies_unary(v, val):
            errors.append(f"Unary constraint failed for {v}={val}.")
    for (u, v), preds in csp.binary_constraints.items():
        for fn in preds:
            if not fn(assignment[u], assignment[v]):
                errors.append(f"Binary constraint failed for ({u}={assignment[u]}, {v}={assignment[v]}).")
    for gfn in csp.global_constraints:
        if not gfn(assignment):
            errors.append("Global grid capacity constraint exceeded.")

    return len(errors) == 0, errors


def solve_optimal_appliance_schedule() -> dict[str, Any]:
    """Solve for the minimum-cost appliance schedule under time-of-use tariff."""
    csp, specs, rates = build_appliance_csp()
    # Order domains by cheapest tariff hour first to speed up branch-and-bound
    for v in csp.variables:
        dur = specs[v]["duration"]
        csp.domains[v] = sorted(
            csp.domains[v],
            key=lambda h, d=dur: sum(rates[h + dt] for dt in range(min(d, 24 - h))),
        )
    res = optimize_csp_min_cost(csp, lambda a: schedule_cost(a, specs, rates))
    return {
        "result": res,
        "specs": specs,
        "rates": rates,
        "total_cost_rs": res.best_cost,
        "valid": verify_appliance_schedule(res.assignment)[0] if res.solved else False,
    }


def compare_appliance_csp_strategies() -> list[dict[str, Any]]:
    """Compare Naive Backtracking vs Forward Checking vs MRV+LCV+MAC on Appliance CSP."""
    rows: list[dict[str, Any]] = []
    configs = [
        ("Naive Backtracking", {"select_var": "first", "order_val": "none", "inference": "none", "run_initial_ac3": False}),
        ("MRV + Forward Checking", {"select_var": "mrv_degree", "order_val": "lcv", "inference": "forward_checking", "run_initial_ac3": False}),
        ("MRV + LCV + MAC (AC-3)", {"select_var": "mrv_degree", "order_val": "lcv", "inference": "mac", "run_initial_ac3": True}),
    ]
    for label, kwargs in configs:
        csp, specs, rates = build_appliance_csp()
        res = backtracking_search(csp, **kwargs)
        rows.append(
            {
                "Strategy": label,
                "Solved": res.solved,
                "Assignments Tried": res.assignments_tried,
                "Backtracks": res.backtracks,
                "AC-3 Revisions": res.ac3_revisions,
                "Cost (Rs.)": schedule_cost(res.assignment, specs, rates) if res.solved else None,
                "Time (ms)": round(res.runtime_ms, 3),
            }
        )
    return rows
