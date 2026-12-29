"""
Module IV (Optimal Decisions in Games & CSPs) - Radio Channel Graph-Coloring CSP.

Implements:
  (a) Syllabus Module IV: CSP formulation & graph-coloring comparison (naive vs MAC/MRV).
  (b) Plain idea: Neighboring Zigbee/Wi-Fi smart devices interfere if assigned the same
      radio channel. Formulating channel assignment as a graph-coloring CSP ensures interference-free
      operation, and also provides a hard 3-coloring benchmark demonstrating MRV + MAC efficiency.
  (c) Complexity: Graph k-coloring is NP-complete in general; AC-3 + MRV prunes dead ends rapidly.
"""

from __future__ import annotations

from typing import Any

from homeai.core.config import load_devices_config
from homeai.m04_games_csp.backtracking import backtracking_search
from homeai.m04_games_csp.csp import CSP, CSPResult


def build_device_channel_csp(channels: list[int] | None = None) -> CSP:
    """Assign non-interfering radio channels to neighboring smart-home devices."""
    palette = channels or [11, 15, 20, 25]
    devices = load_devices_config()["devices"]
    dev_ids = [d["id"] for d in devices]
    domains = {d_id: list(palette) for d_id in dev_ids}
    csp = CSP(variables=dev_ids, domains=domains)

    added_edges: set[tuple[str, str]] = set()
    dev_set = set(dev_ids)
    for d in devices:
        u = d["id"]
        for v in d.get("radio_neighbors", []):
            if v in dev_set and u != v:
                edge = (min(u, v), max(u, v))
                if edge not in added_edges:
                    added_edges.add(edge)
                    csp.add_binary_constraint(u, v, lambda c1, c2: c1 != c2)
    return csp


def build_hard_coloring_csp() -> CSP:
    """Construct a structured graph-coloring instance where naive ordering backtracks heavily
    while MRV + MAC solves cleanly with minimal assignments.
    """
    # Loose peripheral chain + tight 4-node 3-colorable core at the end of variable list
    # Variables ordered deliberately worst-case for naive first-variable ordering:
    variables = ["P1", "P2", "P3", "P4", "P5", "P6", "C1", "C2", "C3", "C4"]
    domains = {v: [1, 2, 3] for v in variables}
    domains["C4"] = [1]  # Tight unary constraint at the end!
    domains["C3"] = [1, 2]
    csp = CSP(variables=variables, domains=domains)

    edges = [
        ("P1", "P2"), ("P2", "P3"), ("P3", "P4"), ("P4", "P5"), ("P5", "P6"),
        ("P1", "C1"), ("P6", "C2"),
        ("C1", "C2"), ("C2", "C3"), ("C1", "C3"), ("C3", "C4"), ("C2", "C4"),
    ]
    for u, v in edges:
        csp.add_binary_constraint(u, v, lambda a, b: a != b)
    return csp


def compare_coloring_strategies() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, kwargs in [
        ("Naive Backtracking", {"select_var": "first", "order_val": "none", "inference": "none", "run_initial_ac3": False}),
        ("MRV + LCV + MAC", {"select_var": "mrv_degree", "order_val": "lcv", "inference": "mac", "run_initial_ac3": True}),
    ]:
        csp = build_hard_coloring_csp()
        res = backtracking_search(csp, **kwargs)
        rows.append(
            {
                "Strategy": label,
                "Solved": res.solved,
                "Assignments Tried": res.assignments_tried,
                "Backtracks": res.backtracks,
                "AC-3 Revisions": res.ac3_revisions,
                "Time (ms)": round(res.runtime_ms, 3),
            }
        )
    return rows
