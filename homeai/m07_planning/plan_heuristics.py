"""
Module VII (State Space Planning) - Domain-Independent Planning Heuristics.

Implements:
  (a) Syllabus Module VII: Algorithms for Planning with State-Space Search (domain-independent
      heuristics: goal-count, ignore-preconditions, and ignore-delete-lists / relaxed plan).
  (b) Plain idea: Relaxing a planning problem by dropping preconditions or delete lists makes
      it solvable in polynomial time, yielding an informative distance-to-goal estimate h(s)
      without hand-writing domain heuristics for each routine.
  (c) Complexity: Goal-count O(|G|); relaxed-plan O(|actions| * |fluents|) per evaluation.
"""

from __future__ import annotations

from homeai.m07_planning.strips import GroundAction, Literal, PlanningProblem


def h_goal_count(state: frozenset[Literal], problem: PlanningProblem) -> float:
    """Count unsatisfied goal literals (simple but can miss ordering interactions)."""
    missing_pos = sum(1 for g in problem.goal_pos if g not in state)
    present_neg = sum(1 for g in problem.goal_neg if g in state)
    return float(missing_pos + present_neg)


def h_ignore_preconditions(state: frozenset[Literal], problem: PlanningProblem) -> float:
    """Greedy set-cover lower bound ignoring all preconditions (admissible if unit costs)."""
    uncovered = set(problem.goal_pos - state)
    steps = 0
    while uncovered:
        best_gain = 0
        best_cov: set[Literal] = set()
        for act in problem.actions:
            cov = uncovered & act.add_eff
            if len(cov) > best_gain:
                best_gain = len(cov)
                best_cov = cov
        if best_gain == 0:
            return float("inf")
        uncovered -= best_cov
        steps += 1
    return float(steps)


def h_ignore_delete_lists(state: frozenset[Literal], problem: PlanningProblem) -> float:
    """Relaxed-plan heuristic: ignore delete lists, expand forward until goals reached, extract relaxed steps."""
    if problem.goal_pos.issubset(state):
        return 0.0
    reached = set(state)
    layers: list[tuple[set[Literal], list[GroundAction]]] = [(set(reached), [])]

    while not problem.goal_pos.issubset(reached):
        applicable = [a for a in problem.actions if a.pre_pos.issubset(reached)]
        new_lits = set(reached)
        added_acts: list[GroundAction] = []
        for a in applicable:
            if not a.add_eff.issubset(reached):
                new_lits |= a.add_eff
                added_acts.append(a)
        if new_lits == reached:
            return float("inf")
        reached = new_lits
        layers.append((set(reached), added_acts))

    # Extract minimal relaxed action count backward across layers
    needed = set(problem.goal_pos - state)
    used_actions: set[str] = set()
    for layer_idx in range(len(layers) - 1, 0, -1):
        prev_lits = layers[layer_idx - 1][0]
        layer_acts = layers[layer_idx][1]
        still_needed = set()
        for g in needed:
            if g in prev_lits:
                still_needed.add(g)
                continue
            for a in layer_acts:
                if g in a.add_eff:
                    used_actions.add(a.name)
                    still_needed |= (a.pre_pos - state)
                    break
        needed = still_needed

    return float(max(len(used_actions), len(problem.goal_pos - state) > 0))
