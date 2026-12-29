"""
Module III (Informed Search Strategies) - Hill-Climbing Variants.

Implements:
  (a) Syllabus Module III: Hill-climbing search (steepest-ascent, first-choice, sideways moves,
      and random-restart hill-climbing).
  (b) Plain idea: Hill climbing repeatedly moves to a neighboring state with a strictly better
      (or equal, with sideways moves) objective value until no better neighbor exists. Because
      local maxima, ridges, and plateaus can trap a single run, random-restart hill climbing runs
      multiple searches from random initial states and keeps the best peak found.
  (c) Complexity: O(steps * |neighbors|) time and O(1) extra memory beyond the current state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np


@dataclass
class LocalSearchResult:
    algorithm: str
    best_state: Any
    best_score: float
    trajectory: list[float] = field(default_factory=list)
    steps: int = 0
    evaluations: int = 0
    restarts: int = 1
    runtime_ms: float = 0.0
    termination_reason: str = "local_optimum"


def steepest_ascent_hill_climbing(
    problem: Any,
    initial_state: Any,
    *,
    max_steps: int = 300,
    max_sideways: int = 0,
) -> LocalSearchResult:
    """Steepest-ascent hill climbing with optional sideways plateau moves."""
    t0 = time.perf_counter()
    current = initial_state
    current_score = problem.objective(current)
    trajectory = [current_score]
    evals = 1
    sideways_used = 0
    steps = 0
    reason = "max_steps"

    for step in range(max_steps):
        nbrs = problem.neighbors(current)
        best_nbr = None
        best_nbr_score = float("-inf")
        for nbr in nbrs:
            sc = problem.objective(nbr)
            evals += 1
            if sc > best_nbr_score:
                best_nbr_score = sc
                best_nbr = nbr

        if best_nbr is None or best_nbr_score < current_score:
            reason = "local_maximum"
            break
        if best_nbr_score == current_score:
            if sideways_used >= max_sideways:
                reason = "plateau"
                break
            sideways_used += 1
        else:
            sideways_used = 0

        current = best_nbr
        current_score = best_nbr_score
        trajectory.append(current_score)
        steps = step + 1

    return LocalSearchResult(
        algorithm=f"Steepest-Ascent HC (sideways={max_sideways})",
        best_state=current,
        best_score=current_score,
        trajectory=trajectory,
        steps=steps,
        evaluations=evals,
        restarts=1,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        termination_reason=reason,
    )


def first_choice_hill_climbing(
    problem: Any,
    initial_state: Any,
    *,
    seed: int = 42,
    max_steps: int = 300,
) -> LocalSearchResult:
    """First-choice hill climbing: picks the first randomly sampled improving neighbor."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    current = initial_state
    current_score = problem.objective(current)
    trajectory = [current_score]
    evals = 1
    steps = 0
    reason = "max_steps"

    for step in range(max_steps):
        nbrs = problem.neighbors(current)
        indices = rng.permutation(len(nbrs))
        moved = False
        for idx in indices:
            cand = nbrs[int(idx)]
            sc = problem.objective(cand)
            evals += 1
            if sc > current_score:
                current = cand
                current_score = sc
                trajectory.append(current_score)
                moved = True
                steps = step + 1
                break
        if not moved:
            reason = "local_maximum"
            break

    return LocalSearchResult(
        algorithm="First-Choice HC",
        best_state=current,
        best_score=current_score,
        trajectory=trajectory,
        steps=steps,
        evaluations=evals,
        restarts=1,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        termination_reason=reason,
    )


def random_restart_hill_climbing(
    problem: Any,
    *,
    n_restarts: int = 10,
    seed: int = 42,
    max_steps: int = 200,
    max_sideways: int = 5,
) -> LocalSearchResult:
    """Run steepest-ascent hill climbing from `n_restarts` random starts and return the best peak."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    best_overall: LocalSearchResult | None = None
    total_evals = 0
    total_steps = 0

    for _ in range(n_restarts):
        init = problem.random_state(rng)
        res = steepest_ascent_hill_climbing(
            problem,
            init,
            max_steps=max_steps,
            max_sideways=max_sideways,
        )
        total_evals += res.evaluations
        total_steps += res.steps
        if best_overall is None or res.best_score > best_overall.best_score:
            best_overall = res

    assert best_overall is not None
    return LocalSearchResult(
        algorithm=f"Random-Restart HC ({n_restarts}x)",
        best_state=best_overall.best_state,
        best_score=best_overall.best_score,
        trajectory=best_overall.trajectory,
        steps=total_steps,
        evaluations=total_evals,
        restarts=n_restarts,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        termination_reason="completed_restarts",
    )
