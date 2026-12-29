"""
Module III (Informed Search Strategies) - Local & Constructive Beam Search.

Implements:
  (a) Syllabus Module III: Beam Search (local beam search with width k).
  (b) Plain idea: Instead of keeping only 1 current state (like hill climbing), local beam
      search maintains `k` states in parallel, expands all of their neighbors, and retains the
      top `k` highest-scoring successors—sharing useful search regions across beams.
  (c) Complexity: O(steps * k * |neighbors|) time and O(k * |neighbors|) memory per step.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from homeai.m03_informed.hill_climbing import LocalSearchResult


def local_beam_search(
    problem: Any,
    *,
    beam_width: int = 5,
    max_steps: int = 120,
    seed: int = 42,
) -> LocalSearchResult:
    """Run local beam search with `beam_width` states."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    beam: list[tuple[float, Any]] = []
    evals = 0
    seen_init: set[Any] = set()

    for _ in range(beam_width):
        s = problem.random_state(rng)
        while s in seen_init:
            s = problem.random_state(rng)
        seen_init.add(s)
        sc = problem.objective(s)
        evals += 1
        beam.append((sc, s))

    beam.sort(key=lambda item: item[0], reverse=True)
    best_score, best_state = beam[0]
    trajectory = [best_score]
    steps = 0
    reason = "max_steps"

    for step in range(max_steps):
        candidates_map: dict[Any, float] = {}
        for _, state in beam:
            for nbr in problem.neighbors(state):
                if nbr not in candidates_map:
                    candidates_map[nbr] = problem.objective(nbr)
                    evals += 1

        if not candidates_map:
            reason = "no_neighbors"
            break

        sorted_cands = sorted(
            ((sc, st) for st, sc in candidates_map.items()),
            key=lambda item: item[0],
            reverse=True,
        )
        top_score, top_state = sorted_cands[0]
        if top_score <= best_score:
            reason = "converged"
            break

        best_score, best_state = top_score, top_state
        beam = sorted_cands[:beam_width]
        trajectory.append(best_score)
        steps = step + 1

    return LocalSearchResult(
        algorithm=f"Local Beam Search (k={beam_width})",
        best_state=best_state,
        best_score=best_score,
        trajectory=trajectory,
        steps=steps,
        evaluations=evals,
        restarts=beam_width,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        termination_reason=reason,
    )


def compare_beam_widths(
    problem: Any,
    widths: tuple[int, ...] = (1, 3, 5, 10),
    seed: int = 42,
    max_steps: int = 80,
) -> list[dict[str, Any]]:
    """Compare beam widths k=1 (hill climbing), 3, 5, 10 on quality vs. evaluations & time."""
    rows: list[dict[str, Any]] = []
    for k in widths:
        res = local_beam_search(problem, beam_width=k, max_steps=max_steps, seed=seed)
        rows.append(
            {
                "Algorithm": res.algorithm,
                "Beam Width (k)": k,
                "Best Score": res.best_score,
                "Steps": res.steps,
                "Evaluations": res.evaluations,
                "Time (ms)": round(res.runtime_ms, 2),
                "Termination": res.termination_reason,
            }
        )
    return rows
