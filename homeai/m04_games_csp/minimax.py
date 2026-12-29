"""
Module IV (Optimal Decisions in Games) - Minimax (Perfect & Imperfect Depth-Limited Decisions).

Implements:
  (a) Syllabus Module IV: Perfect Decisions (full Minimax) and Imperfect Decisions
      (depth-limited Minimax with heuristic evaluation + iterative deepening).
  (b) Plain idea: MAX picks the move maximizing the backed-up value assuming MIN plays
      optimally to minimize it. When the full tree is too deep (e.g. Connect-Four), search
      stops at a depth cutoff and estimates board strength using a weighted feature evaluator.
  (c) Complexity: Time O(b^m), Space O(b*m) in tree depth m (or O(b^d) at depth cutoff d).
"""

from __future__ import annotations

import time
from typing import Any, Callable

from homeai.m04_games_csp.game import Game, GameSearchResult


def minimax_decision(game: Game, state: Any) -> GameSearchResult:
    """Exact full-tree Minimax search for Perfect Decisions."""
    t0 = time.perf_counter()
    player = game.to_move(state)
    nodes = 0

    def max_value(s: Any) -> float:
        nonlocal nodes
        nodes += 1
        if game.is_terminal(s):
            return game.utility(s, player)
        v = float("-inf")
        for a in game.actions(s):
            v = max(v, min_value(game.result(s, a)))
        return v

    def min_value(s: Any) -> float:
        nonlocal nodes
        nodes += 1
        if game.is_terminal(s):
            return game.utility(s, player)
        v = float("inf")
        for a in game.actions(s):
            v = min(v, max_value(game.result(s, a)))
        return v

    best_act = None
    best_val = float("-inf")
    action_vals: dict[Any, float] = {}
    for a in game.actions(state):
        v = min_value(game.result(state, a))
        action_vals[a] = round(v, 4)
        if v > best_val:
            best_val = v
            best_act = a

    return GameSearchResult(
        algorithm="Minimax (Exact)",
        best_action=best_act,
        value=best_val,
        nodes_expanded=nodes,
        pruned_branches=0,
        depth_reached=99,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        action_values=action_vals,
    )


def cutoff_minimax_decision(
    game: Game,
    state: Any,
    *,
    max_depth: int = 3,
    eval_fn: Callable[[Any, Any], float] | None = None,
) -> GameSearchResult:
    """Depth-limited Minimax with heuristic evaluation function (Imperfect Decisions)."""
    t0 = time.perf_counter()
    player = game.to_move(state)
    evaluator = eval_fn or game.evaluate
    nodes = 0

    def max_val(s: Any, depth: int) -> float:
        nonlocal nodes
        nodes += 1
        if game.is_terminal(s):
            return game.utility(s, player)
        if depth >= max_depth:
            return evaluator(s, player)
        v = float("-inf")
        for a in game.actions(s):
            v = max(v, min_val(game.result(s, a), depth + 1))
        return v

    def min_val(s: Any, depth: int) -> float:
        nonlocal nodes
        nodes += 1
        if game.is_terminal(s):
            return game.utility(s, player)
        if depth >= max_depth:
            return evaluator(s, player)
        v = float("inf")
        for a in game.actions(s):
            v = min(v, max_val(game.result(s, a), depth + 1))
        return v

    best_act = None
    best_val = float("-inf")
    action_vals: dict[Any, float] = {}
    for a in game.actions(state):
        v = min_val(game.result(state, a), 1)
        action_vals[a] = round(v, 4)
        if v > best_val:
            best_val = v
            best_act = a

    return GameSearchResult(
        algorithm=f"Minimax (depth={max_depth})",
        best_action=best_act,
        value=best_val,
        nodes_expanded=nodes,
        pruned_branches=0,
        depth_reached=max_depth,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        action_values=action_vals,
    )
