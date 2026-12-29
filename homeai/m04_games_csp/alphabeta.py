"""
Module IV (Optimal Decisions in Games) - Alpha-Beta Pruning & Iterative Deepening.

Implements:
  (a) Syllabus Module IV: Alpha-Beta Pruning with move ordering and iterative deepening under
      a time budget.
  (b) Plain idea: Alpha tracks the best score MAX is already assured; Beta tracks the best score
      MIN is assured. Whenever alpha >= beta in a subtree, remaining siblings cannot affect the
      final choice and are pruned away—returning the exact same value as Minimax while searching
      far fewer nodes.
  (c) Complexity: Best case O(b^(m/2)) with optimal move ordering; worst case O(b^m); Space O(b*m).
"""

from __future__ import annotations

import time
from typing import Any, Callable

from homeai.m04_games_csp.game import Game, GameSearchResult


class _SearchTimeout(Exception):
    pass


def alphabeta_search(
    game: Game,
    state: Any,
    *,
    max_depth: int | None = None,
    eval_fn: Callable[[Any, Any], float] | None = None,
    order_moves: bool = True,
    time_budget_s: float | None = None,
) -> GameSearchResult:
    """Run Alpha-Beta search (exact when max_depth=None, or depth-limited / iterative deepening)."""
    t0 = time.perf_counter()
    deadline = (t0 + time_budget_s) if time_budget_s is not None else None
    player = game.to_move(state)
    evaluator = eval_fn or game.evaluate

    def _run_depth(limit: int | None) -> GameSearchResult:
        nodes = 0
        pruned = 0

        def get_moves(s: Any) -> list[Any]:
            return game.ordered_actions(s, game.to_move(s)) if order_moves else game.actions(s)

        def max_value(s: Any, alpha: float, beta: float, depth: int) -> float:
            nonlocal nodes, pruned
            if deadline is not None and (nodes & 63) == 0 and time.perf_counter() > deadline:
                raise _SearchTimeout()
            nodes += 1
            if game.is_terminal(s):
                return game.utility(s, player)
            if limit is not None and depth >= limit:
                return evaluator(s, player)
            v = float("-inf")
            moves = get_moves(s)
            for idx, a in enumerate(moves):
                v = max(v, min_value(game.result(s, a), alpha, beta, depth + 1))
                if v >= beta:
                    pruned += len(moves) - idx - 1
                    return v
                alpha = max(alpha, v)
            return v

        def min_value(s: Any, alpha: float, beta: float, depth: int) -> float:
            nonlocal nodes, pruned
            if deadline is not None and (nodes & 63) == 0 and time.perf_counter() > deadline:
                raise _SearchTimeout()
            nodes += 1
            if game.is_terminal(s):
                return game.utility(s, player)
            if limit is not None and depth >= limit:
                return evaluator(s, player)
            v = float("inf")
            moves = get_moves(s)
            for idx, a in enumerate(moves):
                v = min(v, max_value(game.result(s, a), alpha, beta, depth + 1))
                if v <= alpha:
                    pruned += len(moves) - idx - 1
                    return v
                beta = min(beta, v)
            return v

        alpha = float("-inf")
        beta = float("inf")
        best_act = None
        best_val = float("-inf")
        action_vals: dict[Any, float] = {}
        for a in get_moves(state):
            v = min_value(game.result(state, a), alpha, beta, 1)
            action_vals[a] = round(v, 4)
            if v > best_val:
                best_val = v
                best_act = a
            alpha = max(alpha, best_val)

        return GameSearchResult(
            algorithm=f"Alpha-Beta (depth={limit if limit is not None else 'exact'})",
            best_action=best_act,
            value=best_val,
            nodes_expanded=nodes,
            pruned_branches=pruned,
            depth_reached=limit if limit is not None else 99,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            action_values=action_vals,
        )

    if time_budget_s is not None:
        # Iterative deepening under time budget
        target_cap = max_depth if max_depth is not None else 12
        last_completed: GameSearchResult | None = None
        total_nodes = 0
        total_pruned = 0
        for d in range(1, target_cap + 1):
            try:
                res = _run_depth(d)
                total_nodes += res.nodes_expanded
                total_pruned += res.pruned_branches
                last_completed = res
            except _SearchTimeout:
                break
        if last_completed is None:
            last_completed = _run_depth(1)
        last_completed.nodes_expanded = max(last_completed.nodes_expanded, total_nodes)
        last_completed.pruned_branches = max(last_completed.pruned_branches, total_pruned)
        last_completed.algorithm = f"Iterative-Deepening Alpha-Beta (d={last_completed.depth_reached})"
        last_completed.runtime_ms = (time.perf_counter() - t0) * 1000.0
        return last_completed

    return _run_depth(max_depth)
