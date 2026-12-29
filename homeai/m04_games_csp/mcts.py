"""
Module IV (Optimal Decisions in Games) - Monte Carlo Tree Search (MCTS with UCT).

Implements:
  (a) Syllabus Module IV: Monte Carlo Tree Search (Selection, Expansion, Simulation/Rollout,
      Back-propagation).
  (b) Plain idea: Instead of evaluating non-terminal states with a hand-crafted heuristic,
      MCTS grows an asymmetric search tree guided by the Upper Confidence Bound for Trees (UCT),
      simulates random playouts to terminal states, and backs up win/draw outcomes.
  (c) Complexity: Time O(iterations * rollout_length), Space O(iterations) nodes stored.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from homeai.m04_games_csp.game import Game, GameSearchResult


class MCTSNode:
    """Tree node storing visit count N, total reward W from parent's perspective, and untried actions."""

    def __init__(
        self,
        state: Any,
        parent: MCTSNode | None = None,
        action: Any = None,
        untried_actions: list[Any] | None = None,
        player_who_moved: Any = None,
    ) -> None:
        self.state = state
        self.parent = parent
        self.action = action
        self.untried_actions = list(untried_actions) if untried_actions is not None else []
        self.player_who_moved = player_who_moved
        self.children: list[MCTSNode] = []
        self.visits: int = 0
        self.total_value: float = 0.0

    def uct_score(self, exploration_c: float = 1.414) -> float:
        if self.visits == 0:
            return float("inf")
        parent_visits = max(1, self.parent.visits if self.parent else 1)
        exploit = self.total_value / self.visits
        explore = exploration_c * math.sqrt(math.log(parent_visits) / self.visits)
        return exploit + explore


def mcts_search(
    game: Game,
    state: Any,
    *,
    iterations: int = 250,
    exploration_c: float = 1.414,
    seed: int = 42,
) -> GameSearchResult:
    """Run four-phase MCTS (Selection, Expansion, Simulation, Back-propagation) on `game`."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    root_player = game.to_move(state)
    root = MCTSNode(state=state, untried_actions=game.actions(state))
    nodes_created = 1

    for _ in range(iterations):
        node = root

        # 1. SELECTION: descend tree via UCT while fully expanded & non-terminal
        while not node.untried_actions and node.children and not game.is_terminal(node.state):
            node = max(node.children, key=lambda ch: ch.uct_score(exploration_c))

        # 2. EXPANSION: expand one untried action if non-terminal
        if node.untried_actions and not game.is_terminal(node.state):
            idx = int(rng.integers(0, len(node.untried_actions)))
            action = node.untried_actions.pop(idx)
            mover = game.to_move(node.state)
            next_state = game.result(node.state, action)
            child = MCTSNode(
                state=next_state,
                parent=node,
                action=action,
                untried_actions=game.actions(next_state) if not game.is_terminal(next_state) else [],
                player_who_moved=mover,
            )
            node.children.append(child)
            node = child
            nodes_created += 1

        # 3. SIMULATION (rollout): uniform random playout until terminal state
        sim_state = node.state
        while not game.is_terminal(sim_state):
            legal = game.actions(sim_state)
            if not legal:
                break
            sim_action = legal[int(rng.integers(0, len(legal)))]
            sim_state = game.result(sim_state, sim_action)

        # 4. BACK-PROPAGATION: map utility to [0, 1] per player who moved into each node
        cur: MCTSNode | None = node
        while cur is not None:
            cur.visits += 1
            if cur.player_who_moved is not None:
                raw_u = game.utility(sim_state, cur.player_who_moved)
                # Normalize win/draw/loss to [1.0, 0.5, 0.0]
                reward = 1.0 if raw_u > 0 else (0.0 if raw_u < 0 else 0.5)
                cur.total_value += reward
            cur = cur.parent

    if not root.children:
        return GameSearchResult(
            algorithm=f"MCTS (iters={iterations})",
            best_action=None,
            value=0.0,
            nodes_expanded=nodes_created,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    best_child = max(root.children, key=lambda ch: ch.visits)
    action_vals = {
        ch.action: round(ch.total_value / max(1, ch.visits), 4)
        for ch in root.children
    }
    return GameSearchResult(
        algorithm=f"MCTS (iters={iterations})",
        best_action=best_child.action,
        value=round(best_child.total_value / max(1, best_child.visits), 4),
        nodes_expanded=nodes_created,
        pruned_branches=0,
        depth_reached=iterations,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        action_values=action_vals,
    )
