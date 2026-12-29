"""
Module IV (Optimal Decisions in Games) - Generic Two-Player Zero-Sum Game Interface.

Implements:
  (a) Syllabus Module IV: Games formulated as search problems.
  (b) Plain idea: A two-player deterministic zero-sum game specifies an initial state, whose
      turn it is (`to_move`), legal `actions`, transition `result`, terminal test, and terminal
      `utility` (plus an optional heuristic `evaluate` function for depth-limited cutoff search).
  (c) Complexity: Interface definitions are O(1); game tree size is O(b^m).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class Game(ABC):
    """AIMA-style two-player zero-sum Game formulation."""

    @property
    @abstractmethod
    def initial_state(self) -> Any:
        """Return initial game state."""

    @abstractmethod
    def to_move(self, state: Any) -> Any:
        """Return the player whose turn it is to move in `state`."""

    @abstractmethod
    def actions(self, state: Any) -> list[Any]:
        """Return list of legal actions in `state`."""

    @abstractmethod
    def result(self, state: Any, action: Any) -> Any:
        """Return state resulting from applying `action` in `state`."""

    @abstractmethod
    def is_terminal(self, state: Any) -> bool:
        """Return True if `state` is a terminal win/loss/draw state."""

    @abstractmethod
    def utility(self, state: Any, player: Any) -> float:
        """Return exact utility of terminal `state` from `player`'s perspective."""

    def evaluate(self, state: Any, player: Any) -> float:
        """Heuristic evaluation for non-terminal states (used in imperfect decisions)."""
        return self.utility(state, player) if self.is_terminal(state) else 0.0

    def ordered_actions(self, state: Any, player: Any) -> list[Any]:
        """Optional domain move ordering to improve alpha-beta pruning."""
        return self.actions(state)


@dataclass
class GameSearchResult:
    algorithm: str
    best_action: Any
    value: float
    nodes_expanded: int = 0
    pruned_branches: int = 0
    depth_reached: int = 0
    runtime_ms: float = 0.0
    action_values: dict[Any, float] = field(default_factory=dict)

    @property
    def pruning_ratio(self) -> float:
        total = self.nodes_expanded + self.pruned_branches
        return round(self.pruned_branches / total, 4) if total > 0 else 0.0
