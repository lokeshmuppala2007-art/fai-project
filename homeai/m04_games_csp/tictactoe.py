"""
Module IV (Optimal Decisions in Games) - Tic-Tac-Toe (Solved Perfect-Decision Game).

Implements:
  (a) Syllabus Module IV: Games as search problems & Perfect Decisions.
  (b) Plain idea: Tic-Tac-Toe has a small game tree (<= 9! states), so exact Minimax or
      Alpha-Beta can search all the way to terminal leaves and play an unbeatable strategy
      that never loses from any legal position.
  (c) Complexity: Up to 9! = 362,880 raw nodes without pruning; Alpha-Beta prunes most branches.
"""

from __future__ import annotations

from typing import Any

from homeai.m04_games_csp.game import Game

TicTacToeState = tuple[tuple[str, ...], str]  # (9-cell tuple, next_player)


class TicTacToeGame(Game):
    """Classic 3x3 Tic-Tac-Toe with players 'X' and 'O'."""

    WIN_LINES = (
        (0, 1, 2), (3, 4, 5), (6, 7, 8),
        (0, 3, 6), (1, 4, 7), (2, 5, 8),
        (0, 4, 8), (2, 4, 6),
    )

    @property
    def initial_state(self) -> TicTacToeState:
        return ((".",) * 9, "X")

    def to_move(self, state: TicTacToeState) -> str:
        return state[1]

    def actions(self, state: TicTacToeState) -> list[int]:
        board, _ = state
        return [i for i, ch in enumerate(board) if ch == "."]

    def ordered_actions(self, state: TicTacToeState, player: str) -> list[int]:
        # Center -> corners -> edges improves alpha-beta pruning
        board, _ = state
        pref = (4, 0, 2, 6, 8, 1, 3, 5, 7)
        return [i for i in pref if board[i] == "."]

    def result(self, state: TicTacToeState, action: int) -> TicTacToeState:
        board, player = state
        lst = list(board)
        lst[action] = player
        next_p = "O" if player == "X" else "X"
        return (tuple(lst), next_p)

    def winner(self, state: TicTacToeState) -> str | None:
        board, _ = state
        for a, b, c in self.WIN_LINES:
            if board[a] != "." and board[a] == board[b] == board[c]:
                return board[a]
        return None

    def is_terminal(self, state: TicTacToeState) -> bool:
        board, _ = state
        return self.winner(state) is not None or "." not in board

    def utility(self, state: TicTacToeState, player: str) -> float:
        win = self.winner(state)
        if win is None:
            return 0.0
        # Slight preference for faster wins / slower losses
        empty_count = sum(1 for ch in state[0] if ch == ".")
        score = 10.0 + empty_count
        return score if win == player else -score

    @staticmethod
    def format_board(state: TicTacToeState) -> str:
        b = state[0]
        rows = [" | ".join(b[r * 3 : r * 3 + 3]) for r in range(3)]
        return "\n---------\n".join(rows)
