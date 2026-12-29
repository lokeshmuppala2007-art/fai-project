"""
Module IV (Optimal Decisions in Games) - Connect-Four with Heuristic Evaluation.

Implements:
  (a) Syllabus Module IV: Imperfect Decisions (cutoff search + evaluation function) and
      adversarial game assistant for Connect-Four.
  (b) Plain idea: Standard 6x7 Connect-Four is too large to search exhaustively, so depth-limited
      Alpha-Beta uses a linear weighted heuristic evaluating 4-cell windows (center column control,
      3-in-a-row, 2-in-a-row, opponent threat blocks), while MCTS samples rollouts.
  (c) Complexity: Branching factor b <= 7; depth-d cutoff search takes O(b^(d/2)) with Alpha-Beta.
"""

from __future__ import annotations

from typing import Any

from homeai.m04_games_csp.game import Game

# State: (tuple of rows top-to-bottom as tuples of '.', 'R', 'Y'; next_player 'R' or 'Y')
Connect4State = tuple[tuple[tuple[str, ...], ...], str]


class ConnectFourGame(Game):
    """Connect-Four (default 6 rows x 7 cols, 4-in-a-row to win)."""

    def __init__(self, rows: int = 6, cols: int = 7, connect: int = 4) -> None:
        self.rows = rows
        self.cols = cols
        self.connect = connect
        self._windows = self._precompute_windows()

    def _precompute_windows(self) -> list[tuple[tuple[int, int], ...]]:
        wins: list[tuple[tuple[int, int], ...]] = []
        k = self.connect
        for r in range(self.rows):
            for c in range(self.cols):
                if c + k <= self.cols:
                    wins.append(tuple((r, c + i) for i in range(k)))
                if r + k <= self.rows:
                    wins.append(tuple((r + i, c) for i in range(k)))
                if r + k <= self.rows and c + k <= self.cols:
                    wins.append(tuple((r + i, c + i) for i in range(k)))
                if r - k + 1 >= 0 and c + k <= self.cols:
                    wins.append(tuple((r - i, c + i) for i in range(k)))
        return wins

    @property
    def initial_state(self) -> Connect4State:
        empty = tuple(tuple("." for _ in range(self.cols)) for _ in range(self.rows))
        return (empty, "R")

    def to_move(self, state: Connect4State) -> str:
        return state[1]

    def actions(self, state: Connect4State) -> list[int]:
        board, _ = state
        return [c for c in range(self.cols) if board[0][c] == "."]

    def ordered_actions(self, state: Connect4State, player: str) -> list[int]:
        center = self.cols // 2
        legal = self.actions(state)
        return sorted(legal, key=lambda c: abs(c - center))

    def result(self, state: Connect4State, action: int) -> Connect4State:
        board, player = state
        grid = [list(row) for row in board]
        for r in range(self.rows - 1, -1, -1):
            if grid[r][action] == ".":
                grid[r][action] = player
                break
        next_p = "Y" if player == "R" else "R"
        return (tuple(tuple(row) for row in grid), next_p)

    def winner(self, state: Connect4State) -> str | None:
        board, _ = state
        for win in self._windows:
            vals = [board[r][c] for r, c in win]
            first = vals[0]
            if first != "." and all(v == first for v in vals):
                return first
        return None

    def is_terminal(self, state: Connect4State) -> bool:
        if self.winner(state) is not None:
            return True
        return all(ch != "." for ch in state[0][0])

    def utility(self, state: Connect4State, player: str) -> float:
        win = self.winner(state)
        if win is None:
            return 0.0
        return 1000.0 if win == player else -1000.0

    def evaluate(self, state: Connect4State, player: str) -> float:
        """Weighted feature evaluation function for Connect-Four (Imperfect Decisions)."""
        win = self.winner(state)
        if win is not None:
            return 1000.0 if win == player else -1000.0
        board, _ = state
        opp = "Y" if player == "R" else "R"
        score = 0.0

        # Feature 1: center column control
        center_col = self.cols // 2
        center_count = sum(1 for r in range(self.rows) if board[r][center_col] == player)
        score += 4.0 * center_count

        # Feature 2: open 2-in-a-row / 3-in-a-row windows
        for win_cells in self._windows:
            vals = [board[r][c] for r, c in win_cells]
            p_cnt = vals.count(player)
            o_cnt = vals.count(opp)
            e_cnt = vals.count(".")
            if p_cnt == 3 and e_cnt == 1:
                score += 18.0
            elif p_cnt == 2 and e_cnt == 2:
                score += 4.0
            elif o_cnt == 3 and e_cnt == 1:
                score -= 22.0
            elif o_cnt == 2 and e_cnt == 2:
                score -= 3.5
        return score

    @staticmethod
    def format_board(state: Connect4State) -> str:
        board, turn = state
        lines = [" ".join(row) for row in board]
        cols_idx = " ".join(str(i) for i in range(len(board[0])))
        return "\n".join(lines) + f"\n{'-' * len(cols_idx)}\n{cols_idx}  (turn: {turn})"
