"""Module IV - Optimal Decisions in Games and Constraint Satisfaction Problems."""

from homeai.m04_games_csp.ac3 import ac3, enforce_node_consistency, forward_check
from homeai.m04_games_csp.alphabeta import alphabeta_search
from homeai.m04_games_csp.appliance_csp import (
    build_appliance_csp,
    compare_appliance_csp_strategies,
    solve_optimal_appliance_schedule,
    verify_appliance_schedule,
)
from homeai.m04_games_csp.backtracking import backtracking_search, optimize_csp_min_cost
from homeai.m04_games_csp.channel_coloring import (
    build_device_channel_csp,
    build_hard_coloring_csp,
    compare_coloring_strategies,
)
from homeai.m04_games_csp.connect4 import ConnectFourGame
from homeai.m04_games_csp.csp import CSP, CSPResult
from homeai.m04_games_csp.energy_game import HomeEnergyAdversarialGame, compare_robust_vs_expected_energy_choice
from homeai.m04_games_csp.game import Game, GameSearchResult
from homeai.m04_games_csp.mcts import MCTSNode, mcts_search
from homeai.m04_games_csp.minimax import cutoff_minimax_decision, minimax_decision
from homeai.m04_games_csp.tictactoe import TicTacToeGame

__all__ = [
    "CSP",
    "CSPResult",
    "ConnectFourGame",
    "Game",
    "GameSearchResult",
    "HomeEnergyAdversarialGame",
    "MCTSNode",
    "TicTacToeGame",
    "ac3",
    "alphabeta_search",
    "backtracking_search",
    "build_appliance_csp",
    "build_device_channel_csp",
    "build_hard_coloring_csp",
    "compare_appliance_csp_strategies",
    "compare_coloring_strategies",
    "compare_robust_vs_expected_energy_choice",
    "cutoff_minimax_decision",
    "enforce_node_consistency",
    "forward_check",
    "mcts_search",
    "minimax_decision",
    "optimize_csp_min_cost",
    "solve_optimal_appliance_schedule",
    "verify_appliance_schedule",
]
