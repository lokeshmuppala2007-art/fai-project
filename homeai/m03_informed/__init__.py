"""Module III - Informed Search and Local Search Strategies."""

from homeai.m03_informed.astar import astar_search
from homeai.m03_informed.beam_search import compare_beam_widths, local_beam_search
from homeai.m03_informed.best_first import greedy_best_first_search
from homeai.m03_informed.heuristics import (
    HEURISTIC_METADATA,
    build_room_graph_heuristic,
    euclidean_distance,
    inadmissible_weighted_manhattan,
    make_grid_heuristic,
    manhattan_distance,
    multi_goal_manhattan,
)
from homeai.m03_informed.hill_climbing import (
    LocalSearchResult,
    first_choice_hill_climbing,
    random_restart_hill_climbing,
    steepest_ascent_hill_climbing,
)
from homeai.m03_informed.schedule_problem import ThermostatScheduleProblem

__all__ = [
    "HEURISTIC_METADATA",
    "LocalSearchResult",
    "ThermostatScheduleProblem",
    "astar_search",
    "build_room_graph_heuristic",
    "compare_beam_widths",
    "euclidean_distance",
    "first_choice_hill_climbing",
    "greedy_best_first_search",
    "inadmissible_weighted_manhattan",
    "local_beam_search",
    "make_grid_heuristic",
    "manhattan_distance",
    "multi_goal_manhattan",
    "random_restart_hill_climbing",
    "steepest_ascent_hill_climbing",
]
