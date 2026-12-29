"""Acceptance and property tests for Module III: Informed and Local Search."""

import numpy as np

from homeai.m02_uninformed import EvacuationProblem, GridNavigationProblem, uniform_cost_search
from homeai.m03_informed import (
    ThermostatScheduleProblem,
    astar_search,
    compare_beam_widths,
    first_choice_hill_climbing,
    greedy_best_first_search,
    local_beam_search,
    make_grid_heuristic,
    random_restart_hill_climbing,
    steepest_ascent_hill_climbing,
)


def test_astar_optimal_and_fewer_expansions_than_ucs(sim):
    prob = GridNavigationProblem.from_simulator(sim, start=(1, 2), goal=(10, 8), use_uniform_cost=False)
    ucs_res = uniform_cost_search(prob)

    for h_name in ("manhattan", "euclidean", "room_graph"):
        h = make_grid_heuristic(h_name, goal=(10, 8), sim=sim)
        astar_res = astar_search(prob, h, record_history=True)
        assert astar_res.found
        assert astar_res.path_cost == ucs_res.path_cost
        assert astar_res.nodes_expanded <= ucs_res.nodes_expanded

    # Evacuation multi-goal A*
    evac = EvacuationProblem.from_simulator(sim, start=(2, 2))
    h_evac = make_grid_heuristic("evacuation", goals=evac.exits)
    evac_ucs = uniform_cost_search(evac)
    evac_astar = astar_search(evac, h_evac)
    assert evac_astar.found
    assert evac_astar.path_cost == evac_ucs.path_cost


def test_greedy_and_inadmissible_suboptimality():
    # Greedy goes straight toward goal through costly cells (1,0),(2,0)=5.0 each, whereas detour costs 1.0/cell
    # Also on graph search with inadmissible 5x heuristic, A* can expand the costly direct path first and commit
    costs = {(1, 0): 5.0, (2, 0): 5.0}
    prob = GridNavigationProblem(
        width=4,
        height=3,
        walls=set(),
        start=(0, 0),
        goal=(3, 0),
        cell_costs=costs,
        use_uniform_cost=False,
    )
    ucs_res = uniform_cost_search(prob)
    greedy_res = greedy_best_first_search(prob, make_grid_heuristic("manhattan", goal=(3, 0)))
    assert greedy_res.found
    assert greedy_res.path_cost > ucs_res.path_cost

    # Deliberately inadmissible heuristic (weight=10) causes suboptimal path in standard non-reopening graph/greedy or weighted A*
    # Let's construct a classic inadmissible-heuristic case where h(detour_node)=50 while direct node h=1:
    inadmissible_h = lambda pos: 0.0 if pos == (3, 0) else (25.0 if pos[1] > 0 else 1.0)
    subopt_res = astar_search(prob, inadmissible_h, graph_search=False)
    assert subopt_res.found
    assert subopt_res.path_cost > ucs_res.path_cost


def test_hill_climbing_random_restart_and_beam_search():
    problem = ThermostatScheduleProblem(preferred_temp_c=23.0)
    plain_scores = []
    restart_scores = []

    for seed in range(50):
        rng = np.random.default_rng(seed)
        init = problem.random_state(rng)
        plain = steepest_ascent_hill_climbing(problem, init, max_steps=80, max_sideways=0)
        plain_scores.append(plain.best_score)

        rr = random_restart_hill_climbing(problem, n_restarts=5, seed=seed, max_steps=80, max_sideways=3)
        restart_scores.append(rr.best_score)

    assert np.mean(restart_scores) >= np.mean(plain_scores)

    fc = first_choice_hill_climbing(problem, problem.random_state(np.random.default_rng(42)), seed=42)
    assert fc.best_score > float("-inf")

    beam_table = compare_beam_widths(problem, widths=(1, 3, 5, 10), seed=42, max_steps=40)
    assert len(beam_table) == 4
    scores_by_k = {row["Beam Width (k)"]: row["Best Score"] for row in beam_table}
    assert scores_by_k[5] >= scores_by_k[1] - 1.0
    b5 = local_beam_search(problem, beam_width=5, seed=42)
    assert len(b5.best_state) == 24
