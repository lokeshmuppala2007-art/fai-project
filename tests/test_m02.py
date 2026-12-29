"""Acceptance and property tests for Module II: Uninformed Search Strategies."""

from homeai.m02_uninformed import (
    EvacuationProblem,
    GridNavigationProblem,
    SceneConfigurationProblem,
    breadth_first_search,
    compare_uninformed_algorithms,
    depth_first_search,
    depth_limited_search,
    iterative_deepening_dfs,
    uniform_cost_search,
)


def test_bfs_equals_ucs_on_uniform_grid(sim):
    prob = GridNavigationProblem.from_simulator(sim, start=(2, 2), goal=(10, 2), use_uniform_cost=True)
    bfs_res = breadth_first_search(prob, record_history=True)
    ucs_res = uniform_cost_search(prob, record_history=True)
    iddfs_res = iterative_deepening_dfs(prob, max_depth=25)

    assert bfs_res.found and ucs_res.found and iddfs_res.found
    assert bfs_res.path_cost == ucs_res.path_cost
    assert len(iddfs_res.actions) == len(bfs_res.actions)
    assert len(bfs_res.history) > 0


def test_ucs_beats_bfs_on_weighted_grid():
    # Direct path (0,0)->(1,0)->(2,0) goes through costly cell (1,0)=10.0 -> total 11.0
    # Detour (0,0)->(0,1)->(1,1)->(2,1)->(2,0) costs 1+1+1+1 = 4.0
    costs = {(1, 0): 10.0}
    prob = GridNavigationProblem(
        width=3,
        height=2,
        walls=set(),
        start=(0, 0),
        goal=(2, 0),
        cell_costs=costs,
        use_uniform_cost=False,
    )
    bfs_res = breadth_first_search(prob)
    ucs_res = uniform_cost_search(prob)
    assert bfs_res.found and ucs_res.found
    assert len(bfs_res.actions) == 2
    assert bfs_res.path_cost == 11.0
    assert ucs_res.path_cost == 4.0
    assert ucs_res.path_cost < bfs_res.path_cost


def test_dfs_suboptimal_and_dls_cutoff_vs_failure(sim):
    # On 3x3 open grid, DFS is not guaranteed shortest path
    open_prob = GridNavigationProblem(width=4, height=4, walls=set(), start=(0, 0), goal=(3, 0), use_uniform_cost=True)
    bfs_res = breadth_first_search(open_prob)
    dfs_res = depth_first_search(open_prob)
    assert bfs_res.path_cost == 3.0
    assert dfs_res.found
    assert dfs_res.path_cost >= bfs_res.path_cost

    # DLS with limit < distance returns cutoff
    nav = GridNavigationProblem.from_simulator(sim, start=(2, 2), goal=(10, 8), use_uniform_cost=True)
    dls_short = depth_limited_search(nav, limit=3)
    assert not dls_short.found
    assert dls_short.status == "cutoff"

    # Disconnected layout: all algorithms return found=False and DLS returns failure (not cutoff)
    walls = {(1, 0), (0, 1), (1, 1)}
    disc = GridNavigationProblem(width=3, height=3, walls=walls, start=(0, 0), goal=(2, 2))
    for fn in (breadth_first_search, depth_first_search, uniform_cost_search, iterative_deepening_dfs):
        r = fn(disc)
        assert not r.found
    dls_disc = depth_limited_search(disc, limit=10)
    assert not dls_disc.found
    assert dls_disc.status == "failure"


def test_evacuation_and_scene_configuration(sim):
    # Block main hallway door from Living Room; robot must evacuate through Kitchen
    sim.trigger_event("fire", "Hallway", cell=(2, 4))
    evac = EvacuationProblem.from_simulator(sim, start=(2, 2))
    ucs_evac = uniform_cost_search(evac)
    assert ucs_evac.found
    assert (2, 4) not in ucs_evac.states
    assert ucs_evac.states[-1] in evac.exits

    scene = SceneConfigurationProblem(
        initial_config={"light_living": "on", "tv_living": "on", "front_door_lock": "unlocked"},
        target_config={"light_living": "off", "tv_living": "off", "front_door_lock": "locked"},
        device_costs={"light_living": 1.0, "tv_living": 2.0, "front_door_lock": 3.0},
    )
    res_all = compare_uninformed_algorithms(scene, dls_limit=4, iddfs_max_depth=5)
    assert all(r.found for r in res_all)
