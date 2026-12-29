"""Acceptance and property tests for Module IV: Games, MCTS, and CSPs."""

import numpy as np

from homeai.m04_games_csp import (
    ConnectFourGame,
    TicTacToeGame,
    alphabeta_search,
    backtracking_search,
    build_device_channel_csp,
    compare_appliance_csp_strategies,
    compare_coloring_strategies,
    compare_robust_vs_expected_energy_choice,
    cutoff_minimax_decision,
    mcts_search,
    minimax_decision,
    solve_optimal_appliance_schedule,
    verify_appliance_schedule,
)


def test_alphabeta_equals_minimax_on_100_random_positions():
    game = TicTacToeGame()
    rng = np.random.default_rng(42)
    tested = 0
    total_mm_nodes = 0
    total_ab_nodes = 0

    while tested < 100:
        state = game.initial_state
        plies = int(rng.integers(3, 7))
        for _ in range(plies):
            if game.is_terminal(state):
                break
            acts = game.actions(state)
            state = game.result(state, acts[int(rng.integers(0, len(acts)))])
        if game.is_terminal(state):
            continue

        mm = minimax_decision(game, state)
        ab = alphabeta_search(game, state)
        assert mm.value == ab.value
        total_mm_nodes += mm.nodes_expanded
        total_ab_nodes += ab.nodes_expanded
        tested += 1

    assert total_ab_nodes < total_mm_nodes


def test_tictactoe_ai_never_loses_against_exhaustive_opponent():
    game = TicTacToeGame()
    ai_cache = {}

    def ai_move(state):
        if state not in ai_cache:
            ai_cache[state] = alphabeta_search(game, state).best_action
        return ai_cache[state]

    def verify_never_loses(state, ai_player):
        if game.is_terminal(state):
            assert game.utility(state, ai_player) >= 0.0
            return
        if game.to_move(state) == ai_player:
            nxt = game.result(state, ai_move(state))
            verify_never_loses(nxt, ai_player)
        else:
            for a in game.actions(state):
                verify_never_loses(game.result(state, a), ai_player)

    # AI plays first ('X') from standard opening + second ('O') against center/corner/edge
    first_x = game.result(game.initial_state, ai_move(game.initial_state))
    verify_never_loses(first_x, "X")
    # Also test AI playing 'O' against representative openings (center=4, corner=0, edge=1)
    for opp_open in (4, 0, 1):
        verify_never_loses(game.result(game.initial_state, opp_open), "O")


def test_connect4_imperfect_decisions_mcts_and_energy_game():
    c4 = ConnectFourGame(rows=6, cols=7)
    s = c4.initial_state
    # Play 2 moves
    s = c4.result(s, 3)
    s = c4.result(s, 2)

    mm_cut = cutoff_minimax_decision(c4, s, max_depth=2)
    ab_cut = alphabeta_search(c4, s, max_depth=2)
    assert mm_cut.value == ab_cut.value
    assert ab_cut.nodes_expanded <= mm_cut.nodes_expanded

    mcts_res = mcts_search(c4, s, iterations=120, seed=42)
    assert mcts_res.best_action in c4.actions(s)

    # Quick tournament: MCTS vs Random on 4x5 Connect-Four (fast & decisive)
    small_c4 = ConnectFourGame(rows=4, cols=5, connect=4)
    rng = np.random.default_rng(7)
    mcts_wins = 0
    for g_idx in range(4):
        st = small_c4.initial_state
        mcts_player = "R" if g_idx % 2 == 0 else "Y"
        while not small_c4.is_terminal(st):
            if small_c4.to_move(st) == mcts_player:
                act = mcts_search(small_c4, st, iterations=80, seed=g_idx + 10).best_action
            else:
                acts = small_c4.actions(st)
                act = acts[int(rng.integers(0, len(acts)))]
            st = small_c4.result(st, act)
        if small_c4.utility(st, mcts_player) >= 0:
            mcts_wins += 1
    assert mcts_wins >= 3

    energy_cmp = compare_robust_vs_expected_energy_choice()
    assert energy_cmp["robust_minimax_action"] in ("battery_backup", "shift_to_offpeak", "pre_cool_eco", "full_comfort")


def test_csp_appliance_scheduler_and_channel_coloring():
    app_rows = compare_appliance_csp_strategies()
    by_name = {r["Strategy"]: r for r in app_rows}
    assert by_name["Naive Backtracking"]["Solved"]
    assert by_name["MRV + LCV + MAC (AC-3)"]["Solved"]
    assert by_name["MRV + LCV + MAC (AC-3)"]["Assignments Tried"] < by_name["Naive Backtracking"]["Assignments Tried"]

    opt = solve_optimal_appliance_schedule()
    assert opt["result"].solved
    assert opt["valid"] is True
    ok, errs = verify_appliance_schedule(opt["result"].assignment)
    assert ok and not errs
    # Verify EV finished before 7 AM and dryer after washer
    assn = opt["result"].assignment
    assert assn["ev_charger"] <= 5
    assert assn["dryer"] >= assn["washing_machine"] + 1

    # Hard coloring instance: MAC/MRV beats naive backtracking
    col_rows = compare_coloring_strategies()
    c_by_name = {r["Strategy"]: r for r in col_rows}
    assert c_by_name["MRV + LCV + MAC"]["Solved"]
    assert c_by_name["MRV + LCV + MAC"]["Assignments Tried"] < c_by_name["Naive Backtracking"]["Assignments Tried"]

    # Smart-home device Zigbee channel coloring
    dev_csp = build_device_channel_csp()
    dev_res = backtracking_search(dev_csp, select_var="mrv_degree", order_val="lcv", inference="mac")
    assert dev_res.solved
    for u in dev_csp.variables:
        for v in dev_csp.neighbors[u]:
            assert dev_res.assignment[u] != dev_res.assignment[v]
