"""Page 6: M4 Game Night + Appliance Scheduler (CSP)."""

import pandas as pd
import streamlit as st

from homeai.m04_games_csp import (
    ConnectFourGame,
    TicTacToeGame,
    alphabeta_search,
    backtracking_search,
    build_device_channel_csp,
    compare_appliance_csp_strategies,
    compare_coloring_strategies,
    compare_robust_vs_expected_energy_choice,
    mcts_search,
    minimax_decision,
    solve_optimal_appliance_schedule,
)
from homeai.ui.components import module_badge

st.header("Module IV: AI Game Assistant & Appliance Scheduling CSP")
module_badge("Module IV", "Minimax, Alpha-Beta, MCTS, Energy Game & CSP Solver")

tab1, tab2, tab3 = st.tabs(["Game Night AI", "Appliance Scheduler (CSP)", "Channel Coloring & Energy Game"])

with tab1:
    game_choice = st.radio("Game", ["Tic-Tac-Toe", "Connect-Four"], horizontal=True)
    engine = st.selectbox("AI Engine", ["Alpha-Beta", "Minimax", "MCTS"])
    diff = st.slider("Difficulty (Depth / MCTS Iterations x50)", 1, 6, 3)

    if game_choice == "Tic-Tac-Toe":
        ttt = TicTacToeGame()
        if "ttt_state" not in st.session_state:
            st.session_state["ttt_state"] = ttt.initial_state
        if st.button("Reset Tic-Tac-Toe"):
            st.session_state["ttt_state"] = ttt.initial_state
        state = st.session_state["ttt_state"]
        cols = st.columns(3)
        for idx in range(9):
            lbl = state[0][idx] if state[0][idx] != "." else f"Cell {idx}"
            if cols[idx % 3].button(lbl, key=f"ttt_{idx}", disabled=(state[0][idx] != "." or ttt.is_terminal(state))):
                state = ttt.result(state, idx)
                if not ttt.is_terminal(state):
                    ai_res = (
                        minimax_decision(ttt, state) if engine == "Minimax"
                        else mcts_search(ttt, state, iterations=diff * 50) if engine == "MCTS"
                        else alphabeta_search(ttt, state)
                    )
                    state = ttt.result(state, ai_res.best_action)
                    st.session_state["ttt_stats"] = ai_res
                st.session_state["ttt_state"] = state
                st.rerun()
        if st.button("Hint (Explain Best Move)") and not ttt.is_terminal(state):
            hint = alphabeta_search(ttt, state)
            st.info(f"Hint: Play cell {hint.best_action} (value={hint.value}, nodes={hint.nodes_expanded}, pruned={hint.pruned_branches}).")
        if ttt.is_terminal(state):
            w = ttt.winner(state)
            st.success(f"Game Over! Winner: {w or 'Draw'}")
    else:
        c4 = ConnectFourGame()
        if "c4_state" not in st.session_state:
            st.session_state["c4_state"] = c4.initial_state
        if st.button("Reset Connect-Four"):
            st.session_state["c4_state"] = c4.initial_state
        c4s = st.session_state["c4_state"]
        st.code(c4.format_board(c4s))
        col_pick = st.selectbox("Drop Disc in Column", c4.actions(c4s) or [0])
        if st.button("Play Move") and not c4.is_terminal(c4s):
            c4s = c4.result(c4s, col_pick)
            if not c4.is_terminal(c4s):
                ai_res = (
                    mcts_search(c4, c4s, iterations=diff * 60) if engine == "MCTS"
                    else alphabeta_search(c4, c4s, max_depth=min(4, diff))
                )
                c4s = c4.result(c4s, ai_res.best_action)
                st.caption(f"AI ({ai_res.algorithm}) chose col {ai_res.best_action} | nodes={ai_res.nodes_expanded}, pruned={ai_res.pruned_branches}")
            st.session_state["c4_state"] = c4s
            st.rerun()
        if c4.is_terminal(c4s):
            st.success(f"Connect-Four finished! Winner: {c4.winner(c4s) or 'Draw'}")

with tab2:
    st.subheader("CSP Strategy Benchmark")
    st.dataframe(pd.DataFrame(compare_appliance_csp_strategies()), use_container_width=True)
    opt = solve_optimal_appliance_schedule()
    st.metric("Minimum Daily Tariff Cost", f"Rs.{opt['total_cost_rs']}")
    st.json(opt["result"].assignment)

with tab3:
    st.subheader("Hard Graph Coloring Benchmark")
    st.dataframe(pd.DataFrame(compare_coloring_strategies()), use_container_width=True)
    st.subheader("Smart-Home Device Zigbee Channels")
    dev_res = backtracking_search(build_device_channel_csp())
    st.json(dev_res.assignment)
    st.subheader("Adversarial Energy Game vs Nature")
    st.json(compare_robust_vs_expected_energy_choice())
