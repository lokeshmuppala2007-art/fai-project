"""
Module VII (State Space Planning) - Planning Graph with Mutex Computation & Level-Sum Heuristic.

Implements:
  (a) Syllabus Module VII: Planning Graphs (alternating literal and action levels, NoOp persistence
      actions, all four mutex types: inconsistent effects, interference, competing needs,
      inconsistent support, level-off detection, and level-sum heuristic).
  (b) Plain idea: A planning graph builds polynomial-size reachability layers of literals S_i
      and actions A_i starting from S_0. Tracking pairwise mutual exclusions (mutexes) catches
      impossible action/literal combinations early and gives GraphPlan a tight search space.
  (c) Complexity: Polynomial in number of ground actions & literals per level.
"""

from __future__ import annotations

from typing import Any

from homeai.m07_planning.strips import GroundAction, Literal, PlanningProblem


def _pair(a: Any, b: Any) -> tuple[Any, Any]:
    return (a, b) if str(a) <= str(b) else (b, a)


class PlanningGraph:
    """Layered STRIPS Planning Graph with explicit mutex tracking."""

    def __init__(self, problem: PlanningProblem) -> None:
        self.problem = problem
        self.s_levels: list[set[Literal]] = [set(problem.initial_state)]
        self.a_levels: list[list[GroundAction]] = []
        self.lit_mutexes: list[set[tuple[Literal, Literal]]] = [set()]
        self.act_mutexes: list[set[tuple[str, str]]] = []
        self.leveled_off: bool = False

    def expand_one_level(self) -> bool:
        """Expand the planning graph by one (A_i, S_{i+1}) layer. Returns False if leveled off."""
        cur_s = self.s_levels[-1]
        cur_lit_mux = self.lit_mutexes[-1]

        # Build applicable actions + NoOp persistence actions
        actions_i: list[GroundAction] = []
        for lit in sorted(cur_s, key=str):
            actions_i.append(
                GroundAction(
                    name=f"NoOp({lit})",
                    pre_pos=frozenset({lit}),
                    pre_neg=frozenset(),
                    add_eff=frozenset({lit}),
                    del_eff=frozenset(),
                    is_noop=True,
                )
            )

        for act in self.problem.actions:
            if act.pre_pos.issubset(cur_s):
                # Also preconditions cannot be pairwise mutex in cur_s
                pre_list = list(act.pre_pos)
                has_mux_pre = any(
                    _pair(pre_list[u], pre_list[v]) in cur_lit_mux
                    for u in range(len(pre_list))
                    for v in range(u + 1, len(pre_list))
                )
                if not has_mux_pre:
                    actions_i.append(act)

        # Compute Action Mutexes for level i
        a_mux: set[tuple[str, str]] = set()
        n_act = len(actions_i)
        for idx1 in range(n_act):
            a1 = actions_i[idx1]
            for idx2 in range(idx1 + 1, n_act):
                a2 = actions_i[idx2]
                # 1. Inconsistent effects
                if not a1.add_eff.isdisjoint(a2.del_eff) or not a2.add_eff.isdisjoint(a1.del_eff):
                    a_mux.add(_pair(a1.name, a2.name))
                    continue
                # 2. Interference
                if not a1.del_eff.isdisjoint(a2.pre_pos) or not a2.del_eff.isdisjoint(a1.pre_pos):
                    a_mux.add(_pair(a1.name, a2.name))
                    continue
                # 3. Competing needs
                comp = False
                for p1 in a1.pre_pos:
                    for p2 in a2.pre_pos:
                        if p1 != p2 and _pair(p1, p2) in cur_lit_mux:
                            comp = True
                            break
                    if comp:
                        break
                if comp:
                    a_mux.add(_pair(a1.name, a2.name))

        # Next literal level S_{i+1}
        next_s: set[Literal] = set()
        achievers: dict[Literal, list[GroundAction]] = {}
        for act in actions_i:
            for lit in act.add_eff:
                next_s.add(lit)
                achievers.setdefault(lit, []).append(act)

        # Compute Literal Mutexes for level i+1 (Inconsistent support)
        next_lit_mux: set[tuple[Literal, Literal]] = set()
        s_list = sorted(next_s, key=str)
        for idx1 in range(len(s_list)):
            l1 = s_list[idx1]
            for idx2 in range(idx1 + 1, len(s_list)):
                l2 = s_list[idx2]
                acts1 = achievers[l1]
                acts2 = achievers[l2]
                all_mutex = True
                for a1 in acts1:
                    for a2 in acts2:
                        if a1.name == a2.name or _pair(a1.name, a2.name) not in a_mux:
                            all_mutex = False
                            break
                    if not all_mutex:
                        break
                if all_mutex:
                    next_lit_mux.add(_pair(l1, l2))

        self.a_levels.append(actions_i)
        self.act_mutexes.append(a_mux)
        self.s_levels.append(next_s)
        self.lit_mutexes.append(next_lit_mux)

        if next_s == cur_s and next_lit_mux == cur_lit_mux:
            self.leveled_off = True
            return False
        return True

    def goals_reachable_non_mutex(self, level: int | None = None) -> bool:
        idx = len(self.s_levels) - 1 if level is None else level
        s = self.s_levels[idx]
        if not self.problem.goal_pos.issubset(s):
            return False
        g_list = list(self.problem.goal_pos)
        mux = self.lit_mutexes[idx]
        return not any(
            _pair(g_list[i], g_list[j]) in mux
            for i in range(len(g_list))
            for j in range(i + 1, len(g_list))
        )

    def level_sum_heuristic(self) -> float:
        """Compute AIMA level-sum heuristic over the expanded planning graph."""
        pg = PlanningGraph(self.problem)
        while not pg.problem.goal_pos.issubset(pg.s_levels[-1]) and not pg.leveled_off:
            pg.expand_one_level()
        total = 0.0
        for g in self.problem.goal_pos:
            lvl = next((i for i, s in enumerate(pg.s_levels) if g in s), None)
            if lvl is None:
                return float("inf")
            total += float(lvl)
        return total


def render_planning_graph_figure(pg: PlanningGraph, max_levels: int = 3) -> plt.Figure:
    """Visualize literal and real-action layers of a PlanningGraph."""
    import matplotlib.pyplot as plt
    import networkx as nx

    fig, ax = plt.subplots(figsize=(9, 4.5))
    G = nx.DiGraph()
    pos: dict[str, tuple[float, float]] = {}

    num_s = min(len(pg.s_levels), max_levels + 1)
    for lvl in range(num_s):
        lits = sorted((str(l) for l in pg.s_levels[lvl]))[:10]
        for idx, l_str in enumerate(lits):
            nid = f"S{lvl}:{l_str}"
            G.add_node(nid, label=l_str)
            pos[nid] = (lvl * 2.0, -idx * 0.65)
        if lvl < len(pg.a_levels) and lvl < max_levels:
            real_acts = [a for a in pg.a_levels[lvl] if not a.is_noop][:8]
            for a_idx, act in enumerate(real_acts):
                aid = f"A{lvl}:{act.name}"
                G.add_node(aid, label=act.name)
                pos[aid] = (lvl * 2.0 + 1.0, -a_idx * 0.75)
                for p in act.pre_pos:
                    pn = f"S{lvl}:{p}"
                    if pn in pos:
                        G.add_edge(pn, aid)
                for e in act.add_eff:
                    en = f"S{lvl+1}:{e}"
                    if en in G.nodes or lvl + 1 < num_s:
                        # connect if rendered in next S layer
                        pass

    # Add A -> S_{lvl+1} edges where nodes exist
    for lvl in range(min(len(pg.a_levels), max_levels)):
        for act in pg.a_levels[lvl]:
            if act.is_noop:
                continue
            aid = f"A{lvl}:{act.name}"
            if aid not in pos:
                continue
            for e in act.add_eff:
                en = f"S{lvl+1}:{e}"
                if en in pos:
                    G.add_edge(aid, en)

    s_nodes = [n for n in G.nodes if n.startswith("S")]
    a_nodes = [n for n in G.nodes if n.startswith("A")]
    nx.draw_networkx_nodes(G, pos, nodelist=s_nodes, node_color="#dbeafe", node_size=650, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=a_nodes, node_color="#fef08a", node_shape="s", node_size=650, ax=ax)
    nx.draw_networkx_edges(G, pos, edge_color="#64748b", arrows=True, ax=ax, alpha=0.7)
    labels = {n: G.nodes[n]["label"] for n in G.nodes}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=7, ax=ax)
    ax.set_title(f"Planning Graph ({pg.problem.name}) - First {num_s} Literal Layers")
    ax.axis("off")
    plt.tight_layout()
    return fig
