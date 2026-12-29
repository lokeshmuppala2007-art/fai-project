"""
Module VIII (Uncertainty in AI) - Bayesian Network Representation, Semantics & Visualization.

Implements:
  (a) Syllabus Module VIII: Representing Knowledge in an Uncertain Domain and The Semantics
      of Bayesian Networks (DAG, acyclicity validation, chain-rule joint probability, Markov
      blanket, compactness vs. full joint table, YAML/dict constructor, and visualization).
  (b) Plain idea: A Bayesian Network is a DAG whose nodes represent random variables and whose
      directed edges capture direct dependencies. By the local Markov assumption, the full joint
      distribution factors cleanly into the product of local CPTs: Prod_i P(X_i | Parents(X_i)).
  (c) Complexity: Joint probability evaluation is O(|V|); memory shrinks from O(2^n) to O(n * 2^k).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from homeai.m08_uncertainty.cpt import CPT


@dataclass
class BayesNode:
    name: str
    states: list[Any]
    parents: list[str]
    cpt: CPT
    children: list[str] = field(default_factory=list)


class BayesNet:
    """Directed Acyclic Graph Bayesian Network with NumPy CPTs."""

    def __init__(self, spec: list[dict[str, Any]] | None = None) -> None:
        self.nodes: dict[str, BayesNode] = {}
        self.topo_order: list[str] = []
        if spec:
            for item in spec:
                self.add_node(
                    name=item["name"],
                    states=item["states"],
                    parents=item.get("parents", []),
                    cpt_table=item["cpt"],
                )

    def add_node(
        self,
        *,
        name: str,
        states: list[Any],
        parents: list[str],
        cpt_table: Any,
    ) -> None:
        if name in self.nodes:
            raise ValueError(f"Duplicate node '{name}'.")
        for p in parents:
            if p not in self.nodes:
                raise ValueError(f"Parent '{p}' must be added before child '{name}' (topological order).")
            if p == name:
                raise ValueError(f"Self-loop not allowed on '{name}'.")

        parent_states = {p: self.nodes[p].states for p in parents}
        cpt = CPT(name, states, parents, parent_states, cpt_table)
        node = BayesNode(name=name, states=list(states), parents=list(parents), cpt=cpt)
        self.nodes[name] = node
        for p in parents:
            self.nodes[p].children.append(name)

        self.topo_order = self._compute_topo_order()

    def _compute_topo_order(self) -> list[str]:
        indeg = {name: len(n.parents) for name, n in self.nodes.items()}
        q = deque(name for name, d in indeg.items() if d == 0)
        order: list[str] = []
        while q:
            cur = q.popleft()
            order.append(cur)
            for ch in self.nodes[cur].children:
                indeg[ch] -= 1
                if indeg[ch] == 0:
                    q.append(ch)
        if len(order) != len(self.nodes):
            raise ValueError("Bayesian Network contains a cycle; must be a DAG.")
        return order

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> BayesNet:
        return cls(cfg["nodes"])

    @classmethod
    def from_yaml(cls, path: Path | str) -> BayesNet:
        with Path(path).open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return cls.from_dict(data)

    def joint_probability(self, assignment: dict[str, Any]) -> float:
        """Compute full joint probability via the Bayesian Network chain rule."""
        p = 1.0
        for name in self.topo_order:
            node = self.nodes[name]
            p *= node.cpt.prob(assignment[name], assignment)
        return float(p)

    def markov_blanket(self, node_name: str) -> set[str]:
        """Return parents, children, and co-parents (children's other parents) of `node_name`."""
        node = self.nodes[node_name]
        mb = set(node.parents) | set(node.children)
        for ch in node.children:
            mb.update(self.nodes[ch].parents)
        mb.discard(node_name)
        return mb

    def total_parameters(self) -> int:
        return sum(n.cpt.parameter_count() for n in self.nodes.values())

    def full_joint_parameters(self) -> int:
        prod = 1
        for n in self.nodes.values():
            prod *= len(n.states)
        return prod - 1

    def to_text(self) -> str:
        lines = [
            f"BayesNet(nodes={len(self.nodes)}, bn_params={self.total_parameters()}, full_joint_params={self.full_joint_parameters()})"
        ]
        for name in self.topo_order:
            n = self.nodes[name]
            lines.append(f"  {name} {n.states} <- parents={n.parents}")
        return "\n".join(lines)


def render_bayes_net_figure(bn: BayesNet, title: str = "Bayesian Network Structure") -> plt.Figure:
    """Draw the Bayesian Network DAG using networkx and matplotlib."""
    import matplotlib.pyplot as plt
    import networkx as nx

    G = nx.DiGraph()
    for name in bn.topo_order:
        G.add_node(name)
        for ch in bn.nodes[name].children:
            G.add_edge(name, ch)

    # Layered topological positions
    layers: dict[str, int] = {}
    for name in bn.topo_order:
        ps = bn.nodes[name].parents
        layers[name] = 0 if not ps else max(layers[p] for p in ps) + 1
    by_layer: dict[int, list[str]] = {}
    for name, lvl in layers.items():
        by_layer.setdefault(lvl, []).append(name)

    pos: dict[str, tuple[float, float]] = {}
    for lvl, names in by_layer.items():
        for i, name in enumerate(names):
            x = (i - (len(names) - 1) / 2.0) * 1.8
            pos[name] = (x, -float(lvl) * 1.3)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    nx.draw_networkx(
        G,
        pos,
        ax=ax,
        with_labels=True,
        node_color="#bfdbfe",
        edge_color="#475569",
        node_size=1800,
        font_size=8,
        font_weight="bold",
        arrows=True,
        arrowsize=16,
    )
    ax.set_title(f"{title} (Params: {bn.total_parameters()} vs Full Joint {bn.full_joint_parameters()})")
    ax.axis("off")
    plt.tight_layout()
    return fig
