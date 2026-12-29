"""
Module VIII (Uncertainty in AI) - Conditional Probability Tables (CPTs) with Validation.

Implements:
  (a) Syllabus Module VIII: Representing conditional distributions in Bayesian Networks.
  (b) Plain idea: Each node X in a Bayesian Network stores a Conditional Probability Table
      P(X | Parents(X)) as a NumPy array whose rows correspond to parent value combinations
      and must be non-negative and sum to 1.0.
  (c) Complexity: Lookup is O(|parents|); table size is O(card(X) * prod(card(Parent_i))).
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np


class CPT:
    """Conditional Probability Table backed by a NumPy probability matrix."""

    def __init__(
        self,
        node: str,
        states: list[Any],
        parents: list[str],
        parent_states: dict[str, list[Any]],
        table: dict[tuple[Any, ...], dict[Any, float]] | dict[tuple[Any, ...], list[float]] | np.ndarray,
    ) -> None:
        self.node = node
        self.states = list(states)
        self.state_index = {s: i for i, s in enumerate(self.states)}
        self.parents = list(parents)
        self.parent_states = {p: list(parent_states[p]) for p in self.parents}

        parent_combos = (
            list(itertools.product(*(self.parent_states[p] for p in self.parents)))
            if self.parents
            else [()]
        )
        self.row_index: dict[tuple[Any, ...], int] = {combo: i for i, combo in enumerate(parent_combos)}
        n_rows = len(parent_combos)
        n_cols = len(self.states)

        if isinstance(table, np.ndarray):
            mat = np.array(table, dtype=float)
            if mat.shape != (n_rows, n_cols):
                raise ValueError(f"CPT for '{node}' expected shape {(n_rows, n_cols)}, got {mat.shape}.")
        else:
            mat = np.zeros((n_rows, n_cols), dtype=float)
            for combo, row_idx in self.row_index.items():
                key = combo if self.parents else ()
                if key not in table and len(combo) == 1 and combo[0] in table:
                    raw_row = table[combo[0]]  # type: ignore[index]
                elif key in table:
                    raw_row = table[key]
                else:
                    raise ValueError(f"Missing parent assignment {key} in CPT for '{node}'.")
                if isinstance(raw_row, dict):
                    for s, p_val in raw_row.items():
                        mat[row_idx, self.state_index[s]] = float(p_val)
                else:
                    mat[row_idx, :] = np.array(raw_row, dtype=float)

        if np.any(mat < -1e-12):
            raise ValueError(f"Negative probability in CPT for '{node}'.")
        row_sums = mat.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-6):
            raise ValueError(f"CPT rows for '{node}' must sum to 1.0, got {row_sums}.")
        # Normalize tiny floating drift cleanly
        self.matrix: np.ndarray = mat / row_sums[:, None]

    def prob(self, state: Any, evidence_parents: dict[str, Any] | tuple[Any, ...]) -> float:
        if isinstance(evidence_parents, dict):
            key = tuple(evidence_parents[p] for p in self.parents)
        else:
            key = tuple(evidence_parents)
        r = self.row_index[key]
        c = self.state_index[state]
        return float(self.matrix[r, c])

    def distribution(self, evidence_parents: dict[str, Any]) -> dict[Any, float]:
        key = tuple(evidence_parents[p] for p in self.parents)
        r = self.row_index[key]
        return {s: float(self.matrix[r, i]) for i, s in enumerate(self.states)}

    def parameter_count(self) -> int:
        return int(self.matrix.shape[0] * (self.matrix.shape[1] - 1))
