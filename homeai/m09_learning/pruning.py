"""
Module IX (General Model of Learning Agents) - Decision Tree Pruning (Reduced-Error & Chi-Square).

Implements:
  (a) Syllabus Module IX: Learning Decision Trees (overfitting prevention via pre-pruning and
      post-pruning: Reduced-Error Pruning and Chi-Square Pruning).
  (b) Plain idea: Full-depth trees memorize random sensor noise in the training set. Reduced-Error
      Pruning walks bottom-up and collapses any internal subtree into a leaf whenever doing so
      does not hurt validation-set accuracy; Chi-Square pruning collapses splits that fail a
      statistical independence significance test.
  (c) Complexity: O(|nodes| * |validation_samples|) for Reduced-Error Pruning.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np

from homeai.m09_learning.decision_tree import DTNode, DecisionTreeClassifier
from homeai.m09_learning.evaluation import accuracy_score


def reduced_error_prune(
    tree: DecisionTreeClassifier,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> DecisionTreeClassifier:
    """Bottom-up Reduced-Error Post-Pruning using a held-out validation set."""
    pruned = deepcopy(tree)
    X_v = np.asarray(X_val, dtype=object)
    y_v = np.asarray(y_val)
    if pruned.root is None:
        return pruned

    def prune_node(node: DTNode) -> None:
        if node.is_leaf:
            return
        for ch in node.children.values():
            prune_node(ch)

        # Evaluate accuracy before vs after collapsing this internal node into a leaf
        acc_before = accuracy_score(y_v, pruned.predict(X_v))
        saved_children = node.children
        saved_leaf = node.is_leaf
        node.is_leaf = True
        node.children = {}
        acc_after = accuracy_score(y_v, pruned.predict(X_v))

        if acc_after < acc_before:
            # Keep subtree
            node.is_leaf = saved_leaf
            node.children = saved_children

    prune_node(pruned.root)
    return pruned


def chi_square_prune(tree: DecisionTreeClassifier, alpha: float = 0.05) -> DecisionTreeClassifier:
    """Bottom-up Chi-Square significance pruning using stored node class counts."""
    from scipy.stats import chi2

    pruned = deepcopy(tree)
    if pruned.root is None:
        return pruned

    def prune_node(node: DTNode) -> None:
        if node.is_leaf:
            return
        for ch in node.children.values():
            prune_node(ch)
        if not all(ch.is_leaf for ch in node.children.values()):
            return

        # Compute Pearson chi-square statistic across children vs parent class distribution
        total = max(1, node.n_samples)
        classes = list(node.class_counts.keys())
        if len(classes) <= 1 or len(node.children) <= 1:
            node.is_leaf = True
            node.children = {}
            return

        stat = 0.0
        for ch in node.children.values():
            n_ch = ch.n_samples
            for cls in classes:
                expected = n_ch * (node.class_counts.get(cls, 0) / total)
                observed = ch.class_counts.get(cls, 0)
                if expected > 1e-9:
                    stat += ((observed - expected) ** 2) / expected

        df = max(1, (len(node.children) - 1) * (len(classes) - 1))
        p_val = float(1.0 - chi2.cdf(stat, df))
        if p_val > alpha:
            node.is_leaf = True
            node.children = {}

    prune_node(pruned.root)
    return pruned
