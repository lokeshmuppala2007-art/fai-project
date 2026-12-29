"""
Module IX (General Model of Learning Agents) - Decision Tree Learning (ID3 / C4.5 Style).

Implements:
  (a) Syllabus Module IX: Learning Decision Trees (ID3 / C4.5 with Information Gain / Gain Ratio,
      continuous threshold splits, missing value handling, stopping criteria, and IF-THEN rule export).
  (b) Plain idea: Recursively splits the dataset on the attribute with highest information gain
      (searching sorted thresholds for continuous features), stopping when pure, depth-limited,
      or samples fall below `min_samples_split`. Leaf-to-root paths export directly as IF-THEN
      rules usable by HomeMind's Module V/VI Knowledge Base.
  (c) Complexity: O(d * N * log N * max_depth) for continuous attributes on N training rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from homeai.m09_learning.info_theory import entropy


@dataclass
class DTNode:
    is_leaf: bool
    prediction: Any = None
    class_counts: dict[Any, int] = field(default_factory=dict)
    feature_idx: int | None = None
    feature_name: str = ""
    is_continuous: bool = False
    threshold: float | None = None
    children: dict[Any, DTNode] = field(default_factory=dict)
    default_child_key: Any = None
    n_samples: int = 0


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (float, np.floating)) and np.isnan(val):
        return True
    return False


class DecisionTreeClassifier:
    """From-scratch ID3/C4.5 decision tree supporting continuous splits, missing values, and rule export."""

    def __init__(
        self,
        *,
        criterion: str = "entropy",
        use_gain_ratio: bool = False,
        max_depth: int = 6,
        min_samples_split: int = 4,
        min_info_gain: float = 1e-4,
    ) -> None:
        self.criterion = criterion
        self.use_gain_ratio = use_gain_ratio
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_info_gain = min_info_gain
        self.root: DTNode | None = None
        self.feature_names: list[str] = []
        self.is_continuous_col: list[bool] = []
        self.classes_: list[Any] = []

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list[str] | None = None) -> DecisionTreeClassifier:
        X_arr = np.asarray(X, dtype=object)
        y_arr = np.asarray(y)
        n_features = X_arr.shape[1]
        self.feature_names = list(feature_names) if feature_names else [f"x{i}" for i in range(n_features)]
        self.classes_ = sorted(set(y_arr.tolist()), key=str)

        # Detect continuous vs categorical columns
        self.is_continuous_col = []
        for j in range(n_features):
            non_missing = [v for v in X_arr[:, j] if not _is_missing(v)]
            is_num = all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) for v in non_missing)
            n_uniq = len(set(non_missing))
            self.is_continuous_col.append(is_num and n_uniq > 5)

        self.root = self._build_tree(X_arr, y_arr, depth=0)
        return self

    @staticmethod
    def _majority_and_counts(y: np.ndarray) -> tuple[Any, dict[Any, int]]:
        vals, cnts = np.unique(y, return_counts=True)
        counts = {v.item() if hasattr(v, "item") else v: int(c) for v, c in zip(vals, cnts)}
        best = vals[int(np.argmax(cnts))]
        return (best.item() if hasattr(best, "item") else best), counts

    def _best_split(self, X: np.ndarray, y: np.ndarray) -> tuple[int | None, float | None, float]:
        n = len(y)
        base_h = entropy(y)
        best_score = -1.0
        best_ig = 0.0
        best_feat: int | None = None
        best_thresh: float | None = None

        for j in range(X.shape[1]):
            col = X[:, j]
            valid_mask = np.array([not _is_missing(v) for v in col], dtype=bool)
            if valid_mask.sum() < 2:
                continue
            col_v = col[valid_mask]
            y_v = y[valid_mask]

            if self.is_continuous_col[j]:
                vals = col_v.astype(float)
                order = np.argsort(vals)
                vals_s = vals[order]
                y_s = y_v[order]
                # Candidate thresholds only where sorted values & labels change (or subsampled quantiles if large)
                diff_idx = np.where((vals_s[:-1] != vals_s[1:]) & (y_s[:-1] != y_s[1:]))[0]
                if len(diff_idx) > 40:
                    diff_idx = diff_idx[np.linspace(0, len(diff_idx) - 1, 40, dtype=int)]
                h_parent = entropy(y_v)
                n_v = len(y_v)
                for idx in diff_idx:
                    thr = 0.5 * float(vals_s[idx] + vals_s[idx + 1])
                    left_y = y_s[: idx + 1]
                    right_y = y_s[idx + 1 :]
                    w_l = len(left_y) / n_v
                    w_r = len(right_y) / n_v
                    ig = h_parent - (w_l * entropy(left_y) + w_r * entropy(right_y))
                    if self.use_gain_ratio:
                        si = -w_l * np.log2(max(w_l, 1e-12)) - w_r * np.log2(max(w_r, 1e-12))
                        score = ig / si if si > 1e-12 else 0.0
                    else:
                        score = ig
                    if score > best_score and ig >= self.min_info_gain:
                        best_score = score
                        best_ig = ig
                        best_feat = j
                        best_thresh = round(thr, 4)
            else:
                uniq_vals = list(dict.fromkeys(col_v.tolist()))
                if len(uniq_vals) <= 1:
                    continue
                h_parent = entropy(y_v)
                n_v = len(y_v)
                cond_h = 0.0
                si = 0.0
                for uv in uniq_vals:
                    sub_y = y_v[col_v == uv]
                    w = len(sub_y) / n_v
                    cond_h += w * entropy(sub_y)
                    si -= w * float(np.log2(max(w, 1e-12)))
                ig = h_parent - cond_h
                score = (ig / si if si > 1e-12 else 0.0) if self.use_gain_ratio else ig
                if score > best_score and ig >= self.min_info_gain:
                    best_score = score
                    best_ig = ig
                    best_feat = j
                    best_thresh = None

        return best_feat, best_thresh, best_ig

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> DTNode:
        maj, counts = self._majority_and_counts(y)
        if len(counts) <= 1 or depth >= self.max_depth or len(y) < self.min_samples_split:
            return DTNode(is_leaf=True, prediction=maj, class_counts=counts, n_samples=len(y))

        feat, thresh, ig = self._best_split(X, y)
        if feat is None or ig < self.min_info_gain:
            return DTNode(is_leaf=True, prediction=maj, class_counts=counts, n_samples=len(y))

        col = X[:, feat]
        valid_mask = np.array([not _is_missing(v) for v in col], dtype=bool)
        children: dict[Any, DTNode] = {}

        if self.is_continuous_col[feat]:
            assert thresh is not None
            left_mask = np.array([not _is_missing(v) and float(v) <= thresh for v in col], dtype=bool)
            right_mask = np.array([not _is_missing(v) and float(v) > thresh for v in col], dtype=bool)
            # Impute missing values during tree growth to majority side
            default_side = "<=" if left_mask.sum() >= right_mask.sum() else ">"
            if (~valid_mask).any():
                if default_side == "<=":
                    left_mask |= ~valid_mask
                else:
                    right_mask |= ~valid_mask
            if left_mask.sum() == 0 or right_mask.sum() == 0:
                return DTNode(is_leaf=True, prediction=maj, class_counts=counts, n_samples=len(y))
            children["<="] = self._build_tree(X[left_mask], y[left_mask], depth + 1)
            children[">"] = self._build_tree(X[right_mask], y[right_mask], depth + 1)
            return DTNode(
                is_leaf=False,
                prediction=maj,
                class_counts=counts,
                feature_idx=feat,
                feature_name=self.feature_names[feat],
                is_continuous=True,
                threshold=thresh,
                children=children,
                default_child_key=default_side,
                n_samples=len(y),
            )

        # Categorical split
        vals_v = col[valid_mask]
        uniq, cnts = np.unique(vals_v, return_counts=True)
        default_val = uniq[int(np.argmax(cnts))]
        default_key = default_val.item() if hasattr(default_val, "item") else default_val

        for uv in uniq:
            uv_key = uv.item() if hasattr(uv, "item") else uv
            mask = np.array([(v == uv) if not _is_missing(v) else (uv_key == default_key) for v in col], dtype=bool)
            children[uv_key] = self._build_tree(X[mask], y[mask], depth + 1)

        return DTNode(
            is_leaf=False,
            prediction=maj,
            class_counts=counts,
            feature_idx=feat,
            feature_name=self.feature_names[feat],
            is_continuous=False,
            children=children,
            default_child_key=default_key,
            n_samples=len(y),
        )

    def _predict_one(self, row: np.ndarray, node: DTNode) -> Any:
        if node.is_leaf:
            return node.prediction
        assert node.feature_idx is not None
        val = row[node.feature_idx]
        if _is_missing(val):
            branch = node.children.get(node.default_child_key)
            return self._predict_one(row, branch) if branch else node.prediction
        if node.is_continuous:
            assert node.threshold is not None
            key = "<=" if float(val) <= node.threshold else ">"
            return self._predict_one(row, node.children[key])
        key = val.item() if hasattr(val, "item") else val
        child = node.children.get(key)
        if child is None:
            return node.prediction
        return self._predict_one(row, child)

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.root is not None
        X_arr = np.asarray(X, dtype=object)
        return np.array([self._predict_one(X_arr[i], self.root) for i in range(len(X_arr))])

    def count_nodes(self, node: DTNode | None = None) -> int:
        n = node or self.root
        if n is None:
            return 0
        if n.is_leaf:
            return 1
        return 1 + sum(self.count_nodes(ch) for ch in n.children.values())

    def format_tree(self, node: DTNode | None = None, indent: str = "") -> str:
        n = node or self.root
        if n is None:
            return "<empty tree>"
        if n.is_leaf:
            return f"{indent}-> Predict: {n.prediction} (n={n.n_samples}, counts={n.class_counts})"
        lines = []
        for key, ch in n.children.items():
            cond = f"{n.feature_name} {key} {n.threshold}" if n.is_continuous else f"{n.feature_name} == {key}"
            lines.append(f"{indent}IF {cond}:")
            lines.append(self.format_tree(ch, indent + "  "))
        return "\n".join(lines)

    def export_rules(self, target_name: str = "Action") -> list[dict[str, Any]]:
        """Export leaf-to-root IF-THEN rules plus Module V FOL-style strings."""
        assert self.root is not None
        rules: list[dict[str, Any]] = []

        def dfs(node: DTNode, conds: list[str], fol_conds: list[str]) -> None:
            if node.is_leaf:
                if_clause = " AND ".join(conds) if conds else "True"
                fol_lhs = " & ".join(fol_conds) if fol_fol(fol_conds) else "Context(Default)"
                rules.append(
                    {
                        "if_then": f"IF {if_clause} THEN {target_name} = {node.prediction}",
                        "fol_rule": f"{fol_lhs} ==> {target_name}_{node.prediction}(Home)",
                        "prediction": node.prediction,
                        "support": node.n_samples,
                    }
                )
                return
            for key, ch in node.children.items():
                if node.is_continuous:
                    cond_str = f"{node.feature_name} {key} {node.threshold}"
                    sym = "LE" if key == "<=" else "GT"
                    fol_pred = f"{node.feature_name}_{sym}_{str(node.threshold).replace('.', '_')}(Home)"
                else:
                    cond_str = f"{node.feature_name} == {key}"
                    fol_pred = f"{node.feature_name}_{str(key)}(Home)"
                dfs(ch, conds + [cond_str], fol_conds + [fol_pred])

        def fol_fol(lst: list[str]) -> bool:
            return len(lst) > 0

        dfs(self.root, [], [])
        return rules
