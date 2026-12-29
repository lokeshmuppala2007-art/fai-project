"""
Module IX (General Model of Learning Agents) - Instance-Based Learning (k-NN & Locally Weighted).

Implements:
  (a) Syllabus Module IX: Instance-Based Learning (k-Nearest Neighbors with feature scaling,
      Euclidean/Manhattan metrics, distance-weighted voting, cross-validated k selection, and
      locally weighted regression).
  (b) Plain idea: Non-parametric instance-based learning memorizes standardized training examples
      and predicts by querying the k closest historical contexts—powering HomeMind's "Scene
      Recommender" and cross-model comparison against Decision Trees and Naive Bayes.
  (c) Complexity: O(N * d) per query over N stored contexts in d features.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from homeai.m09_learning.evaluation import accuracy_score, classification_metrics, k_fold_indices


class KNNClassifier:
    """From-scratch k-Nearest Neighbors classifier with scaling and distance weighting."""

    def __init__(
        self,
        k: int = 5,
        metric: str = "euclidean",
        weights: str = "distance",
    ) -> None:
        self.k = k
        self.metric = metric
        self.weights = weights
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> KNNClassifier:
        arr = np.asarray(X, dtype=float)
        self.mean_ = arr.mean(axis=0)
        self.std_ = np.where(arr.std(axis=0) > 1e-8, arr.std(axis=0), 1.0)
        self.X_train_ = (arr - self.mean_) / self.std_
        self.y_train_ = np.asarray(y)
        return self

    def _distances(self, x_scaled: np.ndarray) -> np.ndarray:
        assert self.X_train_ is not None
        diff = self.X_train_ - x_scaled
        if self.metric == "manhattan":
            return np.sum(np.abs(diff), axis=1)
        return np.sqrt(np.sum(diff ** 2, axis=1))

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.X_train_ is not None and self.y_train_ is not None
        assert self.mean_ is not None and self.std_ is not None
        Xq = (np.asarray(X, dtype=float) - self.mean_) / self.std_
        preds: list[Any] = []
        k_eff = min(self.k, len(self.X_train_))
        for i in range(len(Xq)):
            dists = self._distances(Xq[i])
            nn_idx = np.argpartition(dists, k_eff - 1)[:k_eff]
            scores: dict[Any, float] = {}
            for idx in nn_idx:
                lbl = self.y_train_[idx].item() if hasattr(self.y_train_[idx], "item") else self.y_train_[idx]
                w = (1.0 / (float(dists[idx]) + 1e-5)) if self.weights == "distance" else 1.0
                scores[lbl] = scores.get(lbl, 0.0) + w
            preds.append(max(scores, key=lambda c: scores[c]))
        return np.array(preds)


class LocallyWeightedRegressor:
    """Kernel-weighted local linear regression around query points."""

    def __init__(self, tau: float = 1.0) -> None:
        self.tau = tau
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> LocallyWeightedRegressor:
        arr = np.asarray(X, dtype=float)
        self.mean_ = arr.mean(axis=0)
        self.std_ = np.where(arr.std(axis=0) > 1e-8, arr.std(axis=0), 1.0)
        self.X_train_ = (arr - self.mean_) / self.std_
        self.y_train_ = np.asarray(y, dtype=float).reshape(-1)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.X_train_ is not None and self.y_train_ is not None
        assert self.mean_ is not None and self.std_ is not None
        Xq = (np.asarray(X, dtype=float) - self.mean_) / self.std_
        Xb = np.hstack([np.ones((len(self.X_train_), 1)), self.X_train_])
        preds = np.zeros(len(Xq), dtype=float)
        for i in range(len(Xq)):
            dist2 = np.sum((self.X_train_ - Xq[i]) ** 2, axis=1)
            w = np.exp(-dist2 / (2.0 * self.tau ** 2))
            W = np.diag(w)
            reg = 1e-4 * np.eye(Xb.shape[1])
            theta = np.linalg.solve(Xb.T @ W @ Xb + reg, Xb.T @ (w * self.y_train_))
            preds[i] = float(np.hstack([1.0, Xq[i]]) @ theta)
        return preds


def select_best_k_cv(
    X: np.ndarray,
    y: np.ndarray,
    k_candidates: tuple[int, ...] = (1, 3, 5, 7, 9, 11),
    folds: int = 5,
    seed: int = 42,
) -> tuple[int, dict[int, float]]:
    """Select optimal k via k-fold cross-validation."""
    splits = k_fold_indices(len(X), k=folds, seed=seed)
    cv_scores: dict[int, float] = {}
    for k in k_candidates:
        accs = []
        for tr, va in splits:
            clf = KNNClassifier(k=k, weights="distance").fit(X[tr], y[tr])
            accs.append(accuracy_score(y[va], clf.predict(X[va])))
        cv_scores[k] = round(float(np.mean(accs)), 4)
    best_k = max(cv_scores, key=lambda k: cv_scores[k])
    return best_k, cv_scores


def compare_classifiers(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    """Compare Decision Tree vs Naive Bayes vs k-NN on the same prediction task."""
    from homeai.m09_learning.decision_tree import DecisionTreeClassifier
    from homeai.m09_learning.naive_bayes import MixedNaiveBayesClassifier

    dt = DecisionTreeClassifier(max_depth=6, min_samples_split=5).fit(X_train, y_train, feature_names)
    nb = MixedNaiveBayesClassifier().fit(X_train, y_train)
    best_k, _ = select_best_k_cv(X_train.astype(float), y_train, k_candidates=(3, 5, 7), folds=3)
    knn = KNNClassifier(k=best_k, weights="distance").fit(X_train.astype(float), y_train)

    rows: list[dict[str, Any]] = []
    for label, model, x_in in [
        ("Decision Tree (ID3/C4.5)", dt, X_test),
        ("Naive Bayes (Mixed)", nb, X_test),
        (f"k-NN (k={best_k})", knn, X_test.astype(float)),
    ]:
        preds = model.predict(x_in)
        m = classification_metrics(y_test, preds)
        rows.append(
            {
                "Model": label,
                "Accuracy": m["accuracy"],
                "Precision (macro)": m["precision_macro"],
                "Recall (macro)": m["recall_macro"],
                "F1 (macro)": m["f1_macro"],
            }
        )
    return rows
