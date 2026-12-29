"""
Module IX (General Model of Learning Agents) - Naive Bayes Classifier for Activity Recognition.

Implements:
  (a) Syllabus Module IX: Statistical Learning with Complete Data (Naive Bayes parameter estimation).
  (b) Plain idea: Naive Bayes assumes features are conditionally independent given the class label:
      P(y | x_1..x_d) proportional to P(y) * Prod_j P(x_j | y). Continuous sensors use Gaussian
      likelihoods while discrete sensors use Laplace-smoothed categorical counts.
  (c) Complexity: O(N * d) training and O(K * d) prediction per sample.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class MixedNaiveBayesClassifier:
    """From-scratch Naive Bayes supporting both continuous (Gaussian) and discrete features."""

    def __init__(self, continuous_idx: list[int] | None = None, laplace_alpha: float = 1.0) -> None:
        self.continuous_idx = set(continuous_idx or [])
        self.laplace_alpha = laplace_alpha
        self.classes_: list[Any] = []
        self.log_priors_: dict[Any, float] = {}
        self.gauss_stats_: dict[Any, dict[int, tuple[float, float]]] = {}
        self.cat_probs_: dict[Any, dict[int, dict[Any, float]]] = {}
        self.n_features_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> MixedNaiveBayesClassifier:
        X_arr = np.asarray(X, dtype=object)
        y_arr = np.asarray(y)
        self.n_features_ = X_arr.shape[1]
        n = len(y_arr)
        self.classes_ = sorted(set(y_arr.tolist()), key=str)

        # Infer continuous columns automatically if none provided
        if not self.continuous_idx:
            for j in range(self.n_features_):
                vals = X_arr[:, j]
                is_num = all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) for v in vals)
                if is_num and len(set(vals.tolist())) > 6:
                    self.continuous_idx.add(j)

        # Vocabulary per categorical feature
        cat_vocabs = {
            j: set(X_arr[:, j].tolist())
            for j in range(self.n_features_)
            if j not in self.continuous_idx
        }

        for cls in self.classes_:
            mask = y_arr == cls
            Xc = X_arr[mask]
            nc = len(Xc)
            self.log_priors_[cls] = math.log((nc + self.laplace_alpha) / (n + self.laplace_alpha * len(self.classes_)))
            self.gauss_stats_[cls] = {}
            self.cat_probs_[cls] = {}

            for j in range(self.n_features_):
                col = Xc[:, j]
                if j in self.continuous_idx:
                    vals = col.astype(float)
                    mu = float(np.mean(vals))
                    var = float(np.var(vals)) + 1e-4
                    self.gauss_stats_[cls][j] = (mu, var)
                else:
                    vocab = cat_vocabs[j]
                    denom = nc + self.laplace_alpha * max(1, len(vocab))
                    probs = {
                        v: (float(np.sum(col == v)) + self.laplace_alpha) / denom
                        for v in vocab
                    }
                    probs["__UNK__"] = self.laplace_alpha / denom
                    self.cat_probs_[cls][j] = probs

        return self

    def predict_proba(self, X: np.ndarray) -> list[dict[Any, float]]:
        X_arr = np.asarray(X, dtype=object)
        out: list[dict[Any, float]] = []
        for i in range(len(X_arr)):
            row = X_arr[i]
            log_scores: dict[Any, float] = {}
            for cls in self.classes_:
                lp = self.log_priors_[cls]
                for j in range(self.n_features_):
                    val = row[j]
                    if j in self.continuous_idx:
                        mu, var = self.gauss_stats_[cls][j]
                        x_val = float(val)
                        lp += -0.5 * math.log(2.0 * math.pi * var) - ((x_val - mu) ** 2) / (2.0 * var)
                    else:
                        probs = self.cat_probs_[cls][j]
                        p = probs.get(val, probs["__UNK__"])
                        lp += math.log(max(p, 1e-12))
                log_scores[cls] = lp
            m = max(log_scores.values())
            exps = {c: math.exp(v - m) for c, v in log_scores.items()}
            z = sum(exps.values())
            out.append({c: v / z for c, v in exps.items()})
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        probas = self.predict_proba(X)
        return np.array([max(p, key=lambda c: p[c]) for p in probas])
