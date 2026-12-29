"""
Module IX (General Model of Learning Agents) - EM for Hidden Variables (GMM & Latent Bayes).

Implements:
  (a) Syllabus Module IX: Learning with Hidden Variables (Expectation-Maximization for
      Gaussian Mixture Models and Naive-Bayes / BN mixture with missing class labels).
  (b) Plain idea: When latent variables (such as unlabelled household routine clusters or missing
      `Occupied` labels) are unobserved, EM alternates between the E-step (computing soft
      posterior responsibilities gamma_nk under current parameters) and the M-step (re-estimating
      weights, means, and variances/CPTs weighted by gamma_nk). Each iteration is guaranteed to
      never decrease the observed data log-likelihood.
  (c) Complexity: O(iters * N * K * d) for K clusters on N samples in d dimensions.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class GaussianMixtureEM:
    """From-scratch EM for diagonal/full-covariance Gaussian Mixture Models on unlabeled data."""

    def __init__(
        self,
        n_components: int = 4,
        max_iter: int = 60,
        tol: float = 1e-5,
        reg_covar: float = 1e-4,
        seed: int = 42,
    ) -> None:
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.seed = seed
        self.weights_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.covs_: np.ndarray | None = None
        self.mean_scale_: np.ndarray | None = None
        self.std_scale_: np.ndarray | None = None
        self.log_likelihoods_: list[float] = []
        self.cluster_labels_: dict[int, str] = {}

    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if fit:
            self.mean_scale_ = arr.mean(axis=0)
            self.std_scale_ = np.where(arr.std(axis=0) > 1e-8, arr.std(axis=0), 1.0)
        assert self.mean_scale_ is not None and self.std_scale_ is not None
        return (arr - self.mean_scale_) / self.std_scale_

    def _log_gaussian_diag(self, X: np.ndarray, means: np.ndarray, vars_: np.ndarray) -> np.ndarray:
        # X: (N, d), means: (K, d), vars_: (K, d)
        N, d = X.shape
        K = means.shape[0]
        log_prob = np.zeros((N, K), dtype=float)
        for k in range(K):
            v = np.maximum(vars_[k], self.reg_covar)
            diff = X - means[k]
            log_det = float(np.sum(np.log(2.0 * math.pi * v)))
            mahal = np.sum((diff ** 2) / v, axis=1)
            log_prob[:, k] = -0.5 * (log_det + mahal)
        return log_prob

    def fit(self, X: np.ndarray) -> GaussianMixtureEM:
        Xs = self._standardize(X, fit=True)
        N, d = Xs.shape
        K = self.n_components
        rng = np.random.default_rng(self.seed)

        # Initialize means from K randomly chosen data points
        init_idx = rng.choice(N, size=K, replace=False)
        means = Xs[init_idx].copy()
        vars_ = np.ones((K, d), dtype=float)
        weights = np.full(K, 1.0 / K, dtype=float)

        self.log_likelihoods_ = []
        prev_ll = float("-inf")

        for _ in range(self.max_iter):
            # E-step: compute log responsibilities safely via log-sum-exp
            log_weighted = self._log_gaussian_diag(Xs, means, vars_) + np.log(np.maximum(weights, 1e-12))
            max_lw = np.max(log_weighted, axis=1, keepdims=True)
            log_sum = max_lw + np.log(np.sum(np.exp(log_weighted - max_lw), axis=1, keepdims=True))
            ll = float(np.sum(log_sum))
            self.log_likelihoods_.append(ll)

            log_resp = log_weighted - log_sum
            resp = np.exp(log_resp)

            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll

            # M-step: update weights, means, diagonal variances
            nk = np.sum(resp, axis=0) + 1e-8
            weights = nk / np.sum(nk)
            means = (resp.T @ Xs) / nk[:, None]
            for k in range(K):
                diff = Xs - means[k]
                vars_[k] = np.maximum(
                    np.sum(resp[:, k : k + 1] * (diff ** 2), axis=0) / nk[k],
                    self.reg_covar,
                )

        self.weights_ = weights
        self.means_ = means
        self.covs_ = vars_
        self._label_routine_clusters()
        return self

    def _label_routine_clusters(self) -> None:
        """Assign intuitive human-readable routine names based on standardized centroids."""
        assert self.means_ is not None and self.mean_scale_ is not None and self.std_scale_ is not None
        raw_centers = self.means_ * self.std_scale_ + self.mean_scale_
        labels: dict[int, str] = {}
        for k, c in enumerate(raw_centers):
            # Expected columns when used on routine features: [hour, power_watts, motion]
            hour_c = float(c[0]) if len(c) > 0 else 12.0
            power_c = float(c[1]) if len(c) > 1 else 500.0
            motion_c = float(c[2]) if len(c) > 2 else 0.5
            if motion_c < 0.25 and power_c < 600:
                labels[k] = "sleeping_or_away"
            elif (18 <= hour_c <= 22) and power_c >= 600:
                labels[k] = "evening_active_tv"
            elif power_c >= 800:
                labels[k] = "cooking_high_load"
            else:
                labels[k] = f"routine_cluster_{k}"
        self.cluster_labels_ = labels

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.weights_ is not None and self.means_ is not None and self.covs_ is not None
        Xs = self._standardize(X, fit=False)
        log_weighted = self._log_gaussian_diag(Xs, self.means_, self.covs_) + np.log(np.maximum(self.weights_, 1e-12))
        max_lw = np.max(log_weighted, axis=1, keepdims=True)
        log_sum = max_lw + np.log(np.sum(np.exp(log_weighted - max_lw), axis=1, keepdims=True))
        return np.exp(log_weighted - log_sum)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


class HiddenNaiveBayesEM:
    """EM algorithm for learning a Bayesian Naive-Bayes model when class variable Z is HIDDEN.

    Example: Learning `Occupied` latent clusters and sensor CPTs P(Motion|Z), P(WiFi|Z), P(Power|Z)
    when occupancy labels are completely omitted from the training data!
    """

    def __init__(self, n_classes: int = 2, max_iter: int = 40, tol: float = 1e-5, seed: int = 42) -> None:
        self.n_classes = n_classes
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self.priors_: np.ndarray | None = None
        self.feature_probs_: np.ndarray | None = None  # shape (K, d) for binary features
        self.log_likelihoods_: list[float] = []

    def fit(self, X_binary: np.ndarray) -> HiddenNaiveBayesEM:
        X = np.asarray(X_binary, dtype=float)
        N, d = X.shape
        K = self.n_classes
        rng = np.random.default_rng(self.seed)

        priors = np.full(K, 1.0 / K, dtype=float)
        # Symmetry-breaking random Bernoulli parameters in [0.2, 0.8]
        probs = rng.uniform(0.2, 0.8, size=(K, d))
        self.log_likelihoods_ = []
        prev_ll = float("-inf")

        for _ in range(self.max_iter):
            # E-step
            log_p = np.zeros((N, K), dtype=float)
            for k in range(K):
                pk = np.clip(probs[k], 1e-6, 1.0 - 1e-6)
                log_lik = X @ np.log(pk) + (1.0 - X) @ np.log(1.0 - pk)
                log_p[:, k] = math.log(max(priors[k], 1e-12)) + log_lik

            m = np.max(log_p, axis=1, keepdims=True)
            log_sum = m + np.log(np.sum(np.exp(log_p - m), axis=1, keepdims=True))
            ll = float(np.sum(log_sum))
            self.log_likelihoods_.append(ll)

            resp = np.exp(log_p - log_sum)
            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll

            # M-step
            nk = np.sum(resp, axis=0) + 1e-8
            priors = nk / N
            probs = (resp.T @ X + 0.5) / (nk[:, None] + 1.0)  # gentle Laplace smoothing

        self.priors_ = priors
        self.feature_probs_ = probs
        return self

    def predict(self, X_binary: np.ndarray) -> np.ndarray:
        assert self.priors_ is not None and self.feature_probs_ is not None
        X = np.asarray(X_binary, dtype=float)
        N = len(X)
        K = self.n_classes
        log_p = np.zeros((N, K), dtype=float)
        for k in range(K):
            pk = np.clip(self.feature_probs_[k], 1e-6, 1.0 - 1e-6)
            log_p[:, k] = math.log(max(self.priors_[k], 1e-12)) + X @ np.log(pk) + (1.0 - X) @ np.log(1.0 - pk)
        return np.argmax(log_p, axis=1)
