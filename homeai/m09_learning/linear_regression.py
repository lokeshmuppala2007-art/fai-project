"""
Module IX (General Model of Learning Agents) - Linear Regression (Normal Equation & Gradient Descent).

Implements:
  (a) Syllabus Module IX: Statistical Learning with Complete Data (Linear Regression via
      closed-form Ordinary Least Squares / Ridge and iterative Gradient Descent).
  (b) Plain idea: Fits a linear predictor y_hat = w^T x + b minimizing squared error. Exact OLS
      solves (X^T X + lam*I)^-1 X^T y in one step; batch gradient descent steps opposite the
      gradient iteratively on standardized features, enabling daily/monthly energy bill forecasts.
  (c) Complexity: OLS is O(d^2 * N + d^3); Gradient Descent is O(epochs * N * d).
"""

from __future__ import annotations

import numpy as np


class LinearRegressionScratch:
    """From-scratch Linear Regression supporting Normal Equation and Gradient Descent."""

    def __init__(
        self,
        *,
        method: str = "ols",
        lr: float = 0.05,
        epochs: int = 400,
        l2_reg: float = 1e-4,
    ) -> None:
        self.method = method
        self.lr = lr
        self.epochs = epochs
        self.l2_reg = l2_reg
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.loss_history: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearRegressionScratch:
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        self.mean_ = X_arr.mean(axis=0)
        self.std_ = np.where(X_arr.std(axis=0) > 1e-8, X_arr.std(axis=0), 1.0)
        Xn = (X_arr - self.mean_) / self.std_

        n, d = Xn.shape
        if self.method == "ols":
            Xb = np.hstack([np.ones((n, 1)), Xn])
            reg = self.l2_reg * np.eye(d + 1)
            reg[0, 0] = 0.0
            theta = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y_arr)
            self.bias = float(theta[0])
            self.weights = theta[1:]
            preds = Xn @ self.weights + self.bias
            self.loss_history = [float(np.mean((preds - y_arr) ** 2))]
        else:
            w = np.zeros(d, dtype=float)
            b = 0.0
            self.loss_history = []
            for _ in range(self.epochs):
                preds = Xn @ w + b
                err = preds - y_arr
                self.loss_history.append(float(np.mean(err ** 2)))
                grad_w = (2.0 / n) * (Xn.T @ err) + 2.0 * self.l2_reg * w
                grad_b = (2.0 / n) * float(np.sum(err))
                w -= self.lr * grad_w
                b -= self.lr * grad_b
            self.weights = w
            self.bias = b

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.weights is not None and self.mean_ is not None and self.std_ is not None
        X_arr = np.asarray(X, dtype=float)
        Xn = (X_arr - self.mean_) / self.std_
        return Xn @ self.weights + self.bias
