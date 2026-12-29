"""
Module IX (General Model of Learning Agents) - Inductive Learning Splitting & Evaluation Metrics.

Implements:
  (a) Syllabus Module IX: Inductive Learning (train/val/test split, k-fold cross-validation,
      hypothesis complexity / Ockham's razor bias, classification & regression metrics).
  (b) Plain idea: To avoid memorizing noise (overfitting) or missing structure (underfitting),
      inductive learners separate data into train/validation/test splits or k-fold CV and track
      accuracy, precision, recall, F1, confusion matrices, and MSE/MAE.
  (c) Complexity: Splitting and metric calculation are O(N) in sample count N.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


def train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    *,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = rng.permutation(n)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    tr_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    te_idx = idx[n_train + n_val :]
    return X[tr_idx], X[val_idx], X[te_idx], y[tr_idx], y[val_idx], y[te_idx]


def k_fold_indices(n_samples: int, k: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n_samples)
    folds = np.array_split(idx, k)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(k):
        val = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        splits.append((tr, val))
    return splits


def accuracy_score(y_true: np.ndarray | list[Any], y_pred: np.ndarray | list[Any]) -> float:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    return float(np.mean(yt == yp)) if len(yt) else 0.0


def classification_metrics(y_true: np.ndarray | list[Any], y_pred: np.ndarray | list[Any]) -> dict[str, Any]:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    labels = sorted(set(yt.tolist()) | set(yp.tolist()), key=str)
    n_cls = len(labels)
    lbl_idx = {lbl: i for i, lbl in enumerate(labels)}
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(yt, yp):
        cm[lbl_idx[t], lbl_idx[p]] += 1

    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    for i in range(n_cls):
        tp = cm[i, i]
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    return {
        "accuracy": round(accuracy_score(yt, yp), 4),
        "precision_macro": round(float(np.mean(precisions)), 4),
        "recall_macro": round(float(np.mean(recalls)), 4),
        "f1_macro": round(float(np.mean(f1s)), 4),
        "labels": labels,
        "confusion_matrix": cm.tolist(),
    }


def regression_metrics(y_true: np.ndarray | list[float], y_pred: np.ndarray | list[float]) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yt - yp
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return {
        "mse": round(mse, 4),
        "rmse": round(float(np.sqrt(mse)), 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
    }


def compute_learning_curve(
    fit_predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    fractions: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 1.0),
) -> list[dict[str, Any]]:
    """Measure train and test accuracy across increasing training sample fractions."""
    rows: list[dict[str, Any]] = []
    n = len(X_train)
    for frac in fractions:
        m = max(10, int(n * frac))
        sub_x, sub_y = X_train[:m], y_train[:m]
        pred_tr = fit_predict_fn(sub_x, sub_y, sub_x)
        pred_te = fit_predict_fn(sub_x, sub_y, X_test)
        rows.append(
            {
                "train_size": m,
                "train_acc": round(accuracy_score(sub_y, pred_tr), 4),
                "test_acc": round(accuracy_score(y_test, pred_te), 4),
            }
        )
    return rows
