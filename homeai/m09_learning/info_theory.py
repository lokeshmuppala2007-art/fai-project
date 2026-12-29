"""
Module IX (General Model of Learning Agents) - Information Theory (Entropy, IG, Gain Ratio).

Implements:
  (a) Syllabus Module IX: Using Information Theory (Shannon entropy, conditional entropy,
      information gain, split information, and gain ratio).
  (b) Plain idea: Entropy H(Y) measures uncertainty (bits) in a target distribution—0 when
      pure, 1.0 bit for a 50/50 Boolean split. Decision trees select the attribute whose
      Information Gain IG(Y; A) = H(Y) - H(Y | A) reduces uncertainty the most, or Gain Ratio
      to avoid favoring high-cardinality ID attributes.
  (c) Complexity: O(N) over N samples for discrete attribute entropy calculations.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def binary_entropy(p: float) -> float:
    """B(p) = -p log2(p) - (1-p) log2(1-p) for p in [0, 1]."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p))


def entropy(labels: np.ndarray | list[Any]) -> float:
    """Compute Shannon entropy H(Y) in bits."""
    arr = np.asarray(labels)
    n = len(arr)
    if n == 0:
        return 0.0
    _, counts = np.unique(arr, return_counts=True)
    probs = counts / n
    return float(-np.sum(probs * np.log2(np.maximum(probs, 1e-15))))


def conditional_entropy(feature_col: np.ndarray | list[Any], target_col: np.ndarray | list[Any]) -> float:
    """Compute H(Y | X) = sum_x P(X=x) * H(Y | X=x)."""
    x = np.asarray(feature_col)
    y = np.asarray(target_col)
    n = len(y)
    if n == 0:
        return 0.0
    vals, counts = np.unique(x, return_counts=True)
    h_cond = 0.0
    for val, cnt in zip(vals, counts):
        mask = x == val
        h_cond += (cnt / n) * entropy(y[mask])
    return float(h_cond)


def information_gain(feature_col: np.ndarray | list[Any], target_col: np.ndarray | list[Any]) -> float:
    """IG(Y; X) = H(Y) - H(Y | X)."""
    return max(0.0, entropy(target_col) - conditional_entropy(feature_col, target_col))


def split_information(feature_col: np.ndarray | list[Any]) -> float:
    """SplitInfo(X) = H(X) used to penalize many-valued attributes in C4.5 Gain Ratio."""
    return entropy(feature_col)


def gain_ratio(feature_col: np.ndarray | list[Any], target_col: np.ndarray | list[Any]) -> float:
    """GainRatio(Y; X) = IG(Y; X) / SplitInfo(X)."""
    ig = information_gain(feature_col, target_col)
    si = split_information(feature_col)
    return float(ig / si) if si > 1e-12 else 0.0


def worked_entropy_example() -> dict[str, Any]:
    """Step-by-step classroom example: predicting LightOn from Motion & Lux."""
    motion = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 0])
    dark = np.array([1, 1, 0, 1, 1, 0, 0, 1, 1, 0])
    light_on = np.array([1, 1, 0, 1, 0, 0, 0, 0, 1, 0])

    h_y = entropy(light_on)
    ig_motion = information_gain(motion, light_on)
    ig_dark = information_gain(dark, light_on)
    gr_motion = gain_ratio(motion, light_on)
    gr_dark = gain_ratio(dark, light_on)
    return {
        "H(LightOn)": round(h_y, 4),
        "IG(Motion)": round(ig_motion, 4),
        "IG(Dark)": round(ig_dark, 4),
        "GainRatio(Motion)": round(gr_motion, 4),
        "GainRatio(Dark)": round(gr_dark, 4),
        "BestRootSplit": "Motion" if ig_motion >= ig_dark else "Dark",
    }
