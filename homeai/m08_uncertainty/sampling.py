"""
Module VIII (Uncertainty in AI) - Approximate Inference: Prior, Rejection & Likelihood Weighting.

Implements:
  (a) Syllabus Module VIII: Approximate Inference in Bayesian Networks (Prior Sampling,
      Rejection Sampling, and Likelihood Weighting).
  (b) Plain idea: When exact inference becomes intractable, stochastic simulation estimates
      P(X | e) by drawing random samples in topological order. Prior/rejection sampling draw
      from the unconditional joint (discarding mismatches with e), while likelihood weighting
      clamps evidence variables and weights each sample by Prod P(e_i | Parents(e_i)).
  (c) Complexity: O(N * |V|) for N samples; variance drops as O(1 / sqrt(N)).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from homeai.m08_uncertainty.bayes_net import BayesNet


def _sample_categorical(probs: np.ndarray, rng: np.random.Generator) -> int:
    u = float(rng.random())
    cdf = 0.0
    for i, p in enumerate(probs):
        cdf += float(p)
        if u <= cdf:
            return i
    return len(probs) - 1


def prior_sample(bn: BayesNet, rng: np.random.Generator) -> dict[str, Any]:
    """AIMA PRIOR-SAMPLE: sample every variable in topological order."""
    event: dict[str, Any] = {}
    for name in bn.topo_order:
        node = bn.nodes[name]
        key = tuple(event[p] for p in node.parents)
        r = node.cpt.row_index[key]
        idx = _sample_categorical(node.cpt.matrix[r], rng)
        event[name] = node.states[idx]
    return event


def prior_sampling_ask(
    bn: BayesNet,
    query_var: str,
    n_samples: int = 5000,
    seed: int = 42,
) -> dict[Any, float]:
    """Estimate marginal P(query_var) via Prior Sampling."""
    rng = np.random.default_rng(seed)
    counts = {s: 0.0 for s in bn.nodes[query_var].states}
    for _ in range(n_samples):
        ev = prior_sample(bn, rng)
        counts[ev[query_var]] += 1.0
    return {s: c / n_samples for s, c in counts.items()}


def rejection_sampling_ask(
    bn: BayesNet,
    query_var: str,
    evidence: dict[str, Any],
    n_samples: int = 5000,
    seed: int = 42,
) -> dict[Any, float]:
    """AIMA REJECTION-SAMPLING: sample from prior and keep samples consistent with `evidence`."""
    if query_var in evidence:
        return {s: (1.0 if s == evidence[query_var] else 0.0) for s in bn.nodes[query_var].states}
    rng = np.random.default_rng(seed)
    counts = {s: 0.0 for s in bn.nodes[query_var].states}
    accepted = 0
    for _ in range(n_samples):
        ev = prior_sample(bn, rng)
        if all(ev[k] == v for k, v in evidence.items()):
            counts[ev[query_var]] += 1.0
            accepted += 1
    if accepted == 0:
        u = 1.0 / len(counts)
        return {s: u for s in counts}
    return {s: c / accepted for s, c in counts.items()}


def likelihood_weighting_ask(
    bn: BayesNet,
    query_var: str,
    evidence: dict[str, Any],
    n_samples: int = 5000,
    seed: int = 42,
) -> dict[Any, float]:
    """AIMA LIKELIHOOD-WEIGHTING: clamp evidence and weight samples by evidence likelihood."""
    if query_var in evidence:
        return {s: (1.0 if s == evidence[query_var] else 0.0) for s in bn.nodes[query_var].states}
    rng = np.random.default_rng(seed)
    weights = {s: 0.0 for s in bn.nodes[query_var].states}

    # Pre-bind node references for fast sampling loop
    nodes_seq = [bn.nodes[name] for name in bn.topo_order]

    for _ in range(n_samples):
        event: dict[str, Any] = {}
        w = 1.0
        for node in nodes_seq:
            key = tuple(event[p] for p in node.parents)
            r = node.cpt.row_index[key]
            if node.name in evidence:
                val = evidence[node.name]
                event[node.name] = val
                w *= float(node.cpt.matrix[r, node.cpt.state_index[val]])
            else:
                idx = _sample_categorical(node.cpt.matrix[r], rng)
                event[node.name] = node.states[idx]
        weights[event[query_var]] += w

    total_w = sum(weights.values())
    if total_w <= 0.0:
        u = 1.0 / len(weights)
        return {s: u for s in weights}
    return {s: w / total_w for s, w in weights.items()}
