"""
Module VIII (Uncertainty in AI) - Gibbs Sampling (MCMC) & Convergence Comparison.

Implements:
  (a) Syllabus Module VIII: Approximate Inference via Gibbs Sampling (Markov Chain Monte Carlo)
      and sample-count convergence comparison against exact Variable Elimination.
  (b) Plain idea: Gibbs sampling initializes all non-evidence variables randomly and repeatedly
      resamples each non-evidence variable X_i conditioned on its Markov blanket P(X_i | mb(X_i)).
      After a burn-in period, empirical visit frequencies converge to the exact posterior P(Q | e).
  (c) Complexity: O(N * |non_evidence|) with fast local Markov-blanket evaluations.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from homeai.m08_uncertainty.bayes_net import BayesNet
from homeai.m08_uncertainty.sampling import _sample_categorical, likelihood_weighting_ask, rejection_sampling_ask
from homeai.m08_uncertainty.variable_elimination import variable_elimination_ask


def gibbs_ask(
    bn: BayesNet,
    query_var: str,
    evidence: dict[str, Any],
    n_samples: int = 5000,
    burn_in: int = 500,
    seed: int = 42,
) -> dict[Any, float]:
    """AIMA GIBBS-ASK (MCMC) using Markov blanket conditional sampling."""
    if query_var in evidence:
        return {s: (1.0 if s == evidence[query_var] else 0.0) for s in bn.nodes[query_var].states}

    rng = np.random.default_rng(seed)
    non_evidence = [v for v in bn.topo_order if v not in evidence]
    state: dict[str, Any] = dict(evidence)
    for v in non_evidence:
        sts = bn.nodes[v].states
        state[v] = sts[int(rng.integers(0, len(sts)))]

    counts = {s: 0.0 for s in bn.nodes[query_var].states}
    total_iters = burn_in + n_samples

    # Precompute children lists per variable
    children_map = {v: [bn.nodes[ch] for ch in bn.nodes[v].children] for v in non_evidence}

    for step in range(total_iters):
        for var in non_evidence:
            node = bn.nodes[var]
            parent_key = tuple(state[p] for p in node.parents)
            p_row = node.cpt.row_index[parent_key]
            # Unnormalized P(var = s | mb(var)) proportional to P(var=s | parents) * prod_{ch} P(ch | parents(ch))
            probs = np.array(node.cpt.matrix[p_row], dtype=float)
            orig_val = state[var]
            for s_idx, s_val in enumerate(node.states):
                state[var] = s_val
                for ch_node in children_map[var]:
                    ch_key = tuple(state[p] for p in ch_node.parents)
                    ch_r = ch_node.cpt.row_index[ch_key]
                    ch_c = ch_node.cpt.state_index[state[ch_node.name]]
                    probs[s_idx] *= float(ch_node.cpt.matrix[ch_r, ch_c])
            total_p = float(probs.sum())
            if total_p <= 0.0:
                probs[:] = 1.0 / len(probs)
            else:
                probs /= total_p
            chosen_idx = _sample_categorical(probs, rng)
            state[var] = node.states[chosen_idx]

        if step >= burn_in:
            counts[state[query_var]] += 1.0

    return {s: c / n_samples for s, c in counts.items()}


def compare_approximate_vs_exact(
    bn: BayesNet,
    query_var: str,
    evidence: dict[str, Any],
    sample_sizes: tuple[int, ...] = (100, 500, 2000, 10000),
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compare Rejection Sampling, Likelihood Weighting, and Gibbs Sampling error vs exact VE."""
    exact = variable_elimination_ask(bn, query_var, evidence)
    target_state = bn.nodes[query_var].states[0]
    rows: list[dict[str, Any]] = []

    for n in sample_sizes:
        rej = rejection_sampling_ask(bn, query_var, evidence, n_samples=n, seed=seed)
        lw = likelihood_weighting_ask(bn, query_var, evidence, n_samples=n, seed=seed)
        gib = gibbs_ask(bn, query_var, evidence, n_samples=n, burn_in=min(400, n // 4), seed=seed)
        for name, est in [("Rejection Sampling", rej), ("Likelihood Weighting", lw), ("Gibbs (MCMC)", gib)]:
            mae = float(np.mean([abs(est[s] - exact[s]) for s in exact]))
            rows.append(
                {
                    "Method": name,
                    "Samples": n,
                    f"Est P({query_var}={target_state})": round(est[target_state], 4),
                    f"Exact P({query_var}={target_state})": round(exact[target_state], 4),
                    "MAE": round(mae, 5),
                }
            )
    return rows
