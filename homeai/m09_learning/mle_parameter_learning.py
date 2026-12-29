"""
Module IX (General Model of Learning Agents) - Statistical Learning with Complete Data (MLE/Laplace).

Implements:
  (a) Syllabus Module IX: Statistical Learning with Complete Data (Maximum Likelihood Estimation
      of Bayesian Network CPTs and Laplace / Dirichlet Bayesian smoothing).
  (b) Plain idea: When every variable in a Bayesian network is observed in training logs, the
      MLE probability P(X=x | Parents=pa) is simply the empirical frequency count(x, pa) / count(pa).
      Adding pseudocount alpha (Laplace smoothing / Beta prior) prevents zero probabilities on rare combinations.
  (c) Complexity: O(N * |V|) single pass over N training rows.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd

from homeai.m08_uncertainty.bayes_net import BayesNet


def learn_bn_parameters_mle(
    template_bn: BayesNet,
    df: pd.DataFrame,
    *,
    laplace_alpha: float = 1.0,
) -> BayesNet:
    """Learn all CPT parameters of `template_bn` from complete data in `df`."""
    learned = BayesNet()
    for name in template_bn.topo_order:
        orig = template_bn.nodes[name]
        states = list(orig.states)
        parents = list(orig.parents)
        parent_states = {p: list(template_bn.nodes[p].states) for p in parents}
        combos = (
            list(itertools.product(*(parent_states[p] for p in parents)))
            if parents
            else [()]
        )

        # Count occurrences in df
        cpt_dict: dict[tuple[Any, ...], dict[Any, float]] = {}
        if name not in df.columns or any(p not in df.columns for p in parents):
            # Fallback to original CPT if dataframe lacks columns
            for combo in combos:
                r = orig.cpt.row_index[combo]
                cpt_dict[combo] = {s: float(orig.cpt.matrix[r, i]) for i, s in enumerate(states)}
        else:
            for combo in combos:
                if parents:
                    mask = np.ones(len(df), dtype=bool)
                    for p, pv in zip(parents, combo):
                        mask &= (df[p].values == pv)
                    sub = df[name].values[mask]
                else:
                    sub = df[name].values
                counts = {s: float(np.sum(sub == s)) + laplace_alpha for s in states}
                tot = sum(counts.values())
                cpt_dict[combo] = {s: c / tot for s, c in counts.items()}

        learned.add_node(name=name, states=states, parents=parents, cpt_table=cpt_dict)
    return learned


def prepare_occupancy_bn_dataframe(sensors_df: pd.DataFrame) -> pd.DataFrame:
    """Map raw `sensors_log.csv` columns into the discrete schema of `build_occupancy_network()`."""
    hours = sensors_df["hour"].values
    tod = np.where(
        (hours >= 22) | (hours < 6), "night",
        np.where(hours < 9, "morning", np.where(hours < 18, "workday", "evening")),
    )
    day_type = np.where(sensors_df["is_weekend"].values == 1, "weekend", "weekday")
    occupied = sensors_df["true_occupied"].values == 1
    motion = sensors_df["motion"].values == 1
    power_use = np.where(sensors_df["power_watts"].values > 400.0, "high", "low")
    phone_wifi = sensors_df["wifi_phones"].values > 0
    door_contact = np.where(sensors_df["door_open"].values == 1, "opened", "closed")
    healthy = np.ones(len(sensors_df), dtype=bool)

    return pd.DataFrame(
        {
            "TimeOfDay": tod,
            "DayType": day_type,
            "Occupied": occupied,
            "MotionSensorHealthy": healthy,
            "Motion": motion,
            "DoorContact": door_contact,
            "PowerUse": power_use,
            "PhoneWiFi": phone_wifi,
        }
    )


def cpt_kl_divergence(bn_true: BayesNet, bn_learned: BayesNet, node_name: str = "Occupied") -> float:
    """Compute average KL divergence D_KL(P_true || P_learned) across rows of `node_name`'s CPT."""
    p = bn_true.nodes[node_name].cpt.matrix
    q = np.clip(bn_learned.nodes[node_name].cpt.matrix, 1e-12, 1.0)
    kl_rows = np.sum(p * np.log(np.clip(p, 1e-12, 1.0) / q), axis=1)
    return float(np.mean(kl_rows))
