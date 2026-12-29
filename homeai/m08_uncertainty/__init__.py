"""Module VIII - Uncertainty in AI (Bayesian Networks, Exact & Approximate Inference, EU)."""

from homeai.m08_uncertainty.bayes_net import BayesNet, BayesNode, render_bayes_net_figure
from homeai.m08_uncertainty.cpt import CPT
from homeai.m08_uncertainty.d_separation import is_d_separated, is_numerically_independent
from homeai.m08_uncertainty.decision_utility import (
    decide_hazard_escalation,
    decide_preheat,
    diagnose_motion_sensor_fault,
    value_of_information_ask_user,
)
from homeai.m08_uncertainty.enumeration import enumeration_ask
from homeai.m08_uncertainty.gibbs import compare_approximate_vs_exact, gibbs_ask
from homeai.m08_uncertainty.home_networks import (
    build_comfort_network,
    build_hazard_network,
    build_occupancy_network,
    evidence_from_percept,
)
from homeai.m08_uncertainty.noisy_or import (
    NoisyORModel,
    deterministic_cpt_dict,
    linear_gaussian_discretized_cpt,
)
from homeai.m08_uncertainty.sampling import (
    likelihood_weighting_ask,
    prior_sample,
    prior_sampling_ask,
    rejection_sampling_ask,
)
from homeai.m08_uncertainty.variable_elimination import Factor, variable_elimination_ask

__all__ = [
    "BayesNet",
    "BayesNode",
    "CPT",
    "Factor",
    "NoisyORModel",
    "build_comfort_network",
    "build_hazard_network",
    "build_occupancy_network",
    "compare_approximate_vs_exact",
    "decide_hazard_escalation",
    "decide_preheat",
    "deterministic_cpt_dict",
    "diagnose_motion_sensor_fault",
    "enumeration_ask",
    "evidence_from_percept",
    "gibbs_ask",
    "is_d_separated",
    "is_numerically_independent",
    "likelihood_weighting_ask",
    "linear_gaussian_discretized_cpt",
    "prior_sample",
    "prior_sampling_ask",
    "rejection_sampling_ask",
    "render_bayes_net_figure",
    "value_of_information_ask_user",
    "variable_elimination_ask",
]
