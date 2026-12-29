"""Module IX - General Model of Learning Agents (ML & Reinforcement Learning)."""

from homeai.m09_learning.decision_tree import DTNode, DecisionTreeClassifier
from homeai.m09_learning.em_gmm import GaussianMixtureEM, HiddenNaiveBayesEM
from homeai.m09_learning.evaluation import (
    accuracy_score,
    classification_metrics,
    compute_learning_curve,
    k_fold_indices,
    regression_metrics,
    train_val_test_split,
)
from homeai.m09_learning.info_theory import (
    binary_entropy,
    conditional_entropy,
    entropy,
    gain_ratio,
    information_gain,
    split_information,
    worked_entropy_example,
)
from homeai.m09_learning.knn import (
    KNNClassifier,
    LocallyWeightedRegressor,
    compare_classifiers,
    select_best_k_cv,
)
from homeai.m09_learning.learning_agent import ARTIFACTS_DIR, HomeMindLearningSuite
from homeai.m09_learning.linear_regression import LinearRegressionScratch
from homeai.m09_learning.mdp import TabularMDP, value_iteration
from homeai.m09_learning.mle_parameter_learning import (
    cpt_kl_divergence,
    learn_bn_parameters_mle,
    prepare_occupancy_bn_dataframe,
)
from homeai.m09_learning.naive_bayes import MixedNaiveBayesClassifier
from homeai.m09_learning.pruning import chi_square_prune, reduced_error_prune
from homeai.m09_learning.q_learning import QLearningAgent
from homeai.m09_learning.sarsa import SARSAAgent
from homeai.m09_learning.thermostat_env import (
    ThermostatEnv,
    baseline_always_on,
    baseline_fixed_schedule,
    baseline_reflex_rule,
    evaluate_thermostat_policy,
)

__all__ = [
    "ARTIFACTS_DIR",
    "DTNode",
    "DecisionTreeClassifier",
    "GaussianMixtureEM",
    "HiddenNaiveBayesEM",
    "HomeMindLearningSuite",
    "KNNClassifier",
    "LinearRegressionScratch",
    "LocallyWeightedRegressor",
    "MixedNaiveBayesClassifier",
    "QLearningAgent",
    "SARSAAgent",
    "TabularMDP",
    "ThermostatEnv",
    "accuracy_score",
    "baseline_always_on",
    "baseline_fixed_schedule",
    "baseline_reflex_rule",
    "binary_entropy",
    "chi_square_prune",
    "classification_metrics",
    "compare_classifiers",
    "compute_learning_curve",
    "conditional_entropy",
    "cpt_kl_divergence",
    "entropy",
    "evaluate_thermostat_policy",
    "gain_ratio",
    "information_gain",
    "k_fold_indices",
    "learn_bn_parameters_mle",
    "prepare_occupancy_bn_dataframe",
    "reduced_error_prune",
    "regression_metrics",
    "select_best_k_cv",
    "split_information",
    "train_val_test_split",
    "value_iteration",
    "worked_entropy_example",
]
