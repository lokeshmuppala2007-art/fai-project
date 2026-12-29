"""Acceptance and property tests for Module IX: Machine Learning & Reinforcement Learning."""

import numpy as np
from sklearn import metrics as sk_metrics

try:
    from sklearn.tree import DecisionTreeClassifier as SklearnDecisionTree
except ImportError:
    SklearnDecisionTree = None

from homeai.data.loaders import load_sensors_log
from homeai.m01_agents.agents import LearningAgent
from homeai.m08_uncertainty.home_networks import build_occupancy_network
from homeai.m09_learning import (
    DecisionTreeClassifier,
    GaussianMixtureEM,
    HiddenNaiveBayesEM,
    HomeMindLearningSuite,
    KNNClassifier,
    LinearRegressionScratch,
    MixedNaiveBayesClassifier,
    QLearningAgent,
    SARSAAgent,
    TabularMDP,
    ThermostatEnv,
    accuracy_score,
    baseline_fixed_schedule,
    binary_entropy,
    compare_classifiers,
    cpt_kl_divergence,
    evaluate_thermostat_policy,
    learn_bn_parameters_mle,
    prepare_occupancy_bn_dataframe,
    reduced_error_prune,
    regression_metrics,
    train_val_test_split,
    value_iteration,
    worked_entropy_example,
)


def test_info_theory_and_decision_tree_vs_sklearn():
    assert abs(binary_entropy(0.5) - 1.0) < 1e-9
    assert binary_entropy(0.0) == 0.0
    ex = worked_entropy_example()
    assert ex["IG(Motion)"] > 0.2

    df = load_sensors_log()
    feats = ["true_living_occ", "lux", "hour", "motion", "is_weekend"]
    X = df[feats].values
    y = df["desired_light"].values
    X_tr, X_val, X_te, y_tr, y_val, y_te = train_val_test_split(X, y, seed=42)

    scratch_dt = DecisionTreeClassifier(max_depth=5, min_samples_split=5).fit(X_tr, y_tr, feats)
    preds = scratch_dt.predict(X_te)
    acc_scratch = accuracy_score(y_te, preds)
    assert abs(acc_scratch - float(sk_metrics.accuracy_score(y_te, preds))) < 1e-9

    if SklearnDecisionTree is not None:
        sk_dt = SklearnDecisionTree(criterion="entropy", max_depth=5, random_state=42).fit(X_tr, y_tr)
        acc_sk = accuracy_score(y_te, sk_dt.predict(X_te))
        assert abs(acc_scratch - acc_sk) <= 0.04
    assert acc_scratch >= 0.88

    # Missing value robustness + rule export
    X_missing = X_te[:10].copy().astype(object)
    X_missing[0, 1] = None
    preds_m = scratch_dt.predict(X_missing)
    assert len(preds_m) == 10
    rules = scratch_dt.export_rules("DesiredLight")
    assert len(rules) >= 2


def test_post_pruning_improves_noisy_test_accuracy():
    rng = np.random.default_rng(42)
    n = 600
    X = rng.normal(0, 1, size=(n, 6))
    # True rule depends ONLY on feature 0 > 0; features 1..5 are pure noise + 18% label flip noise!
    y_clean = (X[:, 0] > 0.0).astype(int)
    noise_mask = rng.random(n) < 0.18
    y = np.where(noise_mask, 1 - y_clean, y_clean)

    X_tr, X_val, X_te, y_tr, y_val, y_te = train_val_test_split(X, y, train_frac=0.5, val_frac=0.25, seed=42)
    overfit_tree = DecisionTreeClassifier(max_depth=10, min_samples_split=2, min_info_gain=0.0).fit(X_tr, y_tr)
    pruned_tree = reduced_error_prune(overfit_tree, X_val, y_val)

    acc_unpruned = accuracy_score(y_te, overfit_tree.predict(X_te))
    acc_pruned = accuracy_score(y_te, pruned_tree.predict(X_te))
    assert pruned_tree.count_nodes() < overfit_tree.count_nodes()
    assert acc_pruned >= acc_unpruned


def test_em_monotone_likelihood_and_mle_convergence():
    df = load_sensors_log()
    X_em = df[["hour", "power_watts", "motion"]].values[:1200]
    gmm = GaussianMixtureEM(n_components=4, max_iter=35, seed=42).fit(X_em)
    lls = gmm.log_likelihoods_
    assert len(lls) >= 3
    for i in range(len(lls) - 1):
        assert lls[i + 1] >= lls[i] - 1e-5

    # Hidden-variable Naive Bayes EM
    X_bin = df[["motion", "kitchen_motion"]].values[:800].astype(float)
    X_bin = np.column_stack([X_bin, (df["wifi_phones"].values[:800] > 0).astype(float)])
    hnb = HiddenNaiveBayesEM(n_classes=2, max_iter=25, seed=42).fit(X_bin)
    for i in range(len(hnb.log_likelihoods_) - 1):
        assert hnb.log_likelihoods_[i + 1] >= hnb.log_likelihoods_[i] - 1e-5

    # MLE CPT parameter learning convergence toward true generating BN as N grows
    import pandas as pd
    from homeai.m08_uncertainty.sampling import prior_sample

    occ_bn = build_occupancy_network()
    rng_bn = np.random.default_rng(42)
    gen_rows = [prior_sample(occ_bn, rng_bn) for _ in range(3500)]
    gen_df = pd.DataFrame(gen_rows)
    bn_small = learn_bn_parameters_mle(occ_bn, gen_df.iloc[:100], laplace_alpha=1.0)
    bn_large = learn_bn_parameters_mle(occ_bn, gen_df, laplace_alpha=1.0)
    kl_small = cpt_kl_divergence(occ_bn, bn_small, "Occupied")
    kl_large = cpt_kl_divergence(occ_bn, bn_large, "Occupied")
    assert kl_large < kl_small and kl_large < 0.03


def test_naive_bayes_regression_knn_and_model_comparison():
    df = load_sensors_log()
    feats = ["hour", "motion", "kitchen_motion", "lux", "power_watts", "co2_ppm"]
    X = df[feats].values[:1500]
    y = df["true_activity"].values[:1500]
    X_tr, _, X_te, y_tr, _, y_te = train_val_test_split(X, y, train_frac=0.7, val_frac=0.0, seed=42)

    rows = compare_classifiers(X_tr, y_tr, X_te, y_te, feats)
    assert len(rows) == 3
    for r in rows:
        assert r["Accuracy"] >= 0.65

    # Linear Regression OLS vs Gradient Descent
    rng = np.random.default_rng(42)
    Xr = rng.normal(0, 1, size=(200, 3))
    yr = 4.0 * Xr[:, 0] - 2.0 * Xr[:, 1] + 10.0 + rng.normal(0, 0.2, size=200)
    ols = LinearRegressionScratch(method="ols").fit(Xr[:150], yr[:150])
    gd = LinearRegressionScratch(method="gd", lr=0.08, epochs=250).fit(Xr[:150], yr[:150])
    m_ols = regression_metrics(yr[150:], ols.predict(Xr[150:]))
    m_gd = regression_metrics(yr[150:], gd.predict(Xr[150:]))
    assert m_ols["r2"] > 0.95 and m_gd["r2"] > 0.95


def test_rl_thermostat_beats_fixed_schedule_and_suite_integration(sim):
    # Tiny MDP Value Iteration check
    mdp = TabularMDP(
        states=[0, 1],
        actions=["stay", "move"],
        transitions={(0, "stay"): [(1.0, 0)], (0, "move"): [(1.0, 1)], (1, "stay"): [(1.0, 1)], (1, "move"): [(1.0, 0)]},
        rewards={(0, "stay"): 0.0, (0, "move"): 1.0, (1, "stay"): 2.0, (1, "move"): 0.0},
    )
    _, pol = value_iteration(mdp)
    assert pol[0] == "move" and pol[1] == "stay"

    # Q-Learning & SARSA on ThermostatEnv
    env = ThermostatEnv(seed=42)
    ql = QLearningAgent(seed=42).train(env, episodes=600)
    sarsa = SARSAAgent(seed=42).train(env, episodes=600)
    assert len(ql.episode_rewards) == 600 and len(sarsa.episode_rewards) == 600

    rl_res = evaluate_thermostat_policy(lambda s, e: ql.select_action(s, 0.0), episodes=25, seed=500)
    fixed_res = evaluate_thermostat_policy(baseline_fixed_schedule, episodes=25, seed=500)
    assert rl_res["Avg Daily Cost (Rs.)"] < fixed_res["Avg Daily Cost (Rs.)"]
    assert rl_res["Avg Discomfort"] <= 6.0
    assert rl_res["Comfort Hours (/24)"] >= 22.0

    # Full HomeMindLearningSuite train + persist + wire back into LearningAgent
    suite = HomeMindLearningSuite(seed=42)
    summary = suite.train_all(save_artifacts=True)
    assert summary["em_log_likelihood_monotone"] is True
    assert summary["rl_thermostat"]["cost_savings_vs_fixed_pct"] > 0.0

    agent = LearningAgent(seed=42)
    suite.wire_into_learning_agent(agent)
    percept = sim.reset(seed=42)
    acts = agent.act(percept)
    assert isinstance(acts, list)
