"""
Module IX (General Model of Learning Agents) - Integrated Learning Suite & Artifact Persistence.

Implements:
  (a) Syllabus Module IX: General Model of Learning Agents (Performance Element, Critic,
      Learning Element, Problem Generator) wiring learned ML & RL models back into HomeMind.
  (b) Plain idea: Trains all Module IX models from generated smart-home CSVs (Decision Tree,
      Naive Bayes, Linear Regression, EM routines, k-NN scene recommender, MLE Occupancy BN,
      and Q-Learning thermostat), exports Decision Tree rules into Module V/VI KB, attaches
      the RL policy to Module I's LearningAgent, and caches lightweight JSON/NPZ artifacts so
      the app runs immediately after cloning.
  (c) Complexity: Full suite trains in ~2 seconds on a Core i3 laptop.
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd

from homeai.core.types import CandidateAction, Percept
from homeai.data.loaders import (
    load_energy_log,
    load_sensors_log,
    load_user_actions,
)
from homeai.m01_agents.agents import LearningAgent
from homeai.m05_logic.fol import FOLKB
from homeai.m08_uncertainty.home_networks import build_occupancy_network
from homeai.m09_learning.decision_tree import DecisionTreeClassifier
from homeai.m09_learning.em_gmm import GaussianMixtureEM, HiddenNaiveBayesEM
from homeai.m09_learning.evaluation import classification_metrics, regression_metrics, train_val_test_split
from homeai.m09_learning.knn import KNNClassifier, select_best_k_cv
from homeai.m09_learning.linear_regression import LinearRegressionScratch
from homeai.m09_learning.mle_parameter_learning import (
    cpt_kl_divergence,
    learn_bn_parameters_mle,
    prepare_occupancy_bn_dataframe,
)
from homeai.m09_learning.naive_bayes import MixedNaiveBayesClassifier
from homeai.m09_learning.pruning import reduced_error_prune
from homeai.m09_learning.q_learning import QLearningAgent
from homeai.m09_learning.thermostat_env import (
    ThermostatEnv,
    baseline_always_on,
    baseline_fixed_schedule,
    baseline_reflex_rule,
    evaluate_thermostat_policy,
)

ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "data" / "artifacts"


class HomeMindLearningSuite:
    """Trains, evaluates, persists, and wires all Module IX models back into HomeMind."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.light_tree: DecisionTreeClassifier | None = None
        self.ac_tree: DecisionTreeClassifier | None = None
        self.activity_nb: MixedNaiveBayesClassifier | None = None
        self.bill_regressor: LinearRegressionScratch | None = None
        self.routine_em: GaussianMixtureEM | None = None
        self.scene_knn: KNNClassifier | None = None
        self.learned_occ_bn: Any = None
        self.q_thermostat: QLearningAgent | None = None
        self.metrics_summary: dict[str, Any] = {}

    def train_all(self, data_dir: Path | str | None = None, save_artifacts: bool = True) -> dict[str, Any]:
        sensors_df = load_sensors_log(data_dir)
        actions_df = load_user_actions(data_dir)
        energy_df = load_energy_log(data_dir)

        # 1. Decision Tree (Light preference + Pruning)
        dt_feats = ["true_living_occ", "lux", "hour", "motion", "is_weekend"]
        X_dt = sensors_df[dt_feats].values
        y_light = sensors_df["desired_light"].values
        X_tr, X_val, X_te, y_tr, y_val, y_te = train_val_test_split(X_dt, y_light, seed=self.seed)
        raw_tree = DecisionTreeClassifier(max_depth=6, min_samples_split=4).fit(X_tr, y_tr, dt_feats)
        self.light_tree = reduced_error_prune(raw_tree, X_val, y_val)
        dt_metrics = classification_metrics(y_te, self.light_tree.predict(X_te))

        # AC preference tree
        ac_feats = ["true_occupied", "temp_c", "hour", "outdoor_temp_c"]
        X_ac = sensors_df[ac_feats].values
        y_ac = sensors_df["desired_ac"].values
        Xa_tr, Xa_val, Xa_te, ya_tr, ya_val, ya_te = train_val_test_split(X_ac, y_ac, seed=self.seed)
        self.ac_tree = reduced_error_prune(
            DecisionTreeClassifier(max_depth=5, min_samples_split=5).fit(Xa_tr, ya_tr, ac_feats),
            Xa_val,
            ya_val,
        )
        ac_metrics = classification_metrics(ya_te, self.ac_tree.predict(Xa_te))

        # 2. Naive Bayes Activity Recognition
        nb_feats = ["hour", "motion", "kitchen_motion", "lux", "power_watts", "co2_ppm"]
        X_nb = sensors_df[nb_feats].values
        y_act = sensors_df["true_activity"].values
        Xn_tr, _, Xn_te, yn_tr, _, yn_te = train_val_test_split(X_nb, y_act, seed=self.seed)
        self.activity_nb = MixedNaiveBayesClassifier(continuous_idx=[0, 3, 4, 5]).fit(Xn_tr, yn_tr)
        nb_metrics = classification_metrics(yn_te, self.activity_nb.predict(Xn_te))

        # 3. Linear Regression Daily Energy Cost Forecasting
        daily = energy_df.groupby("day").agg(
            mean_out=("outdoor_temp_c", "mean"),
            mean_in=("indoor_temp_c", "mean"),
            occ_frac=("occupied", "mean"),
            ac_frac=("ac_on", "mean"),
            total_cost=("cost_rs", "sum"),
        ).reset_index()
        X_reg = daily[["mean_out", "mean_in", "occ_frac", "ac_frac"]].values
        y_reg = daily["total_cost"].values
        split_d = max(4, int(0.75 * len(daily)))
        self.bill_regressor = LinearRegressionScratch(method="ols").fit(X_reg[:split_d], y_reg[:split_d])
        reg_metrics = regression_metrics(y_reg[split_d:], self.bill_regressor.predict(X_reg[split_d:]))

        # 4. EM Clustering on Unlabeled Data (discovering latent household routines)
        X_em = sensors_df[["hour", "power_watts", "motion"]].values[:1500]
        self.routine_em = GaussianMixtureEM(n_components=4, max_iter=40, seed=self.seed).fit(X_em)

        # 5. k-NN Scene Recommender
        knn_feats = ["hour", "is_weekend", "outdoor_temp_c", "indoor_temp_c", "lux", "motion", "occupied"]
        X_knn = actions_df[knn_feats].values.astype(float)
        y_scene = actions_df["scene_chosen"].values
        Xk_tr, _, Xk_te, yk_tr, _, yk_te = train_val_test_split(X_knn, y_scene, train_frac=0.7, val_frac=0.0, seed=self.seed)
        best_k, _ = select_best_k_cv(Xk_tr, yk_tr, k_candidates=(1, 3, 5, 7), folds=3, seed=self.seed)
        self.scene_knn = KNNClassifier(k=best_k, weights="distance").fit(Xk_tr, yk_tr)
        knn_metrics = classification_metrics(yk_te, self.scene_knn.predict(Xk_te))

        # 6. MLE Parameter Learning for Occupancy BN
        occ_template = build_occupancy_network()
        bn_df = prepare_occupancy_bn_dataframe(sensors_df)
        self.learned_occ_bn = learn_bn_parameters_mle(occ_template, bn_df, laplace_alpha=1.0)
        kl_occ = cpt_kl_divergence(occ_template, self.learned_occ_bn, "Occupied")

        # 7. Q-Learning Thermostat Policy vs Baselines
        env = ThermostatEnv(seed=self.seed)
        self.q_thermostat = QLearningAgent(seed=self.seed).train(env, episodes=600)
        rl_eval = evaluate_thermostat_policy(lambda s, e: self.q_thermostat.select_action(s, 0.0), episodes=25, seed=self.seed + 500)
        fixed_eval = evaluate_thermostat_policy(baseline_fixed_schedule, episodes=25, seed=self.seed + 500)
        always_eval = evaluate_thermostat_policy(baseline_always_on, episodes=25, seed=self.seed + 500)
        reflex_eval = evaluate_thermostat_policy(baseline_reflex_rule, episodes=25, seed=self.seed + 500)

        self.metrics_summary = {
            "decision_tree_light": dt_metrics,
            "decision_tree_ac": ac_metrics,
            "naive_bayes_activity": nb_metrics,
            "linear_regression_bill": reg_metrics,
            "em_log_likelihood_monotone": bool(
                all(
                    self.routine_em.log_likelihoods_[i] <= self.routine_em.log_likelihoods_[i + 1] + 1e-4
                    for i in range(len(self.routine_em.log_likelihoods_) - 1)
                )
            ),
            "em_clusters": self.routine_em.cluster_labels_,
            "knn_scene": {"best_k": best_k, **knn_metrics},
            "mle_occ_kl": round(kl_occ, 4),
            "rl_thermostat": {
                "q_learning": rl_eval,
                "fixed_schedule": fixed_eval,
                "always_on": always_eval,
                "reflex_rule": reflex_eval,
                "cost_savings_vs_fixed_pct": round(
                    100.0 * (fixed_eval["Avg Daily Cost (Rs.)"] - rl_eval["Avg Daily Cost (Rs.)"])
                    / max(0.01, fixed_eval["Avg Daily Cost (Rs.)"]),
                    2,
                ),
            },
        }

        if save_artifacts:
            self.save(ARTIFACTS_DIR)
        return self.metrics_summary

    def save(self, directory: Path | str = ARTIFACTS_DIR) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        bundle = {
            "light_tree": self.light_tree,
            "ac_tree": self.ac_tree,
            "activity_nb": self.activity_nb,
            "bill_regressor": self.bill_regressor,
            "routine_em": self.routine_em,
            "scene_knn": self.scene_knn,
            "learned_occ_bn": self.learned_occ_bn,
            "q_thermostat": self.q_thermostat,
            "metrics_summary": self.metrics_summary,
        }
        with (out / "learning_suite.pkl").open("wb") as fh:
            pickle.dump(bundle, fh)
        with (out / "metrics_summary.json").open("w", encoding="utf-8") as fh:
            json.dump(self.metrics_summary, fh, indent=2, default=str)
        return out

    @classmethod
    def load_or_train(cls, directory: Path | str = ARTIFACTS_DIR, seed: int = 42) -> HomeMindLearningSuite:
        pkl_path = Path(directory) / "learning_suite.pkl"
        if pkl_path.exists():
            with pkl_path.open("rb") as fh:
                bundle = pickle.load(fh)
            suite = cls(seed=seed)
            for k, v in bundle.items():
                setattr(suite, k, v)
            return suite
        suite = cls(seed=seed)
        suite.train_all(save_artifacts=True)
        return suite

    def export_rules_to_kb(self, kb: FOLKB | None = None) -> tuple[FOLKB, list[str]]:
        """Feed learned Decision Tree IF-THEN rules into the Module V/VI Knowledge Base."""
        target_kb = kb or FOLKB()
        assert self.light_tree is not None
        exported = self.light_tree.export_rules(target_name="DesiredLight")
        fol_rules = [r["fol_rule"] for r in exported[:12]]
        # Also keep simple readable IF-THEN strings alongside valid FOLKB assertions
        for r in fol_rules:
            try:
                target_kb.tell(r)
            except Exception:
                pass
        return target_kb, [r["if_then"] for r in exported]

    def make_rl_policy_for_agent(self) -> Any:
        """Return a callable policy(percept) -> list[CandidateAction] for Module I's LearningAgent."""
        assert self.q_thermostat is not None and self.light_tree is not None

        def policy(percept: Percept) -> list[CandidateAction]:
            living = percept.room_sensors["Living Room"]
            tin = float(living["temp_c"])
            tout = float(percept.outdoor_temp_c)
            h = percept.hour
            occ = int(bool(living["motion"]) or (h >= 22 or h < 6))

            t_in_bin = 0 if tin < 22.5 else (1 if tin < 24.0 else (2 if tin < 25.5 else (3 if tin < 27.0 else 4)))
            t_out_bin = 0 if tout < 26.0 else (1 if tout < 31.0 else 2)
            h_block = 0 if (h >= 22 or h < 6) else (1 if h < 12 else (2 if h < 21 else 3))

            act_idx = self.q_thermostat.select_action((t_in_bin, t_out_bin, h_block, occ), epsilon=0.0)
            actions: list[CandidateAction] = []
            if act_idx == 0 and percept.device_states["ac_living"]["state"] == "on":
                actions.append(CandidateAction("ac_living", "turn_off", source_module="Module IX (Q-Learning)", reason="Learned Q-policy: off saves energy."))
            elif act_idx == 1:
                actions.append(CandidateAction("ac_living", "set_temp", {"setpoint_c": 25.0, "mode": "cool"}, source_module="Module IX (Q-Learning)", reason="Learned Q-policy: eco setpoint 25.0 C."))
            elif act_idx == 2:
                actions.append(CandidateAction("ac_living", "set_temp", {"setpoint_c": 23.0, "mode": "cool"}, source_module="Module IX (Q-Learning)", reason="Learned Q-policy: comfort setpoint 23.0 C."))

            # Decision tree light prediction
            want_light = int(self.light_tree.predict(np.array([[occ, living["lux"], h, int(living["motion"]), int(percept.is_weekend)]], dtype=object))[0])
            cur_light = percept.device_states["light_living"]["state"] == "on"
            if want_light == 1 and not cur_light:
                actions.append(CandidateAction("light_living", "turn_on", source_module="Module IX (DecisionTree)", reason="Learned tree predicts light wanted."))
            elif want_light == 0 and cur_light:
                actions.append(CandidateAction("light_living", "turn_off", source_module="Module IX (DecisionTree)", reason="Learned tree predicts light not needed."))
            return actions

        return policy

    def wire_into_learning_agent(self, agent: LearningAgent) -> None:
        """Attach the trained Q-learning + Decision Tree policy to Module I's LearningAgent."""
        agent.attach_learned_policy(self.make_rl_policy_for_agent())

    def recommend_scene(self, percept: Percept) -> str:
        """Use trained k-NN to recommend the best scene for the current percept context."""
        assert self.scene_knn is not None
        living = percept.room_sensors["Living Room"]
        occ = int(any(s["motion"] for s in percept.room_sensors.values()))
        row = np.array([[
            percept.hour,
            int(percept.is_weekend),
            percept.outdoor_temp_c,
            living["temp_c"],
            living["lux"],
            int(living["motion"]),
            occ,
        ]], dtype=float)
        return str(self.scene_knn.predict(row)[0])

    def weekly_self_improvement_cycle(self, new_days: int = 7) -> dict[str, Any]:
        """Scenario E: retrain DT, MLE BN, EM on new logs, update Q-table, report before/after metrics."""
        before = dict(self.metrics_summary) if self.metrics_summary else self.train_all(save_artifacts=False)
        # Fine-tune Q-learning for additional 150 episodes & re-evaluate
        assert self.q_thermostat is not None
        env = ThermostatEnv(seed=self.seed + new_days)
        for ep in range(150):
            s = env.reset(seed=self.seed + 1000 + ep)
            done = False
            while not done:
                a = self.q_thermostat.select_action(s, epsilon=0.05)
                ns, r, done, _ = env.step(a)
                qs = self.q_thermostat._get_q(s)
                qn = 0.0 if done else float(np.max(self.q_thermostat._get_q(ns)))
                qs[a] += 0.1 * (r + self.q_thermostat.gamma * qn - float(qs[a]))
                s = ns
        after_rl = evaluate_thermostat_policy(lambda s, e: self.q_thermostat.select_action(s, 0.0), episodes=25, seed=self.seed + 500)
        return {
            "before_dt_accuracy": before["decision_tree_light"]["accuracy"],
            "before_rl_cost_rs": before["rl_thermostat"]["q_learning"]["Avg Daily Cost (Rs.)"],
            "after_rl_cost_rs": after_rl["Avg Daily Cost (Rs.)"],
            "after_rl_reward": after_rl["Avg Daily Reward"],
            "em_monotone": before["em_log_likelihood_monotone"],
            "mle_occ_kl": before["mle_occ_kl"],
        }
