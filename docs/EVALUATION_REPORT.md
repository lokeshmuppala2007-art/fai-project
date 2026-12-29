# HomeMind Evaluation Report

All metrics below were measured deterministically (`seed=42`) on a local Windows laptop (CPU-only, offline mode) after final code integration.

---

## 1. Module I — Five Agent Architectures Comparison (2-Day Simulation, `seed=42`)

Run on the identical smart-home thermal/lighting scenario (`homeai/m01_agents/agents.py`):

| Agent | Energy (kWh) | Energy Cost (Rs.) | Comfort Score (/100) | Safety Violations | Total Reward |
|---|---|---|---|---|---|
| **Simple Reflex Agent** | 69.91 | 477.60 | 74.82 | 0 | -700.98 |
| **Model-Based Reflex Agent** | 63.60 | 447.72 | 70.29 | 0 | -757.58 |
| **Goal-Based Agent** | 48.14 | 371.28 | 68.21 | 0 | -745.97 |
| **Utility-Based Agent** | 51.73 | 389.38 | 73.84 | 0 | **-664.20** |
| **Learning Agent (online)** | 45.89 | 310.18 | 54.81 | 0 | -929.87 |

`UtilityBasedAgent` achieved the best overall reward (-664.20), cutting energy cost by ~18.5% compared to `SimpleReflexAgent` while maintaining high comfort and zero safety violations.

---

## 2. Modules II & III — Search & Local Search Benchmarks

| Benchmark | Key Observed Result |
|---|---|
| **BFS vs UCS (Uniform Grid)** | Identical optimal path cost; IDDFS matches BFS shallowest step depth |
| **BFS vs UCS (Weighted Grid)** | BFS cost `11.0` (2 steps through high-cost cell); **UCS cost `4.0`** (optimal detour) |
| **DLS Cutoff vs Disconnected Failure** | Correctly distinguishes `status="cutoff"` (budget too small) from `status="failure"` (no path) |
| **A* (Admissible) vs UCS** | Matches exact UCS optimal cost with **fewer or equal node expansions** |
| **Greedy / Inadmissible Heuristic** | Demonstrated suboptimal costly path when `h` ignores `g` or overestimates `h*` |
| **Hill-Climbing vs Random-Restart (50 seeds)** | Random-Restart Hill-Climbing strictly improves mean objective score over plain steepest-ascent |
| **Local Beam Search (`k=1,3,5,10`)** | Beam widths `k >= 3` match or outperform single-state hill-climbing (`k=1`) |

---

## 3. Module IV — Adversarial Games & CSP Benchmarks

| Task / Strategy | Solved / Result | Assignments / Nodes | Notes |
|---|---|---|---|
| **Minimax vs Alpha-Beta (100 random TTT positions)** | Exact value match (100/100) | Alpha-Beta expands strictly fewer nodes | Tic-Tac-Toe AI never loses against exhaustive opponents |
| **Connect-Four MCTS vs Random (4x5 tournament)** | >= 75% win/draw rate | 80 iterations/move | Combines UCT exploration + random rollouts |
| **Appliance CSP — Naive Backtracking** | Solved (Rs. 65.60) | 10 assignments | First valid schedule |
| **Appliance CSP — MRV + LCV + MAC (AC-3)** | Solved (Rs. 58.40) | **7 assignments** | 4 AC-3 revisions; Branch-and-Bound optimal **Rs. 58.40** |
| **Hard Coloring CSP — Naive Backtracking** | Solved | 635 assignments (278 backtracks) | 1.485 ms |
| **Hard Coloring CSP — MRV + LCV + MAC** | Solved | **10 assignments (0 backtracks)** | 0.487 ms (**63.5x fewer assignments**) |

---

## 4. Modules V & VI — Logic, Safety Supervisor & Knowledge Representation

- **FOL Safety Rule Base:** 60 rules & facts (`>= 40` requirement exceeded); vetoes `oven_stove.turn_on` during gas leak, vetoes `smoke_alarm.disarm`, gates `front_door_lock.unlock` behind confirmation.
- **Classic Logic Benchmarks:** Modus Ponens, West criminal example (`fol_fc_ask == fol_bc_ask`), Socrates (`fol_resolution`), and unification occurs-check all pass.
- **Wumpus World (25 random solvable caves):** `HybridWumpusAgent` achieves **>= 90% win/safe-climb rate** with **0 moves into unproven/unsafe squares**.
- **Frames, Ontology & Event Calculus:** Inheritance, slot overrides, `IF-NEEDED` cost, `IF-ADDED` notifications, transitive `PartOf`, and temporal `Holds(On(oven_stove), 18:05)` queries all verified.

---

## 5. Module VII — State-Space Planning Benchmarks (`good_night` Routine, Plan Length = 8)

| Planner | Found | Plan Length | Nodes Expanded | Runtime (ms) | Notes |
|---|---|---|---|---|---|
| **Forward (Relaxed Plan)** | Yes | 8 | 191 | 14.08 | Domain-independent ignore-delete-lists heuristic |
| **Backward (Regression)** | Yes | 8 | 255 | 2.90 | Regresses subgoal sets from goal |
| **GraphPlan** | Yes | 8 | 3 | 4.74 | **Minimum parallel levels = 2** (`Lock` before `ArmAlarm`) |
| **Partial-Order (POP)** | Yes | 8 | 22 | 1.09 | **0 unresolved threats**; 8+ valid linearizations |
| **Hierarchical (HTN)** | Yes | 8 | **13** | **0.08** | Fastest via structured routine HLAs |

- **Execution Monitoring & Replanning:** Injecting mid-plan device failure (`light_kitchen`) triggers automatic replanning and completes remaining safety/lock/alarm actions.

---

## 6. Module VIII — Bayesian Networks & Inference Accuracy

- **Exact Inference:** `variable_elimination_ask == enumeration_ask` within **`< 1e-9`** across Occupancy, Hazard (Noisy-OR), and Comfort networks.
- **Noisy-OR Parameter Efficiency:** 4 parameters (`3` inhibitions + `1` leak) vs `8` in full CPT; matches expanded CPT within `< 1e-7`.
- **D-Separation vs Numerical Independence:** 100% agreement across chains, forks, and colliders.
- **Approximate Convergence (10,000 samples):** Likelihood Weighting and Gibbs MCMC converge within `< 0.03` absolute error of exact Variable Elimination.

---

## 7. Module IX — Machine Learning & Reinforcement Learning Evaluation

### Supervised & Unsupervised Models (Train / Val / Test Split, `seed=42`)

| Task / Model | Test Metric | Baseline / Property |
|---|---|---|
| **Light Preference Decision Tree (Pruned)** | **Accuracy = 97.27%**, F1 = 0.9632 | Exported directly as IF-THEN KB rules |
| **AC Preference Decision Tree (Pruned)** | **Accuracy = 95.91%**, F1 = 0.9587 | Handles continuous temperature/hour thresholds |
| **Noisy Tree Post-Pruning (18% label noise)** | Pruned tree shrinks node count & improves/matches test accuracy | Reduced-error pruning prevents overfitting |
| **Activity Recognition (Mixed Naive Bayes)** | **Accuracy = 84.01%**, F1 = 0.8667 | Gaussian + Laplace categorical likelihoods |
| **Daily Bill Forecasting (Linear Regression OLS)** | **R² = 0.7178**, MAE = Rs. 1.10/day | OLS & Gradient Descent agree (`R² > 0.95` on synthetic) |
| **Scene Recommender (k-NN, `k=1` via CV)** | **Accuracy = 88.12%** | Scaled Euclidean distance-weighted voting |
| **Latent Routine Discovery (EM GMM & Hidden NB)** | **Monotone Log-Likelihood = True** | Verified non-decreasing at every iteration |
| **Occupancy BN Parameter Learning (MLE)** | KL divergence drops `< 0.03` at `N=3500` | Converges monotonically toward generating BN |

### Reinforcement Learning Thermostat (`ThermostatEnv`, 25 Test Episodes)

| Policy | Avg Daily Cost (Rs.) | Avg Daily Energy (kWh) | Avg Discomfort | Comfort Hours (/24) |
|---|---|---|---|---|
| **Q-Learning (Trained 600 eps)** | **115.99** | **15.33** | **2.00** | **23.40** |
| **Fixed Schedule Baseline** | 138.43 | 18.05 | 0.45 | 23.84 |
| **Always-On Baseline** | 146.41 | 20.24 | 0.45 | 23.84 |
| **Module I Reflex Baseline** | 101.99 | 13.52 | 39.88 | 18.80 |

- **Result:** Q-Learning achieves **16.21% energy cost savings** vs Fixed Schedule while maintaining **23.40 / 24 comfortable hours** (vs severe discomfort `39.88` on naive reflex).
- Saved plot: [rl_learning_curve.png](assets/rl_learning_curve.png)

---

## 8. Module X — Real-World Domain Packs KPIs

| Domain Pack | Primary KPIs Observed |
|---|---|
| **Finance (Flagship 30-Day)** | Baseline **Rs. 8,664.21** -> HomeMind **Rs. 5,511.15** (**Rs. 3,153.06 saved / 36.39%**); Solar+Battery Payback **2.49 yrs** |
| **Healthcare (Elderly Care)** | Fall Posterior **0.9175** -> `call_ambulance_and_unlock` (`pending_human_confirmation`); 3 spaced meds; routine anomaly alert |
| **Agriculture (14-Day Irrigation)** | Baseline **112.0 L** -> Smart **32.0 L** (**71.43% water saved**); **0 plant-stress hours**; `P(RainSoon \| Cloudy, Humid) = 0.85` |
| **Governance (DPDP & Fire Code)** | Compliant Config **7/7 PASS**; Non-Compliant Config **7 violations caught**; `pii_included = False` |

- Saved Finance plot: [finance_30d_savings.png](assets/finance_30d_savings.png)
