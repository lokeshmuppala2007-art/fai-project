# Syllabus Traceability Matrix

Every topic from the **Fundamentals of Artificial Intelligence** syllabus is mapped below to its implementation file(s), test(s), UI/Notebook demo, and HomeMind role. Checkboxes are ticked off as each phase completes and passes acceptance tests.

## Course Outcomes Mapping

| Course Outcome | Description | Modules | Status |
|---|---|---|---|
| **CO1** | Fundamentals, intelligent agents, uninformed and informed search | Modules I, II, III | [x] |
| **CO2** | Optimal decisions in games, CSPs, logical inference, knowledge representation | Modules IV, V, VI | [x] |
| **CO3** | Automated planning and reasoning under uncertainty | Modules VII, VIII | [x] |
| **CO4** | Inductive learning, decision trees, statistical learning, EM, k-NN, RL | Module IX | [x] |
| **CO5** | Real-world AI applications across Healthcare, Finance, Agriculture, Governance | Module X | [x] |

---

## Detailed Topic Matrix

| Status | Module | Syllabus Topic | Implementing File(s) | Test(s) | Demo Location (UI / Notebook) | HomeMind Role |
|---|---|---|---|---|---|---|
| [x] | I | Definition of AI | `homeai/m01_agents/ai_landscape.py` | `tests/test_m01.py` | Page 3 (M1) / `week01` | AI Map & core framing |
| [x] | I | AI applications in various industries | `homeai/m01_agents/ai_landscape.py` | `tests/test_m01.py` | Page 3 (M1) / `week01` | Industry map + Domain links |
| [x] | I | Intelligent Agents and their types | `homeai/m01_agents/peas.py`, `homeai/m01_agents/agents.py` | `tests/test_m01.py` | Page 3 (M1) / `week01` | 5 agent architectures benchmarked |
| [x] | I | AI Ethics and societal impact | `homeai/m01_agents/ethics.py`, `docs/ETHICS.md` | `tests/test_m01.py` | Page 3, 13 / `week01` | Privacy, safety gates, fairness, audit |
| [x] | I | Different Types of AI | `homeai/m01_agents/ai_landscape.py` | `tests/test_m01.py` | Page 3 (M1) / `week01` | Narrow vs General/Super AI map |
| [x] | I | Subfields of AI | `homeai/m01_agents/ai_landscape.py` | `tests/test_m01.py` | Page 3 (M1) / `week01` | Component-to-subfield mapping |
| [x] | I | Recent Advancements in AI | `homeai/llm/*`, `homeai/m01_agents/ai_landscape.py` | `tests/test_llm.py` | Page 2, 3 / `week01` | Optional LangChain LLM interface |
| [x] | II | State space search | `homeai/m02_uninformed/problem.py` | `tests/test_m02.py` | Page 4 (M2) / `week02` | Grid, evacuation, scene problems |
| [x] | II | Blind search algorithms (BFS, DFS) | `homeai/m02_uninformed/bfs.py`, `dfs.py` | `tests/test_m02.py` | Page 4 (M2) / `week02` | Robot routing & baseline search |
| [x] | II | Uniform Cost Search | `homeai/m02_uninformed/ucs.py` | `tests/test_m02.py` | Page 4 (M2) / `week02` | Lowest-cost evacuation & scenes |
| [x] | II | Depth-limited search | `homeai/m02_uninformed/dls.py` | `tests/test_m02.py` | Page 4 (M2) / `week02` | Bounded path/scene search |
| [x] | II | Iterative deepening DFS | `homeai/m02_uninformed/iddfs.py` | `tests/test_m02.py` | Page 4 (M2) / `week02` | Memory-efficient optimal depth search |
| [x] | III | Best-First Search | `homeai/m03_informed/best_first.py`, `heuristics.py` | `tests/test_m03.py` | Page 5 (M3) / `week03` | Fast greedy navigation |
| [x] | III | A* Search | `homeai/m03_informed/astar.py`, `heuristics.py` | `tests/test_m03.py` | Page 5 (M3) / `week03` | Optimal fast evacuation & routing |
| [x] | III | Hill-climbing search | `homeai/m03_informed/hill_climbing.py`, `schedule_problem.py` | `tests/test_m03.py` | Page 5 (M3) / `week03` | 24h thermostat setpoint tuning |
| [x] | III | Beam Search | `homeai/m03_informed/beam_search.py`, `schedule_problem.py` | `tests/test_m03.py` | Page 5 (M3) / `week03` | k-beam schedule optimization |
| [x] | IV | Games as search problems | `homeai/m04_games_csp/game.py`, `energy_game.py` | `tests/test_m04.py` | Page 6 (M4) / `week04` | Game Night + Nature worst-case game |
| [x] | IV | Perfect Decisions | `homeai/m04_games_csp/minimax.py`, `tictactoe.py` | `tests/test_m04.py` | Page 6 (M4) / `week04` | Unbeatable Tic-Tac-Toe assistant |
| [x] | IV | Imperfect Decisions | `homeai/m04_games_csp/minimax.py`, `connect4.py` | `tests/test_m04.py` | Page 6 (M4) / `week04` | Depth-limited heuristic Connect-Four |
| [x] | IV | Alpha-Beta Pruning | `homeai/m04_games_csp/alphabeta.py`, `energy_game.py` | `tests/test_m04.py` | Page 6 (M4) / `week04` | Pruned game search & robust energy |
| [x] | IV | Monte Carlo Tree Search | `homeai/m04_games_csp/mcts.py`, `connect4.py` | `tests/test_m04.py` | Page 6 (M4) / `week04` | UCT simulation Connect-Four AI |
| [x] | IV | Defining Constraint Satisfaction Problems | `homeai/m04_games_csp/csp.py`, `appliance_csp.py`, `channel_coloring.py` | `tests/test_m04.py` | Page 6 (M4) / `week04` | Appliance TOU & channel coloring |
| [x] | IV | Constraint Propagation | `homeai/m04_games_csp/ac3.py` | `tests/test_m04.py` | Page 6 (M4) / `week04` | AC-3 & forward checking pruning |
| [x] | IV | Backtracking Search for CSPs | `homeai/m04_games_csp/backtracking.py` | `tests/test_m04.py` | Page 6 (M4) / `week04` | MRV/LCV/MAC schedule solver |
| [x] | V | Introduction to Logic and Reasoning | `homeai/m05_logic/sentences.py` | `tests/test_m05.py` | Page 7 (M5) / `week05` | Sentence parser & AST |
| [x] | V | Propositional Logic | `homeai/m05_logic/propositional.py`, `resolution_pl.py` | `tests/test_m05.py` | Page 7 (M5) / `week05` | TT-entailment, CNF, PL resolution |
| [x] | V | First-Order Logic | `homeai/m05_logic/fol.py`, `safety_rules.py` | `tests/test_m05.py` | Page 7 (M5) / `week05` | Home safety rule base (>=40 rules) |
| [x] | V | Inference in First-Order Logic | `homeai/m05_logic/fol.py`, `safety_rules.py` | `tests/test_m05.py` | Page 7 (M5) / `week05` | Safety Supervisor inference |
| [x] | V | Unification | `homeai/m05_logic/unification.py` | `tests/test_m05.py` | Page 7 (M5) / `week05` | UNIFY with occurs-check |
| [x] | V | Forward Chaining | `homeai/m05_logic/forward_chaining.py` | `tests/test_m05.py` | Page 7 (M5) / `week05` | Hazard derivation from percepts |
| [x] | V | Backward Chaining | `homeai/m05_logic/backward_chaining.py` | `tests/test_m05.py` | Page 7 (M5) / `week05` | Proof trees for "Why?" queries |
| [x] | V | Resolution | `homeai/m05_logic/resolution_pl.py`, `resolution_fol.py` | `tests/test_m05.py` | Page 7 (M5) / `week05` | FOL/PL refutation proofs |
| [x] | VI | A Knowledge-Based Agent | `homeai/m06_knowledge/kb_agent.py` | `tests/test_m06.py` | Page 8 (M6) / `week06` | TELL/ASK smart-home agent loop |
| [x] | VI | The Wumpus World | `homeai/m06_knowledge/wumpus_world.py`, `wumpus_agent.py` | `tests/test_m06.py` | Page 8 (M6) / `week06` | Classic cave & Hazard Explorer skin |
| [x] | VI | Environment | `homeai/m06_knowledge/wumpus_world.py`, `m01_agents/peas.py` | `tests/test_m06.py` | Page 8 (M6) / `week06` | Environment classification & properties |
| [x] | VI | Semantics | `homeai/m06_knowledge/wumpus_agent.py`, `m05_logic/propositional.py` | `tests/test_m06.py` | Page 8 (M6) / `week06` | Models, entailment, soundness |
| [x] | VI | Frames | `homeai/m06_knowledge/frames.py` | `tests/test_m06.py` | Page 8 (M6) / `week06` | Device/room/scene frame hierarchy |
| [x] | VI | Ontological Engineering | `homeai/m06_knowledge/ontology.py` | `tests/test_m06.py` | Page 8 (M6) / `week06` | Smart-home upper & domain ontology |
| [x] | VI | Categories and Objects | `homeai/m06_knowledge/ontology.py` | `tests/test_m06.py` | Page 8 (M6) / `week06` | PartOf, substances, measurements, beliefs |
| [x] | VI | Events | `homeai/m06_knowledge/event_calculus.py` | `tests/test_m06.py` | Page 8 (M6) / `week06` | Temporal queries & audit timeline |
| [x] | VI | Case Studies of Knowledge-Based Systems | `homeai/m06_knowledge/troubleshooter.py`, `case_studies.md` | `tests/test_m06.py` | Page 8 (M6) / `week06` | Troubleshooter + MYCIN/XCON/Cyc/HA |
| [x] | VII | A Simple Planning Agent | `homeai/m07_planning/planning_agent.py` | `tests/test_m07.py` | Page 9 (M7) / `week07` | Goal execution + failure replanning |
| [x] | VII | From Problem-Solving to Planning | `homeai/m07_planning/strips.py` | `tests/test_m07.py` | Page 9 (M7) / `week07` | Factored planning vs flat search |
| [x] | VII | Basic Representation of Plans | `homeai/m07_planning/strips.py`, `pddl_parser.py`, `home_domain.pddl` | `tests/test_m07.py` | Page 9 (M7) / `week07` | STRIPS schemas & PDDL-like parser |
| [x] | VII | Algorithms for Planning with State-Space Search | `homeai/m07_planning/forward_search.py`, `backward_search.py`, `plan_heuristics.py` | `tests/test_m07.py` | Page 9 (M7) / `week07` | Progression/regression + relaxed plan |
| [x] | VII | Planning Graphs | `homeai/m07_planning/planning_graph.py`, `graphplan.py` | `tests/test_m07.py` | Page 9 (M7) / `week07` | Mutexes, level-off, GraphPlan |
| [x] | VII | Partial-Order Planning | `homeai/m07_planning/pop.py` | `tests/test_m07.py` | Page 9 (M7) / `week07` | Causal links, threats, flexible DAG |
| [x] | VII | Hierarchical Planning | `homeai/m07_planning/htn.py` | `tests/test_m07.py` | Page 9 (M7) / `week07` | HLA refinements for home routines |
| [x] | VIII | Representing Knowledge in an Uncertain Domain | `homeai/m08_uncertainty/bayes_net.py`, `home_networks.py` | `tests/test_m08.py` | Page 10 (M8) / `week08` | Occupancy, Hazard, Comfort BNs |
| [x] | VIII | The Semantics of Bayesian Networks | `homeai/m08_uncertainty/bayes_net.py`, `d_separation.py` | `tests/test_m08.py` | Page 10 (M8) / `week08` | Joint chain rule, Markov blanket, d-sep |
| [x] | VIII | Efficient Representation of Conditional Distributions | `homeai/m08_uncertainty/cpt.py`, `noisy_or.py` | `tests/test_m08.py` | Page 10 (M8) / `week08` | CPTs, Noisy-OR, deterministic/Gaussian |
| [x] | VIII | Exact & Approximate Inference in Bayesian Networks | `enumeration.py`, `variable_elimination.py`, `sampling.py`, `gibbs.py` | `tests/test_m08.py` | Page 10 (M8) / `week08` | Enum/VE reference + Prior/Rej/LW/Gibbs |
| [x] | VIII | Applications of Uncertainty | `homeai/m08_uncertainty/decision_utility.py` | `tests/test_m08.py` | Page 10 (M8) / `week08` | Expected utility, fault diag, VOI |
| [x] | IX | General Model of Learning Agents | `homeai/m09_learning/learning_agent.py` | `tests/test_m09.py` | Page 11 (M9) / `week09` | Critic, learner, problem generator |
| [x] | IX | Inductive Learning | `homeai/m09_learning/evaluation.py` | `tests/test_m09.py` | Page 11 (M9) / `week09` | Splits, k-fold CV, bias-variance |
| [x] | IX | Using Information Theory | `homeai/m09_learning/info_theory.py` | `tests/test_m09.py` | Page 11 (M9) / `week09` | Entropy, conditional entropy, IG, GR |
| [x] | IX | Learning Decision Trees | `homeai/m09_learning/decision_tree.py`, `pruning.py` | `tests/test_m09.py` | Page 11 (M9) / `week09` | ID3/C4.5 rules exported to KB |
| [x] | IX | Statistical Learning with Complete Data | `mle_parameter_learning.py`, `naive_bayes.py`, `linear_regression.py` | `tests/test_m09.py` | Page 11 (M9) / `week09` | CPT MLE/Laplace, activity NB, bill reg |
| [x] | IX | Hidden Variables | `homeai/m09_learning/em_gmm.py` | `tests/test_m09.py` | Page 11 (M9) / `week09` | EM GMM & hidden-Occupied NB |
| [x] | IX | Instance-Based Learning | `homeai/m09_learning/knn.py` | `tests/test_m09.py` | Page 11 (M9) / `week09` | k-NN scene recommender |
| [x] | IX | Introduction to Reinforcement Learning | `mdp.py`, `thermostat_env.py`, `q_learning.py`, `sarsa.py` | `tests/test_m09.py` | Page 11 (M9) / `week09` | RL thermostat policy & savings |
| [x] | X | AI in Healthcare | `homeai/m10_applications/healthcare/`, `docs/case_studies/healthcare.md` | `tests/test_m10.py` | Page 12 (M10) / `week10` | Elderly care & fall escalation |
| [x] | X | AI in Finance | `homeai/m10_applications/finance/`, `docs/case_studies/finance.md` | `tests/test_m10.py` | Page 12 (M10) / `week10` | 30-day energy/bill flagship pack |
| [x] | X | AI in Agriculture | `homeai/m10_applications/agriculture/`, `docs/case_studies/agriculture.md` | `tests/test_m10.py` | Page 12 (M10) / `week10` | Kitchen-garden smart irrigation |
| [x] | X | AI in Governance | `homeai/m10_applications/governance/`, `docs/case_studies/governance.md` | `tests/test_m10.py` | Page 12 (M10) / `week10` | Compliance, DPDP privacy, DR fairness |
