# HomeMind Viva Preparation Notes (Modules I–X)

For each module: **10 likely viva questions with concise answers** plus exact **"Where in the code is X implemented?"** references.

---

## Module I — Introduction to Artificial Intelligence

**Where in the code:**
- PEAS & Environment classification: [peas.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m01_agents/peas.py)
- Five agent architectures: [agents.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m01_agents/agents.py)
- Ethics, privacy, safety gate, fairness: [ethics.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m01_agents/ethics.py)
- AI Map & Advancements: [ai_landscape.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m01_agents/ai_landscape.py)
- LLM / Offline interface: [llm_client.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/llm/llm_client.py), [offline_parser.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/llm/offline_parser.py)

**10 Likely Viva Questions:**
1. **Q: Define AI and state HomeMind's PEAS.**  
   A: AI engineers rational agents that perceive, reason/learn, and act to maximize performance. HomeMind's PEAS: *P* = comfort, tariff savings, safety, explainability; *E* = 12x10 smart home, occupants, weather, tariffs; *A* = lights, HVAC, locks, appliances, valves, robot; *S* = motion, temp, lux, CO2, smoke, gas, power, Wi-Fi, wearable.
2. **Q: How is the smart-home environment classified?**  
   A: Partially observable (noisy sensors), stochastic, sequential, dynamic, hybrid discrete+continuous, and multi-agent (multiple occupants).
3. **Q: Contrast the five intelligent agent types.**  
   A: Simple Reflex reacts to current percept; Model-Based keeps internal state (motion timers); Goal-Based pursues explicit target states; Utility-Based trades off comfort vs cost vs risk numerically; Learning Agent improves its performance element using critic rewards and exploration.
4. **Q: Is HomeMind Narrow AI or General AI?**  
   A: Strictly Narrow (Weak) AI using Limited Memory and Reactive components—designed specifically for home automation and domain packs.
5. **Q: Why can't the LLM control devices directly?**  
   A: To prevent hallucinations and prompt injection; the LLM only emits a validated `HomeCommand` schema (`ALLOWED_INTENTS`), and every `CandidateAction` must pass the Safety Supervisor before `DeviceAdapter`.
6. **Q: How does HomeMind implement Privacy by Design?**  
   A: Local offline-first execution, zero raw audio/video, per-occupant consent flags, and `PrivacyManager.forget_my_data()` anonymizing audit entries.
7. **Q: How are conflicting occupant temperature preferences resolved fairly?**  
   A: `FairnessConflictResolver` computes a transparent role-weighted average (`elderly=1.5`, `child=1.3`, `adult=1.0`) across present occupants.
8. **Q: How does `LLMClient` handle missing API keys or HTTP 429 rate limits?**  
   A: Exponential backoff retries on 429/transient errors, response caching, single schema re-ask, and seamless fallback to deterministic `offline_parser.py`.
9. **Q: What is the role of the Critic vs Problem Generator in a Learning Agent?**  
   A: The Critic converts environment outcomes into reward feedback for the Learning Element; the Problem Generator injects exploration (epsilon-greedy) to discover better actions.
10. **Q: Name three societal risks of smart-home AI and HomeMind's mitigations.**  
    A: Surveillance (no cameras/mics, consent), data breaches (offline default, no hard-coded secrets), and over-reliance (human confirmation on high-risk actuators).

---

## Module II — Uninformed Search Strategies

**Where in the code:**
- Abstract `Problem`, `Node`, `GridNavigationProblem`, `EvacuationProblem`, `SceneConfigurationProblem`: [problem.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m02_uninformed/problem.py)
- BFS, DFS, UCS, DLS, IDDFS: [bfs.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m02_uninformed/bfs.py), [dfs.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m02_uninformed/dfs.py), [ucs.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m02_uninformed/ucs.py), [dls.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m02_uninformed/dls.py), [iddfs.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m02_uninformed/iddfs.py)

**10 Likely Viva Questions:**
1. **Q: What is the difference between TREE-SEARCH and GRAPH-SEARCH?**  
   A: Graph-search tracks an `explored` set so repeated states are not re-expanded, preventing infinite loops on cyclic grids.
2. **Q: When is BFS optimal and when does it fail optimality?**  
   A: BFS is optimal when all step costs are uniform (equal); on weighted grids (e.g., expensive floor cells or smoke), BFS minimizes steps rather than cost, whereas UCS is optimal.
3. **Q: Why does UCS test the goal upon popping from the priority queue rather than upon generation?**  
   A: A newly generated path to the goal might be more expensive than a cheaper path still sitting in the frontier or reached via another branch.
4. **Q: Compare time and space complexity of BFS vs DFS vs IDDFS.**  
   A: BFS: $O(b^d)$ time & space. DFS: $O(b^m)$ time, $O(bm)$ space (tree). IDDFS: $O(b^d)$ time, $O(bd)$ space—optimal shallowest-depth search with linear memory.
5. **Q: Why doesn't IDDFS waste excessive work re-generating upper levels?**  
   A: Because in exponential trees with branching factor $b$, the vast majority of nodes live at the deepest level $d$; re-expanding earlier depths adds only a constant factor $\approx b/(b-1)$.
6. **Q: What distinguishes `cutoff` from `failure` in Depth-Limited Search?**  
   A: `cutoff` means some branch hit the depth limit $l$ (so a deeper solution may still exist); `failure` means the entire reachable space under $l$ was exhausted with no solution (e.g., disconnected room).
7. **Q: Why is DFS neither complete (in infinite/cyclic spaces) nor optimal?**  
   A: DFS commits down the first branch arbitrarily deep and can return a long detour instead of the shallowest or cheapest path.
8. **Q: How is emergency evacuation modeled in `EvacuationProblem`?**  
   A: Goal test accepts any unblocked exit (`front_exit`, `garden_exit`, `service_exit`), walls/fire cells are excluded, and smoke adds heavy step penalties.
9. **Q: How is device scene switching framed as state-space search?**  
   A: `SceneConfigurationProblem` represents states as tuples of `(device_id, state)` and actions as single device toggles weighted by power/time cost.
10. **Q: What data structures back BFS, DFS, and UCS?**  
    A: FIFO `collections.deque` for BFS, LIFO Python `list` stack for DFS, and min-heap `heapq` keyed by path cost $g(n)$ for UCS.

---

## Module III — Informed Search Strategies

**Where in the code:**
- Heuristics: [heuristics.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m03_informed/heuristics.py)
- Greedy Best-First & A*: [best_first.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m03_informed/best_first.py), [astar.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m03_informed/astar.py)
- Local Search (Thermostat schedule, Hill-Climbing, Beam Search): [schedule_problem.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m03_informed/schedule_problem.py), [hill_climbing.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m03_informed/hill_climbing.py), [beam_search.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m03_informed/beam_search.py)

**10 Likely Viva Questions:**
1. **Q: Contrast Greedy Best-First Search and A\*.**  
   A: Greedy uses $f(n) = h(n)$ ignoring cost paid so far (fast but suboptimal); A* uses $f(n) = g(n) + h(n)$, balancing actual path cost and estimated remaining cost.
2. **Q: Define admissibility and consistency of a heuristic.**  
   A: Admissible: $0 \le h(n) \le h^*(n)$ (never overestimates true goal cost). Consistent: $h(n) \le c(n, a, n') + h(n')$ (triangle inequality, implies admissibility).
3. **Q: Why does an inadmissible heuristic break A\* optimality?**  
   A: Overestimating $h$ along the true optimal path can cause A* to expand and accept a suboptimal goal path first.
4. **Q: Compare Manhattan, Euclidean, and Room-Graph heuristics in HomeMind.**  
   A: Euclidean $\le$ Manhattan $\le$ Room-Graph $\le h^*$; Room-Graph traces shortest paths through open doorways so it dominates Manhattan across walled rooms while staying admissible.
5. **Q: What characterizes local maxima, plateaus, and ridges in Hill Climbing?**  
   A: Local maxima have no higher neighbor but aren't globally best; plateaus are flat regions where sideways moves help; ridges are sloped lines that require diagonal/multi-step changes.
6. **Q: Compare steepest-ascent, first-choice, and random-restart hill climbing.**  
   A: Steepest-ascent checks all neighbors and picks best; first-choice picks the first randomly sampled improving neighbor; random-restart runs multiple searches from fresh starts to escape local traps.
7. **Q: What is Local Beam Search and how does it differ from running $k$ independent hill climbs?**  
   A: Local beam search keeps $k$ states simultaneously, pools all their successors, and picks the top $k$ globally—concentrating search around promising regions.
8. **Q: What happens when beam width $k=1$?**  
   A: Local beam search reduces to steepest-ascent hill climbing (without restarts).
9. **Q: How is the 24-hour thermostat schedule optimized via local search?**  
   A: States are 24 integer hourly setpoints; neighbors perturb one hour by $\pm 1^\circ\text{C}$; objective rewards occupied comfort minus TOU tariff cost and cycling penalties.
10. **Q: Why is A\* still exponential in worst case even though it expands fewer nodes than UCS?**  
    A: Unless heuristic error grows only logarithmically ($|h^* - h| \le O(\log h^*)$), the number of nodes with $f(n) \le C^*$ can still grow exponentially with path length.

---

## Module IV — Optimal Decisions in Games & CSPs

**Where in the code:**
- Game interface, Minimax, Alpha-Beta, Tic-Tac-Toe, Connect-Four, MCTS, Energy Game: [game.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m04_games_csp/game.py), [minimax.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m04_games_csp/minimax.py), [alphabeta.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m04_games_csp/alphabeta.py), [mcts.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m04_games_csp/mcts.py), [energy_game.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m04_games_csp/energy_game.py)
- CSP, AC-3, Backtracking, Appliance & Channel CSPs: [csp.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m04_games_csp/csp.py), [ac3.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m04_games_csp/ac3.py), [backtracking.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m04_games_csp/backtracking.py), [appliance_csp.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m04_games_csp/appliance_csp.py)

**10 Likely Viva Questions:**
1. **Q: Distinguish Perfect Decisions from Imperfect Decisions in games.**  
   A: Perfect decisions (Tic-Tac-Toe) search to terminal leaves; imperfect decisions (Connect-Four) stop at a depth cutoff or time budget and apply a heuristic `evaluate(s, player)`.
2. **Q: Does Alpha-Beta pruning change the final minimax value?**  
   A: Never—it provably returns the exact same root value and optimal move as full Minimax while pruning dominated subtrees.
3. **Q: How does move ordering affect Alpha-Beta complexity?**  
   A: Optimal ordering reduces time from $O(b^m)$ to $O(b^{m/2})$, doubling searchable depth in the same budget.
4. **Q: Name the four phases of Monte Carlo Tree Search (MCTS).**  
   A: Selection (via UCT), Expansion, Simulation (random rollout), and Back-propagation.
5. **Q: Explain the UCT formula in MCTS.**  
   A: $\text{UCT}(j) = \bar{X}_j + c \sqrt{\frac{\ln N_p}{N_j}}$ balances exploiting high win-rate moves with exploring under-visited branches.
6. **Q: How is home energy planning modeled as an adversarial game?**  
   A: MAX = HomeMind choosing an energy strategy; MIN = Nature choosing worst-case tariff spikes or heat waves. Alpha-Beta picks the robust worst-case action (`battery_backup` / `shift_to_offpeak`).
7. **Q: Define a CSP and list HomeMind's two CSP problems.**  
   A: A CSP has variables $X$, domains $D$, and constraints $C$. HomeMind solves 24-hour Appliance TOU Scheduling and Zigbee Channel Graph Coloring.
8. **Q: Explain Arc Consistency (AC-3).**  
   A: Arc $(X_i, X_j)$ is consistent iff every $x \in D_i$ has some compatible $y \in D_j$; AC-3 propagates deletions across neighbor arcs until quiescence in $O(cd^3)$.
9. **Q: Explain MRV, Degree Heuristic, LCV, and MAC.**  
   A: MRV picks the variable with fewest legal values (fail-first); Degree breaks ties by most unassigned neighbors; LCV orders values ruling out fewest neighbor choices; MAC runs AC-3 after every variable assignment.
10. **Q: How does Branch-and-Bound minimize electricity tariff cost in Appliance CSP?**  
    A: It tracks the best valid cost seen so far and prunes partial schedules whose accumulated tariff cost already meets or exceeds that best bound.

---

## Module V — Inferences (Logic)

**Where in the code:**
- Parser & AST: [sentences.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m05_logic/sentences.py)
- PL & Resolution: [propositional.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m05_logic/propositional.py), [resolution_pl.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m05_logic/resolution_pl.py)
- Unification, FOL Chaining & FOL Resolution: [unification.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m05_logic/unification.py), [forward_chaining.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m05_logic/forward_chaining.py), [backward_chaining.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m05_logic/backward_chaining.py), [resolution_fol.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m05_logic/resolution_fol.py)
- Safety Supervisor: [safety_rules.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m05_logic/safety_rules.py)

**10 Likely Viva Questions:**
1. **Q: What does entailment $KB \models \alpha$ mean vs inference $KB \vdash \alpha$?**  
   A: Entailment is semantic truth in all models where $KB$ is true; inference is syntactic derivation. Sound inference only derives entailed sentences; complete inference derives all entailed sentences.
2. **Q: Why does Propositional TT-Entails scale poorly, and when are Horn FC/BC faster?**  
   A: TT-Entails enumerates $2^n$ truth assignments; Horn FC/BC run in linear $O(|KB|)$ time for definite clauses.
3. **Q: How does Resolution Refutation work?**  
   A: Convert $KB \land \neg \alpha$ to CNF and resolve complementary literals until the empty clause `[]` (contradiction) is derived.
4. **Q: What is Unification and why do we need the Occurs Check?**  
   A: UNIFY computes a most general unifier (MGU) making two terms equal; occurs-check rejects cyclic infinite terms like unifying $x$ with $F(x)$.
5. **Q: Why must rules be standardized apart before unification?**  
   A: To avoid variable-name collisions across separate rule applications (e.g., `x` in Rule 1 clashing with `x` in Rule 2).
6. **Q: List the steps to convert a First-Order Logic formula to CNF.**  
   A: Eliminate `<=>` and `==>`, move `~` inward, standardize variables, Skolemize `Exists` quantifiers, drop `Forall`, and distribute `|` over `&`.
7. **Q: What is Skolemization?**  
   A: Replacing existentially quantified variables with fresh Skolem constants (or Skolem functions of enclosing universal variables).
8. **Q: When does HomeMind use Forward Chaining vs Backward Chaining?**  
   A: Forward chaining derives active alerts (`FireRisk`, `Hazard`) whenever new sensor facts arrive; backward chaining verifies action safety and constructs `"Why?"` proof trees.
9. **Q: What happens when a user asks to turn on `oven_stove` during a Kitchen gas leak?**  
   A: `SafetySupervisor` proves `ForbiddenTurnOn(oven_stove)` via `GasLeak(r) & Ignition(d) & In(d, r) ==> ForbiddenTurnOn(d)` and vetoes the action.
10. **Q: Is general FOL Resolution decidable?**  
    A: FOL entailment is semi-decidable: resolution will find a proof if entailed, but may run indefinitely if not entailed (handled by clause bounds).

---

## Module VI — Knowledge Representation & Reasoning

**Where in the code:**
- KB Agent: [kb_agent.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m06_knowledge/kb_agent.py)
- Wumpus World & Agent: [wumpus_world.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m06_knowledge/wumpus_world.py), [wumpus_agent.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m06_knowledge/wumpus_agent.py)
- Frames, Ontology, Events, Troubleshooter: [frames.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m06_knowledge/frames.py), [ontology.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m06_knowledge/ontology.py), [event_calculus.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m06_knowledge/event_calculus.py), [troubleshooter.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m06_knowledge/troubleshooter.py)

**10 Likely Viva Questions:**
1. **Q: Describe the AIMA `KB-AGENT` cycle.**  
   A: `MAKE-PERCEPT-SENTENCE -> TELL -> MAKE-ACTION-QUERY -> ASK -> TELL(action) -> increment t`.
2. **Q: How does HomeMind's Wumpus agent guarantee never walking into a provably unsafe square?**  
   A: It asserts Breeze/Stench propositional constraints into its KB and only adds neighbor cells to `safe_cells` when entailment proves `~Pit` and `~Wumpus`.
3. **Q: What is the "Home Hazard Explorer" skin of Wumpus World?**  
   A: Pits map to hidden gas pockets (Breeze = gas smell), Wumpus maps to an intruder (Stench = noise), and Gold maps to a lost target device for the patrol robot.
4. **Q: Contrast `IS-A` vs `INSTANCE-OF` in Frames.**  
   A: `IS-A` links class to superclass (`SmartBulb IS-A Light`); `INSTANCE-OF` links an individual object to its class (`light_living INSTANCE-OF SmartBulb`).
5. **Q: What are `IF-NEEDED` and `IF-ADDED` procedural attachments?**  
   A: `IF-NEEDED` computes a slot dynamically on read (e.g., `hourly_cost_rs`); `IF-ADDED` fires a trigger when a slot is updated (e.g., risk alert when `state` changes).
6. **Q: How are disjoint and exhaustive partitions modeled in `HomeOntology`?**  
   A: `add_partition(parent, children)` records that every `parent` belongs to exactly one mutually disjoint child category.
7. **Q: Why do ontologies distinguish Countable Objects from Substances ("Stuff")?**  
   A: Countable objects like `SmartBulb` keep identity when divided differently than continuous substances like `Electricity`, `Water`, or `NaturalGas`.
8. **Q: How does Event Calculus answer "Was the stove on at 18:05?"**  
   A: `Holds(On(oven_stove), 18:05)` checks whether an earlier `Happens(TurnOn(oven_stove), t1)` initiated the fluent and no terminating event clipped it in `(t1, 18:05]`.
9. **Q: How are mental objects/beliefs represented in `HomeOntology`?**  
   A: As explicit `Belief(agent, proposition, value)` records (e.g., `Asha believes ComfortableTemp = 23.0 degC`) separate from objective world facts.
10. **Q: Name one key lesson HomeMind borrows from MYCIN, XCON, Cyc, and Home Assistant.**  
    A: MYCIN: backward-chained Why explanations; XCON: forward-chained rule triggers; Cyc: upper ontology & PartOf/substances; Home Assistant: local `DeviceAdapter` abstraction.

---

## Module VII — State Space Planning

**Where in the code:**
- STRIPS & PDDL: [strips.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m07_planning/strips.py), [pddl_parser.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m07_planning/pddl_parser.py), [home_domain.pddl](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m07_planning/home_domain.pddl)
- Progression, Regression, Heuristics: [forward_search.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m07_planning/forward_search.py), [backward_search.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m07_planning/backward_search.py), [plan_heuristics.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m07_planning/plan_heuristics.py)
- GraphPlan, POP, HTN, Planning Agent: [planning_graph.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m07_planning/planning_graph.py), [graphplan.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m07_planning/graphplan.py), [pop.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m07_planning/pop.py), [htn.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m07_planning/htn.py), [planning_agent.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m07_planning/planning_agent.py)

**10 Likely Viva Questions:**
1. **Q: Why is STRIPS planning superior to generic atomic search for home routines?**  
   A: Factored literal states + action schemas allow backward regression over relevant actions and automatic relaxed-plan heuristics instead of blind state explosion.
2. **Q: What are preconditions, add lists, and delete lists?**  
   A: `pre_pos/pre_neg` must hold before execution; `apply(s) = (s - del_eff) | add_eff` updates the fluent set.
3. **Q: Explain forward (progression) vs backward (regression) planning.**  
   A: Progression searches from initial state to goal; regression starts from goals, applies relevant actions backward via `(G - add(a)) | pre(a)`, avoiding irrelevant actions.
4. **Q: Contrast the ignore-preconditions vs ignore-delete-lists heuristics.**  
   A: Ignore-preconditions solves a set-cover over add effects; ignore-delete-lists builds a relaxed reachability graph and extracts a relaxed plan (much tighter estimate).
5. **Q: List the four mutex conditions in a Planning Graph.**  
   A: Action mutexes: (1) Inconsistent effects, (2) Interference, (3) Competing needs; Literal mutex: (4) Inconsistent support (plus negated literals).
6. **Q: Why does a Planning Graph include `NoOp` actions?**  
   A: `NoOp(p)` models persistence of true literal $p$ from level $S_i$ to $S_{i+1}$ and tracks whether a real action interferes with keeping $p$ true.
7. **Q: What does GraphPlan guarantee about its solution?**  
   A: It finds a valid layered plan with the minimum number of parallel time levels (e.g., 2 levels for `good_night` because `Lock` precedes `ArmAlarm`).
8. **Q: Explain causal links and threats in Partial-Order Planning (POP).**  
   A: Causal link $A \xrightarrow{p} B$ records that $A$ establishes $p$ for $B$; a third action $C$ deleting $p$ threatens the link and is resolved via Promotion ($B < C$) or Demotion ($C < A$).
9. **Q: Why use HTN planning for smart-home routines?**  
   A: HLAs like `GoodNight -> [PrepareSleepEnvironment, SetNightClimate, SecurePerimeter]` capture expert routine structure, cutting node expansions sharply (13 nodes vs 191 in forward search).
10. **Q: How does `SimplePlanningAgent` handle mid-plan device failure?**  
    A: It monitors execution after each step; upon `ActionStatus.FAILED`, it marks the failed device unavailable and replans the remaining goal.

---

## Module VIII — Uncertainty in AI

**Where in the code:**
- CPT, BayesNet, Noisy-OR, D-separation: [cpt.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m08_uncertainty/cpt.py), [bayes_net.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m08_uncertainty/bayes_net.py), [noisy_or.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m08_uncertainty/noisy_or.py), [d_separation.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m08_uncertainty/d_separation.py)
- Exact & Approximate Inference + EU: [enumeration.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m08_uncertainty/enumeration.py), [variable_elimination.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m08_uncertainty/variable_elimination.py), [sampling.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m08_uncertainty/sampling.py), [gibbs.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m08_uncertainty/gibbs.py), [decision_utility.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m08_uncertainty/decision_utility.py)

**10 Likely Viva Questions:**
1. **Q: Why does HomeMind need Bayesian Networks on top of sensors?**  
   A: Motion, smoke, and wearable sensors have false positives/negatives and failures; BNs fuse noisy evidence into calibrated posterior beliefs.
2. **Q: State the chain-rule semantics of a Bayesian Network.**  
   A: $P(X_1, \dots, X_n) = \prod_{i=1}^n P(X_i \mid \text{Parents}(X_i))$.
3. **Q: What is the Markov Blanket of node $X$?**  
   A: $X$'s parents, children, and children's other parents (co-parents)—given its Markov blanket, $X$ is conditionally independent of all other nodes.
4. **Q: Explain the three d-separation structures (chain, fork, collider).**  
   A: Chains ($A\to B\to C$) and forks ($A\leftarrow B\to C$) are blocked when $B$ is observed; colliders ($A\to B\leftarrow C$) are blocked when $B$ (and its descendants) are *unobserved* and open ("explaining away") when observed!
5. **Q: Why use Noisy-OR for the Alarm node?**  
   A: A 3-parent Alarm needs $2^3 = 8$ rows in a full CPT vs only $3+1=4$ parameters in Noisy-OR ($O(k)$ vs $O(2^k)$).
6. **Q: Why is Variable Elimination faster than Enumeration?**  
   A: VE avoids redundant sub-sums by multiplying and summing out local NumPy factor arrays inside-out using min-fill ordering, matching Enumeration to $<10^{-9}$.
7. **Q: Compare Rejection Sampling vs Likelihood Weighting.**  
   A: Rejection sampling discards samples violating evidence (wasteful for rare evidence); Likelihood Weighting clamps evidence and weights each sample by $\prod P(e_i \mid \text{Parents}(e_i))$.
8. **Q: How does Gibbs Sampling (MCMC) work?**  
   A: It fixes evidence and repeatedly resamples each non-evidence variable conditioned on its Markov blanket, converging to the exact posterior after burn-in.
9. **Q: How does Expected Utility choose between `ignore`, `notify`, and `call_emergency_services`?**  
   A: By computing $\text{EU}(a) = \sum_s P(s \mid e) U(a, s)$; at moderate $P(\text{fire})=0.12$ it notifies, whereas at high $P(\text{fire})$ it escalates to emergency services.
10. **Q: What is Value of Perfect Information (VPI)?**  
    A: $\text{VPI}(E) = \mathbb{E}[\max_a \text{EU}(a \mid E)] - \max_a \text{EU}(a)$—telling HomeMind whether asking the user is worth the interruption cost.

---

## Module IX — General Model of Learning Agents

**Where in the code:**
- Info theory, Decision Tree, Pruning: [info_theory.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m09_learning/info_theory.py), [decision_tree.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m09_learning/decision_tree.py), [pruning.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m09_learning/pruning.py)
- MLE, Naive Bayes, Regression, EM, k-NN: [mle_parameter_learning.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m09_learning/mle_parameter_learning.py), [naive_bayes.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m09_learning/naive_bayes.py), [linear_regression.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m09_learning/linear_regression.py), [em_gmm.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m09_learning/em_gmm.py), [knn.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m09_learning/knn.py)
- RL & Integration: [mdp.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m09_learning/mdp.py), [thermostat_env.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m09_learning/thermostat_env.py), [q_learning.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m09_learning/q_learning.py), [sarsa.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m09_learning/sarsa.py), [learning_agent.py](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m09_learning/learning_agent.py)

**10 Likely Viva Questions:**
1. **Q: Why split data into Train, Validation, and Test sets?**  
   A: Train fits parameters, Validation tunes hyperparameters/pruning without leaking test answers, and Test gives an unbiased generalization metric.
2. **Q: Define Information Gain and Gain Ratio.**  
   A: $\text{IG}(Y; A) = H(Y) - H(Y \mid A)$; Gain Ratio divides IG by SplitInfo $H(A)$ to prevent bias toward many-valued attributes.
3. **Q: How does `DecisionTreeClassifier` handle continuous attributes and missing values?**  
   A: Continuous attributes test sorted label-change thresholds; missing values route via training majority branch.
4. **Q: Why does Reduced-Error Post-Pruning beat stopping early on noisy data?**  
   A: Bottom-up pruning evaluates complete subtrees against validation accuracy, removing noise-fitting branches while keeping genuine multi-feature interactions.
5. **Q: How does Laplace smoothing prevent zero probabilities in MLE & Naive Bayes?**  
   A: Adding pseudocount $\alpha > 0$ to every count ensures unseen events keep small positive probability instead of zeroing out the entire product.
6. **Q: Explain the E-step and M-step in EM and what property its log-likelihood obeys.**  
   A: E-step computes soft cluster responsibilities $\gamma_{nk}$; M-step updates weights, means, and variances weighted by $\gamma_{nk}$. Observed log-likelihood is monotonically non-decreasing.
7. **Q: Why standardize features before k-NN?**  
   A: Without z-score scaling, large-scale features (`power_watts` in thousands) would dominate small-scale features (`motion` 0/1) in Euclidean distance.
8. **Q: Compare Q-Learning vs SARSA.**  
   A: Q-Learning is off-policy (updates toward $\max_{a'} Q(s', a')$); SARSA is on-policy (updates toward $Q(s', a')$ for the actually chosen exploratory action $a'$).
9. **Q: How does Q-learning balance exploration vs exploitation and solve credit assignment?**  
   A: Decaying $\epsilon$-greedy balances exploration and greedy exploitation; TD backups propagate delayed comfort/tariff rewards backward through states.
10. **Q: How do learned Module IX models plug back into HomeMind?**  
    A: Decision Tree IF-THEN rules export to the KB, MLE updates Occupancy BN CPTs, EM discovers routines, k-NN recommends scenes, and the Q-table drives `LearningAgent`.

---

## Module X — Applications of AI

**Where in the code:**
- Healthcare, Finance, Agriculture, Governance: [homeai/m10_applications/](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/homeai/m10_applications/) & [docs/case_studies/](file:///c:/Users/lokes/OneDrive/Desktop/FAI_Project/docs/case_studies/)

**10 Likely Viva Questions:**
1. **Q: Which modules power HomeMind's Healthcare pack?**  
   A: Module VIII BN fall fusion & EU escalation, Module IV Medication CSP, Module V FOL care rules, Module IX routine deviation, and Module I confirmation gates.
2. **Q: How does the Finance pack save 36% over a 30-day billing cycle?**  
   A: Module IV CSP shifts heavy appliances off Rs. 11/kWh peak hours, Module IX Q-learning optimizes HVAC around occupancy, and Linear Regression forecasts monthly bills.
3. **Q: How does the Agriculture pack avoid wasting water before rain?**  
   A: Module VIII BN infers `P(RainSoon | CloudCover, HumidityHigh)`, Module V skips irrigation, Module VII plans safe valve sequences, and Module IX Q-learning minimizes water under zero plant stress.
4. **Q: Which Indian data-protection principles are checked by the Governance pack?**  
   A: India DPDP Act principles—explicit consent, data minimisation (no raw AV), purpose limitation, and bounded retention—verified via Module V backward chaining.
5. **Q: What happens when a non-compliant home config is passed to `check_governance_compliance`?**  
   A: FOL rules prove `Violation(...)` for every missing control (`DPDP_Consent`, `DPDP_DataMinimisation`, `FireSafety_Code`, etc.).
6. **Q: How does Demand-Response fairness protect elderly occupants?**  
   A: `decide_demand_response_compliance` refuses HVAC curtailment if an elderly occupant is present and indoor temperature $\ge 26^\circ\text{C}$.
7. **Q: How are utility aggregate reports kept privacy-safe?**  
   A: `anonymize_aggregate_report` removes PII (`pii_included=False`) and rounds wattages into coarse 50W bins.
8. **Q: What are the key limitations of AI in Healthcare and Governance packs?**  
   A: Decision support only (not medical diagnosis or legal certification); sensor failures and missing context still require human oversight.
9. **Q: How can HomeMind's flagship pack be changed?**  
   A: Via `HOMEMIND_FLAGSHIP_PACK` in `.env` (`finance` by default) or interactively on Page 12 of the UI.
10. **Q: Why can one unified HomeMind engine serve four different industries?**  
    A: Because search, CSPs, FOL rules, planning, Bayesian networks, and RL are domain-independent AI frameworks parameterized by domain configurations and knowledge bases.
