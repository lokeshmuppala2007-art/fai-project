# HomeMind 5-Minute Live Demo Script (Section 16)

Use **Page 14 (`Settings & 5-Min Demo`)** in the Streamlit app for automated step-by-step playback, or walk through each module page in sequence (~35 seconds per step):

1. **(0:00 - 0:35) Module I — Agents, PEAS & Ethics** (`Page 3: M1 Agents & Ethics`)
   - Show the PEAS table, 6-axis environment classification, and the Narrow AI map.
   - Run the 5-agent comparison and contrast `SimpleReflexAgent` vs `UtilityBasedAgent` vs `LearningAgent`.
2. **(0:35 - 1:15) Modules II & III — Search & Gas Evacuation** (`Page 4 & Page 5`)
   - Trigger a fire/gas block at `(2, 4)` and watch **BFS vs UCS vs A*** find the evacuation route with live counters (nodes expanded, path cost).
3. **(1:15 - 1:50) Module IV — Games & Appliance CSP** (`Page 6: M4 Games & CSP`)
   - Play one move of Connect-Four against **MCTS**, click **Hint** to see Alpha-Beta pruning stats, and open the **Appliance Scheduler** tab to show the optimal off-peak TOU schedule under the 4500 W grid cap.
4. **(1:50 - 2:30) Modules V & VI — Logic, Wumpus & Ontology** (`Page 7 & Page 8`)
   - Ask `"Is the kitchen safe?"` and inspect the backward-chaining proof tree.
   - Run **Wumpus World (Home Hazard Explorer skin)** and query `HomeOntology` (`"Kitchen devices > 1 kW"`).
5. **(2:30 - 3:10) Module VII — Planning & Replanning** (`Page 9: M7 Planner Studio` or `Page 2: Chat`)
   - Say `"I'm going to bed, get the house ready and keep the bill low."`
   - Show the **HTN** plan, **POP** causal links & flexible linearizations, and execute `"good_night"` with mid-plan failure on `light_kitchen` to trigger automatic replanning.
6. **(3:10 - 3:45) Module VIII — Uncertainty & Bayesian Reasoning** (`Page 10: M8 Probabilistic Reasoning`)
   - Toggle noisy evidence (`Motion=False`, `PhoneWiFi=True`, `PowerUse=high`) to show `P(Occupied)` and sensor-fault diagnosis; inspect `P(FireStart | Smoke, CO)` and the Expected-Utility decision.
7. **(3:45 - 4:25) Module IX — Machine Learning & RL Thermostat** (`Page 11: M9 ML & RL Lab`)
   - Display exported Decision Tree IF-THEN rules, monotone EM routine clustering log-likelihood, and the **Q-Learning** thermostat curve + cost savings over the fixed schedule.
8. **(4:25 - 5:00) Module X, Ethics & Audit Trail** (`Page 12 & Page 13`)
   - Open Healthcare, Finance (30-day flagship), Agriculture, and Governance KPIs (showing the compliance checker catching violations), and finish on **Page 13** with `"Why?"` traces, the append-only audit log, and `"Forget My Data"`.
