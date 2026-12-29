"""Full Cross-Module Orchestrator connecting Modules I-X and LangChain/Offline NLI."""

from __future__ import annotations

from typing import Any

import numpy as np

from homeai.core.agent_core import AgentCore
from homeai.core.config import load_settings
from homeai.core.types import (
    ActionStatus,
    CandidateAction,
    HomeCommand,
    ReasoningTrace,
    SafetyVerdict,
)
from homeai.llm.command_parser import CommandParser
from homeai.llm.llm_client import LLMClient
from homeai.llm.nlg import GroundedExplainer
from homeai.m02_uninformed.problem import EvacuationProblem, GridNavigationProblem
from homeai.m02_uninformed.ucs import uniform_cost_search
from homeai.m03_informed.astar import astar_search
from homeai.m03_informed.heuristics import make_grid_heuristic
from homeai.m04_games_csp.appliance_csp import solve_optimal_appliance_schedule
from homeai.m06_knowledge.event_calculus import EventCalculusEngine, build_sample_home_timeline
from homeai.m06_knowledge.frames import build_home_frame_system
from homeai.m06_knowledge.ontology import build_home_ontology
from homeai.m07_planning.htn import htn_plan
from homeai.m07_planning.pddl_parser import build_routine_planning_problem
from homeai.m07_planning.planning_agent import ground_action_to_candidate
from homeai.m07_planning.pop import partial_order_plan
from homeai.m08_uncertainty.decision_utility import decide_hazard_escalation, decide_preheat
from homeai.m08_uncertainty.home_networks import (
    build_hazard_network,
    build_occupancy_network,
    evidence_from_percept,
)
from homeai.m08_uncertainty.variable_elimination import variable_elimination_ask
from homeai.m09_learning.learning_agent import HomeMindLearningSuite
from homeai.m10_applications.agriculture import run_agriculture_scenario
from homeai.m10_applications.finance import run_finance_30day_scenario
from homeai.m10_applications.governance import run_governance_scenario
from homeai.m10_applications.healthcare import run_healthcare_scenario


ROOM_CENTERS = {
    "Living Room": (2, 2),
    "Kitchen": (9, 2),
    "Hallway": (4, 5),
    "Bedroom 1": (1, 7),
    "Bathroom": (4, 7),
    "Bedroom 2": (7, 7),
    "Balcony/Garden": (10, 6),
}


class HomeMindOrchestrator:
    """Top-level Learning Agent orchestrating all 10 FAI syllabus modules."""

    def __init__(self, seed: int = 42, llm_client: LLMClient | None = None) -> None:
        self.settings = load_settings()
        self.seed = seed
        self.core = AgentCore(seed=seed)
        self.llm_client = llm_client or LLMClient(self.settings)
        self.parser = CommandParser(self.llm_client)
        self.explainer = GroundedExplainer(self.llm_client)

        # Module VIII Bayesian Networks
        self.occ_bn = build_occupancy_network()
        self.haz_bn, _ = build_hazard_network()

        # Module VI Knowledge Representation
        self.frames = build_home_frame_system()
        self.ontology = build_home_ontology()
        self.event_calculus: EventCalculusEngine = build_sample_home_timeline()

        # Module IX Learning Suite (loaded or trained deterministically)
        self.learning = HomeMindLearningSuite.load_or_train(seed=seed)
        if hasattr(self.core.agent, "attach_learned_policy"):
            self.learning.wire_into_learning_agent(self.core.agent)  # type: ignore[arg-type]

        # Feed learned Decision Tree rules into KB
        _, self.learned_rules = self.learning.export_rules_to_kb()

    # ------------------------------------------------------------------
    # Tool backends exposed to LangChain tools & UI
    # ------------------------------------------------------------------
    def tool_check_safety(self, device_id: str, action: str, user_confirmed: bool = False) -> dict[str, Any]:
        cand = CandidateAction(device_id, action, user_confirmed=user_confirmed)
        dec = self.core.safety_gate.evaluate(cand, self.core.current_percept)
        return {
            "verdict": dec.verdict.value,
            "reason": dec.reason,
            "risk_level": dec.risk_level.value,
            "proof": dec.proof_trace,
        }

    def tool_estimate_occupancy(self) -> dict[str, Any]:
        occ_ev, _ = evidence_from_percept(self.core.current_percept)
        post = variable_elimination_ask(self.occ_bn, "Occupied", occ_ev)
        return {"p_occupied": round(post[True], 4), "evidence": occ_ev}

    def tool_hazard_probability(self) -> dict[str, Any]:
        _, haz_ev = evidence_from_percept(self.core.current_percept)
        p_fire = variable_elimination_ask(self.haz_bn, "FireStart", haz_ev)[True]
        p_gas = variable_elimination_ask(self.haz_bn, "GasLeak", haz_ev)[True]
        return {"p_fire": round(p_fire, 4), "p_gas": round(p_gas, 4), "evidence": haz_ev}

    def tool_find_path(self, target_room: str, mode: str = "astar") -> dict[str, Any]:
        start = self.core.current_percept.robot_pos
        if mode == "evacuation":
            evac = EvacuationProblem.from_simulator(self.core.simulator, start=start)
            res = uniform_cost_search(evac) if mode == "evacuation" else astar_search(evac, make_grid_heuristic("evacuation", goals=evac.exits))
            return {"found": res.found, "algorithm": res.algorithm, "path": res.states, "cost": res.path_cost}
        goal = ROOM_CENTERS.get(target_room, (9, 2))
        prob = GridNavigationProblem.from_simulator(self.core.simulator, start=start, goal=goal)
        res = astar_search(prob, make_grid_heuristic("manhattan", goal=goal)) if mode == "astar" else uniform_cost_search(prob)
        return {"found": res.found, "algorithm": res.algorithm, "path": res.states, "cost": res.path_cost}

    def tool_schedule_appliances(self, constraints: str = "low_cost") -> dict[str, Any]:
        opt = solve_optimal_appliance_schedule()
        return {
            "solved": opt["result"].solved,
            "schedule": opt["result"].assignment,
            "total_cost_rs": opt["total_cost_rs"],
        }

    def tool_plan_routine(self, routine_name: str) -> dict[str, Any]:
        prob = build_routine_planning_problem(routine_name)
        htn = htn_plan(prob)
        pop = partial_order_plan(prob)
        return {
            "routine": routine_name,
            "htn_plan": htn.action_names,
            "pop_causal_links": pop.details.get("causal_links", []),
        }

    def tool_predict_preference(self) -> dict[str, Any]:
        p = self.core.current_percept
        scene = self.learning.recommend_scene(p)
        living = p.room_sensors["Living Room"]
        occ = int(any(s["motion"] for s in p.room_sensors.values()))
        light_pred = int(self.learning.light_tree.predict(np.array([[occ, living["lux"], p.hour, int(living["motion"]), int(p.is_weekend)]], dtype=object))[0])
        return {"recommended_scene": scene, "predicted_light_on": bool(light_pred)}

    def tool_energy_report(self) -> dict[str, Any]:
        fin = run_finance_30day_scenario(seed=self.seed)
        return fin["kpis"]

    # ------------------------------------------------------------------
    # End-to-End Orchestration (Scenarios A-E + Generic Commands)
    # ------------------------------------------------------------------
    def handle_user_request(self, text: str, *, user_confirmed: bool = False) -> dict[str, Any]:
        cmd, parse_meta = self.parser.parse(text)
        res = self.execute_command(cmd, user_confirmed=user_confirmed)
        trace = res["trace"]
        explanation = self.explainer.explain(trace)
        res["command"] = cmd.model_dump()
        res["parse_meta"] = parse_meta
        res["explanation"] = explanation
        return res

    def execute_command(self, cmd: HomeCommand, *, user_confirmed: bool = False) -> dict[str, Any]:
        trace = self.core.explanations.create_trace(trigger=f"command:{cmd.intent}")
        percept = self.core.current_percept

        # SCENARIO A & Routine Activation (Good Night / Leaving Home / Movie Night / Morning / Guests)
        if cmd.intent == "activate_routine":
            routine = cmd.targets[0] if cmd.targets else "good_night"
            occ_info = self.tool_estimate_occupancy()
            trace.add_step(
                "Module VIII",
                "Occupancy Bayesian Network (VE)",
                f"Estimated P(Occupied)={occ_info['p_occupied']:.3f} from {occ_info['evidence']}.",
                occ_info,
            )

            prob = build_routine_planning_problem(routine)
            htn_res = htn_plan(prob)
            pop_res = partial_order_plan(prob)
            trace.add_step(
                "Module VII",
                "HTN & POP Planners",
                f"Planned '{routine}' with {len(htn_res.actions)} actions ({len(pop_res.details.get('linearizations', []))} flexible POP linearizations).",
                {"htn": htn_res.action_names, "causal_links": pop_res.details.get("causal_links", [])[:4]},
            )

            # Module IV Appliance CSP when low_cost or bedtime
            csp_out = None
            if "low_cost" in cmd.constraints or routine == "good_night":
                csp_out = solve_optimal_appliance_schedule()
                trace.add_step(
                    "Module IV",
                    "Appliance Scheduling CSP (MAC+Branch&Bound)",
                    f"Scheduled overnight appliances off-peak: {csp_out['result'].assignment} (Rs.{csp_out['total_cost_rs']}).",
                    {"schedule": csp_out["result"].assignment},
                )

            # Module IX Q-learning night thermostat setpoint
            rl_actions = self.learning.make_rl_policy_for_agent()(percept)
            ac_acts = [a for a in rl_actions if a.device_id == "ac_living"]
            if ac_acts:
                trace.add_step(
                    "Module IX",
                    "Q-Learning Thermostat Policy",
                    f"Policy selected {ac_acts[0].action} ({ac_acts[0].params}) for tariff={percept.tariff_band}.",
                )

            # Execute plan actions via Safety Supervisor (Modules I & V)
            cands = [ground_action_to_candidate(a, user_confirmed=user_confirmed) for a in htn_res.actions]
            if "low_cost" in cmd.constraints and ac_acts:
                cands.append(ac_acts[0])

            exec_results, safety_trace = self.core.evaluate_and_execute(cands, trigger=f"routine:{routine}")
            trace.steps.extend(safety_trace.steps)
            trace.safety_verdict = safety_trace.safety_verdict
            trace.safety_proof = safety_trace.safety_proof
            pending = [r.action.device_id for r in exec_results if r.status == ActionStatus.PENDING_CONFIRMATION]
            trace.summary = (
                f"Executed routine '{routine}' ({sum(1 for r in exec_results if r.status == ActionStatus.EXECUTED)}/{len(exec_results)} actions executed)."
            )
            self.core.explanations.record(trace)
            return {
                "status": "pending_confirmation" if pending else "ok",
                "routine": routine,
                "plan": htn_res.action_names,
                "appliance_schedule": csp_out["result"].assignment if csp_out else None,
                "pending_confirmations": pending,
                "results": exec_results,
                "trace": trace,
            }

        # SCENARIO B: Emergency Gas/Fire/Safety Query + Fast Navigation / Evacuation
        if cmd.intent == "safety_query":
            target_room = cmd.targets[0] if cmd.targets else "Kitchen"
            if cmd.parameters.get("hazard_hint") == "gas":
                # Ensure sensor reflects user report if simulator hasn't spiked yet
                if self.core.current_percept.room_sensors["Kitchen"]["gas_level"] < 0.4:
                    self.core.simulator.trigger_event("gas_leak", "Kitchen")
                    self.core.current_percept = self.core.simulator.step()[0]

            haz_info = self.tool_hazard_probability()
            trace.add_step(
                "Module VIII",
                "Hazard Bayesian Network (Noisy-OR)",
                f"Computed P(GasLeak)={haz_info['p_gas']:.3f}, P(FireStart)={haz_info['p_fire']:.3f}.",
                haz_info,
            )

            alerts = self.core.safety_supervisor.derive_alerts(self.core.current_percept)
            nat_q = self.core.safety_supervisor.answer_natural_query(cmd.raw_text or f"Is {target_room} safe?", self.core.current_percept)
            trace.add_step(
                "Module V & VI",
                "FOL Forward & Backward Chaining",
                f"Safety KB derived alerts={alerts['derived_alerts']}; {nat_q['answer']}",
                {"alerts": alerts["derived_alerts"], "proof": nat_q["proof"]},
            )

            # Navigation (A*) + Evacuation (UCS)
            nav = self.tool_find_path(target_room, mode="astar")
            evac = self.tool_find_path(target_room, mode="evacuation")
            trace.add_step(
                "Module II & III",
                "A* Navigation & UCS Evacuation",
                f"A* path to {target_room} ({len(nav['path'])} cells, cost={nav['cost']}); UCS evacuation exit={evac['path'][-1] if evac['path'] else 'none'}.",
            )

            eu_dec = decide_hazard_escalation(haz_info["p_fire"], p_gas=haz_info["p_gas"])
            trace.add_step(
                "Module VIII & I",
                "Expected Utility Decision",
                f"Escalation recommendation: {eu_dec['recommended_action']}.",
                eu_dec,
            )

            # Propose shutting gas_valve (requires confirmation unless user_confirmed) and turning off oven_stove
            actions_to_check = []
            if haz_info["p_gas"] > 0.2 or cmd.parameters.get("hazard_hint") == "gas":
                actions_to_check.append(
                    CandidateAction("oven_stove", "turn_off", source_module="Module V (Safety)", reason="Turn off ignition source in gas zone.")
                )
                actions_to_check.append(
                    CandidateAction("gas_valve", "close", source_module="Module VIII/I", reason="Shut off main gas valve.", user_confirmed=user_confirmed)
                )

            exec_results, safety_trace = self.core.evaluate_and_execute(actions_to_check, trigger="emergency_safety")
            trace.steps.extend(safety_trace.steps)
            trace.safety_verdict = safety_trace.safety_verdict
            trace.safety_proof = nat_q["proof"] + safety_trace.safety_proof
            trace.summary = f"Safety assessment for {target_room}: {nat_q['answer']}"
            self.core.explanations.record(trace)
            return {
                "status": "ok",
                "hazard_info": haz_info,
                "safety_answer": nat_q,
                "astar_path": nav["path"],
                "evacuation_path": evac["path"],
                "escalation": eu_dec,
                "results": exec_results,
                "trace": trace,
            }

        # SCENARIO C: Why Query (Backward Chaining + BN + RL + Event Calculus)
        if cmd.intent == "ask_why":
            question = cmd.parameters.get("question", cmd.raw_text)
            bc_res = self.core.safety_supervisor.answer_natural_query(question, self.core.current_percept)
            occ_info = self.tool_estimate_occupancy()
            stove_1805, ec_trace = self.event_calculus.holds_at("On(oven_stove)", 18 * 60 + 5)
            latest_trace = self.core.explanations.latest()

            trace.add_step("Module V", "FOL Backward Chaining", bc_res["answer"], {"proof": bc_res["proof"]})
            trace.add_step("Module VIII", "Occupancy BN", f"Current P(Occupied)={occ_info['p_occupied']:.3f}.")
            trace.add_step("Module VI", "Event Calculus", f"Timeline check On(oven_stove)@18:05={stove_1805}.", {"trace": ec_trace})
            if latest_trace is not None:
                trace.add_step("Module I/IX", "Audit & Policy History", f"Latest prior decision: {latest_trace.summary}")
            trace.safety_proof = bc_res["proof"]
            trace.summary = bc_res["answer"]
            self.core.explanations.record(trace)
            return {"status": "ok", "answer": bc_res["answer"], "proof": bc_res["proof"], "trace": trace}

        # Appliance Scheduling CSP
        if cmd.intent == "schedule_appliances":
            opt = solve_optimal_appliance_schedule()
            trace.add_step(
                "Module IV",
                "Appliance CSP (MAC + Branch&Bound)",
                f"Solved schedule: {opt['result'].assignment} at total tariff cost Rs.{opt['total_cost_rs']}.",
            )
            trace.summary = f"Optimal TOU appliance schedule computed (Rs.{opt['total_cost_rs']})."
            self.core.explanations.record(trace)
            return {"status": "ok", "schedule": opt["result"].assignment, "cost_rs": opt["total_cost_rs"], "trace": trace}

        # Robot Navigation
        if cmd.intent == "navigate_robot":
            target = cmd.targets[0] if cmd.targets else "Kitchen"
            nav = self.tool_find_path(target, mode="astar")
            if nav["found"] and nav["path"]:
                act = CandidateAction("patrol_robot", "move", {"pos": nav["path"][-1]}, source_module="Module III (A*)", reason=f"Navigate to {target}")
                self.core.evaluate_and_execute([act], trigger="navigate_robot")
            trace.add_step("Module III", "A* Search", f"Path to {target}: {len(nav['path'])} steps, cost={nav['cost']}.")
            trace.summary = f"Robot routed to {target} via A* ({len(nav['path'])} steps)."
            self.core.explanations.record(trace)
            return {"status": "ok", **nav, "trace": trace}

        # Device Control
        if cmd.intent == "control_device":
            dev_id = cmd.targets[0] if cmd.targets else "light_living"
            action_name = cmd.parameters.get("action", "turn_on")
            params = {k: v for k, v in cmd.parameters.items() if k != "action"}
            cand = CandidateAction(dev_id, action_name, params=params, source_module="LLM/Offline NLI", reason=cmd.raw_text, user_confirmed=user_confirmed)
            exec_res, s_trace = self.core.evaluate_and_execute([cand], trigger="user_control")
            s_trace.summary = f"{dev_id}.{action_name} -> {exec_res[0].status.value}: {exec_res[0].message}"
            return {"status": exec_res[0].status.value, "results": exec_res, "trace": s_trace}

        # Energy Report
        if cmd.intent == "energy_report":
            fin = run_finance_30day_scenario(seed=self.seed)
            trace.add_step("Module X (Finance)", "30-Day Evaluation", f"30-day savings Rs.{fin['savings_30d_rs']} ({fin['savings_pct']}%).")
            trace.summary = f"Finance report: projected bill Rs.{fin['optimized_30d_cost_rs']}, savings {fin['savings_pct']}%."
            self.core.explanations.record(trace)
            return {"status": "ok", "finance": fin, "trace": trace}

        # Domain Pack Query
        if cmd.intent == "domain_pack_query":
            domain = cmd.targets[0] if cmd.targets else "finance"
            if domain == "healthcare":
                out = run_healthcare_scenario()
            elif domain == "agriculture":
                out = run_agriculture_scenario(seed=self.seed)
            elif domain == "governance":
                out = run_governance_scenario()
            else:
                out = run_finance_30day_scenario(seed=self.seed)
            trace.add_step(f"Module X ({domain.capitalize()})", "Domain Pack Scenario", f"KPIs: {out['kpis']}")
            trace.summary = f"Ran {domain} domain pack scenario."
            self.core.explanations.record(trace)
            return {"status": "ok", "domain_output": out, "trace": trace}

        # Default State Query
        occ_info = self.tool_estimate_occupancy()
        pref_info = self.tool_predict_preference()
        trace.add_step("Module VIII", "Occupancy BN", f"P(Occupied)={occ_info['p_occupied']:.3f}")
        trace.add_step("Module IX", "k-NN & DecisionTree", f"Recommended scene: {pref_info['recommended_scene']}")
        trace.summary = f"Home status at {percept.sim_time_str}: P(Occupied)={occ_info['p_occupied']:.2f}, scene={pref_info['recommended_scene']}."
        self.core.explanations.record(trace)
        return {"status": "ok", "occupancy": occ_info, "preference": pref_info, "trace": trace}

    # ------------------------------------------------------------------
    # Explicit Scenario D (Elderly Fall) & Scenario E (Weekly Self-Improvement)
    # ------------------------------------------------------------------
    def run_elderly_fall_scenario(self, *, pre_authorized: bool = False, user_confirmed: bool = False) -> dict[str, Any]:
        """Scenario D: Wearable fall -> Healthcare BN -> EU escalation -> Unlock front door (HIGH risk)."""
        self.core.simulator.trigger_event("elderly_fall", "meera")
        self.core.current_percept = self.core.simulator.step()[0]
        hc = run_healthcare_scenario(fall_triggered=True, pre_authorized_paramedics=pre_authorized)

        trace = self.core.explanations.create_trace(trigger="scenario_d:elderly_fall")
        trace.add_step("Module X (Healthcare)", "Fall Detection BN", f"P(TrueFall | wearable, no motion) = {hc['p_fall']}")
        trace.add_step("Module VIII", "Expected Utility Escalation", f"Decision: {hc['escalation']['decision']}")

        unlock_cand = CandidateAction(
            "front_door_lock",
            "unlock",
            source_module="Module X (Healthcare)",
            reason="Unlock front door for paramedics following high-confidence elderly fall.",
            pre_authorized=pre_authorized,
            user_confirmed=user_confirmed,
        )
        exec_res, s_trace = self.core.evaluate_and_execute([unlock_cand], trigger="scenario_d:elderly_fall")
        trace.steps.extend(s_trace.steps)
        trace.safety_verdict = s_trace.safety_verdict
        trace.safety_proof = s_trace.safety_proof
        trace.summary = f"Elderly fall scenario: P(Fall)={hc['p_fall']}, door action={exec_res[0].status.value}."
        self.core.explanations.record(trace)
        return {"healthcare": hc, "door_result": exec_res[0], "trace": trace}

    def run_weekly_self_improvement(self) -> dict[str, Any]:
        """Scenario E: Retrain DT/BN/EM/Q-table and report before/after metrics."""
        report = self.learning.weekly_self_improvement_cycle()
        trace = self.core.explanations.create_trace(trigger="scenario_e:weekly_learning")
        trace.add_step("Module IX", "Learning Agent Self-Improvement", f"Weekly retraining metrics: {report}")
        trace.summary = f"Weekly self-improvement complete: RL daily cost Rs.{report['after_rl_cost_rs']}."
        self.core.explanations.record(trace)
        return {"report": report, "trace": trace}
