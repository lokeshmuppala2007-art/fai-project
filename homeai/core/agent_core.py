"""Top-level AgentCore connecting Simulator, Safety Gate, Privacy, Explainability, and AuditLog."""

from __future__ import annotations

from typing import Any

from homeai.core.audit_log import AuditLog
from homeai.core.config import load_all_configs
from homeai.core.explanation import ExplanationStore
from homeai.core.types import (
    ActionStatus,
    CandidateAction,
    ExecutionResult,
    Percept,
    ReasoningTrace,
    SafetyVerdict,
)
from homeai.m01_agents.agents import BaseHomeAgent, UtilityBasedAgent
from homeai.m01_agents.ethics import FairnessConflictResolver, PrivacyManager, SafetyPolicyGate
from homeai.m05_logic.safety_rules import SafetySupervisor
from homeai.simulator.adapter import DeviceAdapter, SimulatedDeviceAdapter
from homeai.simulator.world import SmartHomeSimulator


class AgentCore:
    """Central runtime loop coordinating perception, decision, safety mediation, and logging."""

    def __init__(
        self,
        seed: int = 42,
        agent: BaseHomeAgent | None = None,
        simulator: SmartHomeSimulator | None = None,
        adapter: DeviceAdapter | None = None,
    ) -> None:
        self.configs = load_all_configs()
        self.simulator = simulator or SmartHomeSimulator(configs=self.configs, seed=seed)
        self.adapter = adapter or SimulatedDeviceAdapter(self.simulator)
        self.safety_supervisor = SafetySupervisor()
        self.safety_gate = SafetyPolicyGate()
        self.safety_gate.custom_rules.append(self.safety_supervisor.check_action)
        self.privacy = PrivacyManager(self.configs["routines"]["occupants"])
        self.fairness = FairnessConflictResolver()
        self.explanations = ExplanationStore()
        self.audit_log = AuditLog()
        self.agent = agent or UtilityBasedAgent()
        self.current_percept: Percept = self.simulator.reset(seed=seed)

    def reset(self, seed: int | None = None) -> Percept:
        self.current_percept = self.simulator.reset(seed=seed)
        self.agent.reset()
        self.explanations.clear()
        return self.current_percept

    def evaluate_and_execute(
        self,
        actions: list[CandidateAction],
        *,
        trigger: str = "agent_tick",
        occupant_id: str = "system",
    ) -> tuple[list[ExecutionResult], ReasoningTrace]:
        """Run every CandidateAction through the Safety Supervisor before DeviceAdapter."""
        trace = self.explanations.create_trace(trigger=trigger)
        results: list[ExecutionResult] = []
        worst_verdict = SafetyVerdict.APPROVE

        for action in actions:
            decision = self.safety_gate.evaluate(action, self.current_percept)
            result = self.adapter.execute_action(action, decision)
            result.trace_id = trace.decision_id
            results.append(result)

            if decision.verdict == SafetyVerdict.VETO:
                worst_verdict = SafetyVerdict.VETO
            elif decision.verdict == SafetyVerdict.CONFIRM and worst_verdict != SafetyVerdict.VETO:
                worst_verdict = SafetyVerdict.CONFIRM

            trace.add_step(
                module=action.source_module,
                technique=action.action,
                summary=f"{action.device_id}.{action.action} -> {result.status.value}: {action.reason or result.message}",
                details={"params": action.params, "verdict": decision.verdict.value},
            )
            trace.safety_proof.extend(decision.proof_trace)

            self.audit_log.append(
                trigger=trigger,
                module=action.source_module,
                device_id=action.device_id,
                action=action.action,
                status=result.status.value,
                safety_verdict=decision.verdict.value,
                reason=decision.reason,
                trace_id=trace.decision_id,
                occupant_id=occupant_id,
                details={"params": action.params},
            )

        trace.safety_verdict = worst_verdict.value
        if not trace.summary:
            trace.summary = (
                f"Evaluated {len(actions)} action(s); "
                f"{sum(1 for r in results if r.status == ActionStatus.EXECUTED)} executed."
            )
        self.explanations.record(trace)
        return results, trace

    def step_tick(self) -> tuple[Percept, float, list[ExecutionResult], ReasoningTrace]:
        """Execute one full simulation tick via the active BaseHomeAgent."""
        filtered_percept = self.privacy.filter_percept_for_privacy(self.current_percept)
        candidate_actions = self.agent.act(filtered_percept)
        results, trace = self.evaluate_and_execute(candidate_actions, trigger=f"tick_{filtered_percept.tick}")
        next_percept, reward, _, _ = self.simulator.step(None)
        self.current_percept = next_percept
        return next_percept, reward, results, trace
