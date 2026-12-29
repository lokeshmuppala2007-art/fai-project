"""Clean DeviceAdapter interface decoupling HomeMind from simulated or real backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from homeai.core.types import CandidateAction, ExecutionResult, RiskLevel, SafetyDecision, SafetyVerdict
from homeai.simulator.world import SmartHomeSimulator


class DeviceAdapter(ABC):
    """Abstract adapter so Home Assistant / MQTT drivers can be plugged in later."""

    @abstractmethod
    def get_device_states(self) -> dict[str, dict[str, Any]]:
        """Return current device state dictionary."""

    @abstractmethod
    def execute_action(self, action: CandidateAction, safety_decision: SafetyDecision) -> ExecutionResult:
        """Execute a candidate action ONLY when approved by the Safety Supervisor."""


class SimulatedDeviceAdapter(DeviceAdapter):
    """DeviceAdapter implementation backed by SmartHomeSimulator."""

    def __init__(self, simulator: SmartHomeSimulator) -> None:
        self.simulator = simulator

    def get_device_states(self) -> dict[str, dict[str, Any]]:
        return self.simulator.registry.snapshot()

    def execute_action(self, action: CandidateAction, safety_decision: SafetyDecision) -> ExecutionResult:
        from homeai.core.types import ActionStatus

        if safety_decision.verdict == SafetyVerdict.VETO:
            return ExecutionResult(
                action=action,
                status=ActionStatus.VETOED,
                safety_decision=safety_decision,
                message=f"VETOED: {safety_decision.reason}",
            )

        if safety_decision.verdict == SafetyVerdict.CONFIRM and not (action.user_confirmed or action.pre_authorized):
            return ExecutionResult(
                action=action,
                status=ActionStatus.PENDING_CONFIRMATION,
                safety_decision=safety_decision,
                message=f"CONFIRMATION REQUIRED: {safety_decision.reason}",
            )

        ok, msg = self.simulator.apply_raw_action(action.device_id, action.action, action.params)
        return ExecutionResult(
            action=action,
            status=ActionStatus.EXECUTED if ok else ActionStatus.FAILED,
            safety_decision=safety_decision,
            message=msg,
        )
