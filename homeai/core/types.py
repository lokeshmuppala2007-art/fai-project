"""Shared data models and schemas used across HomeMind modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class SafetyVerdict(str, Enum):
    APPROVE = "approve"
    CONFIRM = "confirm"
    VETO = "veto"


class ActionStatus(str, Enum):
    EXECUTED = "executed"
    PENDING_CONFIRMATION = "pending_confirmation"
    VETOED = "vetoed"
    FAILED = "failed"
    NOOP = "noop"


ALLOWED_INTENTS = (
    "control_device",
    "activate_routine",
    "query_state",
    "ask_why",
    "schedule_appliances",
    "set_preference",
    "navigate_robot",
    "safety_query",
    "energy_report",
    "domain_pack_query",
)

IntentType = Literal[
    "control_device",
    "activate_routine",
    "query_state",
    "ask_why",
    "schedule_appliances",
    "set_preference",
    "navigate_robot",
    "safety_query",
    "energy_report",
    "domain_pack_query",
]


class HomeCommand(BaseModel):
    """Structured command parsed from natural language (Section 8)."""

    intent: IntentType
    targets: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    constraints: list[str] = Field(default_factory=list)
    urgency: Literal["low", "normal", "high", "emergency"] = "normal"
    needs_confirmation: bool = False
    raw_text: str = ""
    parser_source: str = "offline"


@dataclass
class DeviceState:
    device_id: str
    name: str
    device_type: str
    room: str
    state: str
    power_watts: float
    risk_level: RiskLevel
    pos: tuple[int, int]
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def is_active(self) -> bool:
        return self.state in {"on", "open", "armed", "moving", "running"}


@dataclass
class Percept:
    """Observable world percept passed to agents at each simulation tick."""

    tick: int
    sim_time_str: str
    hour: int
    day_of_week: int
    is_weekend: bool
    outdoor_temp_c: float
    raining: bool
    tariff_band: str
    tariff_rate: float
    room_sensors: dict[str, dict[str, Any]]
    device_states: dict[str, dict[str, Any]]
    wearable: dict[str, Any] = field(default_factory=dict)
    robot_pos: tuple[int, int] = (2, 2)
    grid_hazards: dict[tuple[int, int], str] = field(default_factory=dict)
    messages: list[str] = field(default_factory=list)


@dataclass
class CandidateAction:
    """A proposed action before passing through the Safety Supervisor."""

    device_id: str
    action: str
    params: dict[str, Any] = field(default_factory=dict)
    source_module: str = "Core"
    reason: str = ""
    user_confirmed: bool = False
    pre_authorized: bool = False


@dataclass
class SafetyDecision:
    verdict: SafetyVerdict
    reason: str
    risk_level: RiskLevel
    proof_trace: list[str] = field(default_factory=list)
    matched_rules: list[str] = field(default_factory=list)


@dataclass
class ReasoningStep:
    module: str
    technique: str
    summary: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReasoningTrace:
    """End-to-end explainability record for a single decision or command."""

    decision_id: str
    timestamp: str
    trigger: str
    summary: str
    steps: list[ReasoningStep] = field(default_factory=list)
    safety_verdict: str = "approve"
    safety_proof: list[str] = field(default_factory=list)

    def add_step(
        self,
        module: str,
        technique: str,
        summary: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.steps.append(
            ReasoningStep(
                module=module,
                technique=technique,
                summary=summary,
                details=details or {},
            )
        )

    def to_plain_text(self) -> str:
        lines = [
            f"Decision [{self.decision_id}] ({self.timestamp})",
            f"Trigger: {self.trigger}",
            f"Summary: {self.summary}",
            f"Safety Verdict: {self.safety_verdict}",
            "Reasoning Steps:",
        ]
        for idx, step in enumerate(self.steps, start=1):
            lines.append(f"  {idx}. [{step.module} | {step.technique}] {step.summary}")
        if self.safety_proof:
            lines.append("Safety Proof:")
            for p in self.safety_proof:
                lines.append(f"  - {p}")
        return "\n".join(lines)


@dataclass
class ExecutionResult:
    action: CandidateAction
    status: ActionStatus
    safety_decision: SafetyDecision
    message: str
    trace_id: str = ""
