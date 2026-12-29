"""Explainability store for HomeMind decisions (Requirement C5)."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from typing import Iterable
import uuid

from homeai.core.types import ReasoningStep, ReasoningTrace


class ExplanationStore:
    """Stores recent ReasoningTrace objects and answers 'Why?' queries."""

    def __init__(self, max_entries: int = 500) -> None:
        self._traces: deque[ReasoningTrace] = deque(maxlen=max_entries)
        self._by_id: dict[str, ReasoningTrace] = {}

    def create_trace(self, trigger: str, summary: str = "") -> ReasoningTrace:
        trace_id = uuid.uuid4().hex[:10]
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        trace = ReasoningTrace(
            decision_id=trace_id,
            timestamp=ts,
            trigger=trigger,
            summary=summary,
        )
        return trace

    def record(self, trace: ReasoningTrace) -> None:
        if len(self._traces) == self._traces.maxlen:
            oldest = self._traces[0]
            self._by_id.pop(oldest.decision_id, None)
        self._traces.append(trace)
        self._by_id[trace.decision_id] = trace

    def get(self, decision_id: str) -> ReasoningTrace | None:
        return self._by_id.get(decision_id)

    def latest(self) -> ReasoningTrace | None:
        return self._traces[-1] if self._traces else None

    def find_by_keyword(self, keyword: str) -> list[ReasoningTrace]:
        kw = keyword.lower().strip()
        matches: list[ReasoningTrace] = []
        for trace in reversed(self._traces):
            haystack = " ".join(
                [trace.trigger, trace.summary]
                + [s.summary for s in trace.steps]
                + trace.safety_proof
            ).lower()
            if kw in haystack:
                matches.append(trace)
        return matches

    def all_traces(self) -> list[ReasoningTrace]:
        return list(self._traces)

    def clear(self) -> None:
        self._traces.clear()
        self._by_id.clear()
