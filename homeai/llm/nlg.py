"""Grounded Natural Language Generation (NLG) from ReasoningTrace objects."""

from __future__ import annotations

from homeai.core.types import ReasoningTrace
from homeai.llm.llm_client import LLMClient
from homeai.llm.offline_parser import render_trace_template


class GroundedExplainer:
    """Generates user-friendly explanations grounded strictly in ReasoningTrace facts."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or LLMClient()

    def explain(self, trace: ReasoningTrace) -> str:
        fallback = lambda: render_trace_template(trace)
        if not self.llm_client.is_online():
            return fallback()

        prompt = (
            "Summarize the following HomeMind reasoning trace in 2-4 clear sentences for a homeowner. "
            "Use ONLY facts explicitly present in the trace below; do not invent numbers, devices, or actions.\n\n"
            f"{trace.to_plain_text()}"
        )
        resp = self.llm_client.generate_text(prompt, offline_fallback_fn=fallback)
        text = resp.text.strip()
        # Grounding sanity check: must mention safety verdict or core summary words if LLM responded
        if not text or (trace.safety_verdict not in text.lower() and not resp.fallback_used):
            return f"{text} [Grounded Safety Verdict: {trace.safety_verdict}]"
        return text
