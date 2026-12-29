"""Tool-calling LangChain agent wrapper with deterministic offline dispatch."""

from __future__ import annotations

from typing import Any

from homeai.llm.command_parser import CommandParser
from homeai.llm.llm_client import LLMClient
from homeai.llm.nlg import GroundedExplainer
from homeai.llm.tools import build_homemind_tools


class HomeMindLangChainAgent:
    """High-level NL interface delegating all decisions to Orchestrator/AgentCore."""

    def __init__(self, orchestrator: Any, llm_client: LLMClient | None = None) -> None:
        self.orchestrator = orchestrator
        self.llm_client = llm_client or LLMClient()
        self.parser = CommandParser(self.llm_client)
        self.explainer = GroundedExplainer(self.llm_client)
        self.tools = build_homemind_tools(orchestrator)

    def handle_message(self, user_text: str, user_confirmed: bool = False) -> dict[str, Any]:
        command, parse_meta = self.parser.parse(user_text)
        result = self.orchestrator.execute_command(command, user_confirmed=user_confirmed)
        trace = result.get("trace")
        explanation = self.explainer.explain(trace) if trace is not None else result.get("message", "")
        return {
            "command": command.model_dump(),
            "parse_meta": parse_meta,
            "result": result,
            "explanation": explanation,
        }
