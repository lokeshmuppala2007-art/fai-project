"""LLM and offline natural-language interface package."""

from homeai.llm.command_parser import CommandParser
from homeai.llm.langchain_agent import HomeMindLangChainAgent
from homeai.llm.llm_client import LLMCallLog, LLMClient, LLMResponse
from homeai.llm.nlg import GroundedExplainer
from homeai.llm.offline_parser import parse_command_offline, render_trace_template, sanitize_user_text
from homeai.llm.tools import build_homemind_tools

__all__ = [
    "CommandParser",
    "GroundedExplainer",
    "HomeMindLangChainAgent",
    "LLMCallLog",
    "LLMClient",
    "LLMResponse",
    "build_homemind_tools",
    "parse_command_offline",
    "render_trace_template",
    "sanitize_user_text",
]
