"""
Module I (Introduction to AI - Recent Advancements) - Resilient LLM Client Layer.

Implements:
  (a) Syllabus Module I (Week 1 Lab): Secure API management (.env), provider switching
      (Gemini / OpenAI / Offline), timeouts, exponential-backoff retries, HTTP 429 rate-limit
      handling, caching, request/response logging, and graceful offline fallback.
  (b) Plain idea: The LLM is used strictly as an optional natural-language interface. If no API
      key is present or a network error occurs, `LLMClient` seamlessly reports offline status
      without crashing so the syllabus decision core remains 100% operational.
  (c) Complexity: O(1) cache lookup; up to O(max_retries) attempts per uncached call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import logging
import time
from typing import Any, Callable, Type, TypeVar

from pydantic import BaseModel

from homeai.core.config import AppSettings, load_settings

logger = logging.getLogger("homeai.llm")
TModel = TypeVar("TModel", bound=BaseModel)


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    cached: bool = False
    fallback_used: bool = False
    latency_ms: float = 0.0
    error: str | None = None
    parsed: Any = None


@dataclass
class LLMCallLog:
    timestamp: str
    provider: str
    model: str
    mode: str
    cached: bool
    latency_ms: float
    status: str
    prompt_preview: str
    error: str | None = None


class RateLimitError(RuntimeError):
    """Raised when an API provider responds with HTTP 429 / quota limit."""


def _is_rate_limit_exception(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "rate limit" in msg or "resource_exhausted" in msg or "quota" in msg


def _extract_message_text(msg: Any) -> str:
    """Extract plain text from LangChain AIMessage string or block-list content."""
    content = getattr(msg, "content", msg)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(p for p in parts if p).strip()
    return str(content)


class LLMClient:
    """Provider-agnostic LLM client with backoff retries, 429 handling, cache, and offline fallback."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        transport_override: Callable[[str, Type[BaseModel] | None], Any] | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self._sleep = sleep_fn
        self._transport_override = transport_override
        self._cache: dict[str, Any] = {}
        self.call_logs: list[LLMCallLog] = []

    @property
    def active_provider(self) -> str:
        """Return effective provider ('offline' if requested or if API key is missing)."""
        if self._transport_override is not None and self.settings.llm_provider != "offline":
            return self.settings.llm_provider
        if self.settings.llm_provider == "gemini" and self.settings.google_api_key:
            return "gemini"
        if self.settings.llm_provider == "openai" and self.settings.openai_api_key:
            return "openai"
        return "offline"

    @property
    def active_model(self) -> str:
        prov = self.active_provider
        if prov == "gemini":
            return self.settings.gemini_model
        if prov == "openai":
            return self.settings.openai_model
        return "offline-template-parser"

    def is_online(self) -> bool:
        return self.active_provider != "offline"

    def _cache_key(self, mode: str, prompt: str, schema_name: str = "") -> str:
        raw = f"{self.active_provider}:{self.active_model}:{mode}:{schema_name}:{prompt}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _record_log(
        self,
        *,
        provider: str,
        model: str,
        mode: str,
        cached: bool,
        latency_ms: float,
        status: str,
        prompt: str,
        error: str | None = None,
    ) -> None:
        preview = prompt.replace("\n", " ")[:90]
        self.call_logs.append(
            LLMCallLog(
                timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                provider=provider,
                model=model,
                mode=mode,
                cached=cached,
                latency_ms=round(latency_ms, 2),
                status=status,
                prompt_preview=preview,
                error=error,
            )
        )

    def _build_langchain_chat_model(self) -> Any:
        prov = self.active_provider
        if prov == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                model=self.settings.gemini_model,
                google_api_key=self.settings.google_api_key,
                temperature=0.0,
                timeout=self.settings.llm_timeout,
                max_retries=0,
            )
        if prov == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=self.settings.openai_model,
                api_key=self.settings.openai_api_key,
                temperature=0.0,
                timeout=self.settings.llm_timeout,
                max_retries=0,
            )
        return None

    def _invoke_with_retries(self, prompt: str, schema_cls: Type[TModel] | None = None) -> Any:
        """Execute LLM call with exponential backoff and explicit HTTP 429 handling."""
        attempts = max(1, self.settings.llm_max_retries + 1)
        last_exc: Exception | None = None

        for attempt in range(attempts):
            try:
                if self._transport_override is not None:
                    return self._transport_override(prompt, schema_cls)

                llm = self._build_langchain_chat_model()
                if llm is None:
                    raise RuntimeError("No online LLM provider configured.")
                if schema_cls is not None:
                    structured = llm.with_structured_output(schema_cls)
                    return structured.invoke(prompt)
                msg = llm.invoke(prompt)
                return _extract_message_text(msg)
            except Exception as exc:
                last_exc = exc
                if attempt < attempts - 1:
                    base_delay = 1.5 if _is_rate_limit_exception(exc) else 0.5
                    delay = base_delay * (2**attempt)
                    logger.warning(
                        "LLM call failed (attempt %d/%d, rate_limit=%s): %s; retrying in %.1fs",
                        attempt + 1,
                        attempts,
                        _is_rate_limit_exception(exc),
                        type(exc).__name__,
                        delay,
                    )
                    self._sleep(delay)

        assert last_exc is not None
        raise last_exc

    def generate_text(self, prompt: str, offline_fallback_fn: Callable[[], str] | None = None) -> LLMResponse:
        """Perform a basic text generation call with cache & graceful offline fallback."""
        start = time.perf_counter()
        prov = self.active_provider
        model = self.active_model
        key = self._cache_key("text", prompt)

        if key in self._cache:
            cached_text = str(self._cache[key])
            latency = (time.perf_counter() - start) * 1000.0
            self._record_log(
                provider=prov, model=model, mode="text", cached=True,
                latency_ms=latency, status="cache_hit", prompt=prompt,
            )
            return LLMResponse(text=cached_text, provider=prov, model=model, cached=True, latency_ms=latency)

        if prov == "offline":
            text = offline_fallback_fn() if offline_fallback_fn else "[Offline mode] LLM disabled; using deterministic engine."
            latency = (time.perf_counter() - start) * 1000.0
            self._record_log(
                provider="offline", model=model, mode="text", cached=False,
                latency_ms=latency, status="offline_fallback", prompt=prompt,
            )
            return LLMResponse(text=text, provider="offline", model=model, fallback_used=True, latency_ms=latency)

        try:
            raw = self._invoke_with_retries(prompt, schema_cls=None)
            text = str(raw)
            self._cache[key] = text
            latency = (time.perf_counter() - start) * 1000.0
            self._record_log(
                provider=prov, model=model, mode="text", cached=False,
                latency_ms=latency, status="ok", prompt=prompt,
            )
            return LLMResponse(text=text, provider=prov, model=model, latency_ms=latency)
        except Exception as exc:
            latency = (time.perf_counter() - start) * 1000.0
            err_msg = f"{type(exc).__name__}: {exc}"
            self._record_log(
                provider=prov, model=model, mode="text", cached=False,
                latency_ms=latency, status="fallback_on_error", prompt=prompt, error=err_msg,
            )
            text = offline_fallback_fn() if offline_fallback_fn else f"[Offline fallback after error: {type(exc).__name__}]"
            return LLMResponse(
                text=text,
                provider="offline",
                model=model,
                fallback_used=True,
                latency_ms=latency,
                error=err_msg,
            )

    def generate_structured(
        self,
        prompt: str,
        schema_cls: Type[TModel],
        offline_fallback_fn: Callable[[], TModel],
    ) -> LLMResponse:
        """Perform a structured-output call validated against `schema_cls`, with offline fallback."""
        start = time.perf_counter()
        prov = self.active_provider
        model = self.active_model
        key = self._cache_key("structured", prompt, schema_cls.__name__)

        if key in self._cache:
            obj = self._cache[key]
            latency = (time.perf_counter() - start) * 1000.0
            self._record_log(
                provider=prov, model=model, mode="structured", cached=True,
                latency_ms=latency, status="cache_hit", prompt=prompt,
            )
            return LLMResponse(
                text=obj.model_dump_json(),
                provider=prov,
                model=model,
                cached=True,
                latency_ms=latency,
                parsed=obj,
            )

        if prov == "offline":
            obj = offline_fallback_fn()
            latency = (time.perf_counter() - start) * 1000.0
            self._record_log(
                provider="offline", model=model, mode="structured", cached=False,
                latency_ms=latency, status="offline_fallback", prompt=prompt,
            )
            return LLMResponse(
                text=obj.model_dump_json(),
                provider="offline",
                model=model,
                fallback_used=True,
                latency_ms=latency,
                parsed=obj,
            )

        try:
            raw = self._invoke_with_retries(prompt, schema_cls=schema_cls)
            obj = raw if isinstance(raw, schema_cls) else schema_cls.model_validate(raw)
            self._cache[key] = obj
            latency = (time.perf_counter() - start) * 1000.0
            self._record_log(
                provider=prov, model=model, mode="structured", cached=False,
                latency_ms=latency, status="ok", prompt=prompt,
            )
            return LLMResponse(
                text=obj.model_dump_json(),
                provider=prov,
                model=model,
                latency_ms=latency,
                parsed=obj,
            )
        except Exception as exc:
            # Re-ask once if malformed schema output before falling back
            err_msg = f"{type(exc).__name__}: {exc}"
            try:
                if "validation" in err_msg.lower() or "json" in err_msg.lower():
                    repair_prompt = f"{prompt}\n\nPrevious output failed validation ({exc}). Return ONLY valid schema fields."
                    raw2 = self._invoke_with_retries(repair_prompt, schema_cls=schema_cls)
                    obj2 = raw2 if isinstance(raw2, schema_cls) else schema_cls.model_validate(raw2)
                    self._cache[key] = obj2
                    latency = (time.perf_counter() - start) * 1000.0
                    self._record_log(
                        provider=prov, model=model, mode="structured", cached=False,
                        latency_ms=latency, status="repaired_ok", prompt=prompt,
                    )
                    return LLMResponse(
                        text=obj2.model_dump_json(),
                        provider=prov,
                        model=model,
                        latency_ms=latency,
                        parsed=obj2,
                    )
            except Exception as exc2:
                err_msg = f"{type(exc2).__name__}: {exc2}"

            latency = (time.perf_counter() - start) * 1000.0
            self._record_log(
                provider=prov, model=model, mode="structured", cached=False,
                latency_ms=latency, status="fallback_on_error", prompt=prompt, error=err_msg,
            )
            obj = offline_fallback_fn()
            return LLMResponse(
                text=obj.model_dump_json(),
                provider="offline",
                model=model,
                fallback_used=True,
                latency_ms=latency,
                error=err_msg,
                parsed=obj,
            )
