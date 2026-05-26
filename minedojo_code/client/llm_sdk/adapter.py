"""Adapter that exposes a ``create_llm(...)`` factory matching the shape
the ported extractors expect, but backed by the plain ``openai`` SDK and
the ``OPENAI_*`` environment variables used by ``dynamic_client.py``.

The extractors call:

    llm = create_llm(config_name=..., default_temperature=0.0)
    response = await llm.ask(
        messages=[{"role": "user", "content": "..."}],
        system_msgs=[{"role": "system", "content": "..."}],
        temperature=0.0,
    )

We match that contract. Retries with exponential backoff cover the same
transient gateway failures (401 / 429 / 5xx / timeout) we already handle
in the main client.

Migrated from ``skill_manager/llm_adapter.py``; the only behavioural
change is that successful completions now report usage to
``llm_sdk.token_stats.GLOBAL_TOKEN_STATS``.
"""
from __future__ import annotations

import asyncio
import os
import random
import time
from typing import Any, Dict, List, Optional, Sequence

from openai import OpenAI

from .token_stats import (
    GLOBAL_TOKEN_STATS,
    extract_usage_from_chunk,
    extract_usage_from_response,
)


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _content_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            else:
                parts.append(str(getattr(item, "text", "") or getattr(item, "content", "") or item))
        return "".join(parts)
    return str(value)


class _SimpleLLM:
    """Minimal async-compatible LLM wrapper that shells out to openai.OpenAI."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        default_temperature: float = 0.2,
        timeout: int = 240,
        max_retries: int = 5,
        retry_initial_delay: float = 2.0,
        retry_max_delay: float = 30.0,
        gateway_retry_delay: Optional[float] = None,
        gateway_max_retries: Optional[int] = None,
    ) -> None:
        self.model = model
        self.default_temperature = float(default_temperature)
        self.timeout = int(timeout)
        self.max_retries = max(1, int(max_retries))
        self.retry_initial_delay = float(retry_initial_delay)
        self.retry_max_delay = float(retry_max_delay)
        # Gateway-outage backoff (one-api ``database is locked`` /
        # ``令牌验证失败`` etc.) — sleep long, don't burn the normal
        # retry budget. See llm_sdk/client.py for the parallel impl.
        self.gateway_retry_delay = float(
            gateway_retry_delay
            if gateway_retry_delay is not None
            else os.environ.get("MINEDOJO_LLM_GATEWAY_RETRY_DELAY", "300")
        )
        self.gateway_max_retries = int(
            gateway_max_retries
            if gateway_max_retries is not None
            else os.environ.get("MINEDOJO_LLM_GATEWAY_MAX_RETRIES", "12")
        )
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self.stream = _env_bool("OPENAI_STREAM", False)
        # Token accounting in the same shape as app.llm.LLM (best-effort).
        # These remain for backward compat; the source-of-truth counter
        # is ``GLOBAL_TOKEN_STATS``.
        self.total_input_tokens = 0
        self.total_completion_tokens = 0

    # -- Retry helpers ---------------------------------------------------------

    @staticmethod
    def _is_gateway_outage(exc: Exception) -> bool:
        """Errors meaning the upstream one-api gateway is sick.

        Mirrors ``LLMClient._is_gateway_outage``. Sleep long, don't count
        toward the normal retry budget.
        """
        msg = str(exc)
        for marker in (
            "令牌验证失败",
            "database is locked",
            "one_api_error",
            "get_user_quota_failed",
        ):
            if marker in msg:
                return True
        return False

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        msg = str(exc).lower()
        for marker in (
            "401", "429", "500", "502", "503", "504",
            "timeout", "timed out", "connection", "reset",
            "令牌", "rate limit", "server error", "gateway",
        ):
            if marker in msg:
                return True
        name = type(exc).__name__
        return name in {
            "APIConnectionError", "APITimeoutError", "RateLimitError",
            "InternalServerError", "AuthenticationError",
        }

    # -- Public API ------------------------------------------------------------

    async def ask(
        self,
        *,
        messages: Sequence[Dict[str, Any]],
        system_msgs: Optional[Sequence[Dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Return the assistant's text reply for a single-turn completion.

        Call signature mirrors app.llm.LLM.ask so the ported extractors can
        use this drop-in. Runs the synchronous openai client in a thread so
        await semantics are preserved.
        """
        merged: List[Dict[str, Any]] = []
        if system_msgs:
            merged.extend(system_msgs)
        merged.extend(messages)

        temp = self.default_temperature if temperature is None else float(temperature)
        return await asyncio.to_thread(
            self._blocking_ask,
            merged,
            temp,
            max_tokens,
        )

    # -- Blocking core ---------------------------------------------------------

    def _blocking_ask(
        self,
        messages: List[Dict[str, Any]],
        temperature: float,
        max_tokens: Optional[int],
    ) -> str:
        delay = self.retry_initial_delay
        last_exc: Optional[Exception] = None
        attempt = 0
        gateway_attempts = 0
        while True:
            attempt += 1
            try:
                kwargs: Dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": temperature,
                    "timeout": self.timeout,
                    "stream": self.stream,
                }
                if self.stream:
                    kwargs["stream_options"] = {"include_usage": True}
                if max_tokens is not None:
                    kwargs["max_tokens"] = int(max_tokens)
                # one-api rejects thinking models when top_p < 0.95;
                # see llm_sdk/client.py for the same workaround.
                if "thinking" in self.model.lower():
                    kwargs["top_p"] = 1.0
                response = self._client.chat.completions.create(**kwargs)

                if self.stream:
                    content, final_usage = self._collect_streaming_response(response)
                else:
                    content, final_usage = self._collect_non_streaming_response(response)

                self.total_input_tokens += int(final_usage["prompt_tokens"])
                self.total_completion_tokens += int(final_usage["completion_tokens"])
                GLOBAL_TOKEN_STATS.record(
                    self.model,
                    final_usage["prompt_tokens"],
                    final_usage["completion_tokens"],
                )
                if final_usage["prompt_tokens"] or final_usage["completion_tokens"]:
                    print(
                        f"[skill_manager.llm] usage: "
                        f"prompt={final_usage['prompt_tokens']} "
                        f"completion={final_usage['completion_tokens']}",
                        flush=True,
                    )
                return content
            except Exception as exc:  # noqa: BLE001
                last_exc = exc

                # Gateway outage: sleep long, don't burn the normal budget.
                if self._is_gateway_outage(exc):
                    gateway_attempts += 1
                    if gateway_attempts > self.gateway_max_retries:
                        break
                    sleep_s = self.gateway_retry_delay
                    print(
                        f"[skill_manager.llm] gateway outage "
                        f"(attempt {gateway_attempts}/{self.gateway_max_retries}): "
                        f"{type(exc).__name__}: {str(exc)[:180]} — "
                        f"sleeping {sleep_s:.0f}s before retry "
                        f"(does NOT count against the normal retry budget)",
                        flush=True,
                    )
                    time.sleep(sleep_s)
                    attempt -= 1
                    continue

                if attempt >= self.max_retries or not self._is_retryable(exc):
                    break
                sleep_s = min(self.retry_max_delay, delay) + random.uniform(0, 0.5)
                print(
                    f"[skill_manager.llm] attempt {attempt}/{self.max_retries} failed: "
                    f"{type(exc).__name__}: {str(exc)[:180]} — retrying in {sleep_s:.1f}s",
                    flush=True,
                )
                time.sleep(sleep_s)
                delay = min(self.retry_max_delay, delay * 2.0)
        raise RuntimeError(
            f"skill_manager.llm exhausted {self.max_retries} attempts "
            f"(+ {gateway_attempts} gateway-outage retries); last error: "
            f"{type(last_exc).__name__}: {last_exc}"
        ) from last_exc

    def _collect_non_streaming_response(self, response: Any) -> tuple[str, Dict[str, int]]:
        message = response.choices[0].message
        reasoning = _content_to_text(
            getattr(message, "reasoning_content", None)
            or getattr(message, "reasoning", None)
        ).strip()
        content = _content_to_text(getattr(message, "content", "")).strip()
        print("[skill_manager.llm] generated response.", flush=True)
        if reasoning:
            print("[skill_manager.llm] reasoning:", flush=True)
            print(reasoning, flush=True)
        if content:
            print("[skill_manager.llm] content:", flush=True)
            print(content, flush=True)
        return content, extract_usage_from_response(response)

    def _collect_streaming_response(self, stream: Any) -> tuple[str, Dict[str, int]]:
        reasoning_parts: List[str] = []
        content_parts: List[str] = []
        printed_reasoning = False
        printed_content = False
        final_usage = {"prompt_tokens": 0, "completion_tokens": 0}
        print("[skill_manager.llm] reasoning stream:", flush=True)
        for chunk in stream:
            chunk_usage = extract_usage_from_chunk(chunk)
            if chunk_usage["prompt_tokens"] or chunk_usage["completion_tokens"]:
                final_usage = chunk_usage
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            reasoning = (
                getattr(delta, "reasoning_content", None)
                or getattr(delta, "reasoning", None)
            )
            content = getattr(delta, "content", None)
            if reasoning:
                reasoning_parts.append(reasoning)
                print(reasoning, end="", flush=True)
                printed_reasoning = True
            if content:
                if not printed_content:
                    print("\n[skill_manager.llm] content stream:", flush=True)
                    printed_content = True
                print(content, end="", flush=True)
                content_parts.append(content)
        if printed_reasoning:
            print("\n[skill_manager.llm] end reasoning stream.", flush=True)
        if printed_content:
            print("\n[skill_manager.llm] end content stream.", flush=True)
        return "".join(content_parts).strip(), final_usage


# -- Factory compatible with the ported extractors ---------------------------

def create_llm(
    config_name: str = "default",
    default_temperature: Optional[float] = None,
) -> _SimpleLLM:
    """Build a _SimpleLLM using OPENAI_* env vars.

    ``config_name`` is accepted for signature compatibility but ignored — all
    values come from env (same source of truth as run.sh / dynamic_client.py).
    """
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    base_url = (
        os.environ.get("OPENAI_API_BASE", "")
        or os.environ.get("OPENAI_BASE_URL", "")
    ).strip()
    model = os.environ.get(
        "SKILL_EXTRACT_MODEL",
        os.environ.get("OPENAI_MODEL", "z-ai/glm-4.7"),
    ).strip()
    if not api_key or not base_url:
        raise RuntimeError(
            "OPENAI_API_KEY and OPENAI_API_BASE must be set for skill extraction"
        )
    temp = (
        float(default_temperature)
        if default_temperature is not None
        else float(os.environ.get("SKILL_EXTRACT_TEMPERATURE", os.environ.get("OPENAI_TEMPERATURE", "0.2")))
    )
    return _SimpleLLM(
        model=model,
        api_key=api_key,
        base_url=base_url,
        default_temperature=temp,
        timeout=int(os.environ.get("SKILL_EXTRACT_TIMEOUT", os.environ.get("OPENAI_TIMEOUT", "240"))),
        max_retries=int(os.environ.get("SKILL_EXTRACT_MAX_RETRIES", os.environ.get("OPENAI_MAX_RETRIES", "5"))),
        retry_initial_delay=float(os.environ.get("OPENAI_RETRY_INITIAL_DELAY", "2.0")),
        retry_max_delay=float(os.environ.get("OPENAI_RETRY_MAX_DELAY", "30.0")),
    )
