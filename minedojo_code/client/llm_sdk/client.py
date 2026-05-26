"""LLMClient — synchronous, streaming OpenAI client used by the agent loop.

Migrated from ``dynamic_client.py``; the only behavioural change is that
each successful completion now reports its usage to
``llm_sdk.token_stats.GLOBAL_TOKEN_STATS``.

Usage protocol notes:
- Non-streaming calls expose usage at ``response.usage`` on the current
  OpenAI-compatible gateway, so that is the default path.
- Streaming remains available with ``OPENAI_STREAM=1``. If the gateway
  ignores ``stream_options={"include_usage": True}``, streaming usage
  records calls but token counts stay at zero.
"""
from __future__ import annotations

import os
import time
from typing import Any, List, Optional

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


class LLMClient:
    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        temperature: float,
        timeout: int,
        max_retries: int = 5,
        retry_initial_delay: float = 2.0,
        retry_max_delay: float = 30.0,
        stream: Optional[bool] = None,
        gateway_retry_delay: Optional[float] = None,
        gateway_max_retries: Optional[int] = None,
    ) -> None:
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        self.retry_initial_delay = float(retry_initial_delay)
        self.retry_max_delay = float(retry_max_delay)
        # Gateway-outage backoff: when the upstream one-api proxy is sick
        # (e.g. ``database is locked``, ``令牌验证失败`` while quota DB is
        # locked), short retries are useless. Sleep much longer instead, and
        # don't burn the normal max_retries budget on the gateway being down.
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
        # Maximum output tokens. Defaults to 16384 so long Python code blocks
        # (which the Minecraft agent often generates) don't get truncated mid-
        # JSON, which would break parse_envelope() in dynamic_client.
        self.max_output_tokens = int(
            os.environ.get("OPENAI_MAX_OUTPUT_TOKENS", "16384")
        )
        self.last_reasoning = ""
        self.last_reply = ""
        self.stream = _env_bool("OPENAI_STREAM", False) if stream is None else bool(stream)
        # Token usage of the most recent successful call
        # (zeros if the gateway didn't return usage info).
        self.last_usage = {"prompt_tokens": 0, "completion_tokens": 0}

    @staticmethod
    def _is_gateway_outage(exc: Exception) -> bool:
        """Errors that mean the upstream one-api gateway is sick.

        Short retries are useless here — the gateway needs minutes to
        unwedge its sqlite / quota check. We sleep `gateway_retry_delay`
        seconds and don't count the retry against `max_retries`.
        """
        msg = str(exc)
        for marker in (
            "令牌验证失败",         # gateway can't read token (often = DB locked)
            "database is locked",   # one-api sqlite contention
            "one_api_error",        # any error tagged by the gateway itself
            "get_user_quota_failed",
        ):
            if marker in msg:
                return True
        return False

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        msg = str(exc).lower()
        for m in (
            "401", "429", "500", "502", "503", "504",
            "timeout", "timed out", "connection", "reset",
            "令牌", "rate limit", "server error", "gateway",
        ):
            if m in msg:
                return True
        return type(exc).__name__ in {
            "APIConnectionError", "APITimeoutError", "RateLimitError",
            "InternalServerError", "AuthenticationError",
        }

    def generate(self, *, system: str, user: str, tag: str = "LLM") -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        delay = self.retry_initial_delay
        last_exc: Optional[Exception] = None
        attempt = 0
        gateway_attempts = 0
        while True:
            attempt += 1
            try:
                if self.stream:
                    return self._generate_streaming(messages, tag)
                return self._generate_non_streaming(messages, tag)
            except Exception as exc:
                last_exc = exc

                # Gateway outage: sleep long, don't burn normal retry budget.
                # We back off this call decision by ``gateway_max_retries``.
                if self._is_gateway_outage(exc):
                    gateway_attempts += 1
                    if gateway_attempts > self.gateway_max_retries:
                        break
                    sleep_s = self.gateway_retry_delay
                    print(
                        f"\n[{tag}] gateway outage "
                        f"(attempt {gateway_attempts}/{self.gateway_max_retries}): "
                        f"{exc}. Sleeping {sleep_s:.0f}s before retry "
                        f"(this does NOT count against the normal retry budget)",
                        flush=True,
                    )
                    time.sleep(sleep_s)
                    # don't increase ``attempt`` — keep normal budget intact
                    attempt -= 1
                    continue

                if not self._is_retryable(exc) or attempt >= self.max_retries:
                    break
                sleep_s = min(self.retry_max_delay, delay)
                print(
                    f"\n[{tag}] attempt {attempt}/{self.max_retries} failed: "
                    f"{exc}. Retrying in {sleep_s:.0f}s",
                    flush=True,
                )
                time.sleep(sleep_s)
                delay = min(self.retry_max_delay, delay * 2.0)
        raise RuntimeError(
            f"LLM exhausted {self.max_retries} attempts "
            f"(+ {gateway_attempts} gateway-outage retries): {last_exc}"
        ) from last_exc

    def _record_usage(self, usage: dict, tag: str) -> None:
        self.last_usage = usage
        GLOBAL_TOKEN_STATS.record(
            self.model,
            usage["prompt_tokens"],
            usage["completion_tokens"],
            usage.get("reasoning_tokens", 0),
            usage.get("cached_tokens", 0),
        )
        if any(v for v in usage.values()):
            print(
                f"[{tag}] usage: prompt={usage['prompt_tokens']} "
                f"completion={usage['completion_tokens']} "
                f"reasoning={usage.get('reasoning_tokens', 0)} "
                f"cached={usage.get('cached_tokens', 0)}",
                flush=True,
            )

    def _thinking_kwargs(self) -> dict:
        """Extra kwargs that some gateways require for ``*-thinking`` models.

        The one-api gateway rejects requests for thinking models when ``top_p``
        is set below 0.95 (some upstream proxies inject a default ``top_p``
        even though we don't pass one). Passing ``top_p=1.0`` explicitly
        bypasses that check.
        """
        if "thinking" in self.model.lower():
            return {"top_p": 1.0}
        return {}

    def _generate_non_streaming(self, messages: List[dict], tag: str) -> str:
        print(f"[{tag}] generating:", flush=True)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            stream=False,
            timeout=self.timeout,
            max_tokens=self.max_output_tokens,
            **self._thinking_kwargs(),
        )
        message = response.choices[0].message
        reasoning = _content_to_text(
            getattr(message, "reasoning_content", None)
            or getattr(message, "reasoning", None)
        ).strip()
        content = _content_to_text(getattr(message, "content", "")).strip()
        if reasoning:
            print(reasoning, flush=True)
            if content:
                print(f"[{tag}] content:", flush=True)
        if content:
            print(content, flush=True)
        print(f"[{tag}] done.", flush=True)
        self.last_reasoning = reasoning
        self.last_reply = content
        self._record_usage(extract_usage_from_response(response), tag)
        return self.last_reply

    def _generate_streaming(self, messages: List[dict], tag: str) -> str:
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            stream=True,
            stream_options={"include_usage": True},
            timeout=self.timeout,
            max_tokens=self.max_output_tokens,
            **self._thinking_kwargs(),
        )
        reasoning_parts: List[str] = []
        content_parts: List[str] = []
        printed_r = printed_c = False
        final_usage = {"prompt_tokens": 0, "completion_tokens": 0}
        print(f"[{tag}] streaming:", flush=True)
        for chunk in stream:
            # Capture usage chunk (typically the last one when
            # include_usage=True). Some chunks have no choices.
            chunk_usage = extract_usage_from_chunk(chunk)
            if chunk_usage["prompt_tokens"] or chunk_usage["completion_tokens"]:
                final_usage = chunk_usage
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            # Anthropic-thinking via one-api uses `reasoning_content`; OpenAI
            # o1-style uses `reasoning`. Try both.
            r = (
                getattr(delta, "reasoning_content", None)
                or getattr(delta, "reasoning", None)
            )
            c = getattr(delta, "content", None)
            if r:
                reasoning_parts.append(r)
                print(r, end="", flush=True)
                printed_r = True
            if c:
                if not printed_c:
                    if printed_r:
                        print(f"\n[{tag}] content:", flush=True)
                    printed_c = True
                print(c, end="", flush=True)
                content_parts.append(c)
        if printed_r or printed_c:
            print(f"\n[{tag}] done.", flush=True)
        self.last_reasoning = "".join(reasoning_parts).strip()
        self.last_reply = "".join(content_parts).strip()
        self._record_usage(final_usage, tag)
        return self.last_reply
