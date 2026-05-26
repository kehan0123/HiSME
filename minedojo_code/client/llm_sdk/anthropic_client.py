"""AnthropicClient — drop-in replacement for ``llm_sdk.LLMClient`` that
talks to Anthropic's native API directly.

Used by ``llm_sdk.factory.build_llm_client`` when the API key starts with
``sk-ant-`` (Anthropic native key prefix).

Exposes the SAME public surface as ``LLMClient``:
  * ``__init__(*, model, api_key, base_url, temperature, timeout, max_retries, ...)``
  * ``generate(*, system, user, tag) -> str`` returning model reply text
  * ``last_usage`` dict with ``prompt_tokens`` / ``completion_tokens``
    (translated from Anthropic's ``input_tokens`` / ``output_tokens``)
  * ``last_reasoning`` (extracted thinking block content)
  * ``last_reply``

The model name is automatically translated: gateway aliases like
``claude-sonnet-4-6-thinking`` are mapped to ``claude-sonnet-4-5`` (the
latest publicly-released Sonnet on Anthropic native at time of writing).
The ``thinking`` block is enabled when the gateway alias contained
``-thinking`` or when env var ``ANTHROPIC_THINKING_BUDGET > 0``.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from .token_stats import GLOBAL_TOKEN_STATS


# Map gateway-style aliases to actual Anthropic model identifiers.
_MODEL_ALIASES = {
    "claude-sonnet-4-6-thinking": "claude-sonnet-4-6",
    # claude-sonnet-4-6 passes through unchanged (verified 2026-05-23)
    "claude-sonnet-4": "claude-sonnet-4-20250514",
    "claude-opus-4-6": "claude-opus-4-5",
}

_DEFAULT_MODEL = "claude-sonnet-4-5"
_API_URL = "https://api.anthropic.com/v1/messages"
_API_VERSION = "2023-06-01"
_RETRYABLE_HTTP = {429, 500, 502, 503, 504, 529}


def _resolve_model(model: Optional[str]) -> tuple[str, bool]:
    """Return (anthropic_model_id, thinking_enabled).

    A model like ``claude-sonnet-4-6-thinking`` resolves to
    ``("claude-sonnet-4-5", thinking=True)``.
    """
    if not model:
        return _DEFAULT_MODEL, True  # default thinking on for our use case
    raw = model.strip()
    thinking = raw.endswith("-thinking")
    base = raw[: -len("-thinking")] if thinking else raw
    return _MODEL_ALIASES.get(base, base), thinking


class AnthropicClient:
    """Anthropic native API client with the same surface as LLMClient."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = _API_URL,
        temperature: float = 0.0,
        timeout: int = 240,
        max_retries: int = 5,
        retry_initial_delay: float = 2.0,
        retry_max_delay: float = 60.0,
        gateway_retry_delay: Optional[float] = None,
        gateway_max_retries: Optional[int] = None,
        thinking_budget: Optional[int] = None,
        max_output_tokens: int = 16384,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url or _API_URL
        # Allow base_url to be just the host (legacy) or the full /v1/messages URL
        if not self.base_url.rstrip("/").endswith("/v1/messages"):
            self.base_url = self.base_url.rstrip("/") + "/v1/messages"

        self.requested_model = model
        self.model, self._thinking_default = _resolve_model(model)
        self.temperature = float(temperature)
        self.timeout = int(timeout)
        self.max_retries = max(1, int(max_retries))
        self.retry_initial_delay = float(retry_initial_delay)
        self.retry_max_delay = float(retry_max_delay)
        self.gateway_retry_delay = float(
            gateway_retry_delay
            if gateway_retry_delay is not None
            else os.environ.get("ANTHROPIC_GATEWAY_RETRY_DELAY", "30"))
        self.gateway_max_retries = int(
            gateway_max_retries
            if gateway_max_retries is not None
            else os.environ.get("ANTHROPIC_GATEWAY_MAX_RETRIES", "8"))

        # Thinking budget. budget_tokens MUST be < max_tokens.
        self.max_output_tokens = int(
            os.environ.get("ANTHROPIC_MAX_OUTPUT_TOKENS",
                           str(max_output_tokens)))
        env_budget = os.environ.get("ANTHROPIC_THINKING_BUDGET")
        if env_budget is not None:
            self.thinking_budget = int(env_budget)
        elif thinking_budget is not None:
            self.thinking_budget = int(thinking_budget)
        else:
            # Default: half of max_output_tokens, capped reasonably
            self.thinking_budget = min(4096, max(1024, self.max_output_tokens // 2))

        # Public-facing fields shared with LLMClient.
        self.last_usage: Dict[str, int] = {
            "prompt_tokens": 0, "completion_tokens": 0,
        }
        self.last_reasoning: str = ""
        self.last_reply: str = ""

    # ── Public API ────────────────────────────────────────────────────

    def generate(self, *, system: str, user: str, tag: str = "anth") -> str:
        """Single LLM round trip. Mirrors LLMClient.generate's contract."""
        body = self._build_body(system=system, user=user)
        delay = self.retry_initial_delay
        last_exc: Optional[Exception] = None
        attempt = 0
        gateway_attempts = 0

        while True:
            attempt += 1
            try:
                resp = self._post(body)
                self._record_usage(resp, tag=tag)
                self.last_reply, self.last_reasoning = self._extract_text(resp)
                return self.last_reply
            except urllib.error.HTTPError as exc:
                last_exc = exc
                code = exc.code
                # Anthropic 5xx / overloaded → long backoff, don't burn budget.
                if code in {529, 503} or self._is_overloaded(exc):
                    gateway_attempts += 1
                    if gateway_attempts > self.gateway_max_retries:
                        break
                    print(f"\n[{tag}] anthropic overloaded "
                          f"({gateway_attempts}/{self.gateway_max_retries}): "
                          f"HTTP {code}. Sleeping {self.gateway_retry_delay:.0f}s",
                          flush=True)
                    time.sleep(self.gateway_retry_delay)
                    attempt -= 1  # don't count toward normal retry budget
                    continue
                if code in _RETRYABLE_HTTP and attempt < self.max_retries:
                    sleep_s = min(self.retry_max_delay, delay)
                    print(f"\n[{tag}] anthropic HTTP {code} "
                          f"(attempt {attempt}/{self.max_retries}); "
                          f"sleeping {sleep_s:.1f}s", flush=True)
                    time.sleep(sleep_s)
                    delay = min(self.retry_max_delay, delay * 2)
                    continue
                # Non-retryable
                msg = exc.read().decode(errors="replace")[:500] if hasattr(exc, "read") else ""
                raise RuntimeError(
                    f"AnthropicClient HTTP {code}: {msg}"
                ) from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    sleep_s = min(self.retry_max_delay, delay)
                    print(f"\n[{tag}] anthropic network error: {exc}; "
                          f"retry {attempt}/{self.max_retries} after {sleep_s:.1f}s",
                          flush=True)
                    time.sleep(sleep_s)
                    delay = min(self.retry_max_delay, delay * 2)
                    continue
                raise

        raise RuntimeError(
            f"AnthropicClient: exhausted retries (attempt={attempt}, "
            f"gateway_attempts={gateway_attempts}); last_exc={last_exc}")

    # ── Internals ─────────────────────────────────────────────────────

    def _build_body(self, *, system: str, user: str) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_output_tokens,
            "messages": [{"role": "user", "content": user}],
        }
        if system:
            body["system"] = system
        # Thinking mode if requested by model alias (or env override)
        if self._thinking_default and self.thinking_budget > 0:
            # budget_tokens must be < max_tokens
            budget = min(self.thinking_budget, self.max_output_tokens - 1024)
            if budget > 0:
                body["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": budget,
                }
                # Anthropic requires temperature=1.0 with thinking enabled.
                body["temperature"] = 1.0
            else:
                body["temperature"] = self.temperature
        else:
            body["temperature"] = self.temperature
        return body

    def _post(self, body: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(
            self.base_url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": _API_VERSION,
                "content-type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())

    @staticmethod
    def _is_overloaded(exc: urllib.error.HTTPError) -> bool:
        if not hasattr(exc, "read"):
            return False
        try:
            body = exc.read().decode(errors="replace")
            return "overloaded" in body.lower() or "rate_limit" in body.lower()
        except Exception:
            return False

    @staticmethod
    def _extract_text(resp: Dict[str, Any]) -> tuple[str, str]:
        content = resp.get("content") or []
        text_parts: List[str] = []
        thinking_parts: List[str] = []
        for blk in content:
            t = blk.get("type")
            if t == "text":
                text_parts.append(str(blk.get("text", "")))
            elif t == "thinking":
                thinking_parts.append(str(blk.get("thinking", "")))
        return "".join(text_parts), "".join(thinking_parts)

    def _record_usage(self, resp: Dict[str, Any], *, tag: str) -> None:
        usage = resp.get("usage") or {}
        # Translate Anthropic's input_tokens/output_tokens → OpenAI naming
        prompt = int(usage.get("input_tokens") or 0)
        completion = int(usage.get("output_tokens") or 0)
        cache_read = int(usage.get("cache_read_input_tokens") or 0)
        cache_create = int(usage.get("cache_creation_input_tokens") or 0)
        self.last_usage = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_create,
        }
        # Record into the global stats so monitor / parse_tokens see it.
        # Tag the model name with "@anthropic" so by_model breakdown can
        # distinguish gateway calls from native calls.
        try:
            GLOBAL_TOKEN_STATS.record(
                model=f"{self.model}@anthropic",
                prompt=prompt,
                completion=completion,
                cached=cache_read,
            )
        except Exception:
            pass


__all__ = ["AnthropicClient"]
