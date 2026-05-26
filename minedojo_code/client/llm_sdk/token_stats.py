"""Process-wide token-usage accounting for all OpenAI-SDK-backed clients.

Both ``LLMClient`` (dynamic_client agent loop) and ``_SimpleLLM``
(skill extraction) call ``GLOBAL_TOKEN_STATS.record(...)`` after each
completion so we can dump a single summary at the end of a run.

We track four numbers per call:
  - prompt_tokens                      (top-level ``prompt_tokens`` / ``input_tokens``)
  - completion_tokens                  (top-level ``completion_tokens`` / ``output_tokens``;
                                        usually already INCLUDES reasoning_tokens)
  - reasoning_tokens                   (``completion_tokens_details.reasoning_tokens``,
                                        ``output_tokens_details.reasoning_tokens``,
                                        or top-level ``reasoning_tokens``)
  - cached_tokens                      (``prompt_tokens_details.cached_tokens`` or
                                        ``cache_read_input_tokens``)

For Anthropic-thinking-style gateways (e.g. one-api forwarding to claude-*-thinking)
the gateway often folds reasoning into ``completion_tokens`` and leaves the
``reasoning_tokens`` slot at 0; in that case we still print it so the user
can see the all-zero state and know that reasoning was billed but not split out.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Dict


@dataclass
class TokenStats:
    """Cumulative token usage across one process."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0
    by_model: Dict[str, Dict[str, int]] = field(default_factory=dict)
    _lock: Lock = field(default_factory=Lock, repr=False)

    def record(
        self,
        model: str,
        prompt: int,
        completion: int,
        reasoning: int = 0,
        cached: int = 0,
    ) -> None:
        prompt = int(prompt or 0)
        completion = int(completion or 0)
        reasoning = int(reasoning or 0)
        cached = int(cached or 0)
        with self._lock:
            self.calls += 1
            self.prompt_tokens += prompt
            self.completion_tokens += completion
            self.reasoning_tokens += reasoning
            self.cached_tokens += cached
            self.total_tokens += prompt + completion
            slot = self.by_model.setdefault(
                model or "(unknown)",
                {"prompt": 0, "completion": 0, "reasoning": 0, "cached": 0, "calls": 0},
            )
            slot["prompt"] += prompt
            slot["completion"] += completion
            slot["reasoning"] = slot.get("reasoning", 0) + reasoning
            slot["cached"] = slot.get("cached", 0) + cached
            slot["calls"] += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "cached_tokens": self.cached_tokens,
                "total_tokens": self.total_tokens,
                "by_model": {m: dict(v) for m, v in self.by_model.items()},
            }

    def format(self) -> str:
        s = self.snapshot()
        lines = [
            f"calls={s['calls']}  "
            f"prompt={s['prompt_tokens']}  "
            f"completion={s['completion_tokens']}  "
            f"reasoning={s['reasoning_tokens']}  "
            f"cached={s['cached_tokens']}  "
            f"total={s['total_tokens']}"
        ]
        for model, v in s["by_model"].items():
            lines.append(
                f"  {model}: prompt={v['prompt']}  "
                f"completion={v['completion']}  "
                f"reasoning={v.get('reasoning', 0)}  "
                f"cached={v.get('cached', 0)}  "
                f"calls={v['calls']}"
            )
        return "\n".join(lines)

    def reset(self) -> None:
        with self._lock:
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self.reasoning_tokens = 0
            self.cached_tokens = 0
            self.total_tokens = 0
            self.calls = 0
            self.by_model = {}


# Process-wide singleton; modules import this directly.
GLOBAL_TOKEN_STATS = TokenStats()


def _get_attr_or_key(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _get_int(obj: Any, key: str) -> int:
    if obj is None:
        return 0
    if isinstance(obj, dict):
        return int(obj.get(key, 0) or 0)
    return int(getattr(obj, key, 0) or 0)


def _usage_dict(usage: Any) -> Dict[str, int]:
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0,
                "reasoning_tokens": 0, "cached_tokens": 0}

    prompt = _get_int(usage, "prompt_tokens") or _get_int(usage, "input_tokens")
    completion = _get_int(usage, "completion_tokens") or _get_int(usage, "output_tokens")
    total = _get_int(usage, "total_tokens")
    if total and prompt and not completion:
        completion = max(0, total - prompt)

    # reasoning lives in *_tokens_details under different gateway dialects
    completion_details = _get_attr_or_key(usage, "completion_tokens_details")
    output_details = _get_attr_or_key(usage, "output_tokens_details")
    reasoning = (
        _get_int(completion_details, "reasoning_tokens")
        or _get_int(output_details, "reasoning_tokens")
        or _get_int(usage, "reasoning_tokens")
    )

    # cached prompt — OpenAI prompt caching / Anthropic cache_read_input
    prompt_details = _get_attr_or_key(usage, "prompt_tokens_details")
    input_details = _get_attr_or_key(usage, "input_tokens_details")
    cached = (
        _get_int(prompt_details, "cached_tokens")
        or _get_int(input_details, "cached_tokens")
        or _get_int(usage, "cache_read_input_tokens")
        or _get_int(usage, "cached_tokens")
    )

    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "cached_tokens": cached,
    }


def extract_usage_from_chunk(chunk: Any) -> Dict[str, int]:
    """Pull token usage from a streaming chunk.

    Returns ``{"prompt_tokens", "completion_tokens", "reasoning_tokens",
    "cached_tokens"}`` (zeros if the chunk has no usage). Tolerates dict /
    pydantic model / None.
    """
    return _usage_dict(_get_attr_or_key(chunk, "usage"))


def extract_usage_from_response(response: Any) -> Dict[str, int]:
    """Pull token usage from a non-streaming completion response."""
    return _usage_dict(_get_attr_or_key(response, "usage"))
