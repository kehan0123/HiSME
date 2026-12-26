"""llm_sdk.factory — vendor-aware client builder.

Pick LLMClient (OpenAI/-compatible gateway) or AnthropicClient based on
the API key prefix. Anthropic native keys start with ``sk-ant-``.

Usage:
    from minedojo_code.client.llm_sdk.factory import build_llm_client
    client = build_llm_client(
        api_key=os.environ["LLM_API_KEY"],
        model=os.environ.get("OPENAI_MODEL", "claude-sonnet-4-6"),
        base_url=os.environ.get("OPENAI_API_BASE", ""),
        temperature=0.0, timeout=240,
    )
    text = client.generate(system="...", user="...", tag="agent")
"""
from __future__ import annotations

import os
from typing import Any

from .client import LLMClient
from .anthropic_client import AnthropicClient


def is_anthropic_native_key(api_key: str) -> bool:
    """True if the key looks like a native Anthropic key (sk-ant-...)."""
    return bool(api_key) and api_key.startswith("sk-ant-")


def build_llm_client(
    *,
    api_key: str,
    model: str,
    base_url: str = "",
    temperature: float = 0.0,
    timeout: int = 240,
    max_retries: int = 5,
    **extra: Any,
):
    """Return an LLM client whose surface matches LLMClient.

    Auto-detects vendor from the api_key prefix. Anthropic native gets
    AnthropicClient (different SDK + model name translation); everything
    else gets the OpenAI-compatible LLMClient (gateway).
    """
    api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
    if is_anthropic_native_key(api_key):
        # Anthropic native: ignore base_url (we always hit api.anthropic.com),
        # let AnthropicClient translate model name.
        return AnthropicClient(
            api_key=api_key,
            model=model,
            base_url="",  # AnthropicClient defaults to api.anthropic.com
            temperature=temperature,
            timeout=timeout,
            max_retries=max_retries,
            **{k: v for k, v in extra.items()
               if k in {"thinking_budget", "max_output_tokens",
                        "gateway_retry_delay", "gateway_max_retries"}},
        )
    # Default: OpenAI-compatible gateway.
    return LLMClient(
        api_key=api_key,
        model=model,
        base_url=base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1",
        temperature=temperature,
        timeout=timeout,
        max_retries=max_retries,
        **{k: v for k, v in extra.items()
           if k in {"retry_initial_delay", "retry_max_delay", "stream",
                    "gateway_retry_delay", "gateway_max_retries"}},
    )


def vendor_for_key(api_key: str) -> str:
    """Return 'anthropic' or 'openai' for stat tagging."""
    return "anthropic" if is_anthropic_native_key(api_key) else "openai"


__all__ = ["build_llm_client", "is_anthropic_native_key", "vendor_for_key"]
