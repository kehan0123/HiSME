"""All OpenAI-SDK / OpenAI-compatible-gateway access lives in this package.

Other modules should import the wrappers below instead of touching
``openai.OpenAI`` directly. See README.md for the rationale.
"""
from __future__ import annotations

from .adapter import _SimpleLLM, create_llm
from .anthropic_client import AnthropicClient
from .client import LLMClient
from .factory import build_llm_client, is_anthropic_native_key, vendor_for_key
from .token_stats import (
    GLOBAL_TOKEN_STATS,
    TokenStats,
    extract_usage_from_chunk,
    extract_usage_from_response,
)

__all__ = [
    "LLMClient",
    "AnthropicClient",
    "_SimpleLLM",
    "create_llm",
    "build_llm_client",
    "is_anthropic_native_key",
    "vendor_for_key",
    "TokenStats",
    "GLOBAL_TOKEN_STATS",
    "extract_usage_from_chunk",
    "extract_usage_from_response",
]
