"""Resolve optional OpenAI-compatible embeddings independently of the LLM."""

import os


def embedding_credentials() -> tuple[str, str | None]:
    base = os.getenv("SKILL_EMBEDDING_BASE_URL")
    key = os.getenv("SKILL_EMBEDDING_API_KEY")
    if base:
        return key or "", base
    if key:
        return key, "https://api.openai.com/v1"
    return os.getenv("OPENAI_API_KEY", ""), os.getenv("OPENAI_API_BASE") or os.getenv(
        "OPENAI_BASE_URL"
    ) or None
