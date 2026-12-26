"""Offline tests must never use ambient model or embedding credentials."""

import os

for key in (
    "OPENAI_API_KEY",
    "OPENAI_EMBEDDING_API_KEY",
    "SKILL_EMBEDDING_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_TYPE",
):
    os.environ.pop(key, None)
