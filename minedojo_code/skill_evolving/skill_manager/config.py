"""Skill manager config for the MineDojo HiSME code.

Paths and tunables for the skill extraction / storage pipeline. All values
can be overridden via environment variables so the defaults here only matter
for quick manual runs.
"""
from __future__ import annotations

import os
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
MINEDOJO_CODE_ROOT = Path(__file__).resolve().parents[2]
SKILL_MANAGER_ROOT = Path(__file__).resolve().parent

# Default locations for store / artifacts. Scripts can override via CLI flags.
DEFAULT_STORE_PATH = MINEDOJO_CODE_ROOT / "run" / "skills_store.json"
DEFAULT_TRACES_DIR = MINEDOJO_CODE_ROOT / "run" / "agent_traces"
DEFAULT_RESULTS_DIR = SKILL_MANAGER_ROOT / "results"

# ── LLM settings for extraction (reads OPENAI_* just like dynamic_client) ────
EXTRACT_MODEL: str = os.environ.get(
    "SKILL_EXTRACT_MODEL",
    os.environ.get("OPENAI_MODEL", "z-ai/glm-4.7"),
)
EXTRACT_TEMPERATURE: float = float(os.environ.get("SKILL_EXTRACT_TEMPERATURE", "0.2"))
EXTRACT_TIMEOUT: int = int(os.environ.get("SKILL_EXTRACT_TIMEOUT", "240"))
EXTRACT_MAX_RETRIES: int = int(os.environ.get("SKILL_EXTRACT_MAX_RETRIES", "5"))

# ── Tester ────────────────────────────────────────────────────────────────────
TEST_EXEC_TIMEOUT: int = int(os.environ.get("SKILL_TEST_EXEC_TIMEOUT", "15"))
