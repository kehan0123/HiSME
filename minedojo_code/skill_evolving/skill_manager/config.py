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
DEFAULT_RESULTS_DIR = Path(os.getenv("TE_RESULTS_DIR", "results")).resolve() / "minedojo"
DEFAULT_STORE_PATH = DEFAULT_RESULTS_DIR / "skills_store.json"
DEFAULT_TRACES_DIR = DEFAULT_RESULTS_DIR / "agent_traces"

# ── LLM settings for extraction (reads OPENAI_* just like dynamic_client) ────
EXTRACT_MODEL: str = os.environ.get(
    "SKILL_EXTRACT_MODEL",
    os.environ.get("OPENAI_MODEL", "claude-sonnet-4-6"),
)
EXTRACT_TEMPERATURE: float = float(os.environ.get("SKILL_EXTRACT_TEMPERATURE", "0.0"))
EXTRACT_TIMEOUT: int = int(os.environ.get("SKILL_EXTRACT_TIMEOUT", "240"))
EXTRACT_MAX_RETRIES: int = int(os.environ.get("SKILL_EXTRACT_MAX_RETRIES", "5"))

# ── Tester ────────────────────────────────────────────────────────────────────
TEST_EXEC_TIMEOUT: int = int(os.environ.get("SKILL_TEST_EXEC_TIMEOUT", "15"))
