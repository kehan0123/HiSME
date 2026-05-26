"""Runtime configuration for HiSME."""
from __future__ import annotations

import os
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(os.environ.get("TE_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
RESULTS_DIR = Path(os.environ.get("TE_RESULTS_DIR", PROJECT_ROOT / "results"))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── LLM model slots ──────────────────────────────────────────────────────────
# Slots are resolved by the lightweight local runtime layer.
# Configure an OpenAI-compatible endpoint with OPENAI_* environment variables.
#
#   AGENT_MODEL  — the "main agent" that solves problems using skills
#   EXTRACT_MODEL — the "skill extractor" that analyses traces → skills
#
# Override via env vars if needed.
AGENT_MODEL: str = os.environ.get("TE_AGENT_MODEL", "bigmodel")
EXTRACT_MODEL: str = os.environ.get("TE_EXTRACT_MODEL", "bigmodel")

# ── Execution ─────────────────────────────────────────────────────────────────
CODE_EXEC_TIMEOUT: int = int(os.environ.get("TE_EXEC_TIMEOUT", "30"))
MAX_AGENT_STEPS: int = int(os.environ.get("TE_MAX_STEPS", "16"))
LLM_CALL_TIMEOUT: int = int(os.environ.get("TE_LLM_TIMEOUT", "600"))
LLM_TIMEOUT_RETRIES: int = int(os.environ.get("TE_TIMEOUT_RETRIES", "3"))
INTER_PROBLEM_DELAY: int = int(os.environ.get("TE_PROBLEM_DELAY", "10"))
RATE_LIMIT_RETRIES: int = int(os.environ.get("TE_RATE_RETRIES", "5"))
RATE_LIMIT_BASE_WAIT: int = int(os.environ.get("TE_RATE_WAIT", "60"))
