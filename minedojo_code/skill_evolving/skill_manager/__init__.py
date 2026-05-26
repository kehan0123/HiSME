"""minedojo_llm skill manager — extract, test, persist reusable helpers."""
from __future__ import annotations

import ast
import re
from typing import List, Optional

from .skill_store import Skill, SkillStore
from .tester import TestResult, test_skill, test_stale_skills
from .extractor import (
    extract_skills,
    extract_skills_from_trace,
    trace_to_extractor_inputs,
)
from .minedojo_extractor import (
    extract_helper_skills,
    extract_helper_skills_from_trace,
    inspect_trace_for_helpers,
)
from .llm_adapter import create_llm


# ── Signature-only renderer for extractor prompts ────────────────────────────

def _skill_signature(code: str) -> str:
    """Return the `def <name>(params) -> Ret:` line, or a best-effort fallback."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        # fall back to a regex over the raw source
        m = re.search(r"def\s+[\w_]+\s*\([^)]*\)\s*(->\s*[^:]+)?\s*:", code)
        return m.group(0) if m else "def <unparseable>():"
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # rebuild signature with default rendering
            try:
                sig = ast.unparse(node.args)
            except Exception:
                sig = ", ".join(a.arg for a in node.args.args)
            ret = ""
            if node.returns is not None:
                try:
                    ret = f" -> {ast.unparse(node.returns)}"
                except Exception:
                    ret = ""
            return f"def {node.name}({sig}){ret}:"
    return "def <unknown>():"


def render_skill_signatures(
    store: SkillStore,
    skills: Optional[List[Skill]] = None,
    max_desc_chars: int = 120,
) -> str:
    """Compact rendering of existing skills for the extractor prompt.

    Code skills show their function signature; note skills show [note] + name.
    """
    target = skills if skills is not None else store.skills
    if not target:
        return "(none yet — you are building the first batch)"
    lines = []
    for sk in target:
        desc = (sk.description or "").strip().replace("\n", " ")
        if len(desc) > max_desc_chars:
            desc = desc[: max_desc_chars - 1].rstrip() + "…"
        if sk.kind == "code":
            sig = _skill_signature(sk.code)
            deps = f"  [calls: {', '.join(sk.dependencies)}]" if sk.dependencies else ""
            lines.append(f"- [code] {sig}{deps}\n    {desc or '(no description)'}")
        else:
            lines.append(f"- [note] {sk.name} ({sk.scope})\n    {desc or '(no description)'}")
    return "\n".join(lines)


__all__ = [
    "Skill",
    "SkillStore",
    "TestResult",
    "test_skill",
    "test_stale_skills",
    "extract_skills",
    "extract_skills_from_trace",
    "extract_helper_skills",
    "extract_helper_skills_from_trace",
    "inspect_trace_for_helpers",
    "trace_to_extractor_inputs",
    "create_llm",
    "render_skill_signatures",
]
