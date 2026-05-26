"""
extractor.py — LLM-based skill extraction from execution traces.

Analyses a solution trace and extracts reusable helper functions
that could speed up similar future problems.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union

from .config import EXTRACT_MODEL
from .llm_adapter import create_llm
from .skill_store import Skill


EXTRACT_SYSTEM = """\
You are a code analyst specialising in extracting reusable helper functions.

Given a problem statement, the code that solved it, and the execution output,
identify computational patterns that could be turned into standalone helper
functions for similar future problems.

## Rules
1. Be AGGRESSIVE about extraction — extract any computational logic that might
   be reused, such as: solving equations, computing sequences, number theory
   operations, combinatorics, geometry calculations, etc.
2. Each helper must be a pure Python function (no side effects, no I/O).
3. Give each function a clear name and a one-line docstring.
4. Make the function GENERAL (parameterized), not hardcoded to the specific
   problem's values. For example, if the code computes GCD of 12 and 18,
   extract a general `gcd(a, b)` function.
5. If you identify a skill that ALREADY EXISTS (listed below), you may output
   an UPDATED version with improvements — keep the same function name.
6. ONLY output NO_SKILL if the solution is trivially simple (e.g., just
   `print(2 + 3)`).
7. SKILL COMPOSITION: You are ENCOURAGED to build new skills that CALL existing
   skills.  For example, if `gcd(a, b)` already exists, you may define
   `lcm(a, b)` that calls `gcd`.  This reduces code duplication and makes
   skills more powerful.  Just reference the existing function by name —
   it will be available at runtime.
8. For EACH skill, also provide a brief TEST snippet — one or two assert
   statements that verify the function works correctly.

## Existing Skills
{existing_skills}

## Output Format
For EACH extracted skill, output exactly:

SKILL_NAME: <function_name>
SKILL_DESC: <one-line description>
```python
def <function_name>(...):
    \"\"\"<docstring>\"\"\"
    ...
```
SKILL_TEST:
```python
assert <function_name>(<args>) == <expected>
```

Separate multiple skills with a blank line.
If nothing to extract, output: NO_SKILL
"""


async def extract_skills(
    query: str,
    code_blocks: List[str],
    outputs: List[str],
    existing_skills_prompt: str = "",
    llm_config: str = EXTRACT_MODEL,
) -> List[Skill]:
    """
    Analyse a solution trace and return 0+ new/updated Skills.
    """
    code_text = "\n\n".join(f"# Block {i+1}\n{c}" for i, c in enumerate(code_blocks))
    output_text = "\n---\n".join(o[:500] for o in outputs)

    system = EXTRACT_SYSTEM.format(existing_skills=existing_skills_prompt or "(none)")
    user_msg = (
        f"## Problem\n{query}\n\n"
        f"## Solution Code\n```python\n{code_text}\n```\n\n"
        f"## Execution Outputs\n```\n{output_text}\n```\n\n"
        "Extract reusable helper functions (or NO_SKILL):"
    )

    llm = create_llm(config_name=llm_config)
    try:
        response = await asyncio.wait_for(
            llm.ask(
                messages=[{"role": "user", "content": user_msg}],
                system_msgs=[{"role": "system", "content": system}],
            ),
            timeout=300,
        )
    except (asyncio.TimeoutError, Exception):
        return []

    if not response or "NO_SKILL" in response:
        return []

    return _parse_skills(response, source_problem=query)


async def extract_skills_from_trace(
    trace: Union[str, Path, Dict[str, Any]],
    existing_skills_prompt: str = "",
    llm_config: str = EXTRACT_MODEL,
) -> List[Skill]:
    """
    Load a saved trace and adapt it into the extractor's native inputs.

    Supports:
      - reference-style trace dicts with `query` / `code_blocks` / `outputs`
      - MineDojo AgentTrace JSON files with per-step `code_block` / `tool_output`
    """
    query, code_blocks, outputs = trace_to_extractor_inputs(trace)
    return await extract_skills(
        query=query,
        code_blocks=code_blocks,
        outputs=outputs,
        existing_skills_prompt=existing_skills_prompt,
        llm_config=llm_config,
    )


def trace_to_extractor_inputs(
    trace: Union[str, Path, Dict[str, Any]],
) -> Tuple[str, List[str], List[str]]:
    """
    Normalize a saved trace into (query, code_blocks, outputs).

    This keeps the original extractor API stable while letting downstream code
    hand in a MineDojo AgentTrace path or dict directly.
    """
    payload = _load_trace_payload(trace)

    if _is_executor_trace_payload(payload):
        query = str(payload.get("query", "")).strip()
        code_blocks = _clean_text_list(payload.get("code_blocks"))
        outputs = _clean_text_list(payload.get("outputs"))
        if not query:
            raise ValueError("Trace payload is missing a non-empty 'query'")
        return query, code_blocks, outputs

    if _is_minedojo_agent_trace_payload(payload):
        return _convert_minedojo_agent_trace(payload)

    raise ValueError(
        "Unsupported trace schema. Expected reference ExecTrace-like data or "
        "MineDojo AgentTrace data."
    )


def _parse_skills(text: str, source_problem: str) -> List[Skill]:
    """Parse the LLM's structured output into Skill objects."""
    skills: List[Skill] = []

    # Split on SKILL_NAME markers
    blocks = re.split(r"(?=SKILL_NAME:)", text)
    for block in blocks:
        block = block.strip()
        if not block.startswith("SKILL_NAME:"):
            continue

        name_m = re.search(r"SKILL_NAME:\s*(\S+)", block)
        desc_m = re.search(r"SKILL_DESC:\s*(.+)", block)
        # First code block = skill code; second (after SKILL_TEST) = test code
        code_matches = re.findall(r"```python\s*\n(.*?)```", block, re.DOTALL)
        code = code_matches[0].strip() if code_matches else ""
        test_code = ""
        # Parse test code: code block after SKILL_TEST marker
        test_m = re.search(r"SKILL_TEST:\s*\n```python\s*\n(.*?)```", block, re.DOTALL)
        if test_m:
            test_code = test_m.group(1).strip()
        elif len(code_matches) >= 2:
            test_code = code_matches[1].strip()

        if name_m and code:
            name = name_m.group(1).strip()
            desc = desc_m.group(1).strip() if desc_m else name

            # Basic validation — must contain 'def '
            if "def " not in code:
                continue

            skills.append(Skill(
                name=name,
                description=desc,
                code=code,
                source_problems=[source_problem[:200]],
                test_code=test_code,
            ))

    return skills


def _load_trace_payload(trace: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(trace, dict):
        return trace

    if isinstance(trace, Path):
        return json.loads(trace.read_text(encoding="utf-8"))

    if isinstance(trace, str):
        stripped = trace.strip()
        if stripped.startswith("{"):
            return json.loads(stripped)
        path = Path(stripped).expanduser()
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        raise FileNotFoundError(f"Trace file not found: {trace}")

    raise TypeError(f"Unsupported trace input type: {type(trace)!r}")


def _is_executor_trace_payload(payload: Dict[str, Any]) -> bool:
    return isinstance(payload.get("code_blocks"), list) and isinstance(payload.get("outputs"), list)


def _is_minedojo_agent_trace_payload(payload: Dict[str, Any]) -> bool:
    steps = payload.get("steps")
    if not isinstance(steps, list):
        return False
    if payload.get("trace_format") == "codeact":
        return True
    return any(isinstance(step, dict) and ("code_block" in step or "tool_output" in step) for step in steps)


def _convert_minedojo_agent_trace(payload: Dict[str, Any]) -> Tuple[str, List[str], List[str]]:
    query = str(payload.get("query", "")).strip()
    if not query:
        raise ValueError("MineDojo AgentTrace is missing a non-empty 'query'")

    code_blocks: List[str] = []
    outputs: List[str] = []
    for step in payload.get("steps", []):
        if not isinstance(step, dict):
            continue

        code = str(step.get("code_block", "") or "").strip()
        if code:
            code_blocks.append(code)

        adapted_output = _extract_minedojo_step_output(step)
        if adapted_output:
            outputs.append(adapted_output)

    return query, code_blocks, outputs


def _extract_minedojo_step_output(step: Dict[str, Any]) -> str:
    tool_output = str(step.get("tool_output", "") or "").strip()
    status = str(step.get("status", "") or "").strip()
    thought = str(step.get("thought", "") or "").strip()
    segments: List[str] = []

    if status:
        segments.append(f"Status: {status}")
    if thought:
        segments.append("Thought:\n" + thought[:500])

    execution_log = _extract_named_section(tool_output, "Execution log")
    execution_error = _extract_named_section(tool_output, "Execution error")
    critic_summary = _extract_named_section(tool_output, "Critic summary")

    if execution_log:
        segments.append("Execution log:\n" + execution_log)
    if execution_error:
        segments.append("Execution error:\n" + execution_error)
    if critic_summary:
        segments.append("Critic summary:\n" + critic_summary)

    if not segments and tool_output:
        segments.append(tool_output[:1200])

    return "\n\n".join(part.strip() for part in segments if part.strip())


def _extract_named_section(text: str, title: str) -> str:
    if not text:
        return ""
    pattern = rf"{re.escape(title)}:\n(.*?)(?:\n\n[A-Z][A-Za-z ]+:\n|\Z)"
    match = re.search(pattern, text, re.DOTALL)
    if not match:
        return ""
    return match.group(1).strip()


def _clean_text_list(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    cleaned: List[str] = []
    for item in value:
        text = str(item or "").strip()
        if text:
            cleaned.append(text)
    return cleaned
