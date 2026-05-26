"""
minedojo_helper_extractor.py — Helper-oriented extraction for MineDojo traces.

This module keeps the existing reference extractor untouched and adds a
MineDojo-specific variant that focuses on reusable MineDojo functions.

Compared with the generic extractor:
  - Input is still adapted from MineDojo AgentTrace via trace_to_extractor_inputs
  - Prompt strongly prefers observation parsing / geometry / reusable control helpers
  - Output validation stays lightweight, similar to reference.extractor
"""
from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union

from .config import EXTRACT_MODEL
from .extractor import trace_to_extractor_inputs
from .llm_adapter import create_llm
from .skill_store import Skill


MINEDOJO_HELPER_SYSTEM = """\
You are a code analyst extracting reusable Python helpers from MineDojo /
Minecraft control traces.

Given a task, the controller code that was generated during the run, and the
execution logs, propose helper functions that would make future controller
code shorter and more reliable.

## What can be extracted
Anything that is genuinely reusable across tasks and worlds. You decide the
granularity, naming, and parameter shape — there is no required tier or
prefix. A helper can be a one-line classifier, a pure geometry routine, an
env interaction loop, or an orchestration that composes other skills. Choose
whatever best captures what actually appeared in the trace.

## Composition is first-class
You MAY call any skill listed in "Existing Skills" by its exact name. The
test harness loads dependencies via topological sort, so do NOT inline an
existing skill's body — just call it.

If a subgoal in the trace is naturally expressed as a composition of existing
skills (scan → approach → attack → collect, or a chain of crafts with
prerequisites), extracting that composition as a single new skill is often
more valuable than yet another atomic helper.

## Return-value contract for controller-using skills
If a skill takes `controller` as a parameter, it MUST return a dict of the
form:

    {{
      "obs": <latest observation>,
      "done": <bool, did the intended condition get reached>,
      "reason": <str, one of: "reached", "no_target", "budget_exhausted",
                 "blocked", or "error:<short_msg>">,
      "steps_used": <int, env.step calls this skill made>,
      "note": <str, one short human-readable sentence>,
    }}

This makes controller skills composable: the caller can inspect `done` and
`reason` without re-parsing obs. Pure-function skills (no `controller`
parameter) are unconstrained and may return whatever is natural.

Also: give controller-using skills an optional `budget` parameter (int,
number of env steps they're allowed to use) when that makes sense — a caller
that composes several of them can then split budget among children.

## Preferences (guidance, not hard rules)
- Prefer helpers that capture a pattern useful across tasks, not just the
  exact task the trace was about.
- Helpers with interesting internal logic (stop conditions, retries, error
  handling, small loops) usually pay off. One-line aliases usually don't.
- When the trace shows a subgoal built from two or more existing skills,
  extracting the composition is usually the highest-value thing to do.
- Pick names that feel natural to you; no required naming scheme.

## What NOT to extract
- `run(controller, obs, memory)` or other whole-task loops.
- Functions that print, write files, use network, or depend on hidden
  globals.
- Hard-coded scripts tied to one exact world coordinate.
- A re-implementation of a skill already in the store, unless it adds new
  behavior (in that case the new name should differ).

## Existing Skills
{existing_skills}

## Output Format
For EACH extracted helper, output exactly:

SKILL_NAME: <function_name>
SKILL_DESC: <one-line description>
```python
def <function_name>(...):
    \"\"\"<docstring>\"\"\"
    ...
```
SKILL_TEST:
```python
# small assertion using mocked obs dicts / numeric values
assert <function_name>(<args>) == <expected>
```

Separate multiple skills with a blank line.
If nothing suitable exists, output: NO_SKILL
"""

MINEDOJO_HELPER_REPAIR_SYSTEM = """\
You are converting a draft MineDojo skill analysis into the exact extraction format.

Output ONLY one or more skill blocks in this exact format:

SKILL_NAME: <function_name>
SKILL_DESC: <one-line description>
```python
def <function_name>(...):
    \"\"\"<docstring>\"\"\"
    ...
```
SKILL_TEST:
```python
assert ...
```

Rules:
- Do not include any commentary, explanation, or bullet points.
- If the draft contains candidate helpers, convert them into the exact format above.
- Controller or env interaction is allowed if the function is reusable.
- Do not output `run`, `main`, or `solve`.
- If the draft truly contains no reusable function, output exactly: NO_SKILL
"""


_FORBIDDEN_FUNC_NAMES = {"run", "main", "solve"}
_FORBIDDEN_CODE_SNIPPETS = [
    "print(",
    "open(",
    "requests.",
    "subprocess",
    "os.system",
]


async def extract_helper_skills(
    query: str,
    code_blocks: List[str],
    outputs: List[str],
    existing_skills_prompt: str = "",
    llm_config: str = EXTRACT_MODEL,
    max_output_chars: int = 1500,
) -> List[Skill]:
    """
    Extract MineDojo-friendly pure helper functions from code blocks and outputs.
    """
    code_text = "\n\n".join(f"# Block {i + 1}\n{c}" for i, c in enumerate(code_blocks))
    output_text = "\n---\n".join(str(o or "")[:max_output_chars] for o in outputs)

    system = MINEDOJO_HELPER_SYSTEM.format(
        existing_skills=existing_skills_prompt or "(none)"
    )
    user_msg = (
        f"## Task\n{query}\n\n"
        f"## Controller Code\n```python\n{code_text}\n```\n\n"
        f"## Execution Outputs\n```\n{output_text}\n```\n\n"
        "Extract reusable MineDojo helper functions (or NO_SKILL):"
    )

    llm = create_llm(config_name=llm_config, default_temperature=0.0)
    try:
        response = await asyncio.wait_for(
            llm.ask(
                messages=[{"role": "user", "content": user_msg}],
                system_msgs=[{"role": "system", "content": system}],
                temperature=0.0,
            ),
            timeout=300,
        )
    except (asyncio.TimeoutError, Exception):
        return []

    if not response or "NO_SKILL" in response:
        return []

    skills = _parse_helper_skills(response, source_problem=query)
    if skills:
        return skills

    try:
        repaired = await asyncio.wait_for(
            llm.ask(
                messages=[{
                    "role": "user",
                    "content": (
                        f"## Task\n{query}\n\n"
                        f"## Draft Extraction Response\n{response}\n\n"
                        "Convert the draft above into the exact skill extraction format."
                    ),
                }],
                system_msgs=[{"role": "system", "content": MINEDOJO_HELPER_REPAIR_SYSTEM}],
                temperature=0.0,
            ),
            timeout=180,
        )
    except (asyncio.TimeoutError, Exception):
        return []

    if not repaired or "NO_SKILL" in repaired:
        return []

    return _parse_helper_skills(repaired, source_problem=query)


async def extract_helper_skills_from_trace(
    trace: Union[str, Path, Dict[str, Any]],
    existing_skills_prompt: str = "",
    llm_config: str = EXTRACT_MODEL,
    max_output_chars: int = 1500,
) -> List[Skill]:
    """
    Load a saved trace, adapt it to extractor inputs, and extract MC helpers.
    """
    query, code_blocks, outputs = trace_to_extractor_inputs(trace)
    return await extract_helper_skills(
        query=query,
        code_blocks=code_blocks,
        outputs=outputs,
        existing_skills_prompt=existing_skills_prompt,
        llm_config=llm_config,
        max_output_chars=max_output_chars,
    )


async def inspect_trace_for_helpers(
    trace: Union[str, Path, Dict[str, Any]],
    llm_config: str = EXTRACT_MODEL,
) -> Dict[str, Any]:
    """
    Convenience helper for quick debugging.

    Returns the normalized query / code_blocks / outputs sizes before extraction.
    """
    query, code_blocks, outputs = trace_to_extractor_inputs(trace)
    skills = await extract_helper_skills(
        query=query,
        code_blocks=code_blocks,
        outputs=outputs,
        llm_config=llm_config,
    )
    return {
        "query": query,
        "code_blocks": len(code_blocks),
        "outputs": len(outputs),
        "skill_names": [sk.name for sk in skills],
    }


def _parse_helper_skills(text: str, source_problem: str) -> List[Skill]:
    skills: List[Skill] = []

    for block in re.split(r"(?=SKILL_NAME:)", text):
        block = block.strip()
        if not block.startswith("SKILL_NAME:"):
            continue

        name_m = re.search(r"SKILL_NAME:\s*(\S+)", block)
        desc_m = re.search(r"SKILL_DESC:\s*(.+)", block)
        code_matches = re.findall(r"```python\s*\n(.*?)```", block, re.DOTALL)
        code = code_matches[0].strip() if code_matches else ""

        test_code = ""
        test_m = re.search(r"SKILL_TEST:\s*\n```python\s*\n(.*?)```", block, re.DOTALL)
        if test_m:
            test_code = test_m.group(1).strip()
        elif len(code_matches) >= 2:
            test_code = code_matches[1].strip()

        if not name_m or not code:
            continue

        name = name_m.group(1).strip()
        desc = desc_m.group(1).strip() if desc_m else name
        if not _is_valid_helper_code(code, expected_name=name):
            continue

        skills.append(
            Skill(
                name=name,
                description=desc,
                code=code,
                source_problems=[source_problem[:200]],
                test_code=test_code,
            )
        )

    return skills


def _is_valid_helper_code(code: str, expected_name: str) -> bool:
    try:
        ast.parse(code)
    except SyntaxError:
        return False

    if "def " not in code:
        return False
    lowered = code.lower()
    if any(snippet in lowered for snippet in _FORBIDDEN_CODE_SNIPPETS):
        return False

    banned_entrypoints = re.findall(r"^\s*def\s+(\w+)\s*\(", code, re.MULTILINE)
    if any(name in _FORBIDDEN_FUNC_NAMES for name in banned_entrypoints):
        return False

    return True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract MineDojo helper skills from a trace")
    parser.add_argument("trace", help="Path to a saved AgentTrace JSON file")
    parser.add_argument("--existing-skills-json", default="", help="Optional existing skills prompt text file")
    args = parser.parse_args()

    existing = ""
    if args.existing_skills_json:
        existing = Path(args.existing_skills_json).read_text(encoding="utf-8")

    async def _main() -> None:
        skills = await extract_helper_skills_from_trace(
            trace=args.trace,
            existing_skills_prompt=existing,
        )
        print(json.dumps([skill.name for skill in skills], ensure_ascii=False, indent=2))

    asyncio.run(_main())
