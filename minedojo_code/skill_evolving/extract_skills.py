#!/usr/bin/env python3
"""extract_skills.py — v2 — 从 codeact_v3 trace 提取 code + note skill。

Compared with v1 the extractor now:
  - Filters down to *productive* rounds first (status=success or
    inventory-changing log lines, plus rounds explicitly flagged by the
    rule_critic / visual_critic if present).
  - Splits long traces into ≤3 round segments and asks the LLM per-segment
    so we don't blow past context on 200-round runs.
  - Exposes `extract_skills_into_store(trace, store, ...)` for in-process
    use by run_evolve.py — no subprocess re-load needed.
  - Builds a workflow record per trace and stores it on the SkillStore.
  - CLI is unchanged for backward compatibility:
        python3 extract_skills.py --trace agent_traces/<file>.json
        python3 extract_skills.py --traces agent_traces/ --only-success
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minedojo_code.skill_evolving.skill_manager.skill_store import Skill, SkillStore, WorkflowRecord

from minedojo_code.client.llm_sdk import LLMClient, GLOBAL_TOKEN_STATS, build_llm_client


# ── 加载 .env ─────────────────────────────────────────────────────────────────

def _load_dotenv() -> None:
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

_load_dotenv()


# ── Trace 解析 ───────────────────────────────────────────────────────────────

def load_trace(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def trace_is_success(trace: Dict[str, Any]) -> bool:
    if trace.get("final_status") == "success":
        return True
    final = str(trace.get("final_answer", "")).lower()
    return "status: success" in final


@dataclass
class RoundView:
    """Normalized per-round view used by the extractor."""
    round_idx: int                      # 0-based index inside trace["steps"]
    code: str
    status: str                         # success | failed | continue
    summary: str
    exec_log: str
    error: str
    steps_used: int
    analysis: str
    retrieved_skills: List[str] = field(default_factory=list)
    productive: bool = False            # set by `productive_round_ids`
    rationale: str = ""                 # why we kept it


def normalize_rounds(trace: Dict[str, Any]) -> List[RoundView]:
    """Project trace["steps"] into a flat list of RoundView."""
    rounds: List[RoundView] = []
    for i, step in enumerate(trace.get("steps", [])):
        if not isinstance(step, dict):
            continue
        exe = step.get("execution", {}) or {}
        if not (isinstance(exe, dict) and exe.get("code")):
            # Skip rounds that never reached `def run` (e.g. all-query rounds)
            continue
        result = exe.get("result", {}) or {}
        rv = RoundView(
            round_idx=i,
            code=str(exe.get("code", "")),
            status=str(result.get("status", "continue")).lower(),
            summary=str(result.get("summary", "")),
            exec_log=str(exe.get("exec_log", "") or ""),
            error=str(exe.get("error", "") or ""),
            steps_used=int(exe.get("steps_used", 0) or 0),
            analysis=str((step.get("llm_output", {}) or {}).get("analysis", "") or ""),
            retrieved_skills=list(step.get("retrieved_skills", []) or []),
        )
        rounds.append(rv)
    return rounds


# ── Productive round selection ────────────────────────────────────────────────

# Phrases in summary / log that signal a real state change worth extracting from
_PRODUCTIVE_PATTERNS = [
    r"\bgained\b", r"\bcollected\b", r"\bmined\b", r"\bcrafted\b",
    r"\bsmelted\b", r"\bplaced\b", r"\bcooked\b", r"\bobtained\b",
    r"\binventory\s+\+", r"\binventory\s+changed\b",
    r"\bdelta_inv\b", r"\bdelta\s*=\s*\{[^}]+\}",
    r"\breached\b", r"\baligned\b", r"\bharvested\b",
    r"\battacked\s+\d+", r"\barrived\b",
]
_PRODUCTIVE_RE = re.compile("|".join(_PRODUCTIVE_PATTERNS), re.IGNORECASE)


def productive_round_ids(rounds: List[RoundView]) -> List[int]:
    """Pick rounds whose code likely produced reusable signal.

    Selection rules (any of):
      1. result.status == "success" — the task itself succeeded here
      2. summary or exec_log matches one of _PRODUCTIVE_PATTERNS
      3. previous round had error and this round has no error (recovery)
      4. final round of the trace if it has no error
    Always drops rounds with hard errors / no code.
    """
    if not rounds:
        return []

    kept: List[int] = []
    prev_error = ""
    last_idx = len(rounds) - 1

    for i, r in enumerate(rounds):
        reason = ""

        if r.error and r.status != "success":
            # but allow it if it's a recovery from prev_error -> handled below
            pass

        if r.status == "success":
            reason = "status=success"
        elif _PRODUCTIVE_RE.search(r.summary or "") or _PRODUCTIVE_RE.search(r.exec_log or ""):
            reason = "productive log/summary"
        elif prev_error and not r.error and r.code.strip():
            reason = "recovery after prev error"
        elif i == last_idx and not r.error and r.code.strip():
            reason = "final round, no error"

        if reason:
            r.productive = True
            r.rationale = reason
            kept.append(i)

        prev_error = r.error

    return kept


def segment_rounds(
    rounds: List[RoundView],
    kept_ids: List[int],
    segment_size: int = 3,
) -> List[List[RoundView]]:
    """Group productive rounds into ≤ segment_size chunks for per-segment LLM calls.

    Adjacent productive rounds (within `segment_size` of each other) are grouped
    so the LLM sees them together. Rounds with bigger gaps start new segments.
    """
    if not kept_ids:
        return []

    by_id = {r.round_idx: r for r in rounds}
    segments: List[List[RoundView]] = []
    cur: List[RoundView] = []
    last: Optional[int] = None
    for rid in kept_ids:
        rv = by_id.get(rid)
        if rv is None:
            continue
        if cur and (rid - last > segment_size or len(cur) >= segment_size):
            segments.append(cur)
            cur = []
        cur.append(rv)
        last = rid
    if cur:
        segments.append(cur)
    return segments


# ── LLM 提取 ─────────────────────────────────────────────────────────────────

EXTRACT_SYSTEM = """\
You are a code analyst extracting reusable skills from MineDojo Minecraft
controller traces. Extract TWO kinds of skills:

## Code Skills — reusable Python helper functions
Functions that take (controller, obs) or just (obs) and do one thing well.
Must be general (parameterized), not hardcoded to one world coordinate.

Examples of good code skills:
- scan_for_block(obs, target_names) → find nearest block in rays
- walk_to(controller, obs, tx, tz, budget) → navigate to xz coordinate
- mine_block(controller, obs, budget) → attack center ray until block breaks
- craft_item(controller, obs, craft_idx) → craft and verify with delta_inv

## Note Skills — textual experience/knowledge
Lessons learned that aren't code but prevent future mistakes.
Group related lessons by topic.

Examples of good note skills:
- mining_basics: pitch alignment, tick counts, item drop collection
- crafting_tips: which items need table, how to verify craft success
- navigation_tips: yaw calculation, continuous correction

## Skill Composition
If existing skills can be combined into a higher-level skill, extract that
composition. Call existing skills by name — do NOT inline their code.

## Quality bar
Only extract skills you can argue produced REAL state change in the
provided rounds. Do NOT invent skills the trace did not actually demonstrate.

## Final TRL extraction rules
These rules were synthesized by the last successful TRL macro pass from
`results/evolve_train_v2_with_TRL_dep.json`. Treat them as hard extraction
guidance even when no runtime feedback block is currently available:

- [contract] Require every executable skill to declare its return type as a
  typed tuple in the docstring and accept an explicit `budget` or `max_steps`
  parameter with a worst-case step count comment.
- [anti-pollution] Never use all-ray scans to confirm attack alignment —
  always verify the target block is in the center ray before attacking; never
  embed biome-specific heuristics or hardcoded block names inside general
  executable skills.
- [scope] Require biome- or context-specific skills to include the context in
  the function name and open the docstring with a one-line scope restriction
  (for example, "TAIGA-ONLY: do not use in other biomes").
- [reusability] Prefer composite skills with automatic strategy selection and
  stall recovery over atomic navigation primitives; when a new skill subsumes
  a narrower one as a special case, replace the narrower skill rather than
  keeping both.
- [naming] Use verb-noun names for executable skills (`mine_block`,
  `find_land_yaw`) and `<context>_notes` for knowledge artifacts; names must
  be unambiguous about action and scope without reading the body.

## Existing Skills
{existing_skills}

## Output Format
For EACH skill, output exactly:

SKILL_NAME: <name>
SKILL_KIND: code
SKILL_DESC: <one-line description>
```python
def <name>(...):
    ...
```

OR for note skills:

SKILL_NAME: <name>
SKILL_KIND: note
SKILL_DESC: <one-line description>
SKILL_CONTENT:
- point 1
- point 2

If nothing to extract: NO_SKILL
"""


def _build_segment_user_msg(
    task: str,
    segment: List[RoundView],
    analyses: List[str],
) -> str:
    code_text = "\n\n".join(
        f"# Round {r.round_idx + 1} ({r.rationale})\n{r.code}" for r in segment
    )
    output_text = "\n---\n".join(
        "\n".join([
            f"round={r.round_idx + 1} status={r.status} steps={r.steps_used}",
            f"summary: {r.summary[:300]}",
            f"log:\n{r.exec_log[:800]}" if r.exec_log else "",
            f"error: {r.error[:300]}" if r.error else "",
        ]).strip()
        for r in segment
    )
    analyses_text = "\n".join(f"- {a[:240]}" for a in analyses[-6:]) if analyses else "(none)"

    return (
        f"## Task\n{task}\n\n"
        f"## Productive rounds in this segment ({len(segment)})\n"
        f"```python\n{code_text}\n```\n\n"
        f"## Execution Outputs\n```\n{output_text}\n```\n\n"
        f"## Recent Agent Analysis\n{analyses_text}\n\n"
        "Extract reusable code skills AND note skills (or NO_SKILL):"
    )


def _llm_extract_segment(
    *,
    task: str,
    segment: List[RoundView],
    analyses: List[str],
    existing_render: str,
    llm: LLMClient,
    extractor_feedback_block: str = "",
) -> List[Skill]:
    user_msg = _build_segment_user_msg(task, segment, analyses)
    system = EXTRACT_SYSTEM.format(existing_skills=existing_render or "(none)")
    # paper §3.1.1 M: append the extractor feedback rules block (which lists
    # recently-revoked / recently-disabled skill names so the extractor avoids
    # proposing similar duds again). Empty string when M is fresh.
    if extractor_feedback_block:
        system = system + "\n\n" + extractor_feedback_block
    try:
        response = llm.generate(system=system, user=user_msg, tag="extract")
    except Exception as exc:
        print(f"  LLM error: {exc}")
        return []
    if not response or "NO_SKILL" in response:
        return []
    return parse_skills(response, source=task)


def extract_from_trace(
    trace: Dict[str, Any],
    store: SkillStore,
    *,
    segment_size: int = 3,
    max_segments: int = 6,
    only_productive: bool = True,
    extractor_feedback_block: str = "",
) -> Tuple[List[Skill], Optional[WorkflowRecord]]:
    """Run the v2 segmented extractor against a single trace.

    Returns:
      (new_skills, workflow_record)

    workflow_record is None if there's nothing reusable to log.

    *extractor_feedback_block* is the rendered string from
    `ExtractorFeedbackRules.render_for_extractor_prompt()` (paper §3.1.1 M).
    Empty string disables the feedback block.
    """
    task = str(trace.get("query", "")).strip()
    if not task:
        return [], None

    rounds = normalize_rounds(trace)
    analyses: List[str] = list(trace.get("analysis_history", []) or [])
    for r in rounds:
        if r.analysis and r.analysis not in analyses:
            analyses.append(r.analysis)

    if not rounds:
        return [], None

    if only_productive:
        kept = productive_round_ids(rounds)
        if not kept:
            # fall back to using every round when filter rejects everything
            kept = [r.round_idx for r in rounds]
            for r in rounds:
                r.productive = True
                r.rationale = r.rationale or "fallback (no productive rounds)"
    else:
        for r in rounds:
            r.productive = True
            r.rationale = r.rationale or "(all rounds)"
        kept = [r.round_idx for r in rounds]

    segments = segment_rounds(rounds, kept, segment_size=segment_size)
    if not segments:
        return [], None
    if len(segments) > max_segments:
        # Keep the last *max_segments* — the agent most often hits the goal
        # near the end, so segments closest to success carry the best signal.
        segments = segments[-max_segments:]

    existing_render = _render_existing(store)
    # Use build_llm_client so sk-ant- keys auto-route to AnthropicClient.
    llm = build_llm_client(
        model=os.environ.get("OPENAI_MODEL", "claude-sonnet-4-6"),
        base_url=os.environ.get("OPENAI_API_BASE", ""),
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        temperature=0.0,
        timeout=240,
    )

    all_new: Dict[str, Skill] = {}
    for seg in segments:
        new_in_seg = _llm_extract_segment(
            task=task, segment=seg, analyses=analyses,
            existing_render=existing_render, llm=llm,
            extractor_feedback_block=extractor_feedback_block,
        )
        for sk in new_in_seg:
            # If the same skill name appears in multiple segments, the later
            # version wins — typically a more refined definition.
            all_new[sk.name] = sk

    # Build a workflow record (always — even when no new skill was extracted,
    # we still want to remember "we tried task X using these skills").
    last_round = rounds[-1] if rounds else None
    final_status = str(trace.get("final_status", "")) or (last_round.status if last_round else "")
    final_inventory = trace.get("final_inventory", [])
    workflow_summary_parts: List[str] = []
    if last_round:
        workflow_summary_parts.append(
            f"final round status={last_round.status} summary={last_round.summary[:200]}"
        )
    if analyses:
        workflow_summary_parts.append("analyses: " + " | ".join(a[:120] for a in analyses[-3:]))

    retrieved_set: List[str] = []
    seen: set = set()
    for r in rounds:
        for s in r.retrieved_skills:
            if s not in seen:
                retrieved_set.append(s)
                seen.add(s)

    record = WorkflowRecord(
        query=task,
        workflow_summary="\n".join(workflow_summary_parts)[:1200],
        workflow_plan="",
        workflow_decision="reuse_plan" if retrieved_set else "fresh",
        final_answer=f"final_status={final_status}; inventory={str(final_inventory)[:200]}",
        source_problem=task,
        retrieved_skills=retrieved_set[:12],
        timestamp=time.time(),
    )

    return list(all_new.values()), record


def extract_skills_into_store(
    trace: Dict[str, Any],
    store: SkillStore,
    *,
    as_pending: bool = True,
    current_round: int = -1,
    extractor_feedback_rules: Any = None,
    **kwargs,
) -> Tuple[List[Skill], Optional[WorkflowRecord]]:
    """In-process helper used by run_evolve.py.

    Runs `extract_from_trace`, then commits each extracted Skill into *store*
    and appends the workflow record. Returns whatever was extracted so the
    caller can log per-task metrics.

    paper §3.1.7 alignment:
      - ``as_pending=True`` (default): new skills enter via
        :py:meth:`SkillStore.add_pending` so the retriever cannot see them
        until macro evidence (or fast-path reuse evidence) promotes them.
      - ``current_round`` is stamped on each Skill's ``extracted_at_round``
        field so revoke / promote bookkeeping has the lineage.

    paper §3.1.1 M:
      - ``extractor_feedback_rules`` is an :class:`ExtractorFeedbackRules`-like
        object (or any object exposing ``render_for_extractor_prompt() -> str``).
        ``None`` disables the feedback block entirely.
    """
    # Pull off the feedback block if any. Doing this here (not in
    # extract_from_trace) keeps extract_from_trace's contract small.
    feedback_block = ""
    if extractor_feedback_rules is not None:
        try:
            feedback_block = extractor_feedback_rules.render_for_extractor_prompt() or ""
        except Exception:
            feedback_block = ""

    new_skills, record = extract_from_trace(
        trace, store,
        extractor_feedback_block=feedback_block,
        **kwargs,
    )

    # Stamp lineage / source metadata before committing
    source_task_id = str(trace.get("source_task_id") or trace.get("query", "") or "")
    for sk in new_skills:
        sk.extracted_at_round = current_round
        if source_task_id and not sk.source_task_id:
            sk.source_task_id = source_task_id

    # Commit
    for sk in new_skills:
        existing = store.get(sk.name)
        if existing is not None:
            # The name collides with an existing skill (active/pending/etc.).
            # Honor the legacy semantics: this is an *update*, not a new
            # candidate, so go through `add()` to push the old version onto
            # history. Status of `existing` is preserved.
            store.add(sk)
            cur = store.get(sk.name)
            print(f"    updated: [{sk.kind}] {sk.name} v{existing.version}→v{cur.version}")
        elif as_pending:
            store.add_pending(sk)
            print(f"    added (pending): [{sk.kind}] {sk.name}")
        else:
            store.add(sk)
            print(f"    added (active): [{sk.kind}] {sk.name}")

    if record is not None:
        store.add_workflow_record(record)
    return new_skills, record


def _render_existing(store: SkillStore) -> str:
    if not store.skills:
        return ""
    lines = []
    for sk in store.skills:
        if sk.kind == "code":
            sig = _extract_signature(sk.code)
            deps = f"  [calls: {', '.join(sk.dependencies)}]" if sk.dependencies else ""
            lines.append(f"- [code] {sig}{deps}: {sk.description}")
        else:
            lines.append(f"- [note] {sk.name}: {sk.description}")
    return "\n".join(lines)


def _extract_signature(code: str) -> str:
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                args = ", ".join(a.arg for a in node.args.args)
                return f"def {node.name}({args})"
    except SyntaxError:
        pass
    m = re.search(r"def\s+\w+\s*\([^)]*\)", code)
    return m.group(0) if m else "def ?()"


# ── 解析 LLM 输出 ────────────────────────────────────────────────────────────

def parse_skills(text: str, source: str) -> List[Skill]:
    skills: List[Skill] = []
    for block in re.split(r"(?=SKILL_NAME:)", text):
        block = block.strip()
        if not block.startswith("SKILL_NAME:"):
            continue

        name_m = re.search(r"SKILL_NAME:\s*(\S+)", block)
        kind_m = re.search(r"SKILL_KIND:\s*(\S+)", block)
        desc_m = re.search(r"SKILL_DESC:\s*(.+)", block)

        if not name_m:
            continue

        name = name_m.group(1).strip()
        kind = (kind_m.group(1).strip() if kind_m else "code").lower()
        desc = desc_m.group(1).strip() if desc_m else name

        if kind == "note":
            content_m = re.search(r"SKILL_CONTENT:\s*\n(.*?)(?=\nSKILL_NAME:|\Z)", block, re.DOTALL)
            content = content_m.group(1).strip() if content_m else ""
            if not content:
                continue
            skills.append(Skill(
                name=name, description=desc, code=content,
                kind="note", source_problems=[source[:200]],
            ))
        else:
            code_matches = re.findall(r"```python\s*\n(.*?)```", block, re.DOTALL)
            code = code_matches[0].strip() if code_matches else ""
            if not code or "def " not in code:
                continue
            try:
                ast.parse(code)
            except SyntaxError:
                continue
            test_code = ""
            if len(code_matches) >= 2:
                test_code = code_matches[1].strip()
            skills.append(Skill(
                name=name, description=desc, code=code,
                kind="code", source_problems=[source[:200]],
                test_code=test_code,
            ))

    return skills


# ── 主流程 (CLI) ──────────────────────────────────────────────────────────────

def run(args: argparse.Namespace) -> int:
    store_path = Path(args.store).resolve()

    if args.model:
        os.environ["OPENAI_MODEL"] = args.model

    store = SkillStore.load(store_path) if store_path.exists() else SkillStore()
    print(f"[extract] loaded {len(store)} existing skills "
          f"({len(store.workflow_records)} workflows) from {store_path}")
    print(f"[extract] model: {os.environ.get('OPENAI_MODEL', '?')}")

    if args.trace:
        trace_paths = [Path(args.trace).resolve()]
    else:
        traces_dir = Path(args.traces).resolve()
        if not traces_dir.exists():
            print(f"[extract] traces dir not found: {traces_dir}")
            return 1
        trace_paths = sorted(traces_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)

    for tp in trace_paths:
        print(f"\n[extract] processing {tp.name} ...")
        trace = load_trace(tp)

        if args.only_success and not trace_is_success(trace):
            print(f"  skip: not success (final_status={trace.get('final_status', '?')})")
            continue

        rounds = normalize_rounds(trace)
        kept = productive_round_ids(rounds) if not args.no_filter else [r.round_idx for r in rounds]
        if not kept:
            print(f"  skip: no productive rounds in {len(rounds)} total")
            continue
        print(f"  rounds={len(rounds)} productive={len(kept)} segments=…")

        new_skills, record = extract_skills_into_store(
            trace, store,
            segment_size=args.segment_size,
            max_segments=args.max_segments,
            only_productive=not args.no_filter,
        )
        print(f"  → +{len(new_skills)} new/updated skills"
              f"{' + 1 workflow record' if record else ''}")

    store.save(store_path)

    print(f"\n[extract] store: {len(store)} skills "
          f"({len(store.workflow_records)} workflows) → {store_path}")

    code_skills = [s for s in store.skills if s.kind == "code"]
    note_skills = [s for s in store.skills if s.kind == "note"]
    print(f"[extract] code skills: {len(code_skills)}, note skills: {len(note_skills)}")
    for sk in store.skills:
        deps = f" → calls [{', '.join(sk.dependencies)}]" if sk.dependencies else ""
        print(f"  [{sk.kind}] {sk.name} v{sk.version}{deps}: {sk.description[:80]}")

    print("[token-usage] " + GLOBAL_TOKEN_STATS.format())

    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Extract skills from MineDojo traces (v2)")
    p.add_argument("--traces", default="agent_traces")
    p.add_argument("--trace", default="", help="single trace file to process")
    p.add_argument("--store", default="skills_store.json")
    p.add_argument("--model", default="", help="override LLM model for extraction")
    p.add_argument("--only-success", action="store_true",
                   help="skip traces whose final_status is not 'success'")
    p.add_argument("--no-filter", action="store_true",
                   help="disable productive-round filtering (use every round)")
    p.add_argument("--segment-size", type=int, default=3,
                   help="max productive rounds per LLM call")
    p.add_argument("--max-segments", type=int, default=6,
                   help="max number of LLM calls per trace")
    p.add_argument("--rebuild", action="store_true", help="(reserved) re-process all traces")
    return run(p.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
