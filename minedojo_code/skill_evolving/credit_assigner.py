"""credit_assigner.py — paper §3.1.5 Credit Assignment (Algo 3 upper half).

Per-task LLM call that attributes the final outcome to each retrieved /
injected / used skill, producing a CreditReport with per-skill judgments and
bundle-case suggestions. The downstream :mod:`bundle_cases` module turns the
suggestions into actual :class:`SkillBundleCase` objects with polarity gating.

If the LLM call fails (gateway down, timeout, malformed JSON, etc.), we fall
back to a 0/1 ground-truth signal derived from ``verify_success``: every
retrieved skill is marked ``helpful`` (success) or ``harmful`` (failure)
with confidence 0.5. This guarantees the evolve loop never stalls just
because the credit assigner had a bad day.

Usage (called from run_evolve.py main loop, paper Algo 1 step 2):

    credit = assign_credit(
        task=task_dict,
        learn_trace=trace_dict,             # parsed trace JSON
        verify_trace=verify_trace_dict,     # parsed verify trace JSON (or None)
        verify_success=bool,
        relevant_skills=retrieved_or_used_names,
        store=store,
    )
    # credit.skill_events: List[CreditEvent]
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

from minedojo_code.client.llm_sdk import LLMClient, build_llm_client
from minedojo_code.skill_evolving.skill_manager.skill_store import Skill, SkillStore


# ── Data classes ─────────────────────────────────────────────────────────────


@dataclass
class BundleCaseSuggestion:
    """A suggestion for the BundleCases module to materialize.

    Mirrors paper §3.1.5: ``polarity / focus_turn_indices / expected_contract /
    task_fragment_policy / reason``.
    """
    polarity: str = "neutral"           # positive | negative | integration | neutral
    focus_turn_indices: List[int] = field(default_factory=list)
    expected_contract: str = ""
    task_fragment_policy: str = "trace_slice"
    reason: str = ""


@dataclass
class CreditEvent:
    """Per-skill credit verdict (paper §3.1.5).

    ``judgment`` ∈ {helpful, harmful, neutral, uncertain}.
    """
    skill_name: str
    judgment: str = "uncertain"
    confidence: float = 0.0
    evidence_strength: str = "weak"     # strong | medium | weak
    attribution_scope: str = "task"     # task | turn | step
    effect_type: str = ""               # token_saving | schema_help | workflow_alignment | correctness_gain |
                                        # domain_mismatch | workflow_pollution | schema_harm | correctness_harm | ""
    reason: str = ""
    used: bool = False                  # was the skill actually invoked in code?
    refinement_required: bool = False
    filter_candidate: bool = False
    bundle_case_suggestions: List[BundleCaseSuggestion] = field(default_factory=list)
    task_id: str = ""

    def as_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


@dataclass
class CreditReport:
    """All credit events for a single task, plus metadata."""
    task_id: str
    verify_success: bool
    skill_events: List[CreditEvent] = field(default_factory=list)
    fallback_used: bool = False
    fallback_reason: str = ""
    raw_response: str = ""

    def for_skill(self, name: str) -> Optional[CreditEvent]:
        for ev in self.skill_events:
            if ev.skill_name == name:
                return ev
        return None

    def by_skill(self) -> Dict[str, CreditEvent]:
        return {ev.skill_name: ev for ev in self.skill_events}

    def strong_targets(self) -> List[str]:
        """Skills with strong helpful/harmful credit. Used by Algo 4 to pick
        targets for micro maintenance."""
        names: List[str] = []
        for ev in self.skill_events:
            if ev.judgment not in {"helpful", "harmful"}:
                continue
            if ev.confidence >= 0.65 or ev.used:
                names.append(ev.skill_name)
        return names

    def filter_candidates(self) -> List[str]:
        return [ev.skill_name for ev in self.skill_events if ev.filter_candidate]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "verify_success": self.verify_success,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "skill_events": [ev.as_dict() for ev in self.skill_events],
        }


# ── Public API ───────────────────────────────────────────────────────────────


def retrieved_or_used_skills(trace: Dict[str, Any]) -> List[str]:
    """Union of every ``retrieved_skills`` entry across all steps.

    Used as the candidate set for credit assignment (paper §3.1.5
    "retrieved/injected/used"). De-duplicated, preserves first-seen order.
    """
    seen: List[str] = []
    seen_set: set = set()
    for step in trace.get("steps", []) or []:
        for name in step.get("retrieved_skills", []) or []:
            if name and name not in seen_set:
                seen.append(name)
                seen_set.add(name)
    return seen


def assign_credit(
    *,
    task: Dict[str, Any],
    learn_trace: Dict[str, Any],
    verify_trace: Optional[Dict[str, Any]],
    verify_success: bool,
    relevant_skills: Sequence[str],
    store: SkillStore,
    llm_client: Optional[LLMClient] = None,
    timeout: int = 120,
    enable_llm: Optional[bool] = None,
) -> CreditReport:
    """paper §3.1.5 Algo 3 upper half. Returns a :class:`CreditReport`.

    If the LLM is disabled (env ``CREDIT_ASSIGNER_ENABLE_LLM=0``) or the call
    fails for any reason, we synthesize a fallback report from
    ``verify_success`` so the evolve loop has *something* to act on.
    """
    task_id = str(task.get("task_id") or "")
    skill_list = list(dict.fromkeys(name for name in relevant_skills if name))

    if enable_llm is None:
        enable_llm = os.environ.get("CREDIT_ASSIGNER_ENABLE_LLM", "1").strip() != "0"

    if not skill_list:
        # No retrieved skills → no credit to assign. Return empty report.
        return CreditReport(task_id=task_id, verify_success=verify_success, skill_events=[])

    if not enable_llm:
        return _verify_success_fallback(
            task_id=task_id,
            verify_success=verify_success,
            skill_names=skill_list,
            reason="LLM disabled via CREDIT_ASSIGNER_ENABLE_LLM=0",
            learn_trace=learn_trace,
        )

    try:
        client = llm_client or _default_llm_client(timeout=timeout)
        report = _llm_assign_credit(
            client=client,
            task=task,
            learn_trace=learn_trace,
            verify_trace=verify_trace,
            verify_success=verify_success,
            skill_list=skill_list,
            store=store,
            task_id=task_id,
        )
        return report
    except Exception as exc:
        return _verify_success_fallback(
            task_id=task_id,
            verify_success=verify_success,
            skill_names=skill_list,
            reason=f"LLM error: {type(exc).__name__}: {str(exc)[:120]}",
            learn_trace=learn_trace,
        )


# ── Fallback ─────────────────────────────────────────────────────────────────


def _verify_success_fallback(
    *,
    task_id: str,
    verify_success: bool,
    skill_names: Sequence[str],
    reason: str,
    learn_trace: Optional[Dict[str, Any]] = None,
) -> CreditReport:
    """Coarse 0/1 verdict: every retrieved skill is helpful (if verify ok)
    or harmful (if verify failed). Confidence is 0.5 — we have a real signal
    but no per-skill resolution."""
    judgment = "helpful" if verify_success else "harmful"
    used_set = _used_skill_names_from_trace(learn_trace)
    events: List[CreditEvent] = []
    for name in skill_names:
        events.append(CreditEvent(
            skill_name=name,
            task_id=task_id,
            judgment=judgment,
            confidence=0.5,
            evidence_strength="weak",
            attribution_scope="task",
            effect_type="correctness_gain" if verify_success else "correctness_harm",
            reason=f"fallback (no LLM): verify_success={verify_success}",
            used=name in used_set,
            refinement_required=False,
            filter_candidate=False,
            bundle_case_suggestions=[],
        ))
    return CreditReport(
        task_id=task_id,
        verify_success=verify_success,
        skill_events=events,
        fallback_used=True,
        fallback_reason=reason,
    )


def _used_skill_names_from_trace(trace: Optional[Dict[str, Any]]) -> set:
    """Approximate "the agent actually called this skill" by scanning generated
    code for the skill name as a function call.

    Not perfect: false positives for shared identifiers, false negatives for
    indirect dispatch. Good enough as a `used` signal in fallback mode.
    """
    if not trace:
        return set()
    used: set = set()
    for step in trace.get("steps", []) or []:
        code = ""
        exec_block = step.get("execution") or {}
        if isinstance(exec_block, dict):
            code = str(exec_block.get("code") or "")
        if not code:
            continue
        for name in step.get("retrieved_skills", []) or []:
            if not name:
                continue
            # Cheap call check
            if re.search(rf"\b{re.escape(name)}\s*\(", code):
                used.add(name)
    return used


# ── LLM path ─────────────────────────────────────────────────────────────────


def _default_llm_client(*, timeout: int):
    # Use build_llm_client so sk-ant- keys auto-route to AnthropicClient.
    return build_llm_client(
        model=os.environ.get("OPENAI_MODEL", "claude-sonnet-4-6"),
        base_url=os.environ.get("OPENAI_API_BASE", ""),
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        temperature=0.0,
        timeout=timeout,
    )


CREDIT_SYSTEM = """\
You are the credit-assigner role in a skill-repository maintenance system.

Inputs you receive:
- a compact task summary (final result, inventory delta, token/step metrics)
- the list of retrieved/injected/used skill names
- compact projections of those candidate skills (name, description, signature)
- focused turns from the trace (at most 3 successes and 3 errors)

For EACH candidate skill, output a JSON object with these fields:
  skill_name        : str
  judgment          : "helpful" | "harmful" | "neutral" | "uncertain"
  confidence        : float in [0, 1]
  evidence_strength : "strong" | "medium" | "weak"
  attribution_scope : "task" | "turn" | "step"
  effect_type       : one of {"token_saving", "schema_help", "workflow_alignment",
                              "correctness_gain", "domain_mismatch",
                              "workflow_pollution", "schema_harm",
                              "correctness_harm", ""}
  reason            : 1-2 sentence justification
  used              : bool — did the agent actually invoke this skill in code?
  refinement_required : bool — does the skill need a fix?
  filter_candidate   : bool — should this skill be considered for global filter?
  bundle_case_suggestions : list of objects with fields:
        polarity ("positive" | "negative" | "integration"),
        focus_turn_indices (list of int),
        expected_contract (str), task_fragment_policy (str), reason (str)

Rules of evidence:
  - "helpful" requires concrete benefit (gained item, avoided error, fewer steps).
  - "harmful" requires evidence the skill caused a failure or pollution.
  - Default to "uncertain"/"neutral" when evidence is missing.
  - Only set `filter_candidate=true` when judgment is harmful with confidence >= 0.65.
  - Only suggest a positive bundle case when effect_type is one of
    {token_saving, schema_help, workflow_alignment, correctness_gain}.

Return a SINGLE JSON OBJECT of the form:
  {"skill_events": [<one object per candidate skill>]}
No prose, no markdown, no fenced code — just the JSON.
"""


def _llm_assign_credit(
    *,
    client: LLMClient,
    task: Dict[str, Any],
    learn_trace: Dict[str, Any],
    verify_trace: Optional[Dict[str, Any]],
    verify_success: bool,
    skill_list: List[str],
    store: SkillStore,
    task_id: str,
) -> CreditReport:
    user_msg = _build_credit_user_msg(
        task=task,
        learn_trace=learn_trace,
        verify_trace=verify_trace,
        verify_success=verify_success,
        skill_list=skill_list,
        store=store,
    )
    response = client.generate(system=CREDIT_SYSTEM, user=user_msg, tag="credit")
    payload = _parse_credit_json(response)
    if payload is None:
        return _verify_success_fallback(
            task_id=task_id,
            verify_success=verify_success,
            skill_names=skill_list,
            reason="malformed JSON from credit assigner",
            learn_trace=learn_trace,
        )

    events: List[CreditEvent] = []
    for raw in payload.get("skill_events", []) or []:
        if not isinstance(raw, dict):
            continue
        events.append(_event_from_dict(raw, task_id=task_id))

    # Make sure every skill in skill_list has an event (LLM might miss some).
    seen = {ev.skill_name for ev in events}
    for name in skill_list:
        if name not in seen:
            events.append(CreditEvent(
                skill_name=name,
                task_id=task_id,
                judgment="uncertain",
                confidence=0.0,
                reason="LLM did not return a verdict for this skill",
            ))

    return CreditReport(
        task_id=task_id,
        verify_success=verify_success,
        skill_events=events,
        fallback_used=False,
        raw_response=response[:4000],
    )


def _event_from_dict(raw: Dict[str, Any], *, task_id: str) -> CreditEvent:
    judgment = str(raw.get("judgment") or "uncertain").strip().lower()
    if judgment not in {"helpful", "harmful", "neutral", "uncertain"}:
        judgment = "uncertain"
    suggestions: List[BundleCaseSuggestion] = []
    for sg in raw.get("bundle_case_suggestions") or []:
        if not isinstance(sg, dict):
            continue
        polarity = str(sg.get("polarity") or "neutral").strip().lower()
        if polarity not in {"positive", "negative", "integration", "neutral"}:
            polarity = "neutral"
        try:
            indices = [int(i) for i in (sg.get("focus_turn_indices") or [])]
        except Exception:
            indices = []
        suggestions.append(BundleCaseSuggestion(
            polarity=polarity,
            focus_turn_indices=indices,
            expected_contract=str(sg.get("expected_contract") or ""),
            task_fragment_policy=str(sg.get("task_fragment_policy") or "trace_slice"),
            reason=str(sg.get("reason") or ""),
        ))
    return CreditEvent(
        skill_name=str(raw.get("skill_name") or "").strip(),
        task_id=task_id,
        judgment=judgment,
        confidence=float(raw.get("confidence") or 0.0),
        evidence_strength=str(raw.get("evidence_strength") or "weak").lower(),
        attribution_scope=str(raw.get("attribution_scope") or "task").lower(),
        effect_type=str(raw.get("effect_type") or ""),
        reason=str(raw.get("reason") or ""),
        used=bool(raw.get("used")),
        refinement_required=bool(raw.get("refinement_required")),
        filter_candidate=bool(raw.get("filter_candidate")),
        bundle_case_suggestions=suggestions,
    )


def _parse_credit_json(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    text = text.strip()
    # strip ```json fences if any
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
    # find the first { ... } that parses
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


# ── Prompt construction ─────────────────────────────────────────────────────


_FOCUS_TURNS_LIMIT = 6
_TURN_TEXT_BUDGET = 600


def _build_credit_user_msg(
    *,
    task: Dict[str, Any],
    learn_trace: Dict[str, Any],
    verify_trace: Optional[Dict[str, Any]],
    verify_success: bool,
    skill_list: List[str],
    store: SkillStore,
) -> str:
    task_id = str(task.get("task_id") or "")
    task_prompt = str(task.get("prompt") or task.get("task") or "")
    tier = str(task.get("tier") or "")

    summary_parts = [
        f"task_id: {task_id}",
        f"tier: {tier}",
        f"prompt: {task_prompt}",
        f"verify_success: {verify_success}",
    ]
    final_status = str(learn_trace.get("final_status") or "")
    final_inventory = learn_trace.get("final_inventory")
    if final_status:
        summary_parts.append(f"learn final_status: {final_status}")
    if final_inventory is not None:
        summary_parts.append(f"learn final_inventory: {str(final_inventory)[:300]}")
    if verify_trace is not None:
        v_status = str(verify_trace.get("final_status") or "")
        v_inv = verify_trace.get("final_inventory")
        if v_status:
            summary_parts.append(f"verify final_status: {v_status}")
        if v_inv is not None:
            summary_parts.append(f"verify final_inventory: {str(v_inv)[:300]}")
    # token / step metrics if present
    learn_tu = learn_trace.get("token_usage") or {}
    summary_parts.append(
        "learn metrics: "
        f"steps={len(learn_trace.get('steps', []) or [])} "
        f"prompt_tokens={learn_tu.get('prompt_tokens', 0)} "
        f"completion_tokens={learn_tu.get('completion_tokens', 0)}"
    )
    if verify_trace is not None:
        verify_tu = verify_trace.get("token_usage") or {}
        summary_parts.append(
            "verify metrics: "
            f"steps={len(verify_trace.get('steps', []) or [])} "
            f"prompt_tokens={verify_tu.get('prompt_tokens', 0)} "
            f"completion_tokens={verify_tu.get('completion_tokens', 0)}"
        )

    skill_proj = _render_skill_projections(skill_list, store)

    focus_blob = _render_focus_turns(learn_trace, "learn")
    if verify_trace is not None:
        focus_blob += "\n" + _render_focus_turns(verify_trace, "verify")

    user = (
        "## Task summary\n"
        + "\n".join(summary_parts)
        + "\n\n## Candidate skills (retrieved/injected/used)\n"
        + skill_proj
        + "\n\n## Focused turns (success and error)\n"
        + (focus_blob or "(no focus turns found)")
        + "\n\nReturn the credit JSON now."
    )
    return user


def _render_skill_projections(names: Sequence[str], store: SkillStore) -> str:
    lines: List[str] = []
    for name in names:
        sk = store.get(name)
        if sk is None:
            lines.append(f"- {name}: (not in store)")
            continue
        sig = ""
        if sk.kind == "code":
            m = re.search(r"def\s+\w+\s*\([^)]*\)", sk.code)
            if m:
                sig = f"  sig: {m.group(0)}"
        lines.append(f"- {name} (v{sk.version}, {sk.status}): {sk.description[:200]}{sig}")
    return "\n".join(lines) if lines else "(none)"


def _render_focus_turns(trace: Dict[str, Any], label: str) -> str:
    """Pick at most _FOCUS_TURNS_LIMIT/2 successes and _FOCUS_TURNS_LIMIT/2 errors.
    Each turn text is clipped to _TURN_TEXT_BUDGET chars."""
    steps = trace.get("steps", []) or []
    success_turns: List[tuple] = []
    error_turns: List[tuple] = []
    for idx, step in enumerate(steps):
        exec_block = step.get("execution") or {}
        if not isinstance(exec_block, dict):
            continue
        result = exec_block.get("result") or {}
        status = str(result.get("status") if isinstance(result, dict) else "") or ""
        error = str(exec_block.get("error") or "")
        summary = (
            str(result.get("summary") if isinstance(result, dict) else "")
            or str(exec_block.get("exec_log") or "")
        )
        text = f"  status={status} error={error[:150]} summary={summary[:300]}"
        if status == "success" and not error:
            success_turns.append((idx, text))
        elif error:
            error_turns.append((idx, text))
    half = max(1, _FOCUS_TURNS_LIMIT // 2)
    picks = success_turns[:half] + error_turns[:half]
    picks.sort(key=lambda t: t[0])
    parts = [f"### {label} focus turns:"]
    for idx, text in picks:
        parts.append(f"- turn {idx}\n{text}")
    if len(parts) == 1:
        parts.append("(no notable turns)")
    return "\n".join(parts)
