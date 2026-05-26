"""skill_refiner.py — paper §3.1.6 / Algo 4 Refiner role.

Per-skill LLM refine call invoked by Micro Maintenance when:
  * a strong-credit skill needs pre-refinement (paper Algo 4 ShouldPreRefine), or
  * the bundle test fails and we have repair budget left.

Decision space (mirrors reference):

  keep          — leave the skill unchanged
  refine_minor  — patch code/interface, keep version_kind="minor"
  refine_major  — same but signal a breaking change (bumps via store.add)
  disable       — give up; mark the skill disabled

Plus the **strong-harmful fallback** from reference's
``_fallback_scope_refine_payload_for_strong_harm``: if the LLM returns
``keep`` but the credit is strongly harmful, override to ``refine_minor``
with a ``retrieval_guard`` metadata patch that narrows where the skill is
considered for retrieval. This handles the LLM's tendency to be too
conservative on bad skills.

Public surface:

    decision = refine_skill_llm(
        artifact=skill,
        failed_cases=test_result.failed_cases,
        credit_context=credit.for_skill(name),
        dependency_neighborhood=store.neighbors(name),
        refinement_history=skill.refinement_history,
    )
    # decision.action: "keep" | "refine_minor" | "refine_major" | "disable"
    # decision.new_skill: Skill (only set for refine_*)
"""
from __future__ import annotations

import copy
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .credit_assigner import CreditEvent
from minedojo_code.client.llm_sdk import LLMClient, build_llm_client
from minedojo_code.skill_evolving.skill_manager.skill_store import (
    BundleCase,
    Skill,
    SkillBundle,
)


# ── Constants ────────────────────────────────────────────────────────────────


VALID_ACTIONS = {"keep", "refine_minor", "refine_major", "disable"}
HARM_EFFECT_TYPES = {
    "domain_mismatch",
    "workflow_pollution",
    "schema_harm",
    "correctness_harm",
}
STRONG_HARM_CONFIDENCE_THRESHOLD = 0.65


# ── Data classes ────────────────────────────────────────────────────────────


@dataclass
class RefineDecision:
    skill_name: str
    action: str = "keep"           # see VALID_ACTIONS
    reason: str = ""
    version_kind: str = "minor"    # "minor" | "major" (only for refine_*)
    migration_reason: str = ""
    new_skill: Optional[Skill] = None
    fallback_used: bool = False
    fallback_reason: str = ""
    raw_response: str = ""

    def changed(self) -> bool:
        return self.action != "keep"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "skill_name": self.skill_name,
            "action": self.action,
            "reason": self.reason,
            "version_kind": self.version_kind,
            "migration_reason": self.migration_reason,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "changed": self.changed(),
        }


# ── Public API ──────────────────────────────────────────────────────────────


def refine_skill_llm(
    *,
    artifact: Skill,
    failed_cases: Sequence[BundleCase],
    credit_context: Optional[CreditEvent],
    dependency_neighborhood: Sequence[Skill],
    refinement_history: Sequence[Dict[str, Any]],
    llm_client: Optional[LLMClient] = None,
    timeout: int = 180,
    enable_llm: Optional[bool] = None,
) -> RefineDecision:
    """paper §3.1.6 Algo 4 Refiner.

    If LLM is disabled (env ``REFINER_ENABLE_LLM=0``) or the call fails,
    falls back to a deterministic decision:
      * if there are failed_cases → ``disable`` (we can't fix it without LLM)
      * otherwise → ``keep``
    Plus the strong-harmful guard fires regardless of LLM availability.
    """
    if enable_llm is None:
        enable_llm = os.environ.get("REFINER_ENABLE_LLM", "1").strip() != "0"

    decision: RefineDecision

    if not enable_llm:
        decision = _no_llm_decision(artifact, failed_cases)
    else:
        try:
            client = llm_client or _default_llm_client(timeout=timeout)
            decision = _llm_refine(
                client=client,
                artifact=artifact,
                failed_cases=failed_cases,
                credit_context=credit_context,
                dependency_neighborhood=dependency_neighborhood,
                refinement_history=refinement_history,
            )
        except Exception as exc:
            decision = _no_llm_decision(artifact, failed_cases)
            decision.fallback_used = True
            decision.fallback_reason = (
                f"LLM error: {type(exc).__name__}: {str(exc)[:120]}"
            )

    # Strong-harmful guard: if decision is `keep` but credit says strongly
    # harmful, override to refine_minor with retrieval_guard.
    if (
        decision.action == "keep"
        and credit_context is not None
        and _is_strong_harmful(credit_context)
    ):
        decision = _strong_harm_fallback(artifact, credit_context, decision)

    return decision


# ── No-LLM / failure fallback ───────────────────────────────────────────────


def _no_llm_decision(
    artifact: Skill,
    failed_cases: Sequence[BundleCase],
) -> RefineDecision:
    if failed_cases:
        return RefineDecision(
            skill_name=artifact.name,
            action="disable",
            reason="LLM unavailable and bundle has failed cases",
            fallback_used=True,
            fallback_reason="no LLM, with failures",
        )
    return RefineDecision(
        skill_name=artifact.name,
        action="keep",
        reason="LLM unavailable, no failures",
        fallback_used=True,
        fallback_reason="no LLM, no failures",
    )


# ── Strong-harmful fallback (reference parity) ───────────────────────────────


def _is_strong_harmful(credit: CreditEvent) -> bool:
    if credit.judgment != "harmful":
        return False
    if credit.confidence < STRONG_HARM_CONFIDENCE_THRESHOLD:
        return False
    if credit.evidence_strength in {"strong", "medium"}:
        return True
    if credit.effect_type in HARM_EFFECT_TYPES:
        return True
    return False


def _strong_harm_fallback(
    artifact: Skill,
    credit: CreditEvent,
    keep_decision: RefineDecision,
) -> RefineDecision:
    """Reference's strong-harm scope guard. Overrides `keep` to a minor
    refine that records a retrieval_guard.harmful_task_ids."""
    new_skill = copy.deepcopy(artifact)
    guard = dict(new_skill.retrieval_guard or {})
    harmful_task_ids = list(guard.get("harmful_task_ids") or [])
    if credit.task_id and credit.task_id not in harmful_task_ids:
        harmful_task_ids.append(credit.task_id)
    guard["harmful_task_ids"] = harmful_task_ids
    guard["source"] = "strong_harmful_credit_fallback"
    guard["last_credit_reason"] = (credit.reason or "")[:300]
    new_skill.retrieval_guard = guard
    new_skill.refinement_history = list(new_skill.refinement_history or []) + [{
        "kind": "strong_harm_fallback",
        "credit_reason": credit.reason,
        "credit_confidence": credit.confidence,
        "effect_type": credit.effect_type,
        "timestamp": time.time(),
    }]

    return RefineDecision(
        skill_name=artifact.name,
        action="refine_minor",
        reason=(
            "LLM returned keep despite strong harmful credit; applying "
            f"retrieval_guard. Original reason: {keep_decision.reason}"
        ),
        version_kind="minor",
        migration_reason="strong_harmful_credit_scope_guard",
        new_skill=new_skill,
        fallback_used=True,
        fallback_reason="strong_harm_fallback (LLM said keep)",
    )


# ── LLM path ────────────────────────────────────────────────────────────────


def _default_llm_client(*, timeout: int):
    # Use build_llm_client so sk-ant- keys auto-route to AnthropicClient.
    return build_llm_client(
        model=os.environ.get("OPENAI_MODEL", "claude-sonnet-4-6"),
        base_url=os.environ.get("OPENAI_API_BASE", ""),
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        temperature=0.0,
        timeout=timeout,
    )


REFINER_SYSTEM = """\
You are the refiner role in a skill-repository maintenance system.

Inputs you receive:
- the current skill artifact (name, description, code)
- failed bundle cases (with fragments showing the failing inputs/outputs)
- credit context (a verdict the credit assigner gave for this skill on the
  most recent task)
- dependency neighborhood (skills this one calls or that call this one)
- refinement history (previous refine decisions on this skill, latest first)

Decision policy:

  keep          — the skill is fine as-is; only choose this if you have
                  no failed cases AND the credit context isn't strongly
                  harmful. Default conservative answer when in doubt.
  refine_minor  — patch the skill body. Keep the function signature stable.
                  Use for bug fixes, off-by-one errors, missed edge cases.
  refine_major  — change the function signature or contract. Use sparingly;
                  it invalidates dependents.
  disable       — the skill is fundamentally wrong and shouldn't be
                  retrieved. Use when no fix is obvious.

Return a SINGLE JSON OBJECT with these fields:

  {
    "action": "keep" | "refine_minor" | "refine_major" | "disable",
    "reason": "<1-2 sentences>",
    "migration_reason": "<key word like 'fix_off_by_one' or '' for keep>",
    "new_code": "<the new function source — required for refine_*; pass the
                  original verbatim for keep/disable to satisfy the schema>",
    "new_description": "<short prose, optional>"
  }

No prose outside the JSON. No markdown fences.
"""


def _llm_refine(
    *,
    client: LLMClient,
    artifact: Skill,
    failed_cases: Sequence[BundleCase],
    credit_context: Optional[CreditEvent],
    dependency_neighborhood: Sequence[Skill],
    refinement_history: Sequence[Dict[str, Any]],
) -> RefineDecision:
    user_msg = _build_refiner_user_msg(
        artifact=artifact,
        failed_cases=failed_cases,
        credit_context=credit_context,
        dependency_neighborhood=dependency_neighborhood,
        refinement_history=refinement_history,
    )
    response = client.generate(system=REFINER_SYSTEM, user=user_msg, tag="refine")
    payload = _parse_refine_json(response)
    if payload is None:
        return RefineDecision(
            skill_name=artifact.name,
            action="keep",
            reason="malformed refine JSON; keeping",
            fallback_used=True,
            fallback_reason="malformed JSON",
            raw_response=response[:2000],
        )

    action = str(payload.get("action") or "keep").strip().lower()
    if action not in VALID_ACTIONS:
        action = "keep"
    decision = RefineDecision(
        skill_name=artifact.name,
        action=action,
        reason=str(payload.get("reason") or "")[:600],
        version_kind="major" if action == "refine_major" else "minor",
        migration_reason=str(payload.get("migration_reason") or "")[:200],
        raw_response=response[:2000],
    )

    if action in {"refine_minor", "refine_major"}:
        new_code = str(payload.get("new_code") or "").strip()
        if not new_code:
            # Refine without new code makes no sense → degrade to keep
            decision.action = "keep"
            decision.reason = (decision.reason + " (no new_code provided; downgraded to keep)").strip()
        else:
            new_skill = copy.deepcopy(artifact)
            new_skill.code = new_code
            desc = str(payload.get("new_description") or "").strip()
            if desc:
                new_skill.description = desc
            new_skill.refinement_history = list(new_skill.refinement_history or []) + [{
                "kind": action,
                "reason": decision.reason,
                "migration_reason": decision.migration_reason,
                "timestamp": time.time(),
            }]
            decision.new_skill = new_skill

    return decision


def _parse_refine_json(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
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


def _build_refiner_user_msg(
    *,
    artifact: Skill,
    failed_cases: Sequence[BundleCase],
    credit_context: Optional[CreditEvent],
    dependency_neighborhood: Sequence[Skill],
    refinement_history: Sequence[Dict[str, Any]],
) -> str:
    parts: List[str] = []

    parts.append("## Current skill")
    parts.append(f"name: {artifact.name}")
    parts.append(f"version: {artifact.version}")
    parts.append(f"status: {artifact.status}")
    parts.append(f"description: {artifact.description}")
    parts.append(f"code:\n```python\n{artifact.code[:4000]}\n```")
    if artifact.dependencies:
        parts.append(f"dependencies: {artifact.dependencies}")

    if credit_context is not None:
        parts.append("\n## Credit context (most recent task)")
        parts.append(
            f"judgment: {credit_context.judgment} "
            f"confidence: {credit_context.confidence:.2f} "
            f"effect_type: {credit_context.effect_type or '(none)'}"
        )
        parts.append(f"reason: {credit_context.reason[:600]}")
        parts.append(f"used: {credit_context.used} task_id: {credit_context.task_id}")

    if failed_cases:
        parts.append(f"\n## Failed bundle cases ({len(failed_cases)})")
        for case in failed_cases[:6]:
            parts.append(f"- case_id: {case.case_id} polarity: {case.polarity}")
            parts.append(f"  reason: {case.reason[:300]}")
            turns = case.fragment.get("turns") or []
            for t in turns[:2]:
                parts.append(
                    f"  turn {t.get('turn_idx')}: code=`{(t.get('code') or '')[:300]}`"
                    f" error=`{(t.get('error') or '')[:200]}`"
                )

    if dependency_neighborhood:
        parts.append(f"\n## Dependency neighborhood ({len(dependency_neighborhood)})")
        for dep in list(dependency_neighborhood)[:6]:
            parts.append(f"- {dep.name} (v{dep.version}, {dep.status}): {dep.description[:140]}")

    if refinement_history:
        parts.append("\n## Refinement history (latest 3)")
        for h in list(refinement_history)[-3:]:
            parts.append(f"- {h.get('kind') or '?'}: {str(h.get('reason') or '')[:200]}")

    parts.append("\nReturn the decision JSON now.")
    return "\n".join(parts)
