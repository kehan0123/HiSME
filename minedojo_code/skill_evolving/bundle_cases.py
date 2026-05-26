"""bundle_cases.py — paper §3.1.5 BuildFocusedBundleCases (Algo 3 lower half).

Takes a :class:`CreditReport` plus the source learn-trace and emits a list of
:class:`SkillBundleCase` ready to be appended to each skill's
:class:`SkillBundle`. MineDojo can't ``SliceOfficialTaskSnapshot`` (no env
replay), so a "fragment" is a structured projection of the relevant trace
turns: code + observation excerpt + result summary + error string.

Polarity gating mirrors paper Algo 3 exactly:

  * negative case ⇐ judgment == harmful AND (confidence ≥ 0.65 OR used)
  * positive case ⇐ judgment == helpful AND
                     effect_type ∈ {token_saving, schema_help,
                                    workflow_alignment, correctness_gain}
  * integration case is always allowed (carries no extra gate beyond
    suggestion polarity).

Bundle size is bounded by polarity (default 2 each) and total (default 6),
LRU on creation order — a direct translation of reference's
``_trim_bundle_projection``.
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .credit_assigner import BundleCaseSuggestion, CreditEvent, CreditReport
from minedojo_code.skill_evolving.skill_manager.skill_store import (
    BundleCase,
    Skill,
    SkillBundle,
    SkillStore,
    make_case_id,
)


# ── Tunables (env override) ─────────────────────────────────────────────────


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)) or default)
    except Exception:
        return default


PER_POLARITY_LIMIT = _env_int("BUNDLE_CASE_LIMIT_PER_POLARITY", 2)
TOTAL_LIMIT = _env_int("BUNDLE_MAX_TOTAL_CASES", 6)
HARMFUL_CONFIDENCE_THRESHOLD = 0.65   # paper §3.1.5
HELPFUL_EFFECT_TYPES = {
    "token_saving",
    "schema_help",
    "workflow_alignment",
    "correctness_gain",
}


# ── Public API ──────────────────────────────────────────────────────────────


def build_focused_bundle_cases(
    *,
    credit: CreditReport,
    learn_trace: Dict[str, Any],
) -> List[BundleCase]:
    """Produce :class:`BundleCase` objects from a credit report.

    Returns a flat list (caller decides where to file each case — typically
    we file by ``BundleCase.fragment["skill_name"]``).
    """
    cases: List[BundleCase] = []
    for ev in credit.skill_events:
        for sug in ev.bundle_case_suggestions:
            if not _passes_polarity_gate(ev, sug):
                continue
            fragment = _slice_trace_fragment(
                trace=learn_trace,
                turn_indices=sug.focus_turn_indices,
                policy=sug.task_fragment_policy,
                skill_name=ev.skill_name,
                expected_contract=sug.expected_contract,
            )
            if not _fragment_is_complete(fragment):
                # paper RecordEvidenceWithoutCase — keep evidence on the event,
                # but don't materialize a case.
                continue
            case = BundleCase(
                case_id=make_case_id(
                    skill_name=ev.skill_name,
                    polarity=sug.polarity,
                    source_task_id=ev.task_id,
                ),
                polarity=sug.polarity,
                fragment=fragment,
                reason=(sug.reason or ev.reason or "").strip()[:600],
                source_task_id=ev.task_id,
                confidence=float(ev.confidence or 0.0),
                effect_type=ev.effect_type,
                created_at_round=int(fragment.get("source_round_idx") or -1),
            )
            cases.append(case)
    return cases


def append_cases_to_store(
    store: SkillStore,
    cases: Sequence[BundleCase],
    *,
    per_polarity_limit: int = PER_POLARITY_LIMIT,
    total_limit: int = TOTAL_LIMIT,
) -> Dict[str, List[str]]:
    """Distribute cases into each target skill's bundle, then trim each
    bundle to ``per_polarity_limit`` per category and ``total_limit`` overall.

    Returns a map ``{skill_name: [appended_case_ids]}`` for logging.
    """
    appended: Dict[str, List[str]] = {}
    for case in cases:
        # Each case carries skill_name in fragment["skill_name"]; otherwise
        # we have no destination.
        target = str(case.fragment.get("skill_name") or "")
        if not target:
            continue
        sk = store.get(target)
        if sk is None:
            continue
        if sk.bundle is None:
            sk.bundle = SkillBundle()
        if case.polarity == "positive":
            sk.bundle.positive_cases.append(case)
        elif case.polarity == "negative":
            sk.bundle.negative_cases.append(case)
        elif case.polarity == "integration":
            sk.bundle.integration_cases.append(case)
        else:
            # paper Algo 3 only emits positive/negative/integration; skip neutral.
            continue
        appended.setdefault(target, []).append(case.case_id)

    # Trim per skill
    for name in appended:
        sk = store.get(name)
        if sk is None:
            continue
        _trim_bundle(sk.bundle,
                     per_polarity_limit=per_polarity_limit,
                     total_limit=total_limit)
    return appended


# ── Internals ───────────────────────────────────────────────────────────────


def _passes_polarity_gate(event: CreditEvent, suggestion: BundleCaseSuggestion) -> bool:
    """paper Algo 3 polarity gating (verbatim)."""
    if suggestion.polarity == "negative":
        if event.judgment != "harmful":
            return False
        if event.confidence < HARMFUL_CONFIDENCE_THRESHOLD and not event.used:
            return False
        return True
    if suggestion.polarity == "positive":
        if event.judgment != "helpful":
            return False
        if event.effect_type not in HELPFUL_EFFECT_TYPES:
            return False
        return True
    if suggestion.polarity == "integration":
        # No additional gate beyond having an integration suggestion.
        return True
    return False


def _slice_trace_fragment(
    *,
    trace: Dict[str, Any],
    turn_indices: Sequence[int],
    policy: str,
    skill_name: str,
    expected_contract: str,
) -> Dict[str, Any]:
    """MineDojo's stand-in for SliceOfficialTaskSnapshot.

    A fragment is a *structured evidence package* the bundle tester can
    inspect later. It's not replayable in env, but it carries enough info
    for syntax + import + mock-controller checks (see :mod:`bundle_tester`).
    """
    steps = trace.get("steps", []) or []
    turns: List[Dict[str, Any]] = []
    valid_indices = [i for i in (turn_indices or []) if 0 <= i < len(steps)]
    if not valid_indices and steps:
        # Default policy: pick the last turn that mentions the skill, fallback
        # to the final turn.
        for i in range(len(steps) - 1, -1, -1):
            retrieved = steps[i].get("retrieved_skills") or []
            if skill_name in retrieved:
                valid_indices = [i]
                break
        if not valid_indices:
            valid_indices = [len(steps) - 1]

    for i in valid_indices:
        step = steps[i] or {}
        exec_block = step.get("execution") or {}
        if not isinstance(exec_block, dict):
            exec_block = {}
        result = exec_block.get("result") or {}
        if not isinstance(result, dict):
            result = {}
        turns.append({
            "turn_idx": i,
            "obs_text": str(step.get("obs_text") or "")[:600],
            "code": str(exec_block.get("code") or "")[:2000],
            "result_status": str(result.get("status") or ""),
            "result_summary": str(result.get("summary") or "")[:600],
            "exec_log": str(exec_block.get("exec_log") or "")[:600],
            "error": str(exec_block.get("error") or "")[:400],
            "retrieved_skills": list(step.get("retrieved_skills") or []),
        })

    return {
        "skill_name": skill_name,
        "policy": policy or "trace_slice",
        "turns": turns,
        "expected_contract": expected_contract or "",
        "source_task_id": str(trace.get("source_task_id") or trace.get("query") or ""),
        "source_round_idx": valid_indices[-1] if valid_indices else -1,
        "final_status": str(trace.get("final_status") or ""),
        "final_inventory": trace.get("final_inventory"),
        "created_at": time.time(),
    }


def _fragment_is_complete(fragment: Dict[str, Any]) -> bool:
    """A fragment is replayable-ish iff it has at least one turn with code."""
    turns = fragment.get("turns") or []
    if not turns:
        return False
    for t in turns:
        if t.get("code"):
            return True
    return False


def _trim_bundle(
    bundle: SkillBundle,
    *,
    per_polarity_limit: int,
    total_limit: int,
) -> bool:
    """In-place trim mirroring reference's ``_trim_bundle_projection``.

    Strategy:
      1. cap each polarity to ``per_polarity_limit`` (drop oldest first)
      2. if total still > ``total_limit``, round-robin keep the most recent
         from each polarity until total fits.
    """
    changed = False
    for attr in ("positive_cases", "negative_cases", "integration_cases"):
        cases = list(getattr(bundle, attr) or [])
        if len(cases) > per_polarity_limit:
            # keep the most recent (== last appended)
            setattr(bundle, attr, cases[-per_polarity_limit:])
            changed = True

    total = bundle.total_count()
    if total > total_limit:
        kept = {
            "positive_cases": [],
            "negative_cases": [],
            "integration_cases": [],
        }
        # take last-appended first, round-robin
        sources = {
            "positive_cases": list(reversed(bundle.positive_cases or [])),
            "negative_cases": list(reversed(bundle.negative_cases or [])),
            "integration_cases": list(reversed(bundle.integration_cases or [])),
        }
        while sum(len(v) for v in kept.values()) < total_limit:
            progressed = False
            for k in ("positive_cases", "negative_cases", "integration_cases"):
                if sources[k]:
                    kept[k].append(sources[k].pop(0))
                    progressed = True
                    if sum(len(v) for v in kept.values()) >= total_limit:
                        break
            if not progressed:
                break
        # restore chronological order (we popped from reverse)
        bundle.positive_cases = list(reversed(kept["positive_cases"]))
        bundle.negative_cases = list(reversed(kept["negative_cases"]))
        bundle.integration_cases = list(reversed(kept["integration_cases"]))
        changed = True

    if changed:
        bundle.bundle_version = max(int(bundle.bundle_version or 1), 1) + 1
    return changed


# ── Convenience: also build initial bundle when a skill is first added ──────


def build_initial_bundle(
    skill: Skill,
    *,
    source_trace: Dict[str, Any],
    source_round_indices: Sequence[int] | None = None,
) -> SkillBundle:
    """paper §3.1.7 "initial bundle builder".

    When a fresh skill is extracted from a successful trace, seed its bundle
    with one positive case derived from the originating turns. This gives the
    Bundle Tester something to validate against later.
    """
    bundle = SkillBundle()
    if str(source_trace.get("final_status") or "").lower() != "success":
        return bundle
    turn_indices = list(source_round_indices or [])
    if not turn_indices:
        # default: use the last turn that retrieved this skill
        for i, step in enumerate(reversed(source_trace.get("steps", []) or [])):
            if skill.name in (step.get("retrieved_skills") or []):
                turn_indices = [len(source_trace.get("steps", []) or []) - 1 - i]
                break
    fragment = _slice_trace_fragment(
        trace=source_trace,
        turn_indices=turn_indices,
        policy="initial",
        skill_name=skill.name,
        expected_contract="",
    )
    if not _fragment_is_complete(fragment):
        return bundle
    bundle.positive_cases.append(BundleCase(
        case_id=make_case_id(skill_name=skill.name, polarity="positive",
                             source_task_id=skill.source_task_id),
        polarity="positive",
        fragment=fragment,
        reason="initial: extracted from successful trace",
        source_task_id=skill.source_task_id,
        confidence=0.5,
        effect_type="correctness_gain",
        created_at_round=int(fragment.get("source_round_idx") or -1),
    ))
    return bundle
