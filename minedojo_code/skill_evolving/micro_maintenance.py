"""Test and refine skills after a task."""
from __future__ import annotations

import copy
import os
from dataclasses import asdict
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .bundle_tester import bundle_test_minedojo
from .credit_assigner import CreditEvent, CreditReport
from minedojo_code.skill_evolving.skill_manager.skill_store import (
    BundleCase,
    Skill,
    SkillStore,
)
from .skill_refiner import RefineDecision, refine_skill_llm


# ── Tunables ───────────────────────────────────────────────────────────────


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)) or default)
    except Exception:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)) or default)
    except Exception:
        return default


MAX_REPAIR_ROUNDS = _env_int("MICRO_MAX_REPAIR_ROUNDS", 1)

PROMOTE_MIN_USED = _env_int("EVOLVE_PROMOTE_MIN_USED", 2)
PROMOTE_MIN_RATIO = _env_float("EVOLVE_PROMOTE_MIN_RATIO", 0.5)
DISABLE_MIN_USED = _env_int("EVOLVE_DISABLE_MIN_USED", 3)
DISABLE_MAX_RATIO = _env_float("EVOLVE_DISABLE_MAX_RATIO", 0.3)


# ── Public API ──────────────────────────────────────────────────────────────


def run_micro_maintenance(
    *,
    store: SkillStore,
    task: Dict[str, Any],
    credit: CreditReport,
    credit_cases_appended: Dict[str, List[str]],
    relevant_skill_names: Sequence[str],
    round_idx: int,
    role_rules: str = "",
) -> Dict[str, Any]:
    """Check skills affected by new regression cases or credit events."""
    # ── target selection ────────────────────────────────────────────────
    targets = set(name for name in credit_cases_appended.keys() if name)
    targets |= set(credit.strong_targets()) & set(relevant_skill_names)
    targets = [n for n in targets if store.get(n) is not None]

    report: Dict[str, Any] = {
        "phase": "micro",
        "task_id": str(task.get("task_id") or ""),
        "round_idx": round_idx,
        "targets": list(targets),
        "relevant_skill_names": list(relevant_skill_names),
        "refine_decisions": [],
        "bundle_test_results": [],
        "promotions_this_call": [],
        "disablements_this_call": [],
    }

    if not targets:
        report["reason"] = "no targets (no credit cases, no strong credit on relevant skills)"
        promo, disable = _apply_reuse_evidence(
            store=store,
            relevant_skill_names=relevant_skill_names,
            round_idx=round_idx,
        )
        report["promotions_this_call"].extend(promo)
        report["disablements_this_call"].extend(disable)
        return report

    # ── per-target refine + test ────────────────────────────────────────
    for name in targets:
        target_report = _maintain_one(
            store=store,
            name=name,
            credit_event=credit.for_skill(name),
            failed_cases_seed=[],
            role_rules=role_rules,
            round_idx=round_idx,
        )
        report["refine_decisions"].extend(target_report["refine_decisions"])
        report["bundle_test_results"].extend(target_report["bundle_test_results"])

    promo, disable = _apply_reuse_evidence(
        store=store,
        relevant_skill_names=relevant_skill_names,
        round_idx=round_idx,
    )
    report["promotions_this_call"].extend(promo)
    report["disablements_this_call"].extend(disable)
    return report


# ── Per-target ──────────────────────────────────────────────────────────────


def _maintain_one(
    *,
    store: SkillStore,
    name: str,
    credit_event: Optional[CreditEvent],
    failed_cases_seed: Sequence[BundleCase],
    round_idx: int,
    role_rules: str = "",
) -> Dict[str, Any]:
    """Run all checks on a detached candidate. A failed gate leaves the parent intact."""
    decisions, tests = [], []
    report = {"refine_decisions": decisions, "bundle_test_results": tests}
    parent = store.get(name)
    if parent is None or parent.status not in {"active", "pending"}:
        return report
    candidate = copy.deepcopy(parent)
    failed = list(failed_cases_seed)
    revise = bool(credit_event and credit_event.refinement_required)
    for attempt in range(MAX_REPAIR_ROUNDS + 1):
        if revise or attempt:
            decision = refine_skill_llm(
                artifact=candidate, failed_cases=failed, credit_context=credit_event,
                dependency_neighborhood=store.neighbors(name),
                refinement_history=candidate.refinement_history, role_rules=role_rules,
            )
            decisions.append({"phase": "pre_refine" if not attempt else f"repair_{attempt}",
                              **decision.as_dict()})
            if decision.action == "disable":
                if not decision.fallback_used and not tests:
                    store.disable(name, reason=decision.reason)
                break
            if decision.new_skill is not None:
                candidate = decision.new_skill
            elif attempt:
                break
        if candidate.name != name:
            break
        result = bundle_test_minedojo(candidate, store)
        tests.append({"phase": f"gate_{attempt}", **result.aggregate(),
                      "failure_reasons": dict(result.failure_reasons), "error": result.error})
        if result.passed:
            if candidate != parent:
                store.commit_revision(candidate, role="refiner")
            else:
                parent.last_gate = "passed"
            break
        failed = result.failed_cases
        if candidate == parent:
            parent.last_gate = "failed"
    return report


# ── Reuse-evidence fast-path ────────────────────────────────────────────────


def _apply_reuse_evidence(
    *,
    store: SkillStore,
    relevant_skill_names: Sequence[str],
    round_idx: int,
) -> tuple[list[str], list[str]]:
    """Promote pending skills with sufficient reuse evidence."""
    promoted: List[str] = []
    disabled: List[str] = []
    for name in set(relevant_skill_names):
        sk = store.get(name)
        if sk is None:
            continue
        total = sk.helpful_count + sk.harmful_count
        if total < 1:
            continue
        ratio = sk.helpful_ratio
        if (sk.status == "pending"
            and sk.last_gate == "passed"
            and sk.used_count >= PROMOTE_MIN_USED
            and ratio >= PROMOTE_MIN_RATIO):
            if store.promote(name, round_idx=round_idx,
                             reason=f"reuse evidence: used={sk.used_count} ratio={ratio:.2f}"):
                promoted.append(name)
    return promoted, disabled
