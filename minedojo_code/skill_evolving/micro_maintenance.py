"""micro_maintenance.py — paper §3.1.6 Algo 4: Credit-Guided Micro Maintenance.

Per-task, skill-local maintenance. Targets are the skills that:
  * have a new bundle case from the credit pass, or
  * received strong helpful/harmful credit on this task

For each target:
  1. (optional) pre-refine if credit suggests refinement_required
  2. run Bundle Tester
  3. if test fails and we have repair budget left → refine → retest

This is the **only** path that actively mutates skill code in Tier A.
Macro Maintenance handles store-level decisions (filter/revoke/feedback).

Public surface:

    report = run_micro_maintenance(
        store=S,
        task=task_dict,
        credit=credit_report,
        credit_cases_appended=appended_dict,   # from append_cases_to_store
        relevant_skill_names=names,
        round_idx=i,
    )

    # report["targets"] : List[str]
    # report["refine_decisions"] : List[Dict]
    # report["bundle_test_results"] : List[Dict]
    # report["promotions_this_call"] : List[str]
    # report["disablements_this_call"] : List[str]
"""
from __future__ import annotations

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

# Reuse-evidence promotion fast-path (paper §3.1.7 + minedojo extension)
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
) -> Dict[str, Any]:
    """paper §3.1.6 Algo 4 main body.

    `credit_cases_appended` is the dict returned by
    :func:`bundle_cases.append_cases_to_store`. We only treat skills that
    appear there as having a *new* bundle case.
    """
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
        # Even with no Algo-4 targets, run reuse-evidence promote/disable on
        # everyone whose counter just changed (paper §3.1.7 fast-path).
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
            failed_cases_seed=[],   # initially empty, filled from test result
            round_idx=round_idx,
        )
        report["refine_decisions"].extend(target_report["refine_decisions"])
        report["bundle_test_results"].extend(target_report["bundle_test_results"])

    # ── reuse-evidence fast-path (paper §3.1.7) ─────────────────────────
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
) -> Dict[str, Any]:
    """Pre-refine → bundle test → refine repair loop (≤MAX_REPAIR_ROUNDS).

    Mutates the store in place (decisions are committed via store.replace
    or store.disable).
    """
    refine_decisions: List[Dict[str, Any]] = []
    test_results: List[Dict[str, Any]] = []

    sk = store.get(name)
    if sk is None:
        return {"refine_decisions": [], "bundle_test_results": []}

    # ── Pre-refine? (paper Algo 4 ShouldPreRefine) ──────────────────────
    if credit_event is not None and credit_event.refinement_required:
        decision = refine_skill_llm(
            artifact=sk,
            failed_cases=list(failed_cases_seed),
            credit_context=credit_event,
            dependency_neighborhood=store.neighbors(name),
            refinement_history=sk.refinement_history,
        )
        refine_decisions.append({"phase": "pre_refine", **decision.as_dict()})
        sk = _apply_refine_decision(store, sk, decision)
        if sk is None:
            return {"refine_decisions": refine_decisions, "bundle_test_results": []}

    # ── Bundle test ─────────────────────────────────────────────────────
    test_result = bundle_test_minedojo(sk, store)
    test_results.append({"phase": "initial_test", **test_result.aggregate(),
                         "failure_reasons": dict(test_result.failure_reasons)})

    # ── Refine repair loop ──────────────────────────────────────────────
    rounds = 0
    while not test_result.passed and rounds < MAX_REPAIR_ROUNDS:
        rounds += 1
        decision = refine_skill_llm(
            artifact=sk,
            failed_cases=test_result.failed_cases,
            credit_context=credit_event,
            dependency_neighborhood=store.neighbors(name),
            refinement_history=sk.refinement_history,
        )
        refine_decisions.append({"phase": f"repair_{rounds}", **decision.as_dict()})
        sk = _apply_refine_decision(store, sk, decision)
        if sk is None:
            break    # disabled, no more retests
        test_result = bundle_test_minedojo(sk, store)
        test_results.append({"phase": f"retest_{rounds}", **test_result.aggregate(),
                             "failure_reasons": dict(test_result.failure_reasons)})

    return {
        "refine_decisions": refine_decisions,
        "bundle_test_results": test_results,
    }


def _apply_refine_decision(
    store: SkillStore,
    artifact: Skill,
    decision: RefineDecision,
) -> Optional[Skill]:
    """Commit a RefineDecision into the store. Returns the new live Skill, or
    None if the skill was disabled."""
    if decision.action == "keep":
        return store.get(decision.skill_name)
    if decision.action == "disable":
        store.disable(decision.skill_name, reason=decision.reason)
        return None
    if decision.action in {"refine_minor", "refine_major"}:
        new_skill = decision.new_skill
        if new_skill is None:
            return store.get(decision.skill_name)
        # `add` bumps version + pushes to history; replace would not.
        store.add(new_skill)
        return store.get(decision.skill_name)
    return store.get(decision.skill_name)


# ── Reuse-evidence fast-path ────────────────────────────────────────────────


def _apply_reuse_evidence(
    *,
    store: SkillStore,
    relevant_skill_names: Sequence[str],
    round_idx: int,
) -> tuple[list[str], list[str]]:
    """paper §3.1.7 fast-path: promote pending skills with enough reuse
    evidence; disable active skills that consistently hurt.

    Only checks skills in ``relevant_skill_names`` so we don't scan the
    whole store every task."""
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
            and sk.used_count >= PROMOTE_MIN_USED
            and ratio >= PROMOTE_MIN_RATIO):
            if store.promote(name, round_idx=round_idx,
                             reason=f"reuse evidence: used={sk.used_count} ratio={ratio:.2f}"):
                promoted.append(name)
        elif (sk.status == "active"
              and sk.used_count >= DISABLE_MIN_USED
              and ratio < DISABLE_MAX_RATIO):
            if store.disable(name,
                             reason=f"reuse evidence: used={sk.used_count} ratio={ratio:.2f}"):
                disabled.append(name)
    return promoted, disabled
