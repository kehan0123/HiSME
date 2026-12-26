"""Window-level refactoring, version-aware credit filtering and role feedback.

The training driver supplies the overlap graph and merge hook every five
tasks. Updates for each role are driven by its own skill evidence.
"""
from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from .credit_assigner import CreditEvent
from .extractor_feedback import ExtractorFeedbackRules
from minedojo_code.skill_evolving.skill_manager.skill_store import SkillStore


# ── Tunables ────────────────────────────────────────────────────────────────


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)) or default)
    except Exception:
        return default


CREDIT_FILTER_THRESHOLD = _env_int("MACRO_CREDIT_FILTER_THRESHOLD", 2)
PENDING_MAX_AGE_TASKS = _env_int("EVOLVE_PENDING_MAX_AGE", 20)
"""Number of tasks since extraction beyond which a still-pending skill is
revoked. Default = 20 (= 4 macro windows of 5). Override with
``EVOLVE_PENDING_MAX_AGE``."""


# ── Data classes ────────────────────────────────────────────────────────────


@dataclass
class MaintenanceWindow:
    """Tasks and credit events collected since the last update."""
    window_idx: int
    task_ids: List[str] = field(default_factory=list)
    credit_events: List[Any] = field(default_factory=list)   # CreditEvent objs
    last_round_idx: int = -1
    # We keep references rather than deepcopies — the macro path is read-only
    # except for the credit_filter / revoke decisions it commits.

    def add_task(
        self,
        *,
        task_id: str,
        credit_events: Sequence[Any],
        round_idx: int,
    ) -> None:
        self.task_ids.append(task_id)
        self.credit_events.extend(credit_events)
        self.last_round_idx = max(self.last_round_idx, round_idx)

    def is_empty(self) -> bool:
        return not self.task_ids and not self.credit_events

    def clear(self) -> None:
        self.task_ids = []
        self.credit_events = []
        self.last_round_idx = -1


# ── Public API ──────────────────────────────────────────────────────────────


def run_macro_maintenance(
    *,
    store: SkillStore,
    window: MaintenanceWindow,
    extractor_feedback: Optional[ExtractorFeedbackRules],
    refactor_hook: Optional[Callable[..., Dict[str, Any]]] = None,
    pending_max_age_tasks: Optional[int] = None,
    overlap_graph: Optional[Any] = None,
    trl_llm_client: Optional[Any] = None,
    role_feedback: Optional[Dict[str, ExtractorFeedbackRules]] = None,
) -> Dict[str, Any]:
    """Refactor skills, filter the store and update role feedback."""
    report: Dict[str, Any] = {
        "phase": "macro",
        "window_idx": window.window_idx,
        "task_ids": list(window.task_ids),
        "n_credit_events": len(window.credit_events),
        "refactor_attempts": [],
        "promoted_pending": [],
        "relations_added": [],
        "credit_filter_disabled": [],
        "credit_filter_reasons": {},
        "pending_revoked": [],
        "extractor_feedback_update": {"updated": False, "rows_seen": 0},
        "trl_llm_update": {"called": False},
        "graph_stats": (overlap_graph.stats() if overlap_graph is not None else None),
    }

    if refactor_hook is not None:
        refactor_report = refactor_hook(store, window, overlap_graph=overlap_graph) or {}
        report["refactor_attempts"] = list(refactor_report.get("attempts") or [])
        report["refactor_summary"] = refactor_report.get("summary") or ""
        report["promoted_pending"] = list(refactor_report.get("promoted_pending") or [])
        report["relations_added"] = list(refactor_report.get("relations_added") or [])

    # ── Step 2: conservative skill-credit filter ────────────────────────
    disabled, reasons = apply_conservative_credit_filter(
        store=store,
        credit_events=window.credit_events,
        threshold=CREDIT_FILTER_THRESHOLD,
    )
    report["credit_filter_disabled"] = list(disabled)
    report["credit_filter_reasons"] = dict(reasons)

    # ── Step 3: revoke unpromoted pending ───────────────────────────────
    age = (
        pending_max_age_tasks
        if pending_max_age_tasks is not None
        else PENDING_MAX_AGE_TASKS
    )
    before_revoke = {sk.name: sk for sk in store.skills}
    revoked = store.revoke_unpromoted_pending(
        current_round=window.last_round_idx,
        max_age=int(age),
    )
    report["pending_revoked"] = list(revoked)

    # Algorithm 5. Only use observations about the role's own outputs.
    banks = role_feedback or ({"extractor": extractor_feedback} if extractor_feedback else {})
    by_role = {role: [] for role in banks}
    observed = set()
    for event in window.credit_events:
        ev = event if isinstance(event, dict) else event.as_dict()
        observed.add((ev.get("skill_name"), ev.get("skill_version", 0)))
    for sk in before_revoke.values():
        role = sk.source_role
        if role not in banks:
            continue
        action = "observed"
        if sk.name in revoked:
            action = "revoked"
        elif sk.name in disabled:
            action = "disabled"
        elif sk.promoted_at_round >= max(0, window.last_round_idx - len(window.task_ids) + 1):
            action = "promoted"
        elif (sk.name, sk.version) not in observed and (sk.name, 0) not in observed:
            continue
        if not (sk.helpful_count or sk.harmful_count or sk.neutral_count or action != "observed"):
            continue
        parent = sk.history[-1].get("snapshot", {}) if sk.history else {}
        by_role[role].append({
            "skill_name": sk.name, "version": sk.version, "action": action,
            "description": sk.description[:240], "code_preview": sk.code[:300],
            "helpful": sk.helpful_count, "harmful": sk.harmful_count,
            "neutral": sk.neutral_count, "uncertain": sk.uncertain_count,
            "used": sk.used_count, "exposed": sk.exposure_count, "bundle": sk.last_gate,
            "parent": {k: parent[k] for k in ("version", "description", "helpful_count",
                       "harmful_count", "last_gate") if k in parent},
        })
    report["role_updates"] = {}
    for role, bank in banks.items():
        rows = by_role[role]
        if role == "extractor":
            bank.update(rows)
            report["extractor_feedback_update"] = {"updated": bool(rows), "rows_seen": len(rows)}
        bank.replay = (bank.replay + rows)[-32:]
        info = {"called": False, "rows_seen": len(rows)}
        if rows and bank.llm_enabled and trl_llm_client is not None:
            update = bank.refresh_llm_rules(bank.replay[-8:], llm_client=trl_llm_client)
            info.update(called=True, summary=update.get("summary"), rules=bank.llm_rules)
        report["role_updates"][role] = info
        if role == "extractor":
            report["trl_llm_update"] = info
    return report


# ── Step 2 helper ───────────────────────────────────────────────────────────


def apply_conservative_credit_filter(
    *,
    store: SkillStore,
    credit_events: Sequence[Any],
    threshold: int = CREDIT_FILTER_THRESHOLD,
    positive_threshold: int = 2,
) -> tuple[list[str], dict[str, str]]:
    """Count evidence for the current version of each skill."""
    harmful_count: Dict[str, int] = defaultdict(int)
    helpful_count: Dict[str, int] = defaultdict(int)
    last_reason: Dict[str, str] = {}
    for ev in credit_events or []:
        row = ev if isinstance(ev, dict) else ev.as_dict()
        name = row.get("skill_name")
        sk = store.get(name)
        if sk is None or row.get("skill_version") not in (None, 0, sk.version):
            continue
        if row.get("judgment") == "helpful":
            helpful_count[name] += 1
        elif row.get("judgment") == "harmful":
            harmful_count[name] += 1
            last_reason[name] = str(row.get("reason") or "")

    disabled: List[str] = []
    reasons: Dict[str, str] = {}
    for name, n in harmful_count.items():
        if n < threshold or helpful_count[name] >= positive_threshold:
            continue
        sk = store.get(name)
        if sk is None or sk.status != "active":
            continue
        msg = (
            f"macro_credit_filter: {n} harmful events; "
            f"last_reason: {last_reason.get(name, '')[:200]}"
        )
        if store.disable(name, reason=msg):
            disabled.append(name)
            reasons[name] = msg
    return disabled, reasons
