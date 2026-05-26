"""macro_maintenance.py — paper §3.1.8 / Algo 5: Macro Maintenance.

Repository-level maintenance that runs every ``K_MACRO`` tasks (default 10).
Tier A scope:

  * conservative skill-credit filter (skills with strong harmful credit ≥ N times → disable)
  * revoke unpromoted pending skills (paper §3.1.7)
  * update extractor feedback rules M with the runtime feedback rows

Tier A explicitly does NOT do:

  * heterogeneous-graph clique refactoring (needs G with embeddings; deferred)
  * affected-skill bundle gates for refactor proposals (depends on refactor)

The interface keeps a ``refactor_hook`` parameter that's a no-op in Tier A
but lets us plug in clique refactoring later without changing call sites.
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
revoked. Default = 20 (= 2 macro windows of 10). Override with
``EVOLVE_PENDING_MAX_AGE``."""


# ── Data classes ────────────────────────────────────────────────────────────


@dataclass
class MaintenanceWindow:
    """Snapshot of one macro window's worth of evidence (paper §3.1.3 W)."""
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
    # ── paper §3.1.8 G + Trl wiring (new) ──────────────────────────────
    overlap_graph: Optional[Any] = None,
    trl_llm_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """paper §3.1.8 Algo 5 main body.

    Sub-steps in order (all optional except step 2/3):
      1. **refactor_hook** — clique-driven refactoring (Algo 5 line 397-427).
         When ``overlap_graph`` is supplied, the hook is invoked with
         ``(store, window, overlap_graph)`` so it can read cliques.
         Hook may return ``{"attempts": [...], "promoted_pending": [...],
         "relations_added": [...]}`` — the latter two come from
         PromotePendingEvidence + UpdateSkillRelations on accepted proposals.
      2. **apply_conservative_credit_filter** — disable active skills with
         strong harmful credit (Algo 5 line 429).
      3. **revoke_unpromoted_pending** — drop pending skills that aged out
         (Algo 5 line 430).
      4. **update extractor_feedback rules M**:
         (a) statistical sliding window (always)
         (b) LLM-based Trl() (paper Algo 5 line 432) when
             ``EVOLVE_TRL_LLM_ENABLED=1`` AND ``trl_llm_client`` provided.
    """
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

    # ── Step 1: refactor (paper Algo 5 lines 397-427) ───────────────────
    if refactor_hook is not None:
        try:
            # Backward-compatible: hook may take (store, window) or
            # (store, window, overlap_graph). Pass the optional kwarg.
            try:
                refactor_report = refactor_hook(
                    store, window, overlap_graph=overlap_graph,
                ) or {}
            except TypeError:
                refactor_report = refactor_hook(store, window) or {}
        except Exception as exc:
            refactor_report = {"error": f"{type(exc).__name__}: {exc}"}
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
    revoked = store.revoke_unpromoted_pending(
        current_round=window.last_round_idx,
        max_age=int(age),
    )
    report["pending_revoked"] = list(revoked)

    # ── Step 4: update extractor feedback rules M ───────────────────────
    if extractor_feedback is not None:
        rows = []
        for name in revoked:
            sk = store.get(name)
            rows.append({
                "action": "revoked",
                "skill_name": name,
                "description": (sk.description or "")[:300] if sk else "",
                "code_preview": (sk.code or "")[:600] if sk else "",
            })
        for name in disabled:
            sk = store.get(name)
            rows.append({
                "action": "disabled",
                "skill_name": name,
                "reason": reasons.get(name, ""),
                "description": (sk.description or "")[:300] if sk else "",
                "code_preview": (sk.code or "")[:600] if sk else "",
            })
        # paper §3.1.7: pending → active promotion is also runtime evidence
        for name in report["promoted_pending"]:
            sk = store.get(name)
            rows.append({
                "action": "promoted",
                "skill_name": name,
                "description": (sk.description or "")[:300] if sk else "",
                "code_preview": (sk.code or "")[:600] if sk else "",
            })
        # ── Also capture micro fast-path promotions (§3.1.7) ─────────────
        # Micro promotes happen during phase 2 (per-case) and are NOT
        # reflected in report["promoted_pending"] (which only comes from
        # refactor hook). Scan the store for skills promoted within this
        # window's round range so TRL can learn from positive evidence.
        _already_in_rows = {r["skill_name"] for r in rows}
        _first_round = max(0, window.last_round_idx - len(window.task_ids) + 1)
        for sk in store.active_skills():
            if (sk.promoted_at_round >= _first_round
                    and sk.promoted_at_round <= window.last_round_idx
                    and sk.name not in _already_in_rows):
                rows.append({
                    "action": "promoted",
                    "skill_name": sk.name,
                    "description": (sk.description or "")[:300],
                    "code_preview": (sk.code or "")[:600],
                })
        if rows:
            extractor_feedback.update(rows)
        report["extractor_feedback_update"] = {
            "updated": bool(rows),
            "rows_seen": len(rows),
            "current_revoked": list(extractor_feedback.recently_revoked),
            "current_disabled": list(extractor_feedback.recently_disabled),
            "current_promoted": list(extractor_feedback.recently_promoted),
        }
        # ── Step 4b: LLM-based Trl() (paper Algo 5 line 432) ─────────────
        if extractor_feedback.llm_enabled and trl_llm_client is not None and rows:
            trl_report = extractor_feedback.refresh_llm_rules(
                rows, llm_client=trl_llm_client,
            )
            report["trl_llm_update"] = {
                "called": True,
                **{k: v for k, v in (trl_report or {}).items() if k != "raw_reply"},
            }

    return report


# ── Step 2 helper ───────────────────────────────────────────────────────────


def apply_conservative_credit_filter(
    *,
    store: SkillStore,
    credit_events: Sequence[Any],
    threshold: int = CREDIT_FILTER_THRESHOLD,
) -> tuple[list[str], dict[str, str]]:
    """Disable any **active** skill that received ``threshold`` or more
    strong harmful credit events (confidence ≥ 0.65) within the macro window.

    Direct port of reference ``_apply_skill_credit_filter`` (§3.1.8).
    """
    harmful_count: Dict[str, int] = defaultdict(int)
    last_reason: Dict[str, str] = {}
    for ev in credit_events or []:
        # Accept both CreditEvent objects and dicts (defensive)
        if isinstance(ev, dict):
            judgment = str(ev.get("judgment") or "").lower()
            confidence = float(ev.get("confidence") or 0.0)
            name = str(ev.get("skill_name") or "")
            reason = str(ev.get("reason") or "")
        else:
            judgment = str(getattr(ev, "judgment", "") or "").lower()
            confidence = float(getattr(ev, "confidence", 0.0) or 0.0)
            name = str(getattr(ev, "skill_name", "") or "")
            reason = str(getattr(ev, "reason", "") or "")
        if judgment != "harmful" or not name:
            continue
        if confidence < 0.65:
            continue
        harmful_count[name] += 1
        last_reason[name] = reason

    disabled: List[str] = []
    reasons: Dict[str, str] = {}
    for name, n in harmful_count.items():
        if n < threshold:
            continue
        sk = store.get(name)
        if sk is None or sk.status != "active":
            continue
        msg = (
            f"macro_credit_filter: {n} strong harmful events; "
            f"last_reason: {last_reason.get(name, '')[:200]}"
        )
        if store.disable(name, reason=msg):
            disabled.append(name)
            reasons[name] = msg
    return disabled, reasons
