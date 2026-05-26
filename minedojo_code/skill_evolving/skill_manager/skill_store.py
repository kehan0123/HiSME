"""
skill_store.py — In-memory skill library with version control, dependency
tracking, lazy-update support, and **paper §3 alignment** (status machine,
reuse counters, bundle, lineage).

Skills come in two kinds:
  - kind="code": a reusable Python helper function (can be exec'd, tested, composed)
  - kind="note": free-form textual experience (workflow, checklist, lesson learned,
    naming convention, hard constants, etc.)

Both kinds share the same dataclass, the same JSON persistence, and the same
TF-IDF retrieval. The only behavioral difference is that the tester skips
kind="note" entries and dependency detection only applies to kind="code".

Key mechanisms:
  - Version control: every update pushes the old version to `history`
  - Skill composition: code skills can call each other; `dependencies` is auto-detected via AST
  - Lazy update: when a code skill is updated, all dependents are marked `stale`
  - Persistence: JSON-based, backward compatible with v1 and v2 formats

paper §3 alignment additions (v4):
  - status: pending | active | disabled | archived  (paper §3.1.2)
  - used / helpful / harmful counters (paper §3.1.5 credit accumulation)
  - bundle: positive / negative / integration cases (paper §3.1.5, §3.1.7)
  - lineage / source metadata (paper §3.1.7)
  - candidate_group_id / competition_status (paper §3.1.5 candidate
    competition; not used in Tier A but kept on the schema)
"""
from __future__ import annotations

import ast
import json
import math
import re
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


# ── Skill status (paper §3.1.2) ───────────────────────────────────────────────

STATUS_PENDING = "pending"
STATUS_ACTIVE = "active"
STATUS_DISABLED = "disabled"
STATUS_ARCHIVED = "archived"

ALL_STATUSES = {STATUS_PENDING, STATUS_ACTIVE, STATUS_DISABLED, STATUS_ARCHIVED}


# ── Bundle ────────────────────────────────────────────────────────────────────

@dataclass
class BundleCase:
    """A focused regression case for a skill (paper §3.1.5 / Algo 3).

    `fragment` is a serialized projection of the source trace's relevant
    rounds — for MineDojo we cannot replay the env, so the fragment is just
    structured evidence (code, observation excerpt, error string), used by
    the lite Bundle Tester (mock-controller execution + contract checks).
    """
    case_id: str
    polarity: str            # "positive" | "negative" | "integration"
    fragment: Dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    source_task_id: str = ""
    confidence: float = 0.0
    effect_type: str = ""
    created_at_round: int = -1


@dataclass
class SkillBundle:
    """A bounded set of regression cases per skill (paper §3.1.7)."""
    positive_cases: List[BundleCase] = field(default_factory=list)
    negative_cases: List[BundleCase] = field(default_factory=list)
    integration_cases: List[BundleCase] = field(default_factory=list)
    bundle_version: int = 1

    def all_cases(self) -> List[BundleCase]:
        return [*self.positive_cases, *self.negative_cases, *self.integration_cases]

    def total_count(self) -> int:
        return len(self.all_cases())


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class SkillVersion:
    """Snapshot of a skill at a specific version."""
    version: int
    code: str
    description: str
    timestamp: float = 0.0


@dataclass
class Skill:
    """A reusable skill — either executable code or textual experience.

    Status machine (paper §3.1.2):

        ┌─────────┐  promote  ┌────────┐  disable  ┌──────────┐
        │ pending │ ────────▶ │ active │ ────────▶ │ disabled │
        └─────────┘           └────────┘           └──────────┘
             │
             │ revoke (no promotion within max_age)
             ▼
          (deleted)

    `archived` is used for skills explicitly retired via maintenance UI;
    `disabled` is a sticky state set by macro credit filter or refiner
    decision.
    """
    name: str
    description: str
    code: str                       # kind=code → function source; kind=note → free text
    kind: str = "code"              # "code" | "note"
    lang: str = "py"                # "py" | "js"  (only meaningful when kind="code")
    source_problems: List[str] = field(default_factory=list)
    version: int = 1
    usage_count: int = 0
    success_count: int = 0
    scope: str = "general"          # "general" | "task_specific"
    # ── v2 additions ──────────────────────────────────────────────────────
    history: List[Dict] = field(default_factory=list)      # serialized SkillVersion dicts
    dependencies: List[str] = field(default_factory=list)   # names of skills this one calls (code only)
    stale: bool = False                                     # True when a dependency was updated
    test_code: str = ""                                     # assertion code for testing (code only)
    # ── v3 additions (parity with skill_evolving/reference) ────────────────
    test_queries: List[Any] = field(default_factory=list)   # optional [(args, expected), ...]
    embedding: Optional[List[float]] = field(default=None, repr=False)  # optional dense vector
    # ── v4 paper §3 alignment ─────────────────────────────────────────────
    status: str = STATUS_ACTIVE     # pending | active | disabled | archived
    # reuse counters (paper §3.1.5 credit accumulation)
    used_count: int = 0             # # verifies that retrieved this skill (per-task)
    helpful_count: int = 0          # of those, where verify_success == True
    harmful_count: int = 0          # of those, where verify_success == False
    # lineage / source bookkeeping (paper §3.1.7)
    extracted_at_round: int = -1
    last_used_round: int = -1
    promoted_at_round: int = -1
    source_task_id: str = ""
    source_segments: List[str] = field(default_factory=list)
    # bundle of regression cases (paper §3.1.5 / §3.1.7)
    bundle: SkillBundle = field(default_factory=SkillBundle)
    # refinement history (paper §3.1.6 Algo 4)
    refinement_history: List[Dict] = field(default_factory=list)
    # candidate competition (paper §3.1.5; not used in Tier A but on schema)
    candidate_group_id: str = ""
    competition_status: str = ""    # "" | "trial" | "winner" | "loser"
    # retrieval guard for strong-harm fallback (paper Refiner fallback)
    retrieval_guard: Dict[str, Any] = field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        return self.success_count / max(self.usage_count, 1)

    @property
    def helpful_ratio(self) -> float:
        total = self.helpful_count + self.harmful_count
        if total <= 0:
            return 0.0
        return self.helpful_count / total

    def as_import_block(self) -> str:
        """Return code ready to exec() so the function is available."""
        return self.code

    def rollback(self) -> bool:
        """Revert to the previous version.  Returns True if successful."""
        if not self.history:
            return False
        prev = self.history.pop()
        # Save current as a "rolled-forward" snapshot (don't push to history)
        self.version = prev["version"]
        self.code = prev["code"]
        self.description = prev["description"]
        self.stale = False
        return True


# ── Workflow records (parity with reference skill_evolving) ────────────────────

@dataclass
class WorkflowRecord:
    """A single past solving workflow we can show to future runs as in-context
    inspiration.  Mirrors `skill_evolving/reference` so the same JSON store can
    be re-used across both code-bases later."""
    query: str
    workflow_summary: str                       # short prose: what the agent ended up doing
    workflow_plan: str = ""                     # ordered subtask plan if any
    workflow_decision: str = ""                 # reuse_plan | adapt_plan | fresh | fragment | propose_shared_skill
    final_answer: str = ""                      # final inventory / status / answer string
    source_problem: str = ""                    # task_id / problem id
    retrieved_skills: List[str] = field(default_factory=list)
    timestamp: float = 0.0


# ── Skill Store ───────────────────────────────────────────────────────────────

class SkillStore:
    """Skill library with TF-IDF retrieval, version control, dependency tracking,
    and paper §3 status machine + reuse counters."""

    def __init__(self) -> None:
        self._skills: Dict[str, Skill] = {}
        self._workflow_records: List[WorkflowRecord] = []

    # ── CRUD ──────────────────────────────────────────────────────────────
    def add(self, skill: Skill) -> None:
        """Add or update a skill (existing semantics preserved).

        On update: pushes old version to history, bumps version, re-detects
        dependencies, marks dependents stale.

        NOTE: this is the legacy entry point. `add_pending` is the
        paper §3.1.7 way to introduce new skills; only Tier-A bypass /
        macro-refactor-promotion paths should call `add` directly.
        """
        existing = self._skills.get(skill.name)
        if existing:
            # Push old version to history
            existing.history.append({
                "version": existing.version,
                "code": existing.code,
                "description": existing.description,
                "timestamp": time.time(),
            })
            existing.code = skill.code
            existing.description = skill.description
            existing.version += 1
            existing.source_problems.extend(skill.source_problems)
            if skill.test_code:
                existing.test_code = skill.test_code
            existing.stale = False
            # Re-detect dependencies and mark dependents stale
            existing.dependencies = self._detect_dependencies(existing)
            self._mark_dependents_stale(existing.name)
        else:
            skill.dependencies = self._detect_dependencies(skill)
            self._skills[skill.name] = skill

    def add_pending(self, skill: Skill) -> None:
        """Add a freshly-extracted skill in `pending` status (paper §3.1.7).

        Pending skills are invisible to the retriever and only become visible
        when promoted. If `name` already exists this is a no-op (the existing
        skill keeps its current status).
        """
        if skill.name in self._skills:
            return
        skill.status = STATUS_PENDING
        skill.dependencies = self._detect_dependencies(skill)
        self._skills[skill.name] = skill

    def get(self, name: str) -> Optional[Skill]:
        return self._skills.get(name)

    def remove(self, name: str) -> None:
        self._skills.pop(name, None)

    def replace(self, skill: Skill) -> None:
        """Atomic replace of a skill keeping its name as key. Used by Refiner
        after `refine_minor` / `refine_major`."""
        self._skills[skill.name] = skill
        skill.dependencies = self._detect_dependencies(skill)

    @property
    def skills(self) -> List[Skill]:
        return list(self._skills.values())

    def all(self) -> List[Skill]:
        """Alias for parity with reference's ArtifactStore."""
        return self.skills

    def __len__(self) -> int:
        return len(self._skills)

    # ── Status machine (paper §3.1.2) ─────────────────────────────────────

    def active_skills(self) -> List[Skill]:
        return [s for s in self._skills.values() if s.status == STATUS_ACTIVE]

    def pending_skills(self) -> List[Skill]:
        return [s for s in self._skills.values() if s.status == STATUS_PENDING]

    def disabled_skills(self) -> List[Skill]:
        return [s for s in self._skills.values() if s.status == STATUS_DISABLED]

    def active_and_pending(self) -> List[Skill]:
        """For graph G's node enumeration (paper §3.1.2)."""
        return [
            s for s in self._skills.values()
            if s.status in {STATUS_ACTIVE, STATUS_PENDING}
        ]

    def promote(
        self,
        name: str,
        *,
        reason: str = "",
        round_idx: int = -1,
    ) -> bool:
        """Pending → Active (paper §3.1.7)."""
        sk = self._skills.get(name)
        if sk is None or sk.status != STATUS_PENDING:
            return False
        sk.status = STATUS_ACTIVE
        sk.promoted_at_round = round_idx
        if reason:
            sk.refinement_history.append({
                "kind": "promote",
                "reason": reason,
                "at_round": round_idx,
                "timestamp": time.time(),
            })
        return True

    def disable(self, name: str, *, reason: str = "") -> bool:
        """Active → Disabled (sticky; macro credit filter or refiner decision)."""
        sk = self._skills.get(name)
        if sk is None:
            return False
        sk.status = STATUS_DISABLED
        if reason:
            sk.refinement_history.append({
                "kind": "disable",
                "reason": reason,
                "timestamp": time.time(),
            })
        return True

    def archive(self, name: str, *, reason: str = "") -> bool:
        sk = self._skills.get(name)
        if sk is None:
            return False
        sk.status = STATUS_ARCHIVED
        if reason:
            sk.refinement_history.append({
                "kind": "archive",
                "reason": reason,
                "timestamp": time.time(),
            })
        return True

    def revoke_unpromoted_pending(
        self,
        *,
        current_round: int,
        max_age: int,
    ) -> List[str]:
        """Drop pending skills that have not been promoted within `max_age`
        rounds since extraction. Returns the names dropped (paper §3.1.8)."""
        revoked: List[str] = []
        for name, sk in list(self._skills.items()):
            if sk.status != STATUS_PENDING:
                continue
            age = current_round - sk.extracted_at_round
            if age >= max_age:
                self._skills.pop(name)
                revoked.append(name)
        return revoked

    # ── Credit accumulation (paper §3.1.5) ────────────────────────────────

    def credit_increment(
        self,
        name: str,
        *,
        helpful: bool,
        round_idx: int,
    ) -> Optional[Dict[str, int]]:
        """Atomically bump (used_count, helpful_count or harmful_count,
        last_used_round). Returns the post-increment counters, or None if
        name unknown.

        One skill is counted *once per task*, regardless of how many agent
        rounds retrieved it — caller is responsible for de-duplication
        across rounds within a single task.
        """
        sk = self._skills.get(name)
        if sk is None:
            return None
        sk.used_count += 1
        if helpful:
            sk.helpful_count += 1
        else:
            sk.harmful_count += 1
        if round_idx >= 0:
            sk.last_used_round = round_idx
        return {
            "used": sk.used_count,
            "helpful": sk.helpful_count,
            "harmful": sk.harmful_count,
        }

    # ── Dependency management ─────────────────────────────────────────────

    def _detect_dependencies(self, skill: Skill) -> List[str]:
        """Find calls to other skills in the store.
        Python skills: AST walk for ast.Call/ast.Name.
        JS skills: regex for `await foo(` and bare `foo(` calls.
        Notes (kind='note') always return []."""
        if skill.kind != "code":
            return []
        if skill.lang == "js":
            return self._detect_js_dependencies(skill)
        # default: python
        try:
            tree = ast.parse(skill.code)
        except SyntaxError:
            return []

        called: Set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                called.add(node.func.id)

        return [n for n in called if n in self._skills and n != skill.name]

    def _detect_js_dependencies(self, skill: Skill) -> List[str]:
        """Find names called from a JS async function.
        We don't run a full JS parser — just match identifier-shaped tokens
        immediately followed by `(`. False positives are filtered against the
        store, so unrelated names just drop out."""
        # remove line and block comments first to avoid matching commented-out calls
        code = re.sub(r"//[^\n]*", "", skill.code)
        code = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
        # any `name(` or `await name(` — \b ensures word boundary
        called: Set[str] = set(re.findall(r"\b([A-Za-z_$][\w$]*)\s*\(", code))
        # drop the skill's own name and JS keywords / builtins that look like calls
        keywords = {
            "if", "for", "while", "switch", "return", "function", "async",
            "await", "new", "typeof", "instanceof", "throw", "catch", "Math",
            "Object", "Array", "Number", "String", "Boolean", "Promise",
            "setTimeout", "setInterval", "clearTimeout", "clearInterval",
            "console", "JSON", "parseInt", "parseFloat", "isNaN", "Date",
        }
        called -= keywords
        return [n for n in called if n in self._skills and n != skill.name]

    def refresh_all_dependencies(self) -> None:
        """Re-detect dependencies for every skill (useful after bulk load)."""
        for sk in self._skills.values():
            sk.dependencies = self._detect_dependencies(sk)

    def _mark_dependents_stale(self, updated_name: str) -> List[str]:
        """BFS: mark every skill that (transitively) depends on *updated_name*
        as stale.  Returns list of names marked."""
        marked: List[str] = []
        queue: deque[str] = deque([updated_name])
        visited: Set[str] = {updated_name}
        while queue:
            name = queue.popleft()
            for sk in self._skills.values():
                if sk.name in visited:
                    continue
                if name in sk.dependencies:
                    sk.stale = True
                    marked.append(sk.name)
                    visited.add(sk.name)
                    queue.append(sk.name)
        return marked

    def get_stale_skills(self) -> List[Skill]:
        return [sk for sk in self._skills.values() if sk.stale]

    def clear_stale(self, name: str) -> None:
        sk = self._skills.get(name)
        if sk:
            sk.stale = False

    def neighbors(self, name: str) -> List[Skill]:
        """Return skills that this skill depends on AND skills that depend on
        it (paper §3.1.6 dependency_neighborhood for Refiner)."""
        sk = self._skills.get(name)
        if sk is None:
            return []
        out: Dict[str, Skill] = {}
        # outgoing
        for dep in sk.dependencies:
            d = self._skills.get(dep)
            if d is not None:
                out[d.name] = d
        # incoming
        for other in self._skills.values():
            if name in other.dependencies and other.name != name:
                out[other.name] = other
        return list(out.values())

    # ── Topological sort ──────────────────────────────────────────────────

    def topological_sort(self, skills: List[Skill]) -> List[Skill]:
        """Sort skills so that dependencies come before dependents.
        Falls back to original order on cycles."""
        name_set = {sk.name for sk in skills}
        in_degree: Dict[str, int] = {sk.name: 0 for sk in skills}
        adj: Dict[str, List[str]] = {sk.name: [] for sk in skills}

        for sk in skills:
            for dep in sk.dependencies:
                if dep in name_set:
                    adj[dep].append(sk.name)
                    in_degree[sk.name] += 1

        queue = deque(n for n, d in in_degree.items() if d == 0)
        order: List[str] = []
        while queue:
            n = queue.popleft()
            order.append(n)
            for nb in adj[n]:
                in_degree[nb] -= 1
                if in_degree[nb] == 0:
                    queue.append(nb)

        if len(order) != len(skills):
            return skills  # cycle — keep original order

        by_name = {sk.name: sk for sk in skills}
        return [by_name[n] for n in order]

    def resolve_with_deps(self, skills: List[Skill]) -> List[Skill]:
        """Given a list of skills, include any missing dependencies from the
        store and return them in topological order."""
        needed: Dict[str, Skill] = {sk.name: sk for sk in skills}
        queue = list(skills)
        while queue:
            sk = queue.pop()
            for dep_name in sk.dependencies:
                if dep_name not in needed:
                    dep = self._skills.get(dep_name)
                    if dep:
                        needed[dep_name] = dep
                        queue.append(dep)
        return self.topological_sort(list(needed.values()))

    # ── Retrieval (TF-IDF cosine) ─────────────────────────────────────────
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        candidates: Optional[List[Skill]] = None,
    ) -> List[Skill]:
        """Return most relevant skills for *query* using bag-of-words cosine.

        If *candidates* is None, search over **active** skills only (paper
        §3.1.4). Pass `candidates=self.skills` to search the whole store
        (debug only).
        """
        pool = candidates if candidates is not None else self.active_skills()
        if not pool:
            return []

        query_tokens = _tokenize(query)
        scored: List[tuple] = []
        for skill in pool:
            doc_text = (
                skill.description + " " + skill.name + " " +
                " ".join(skill.source_problems)
            )
            doc_tokens = _tokenize(doc_text)
            sim = _cosine(query_tokens, doc_tokens)
            scored.append((sim, skill))

        scored.sort(key=lambda t: t[0], reverse=True)
        if len(pool) <= top_k:
            return [s for _, s in scored]
        return [s for _, s in scored[:top_k] if _ > 0.0]

    # ── Workflow records ──────────────────────────────────────────────────

    @property
    def workflow_records(self) -> List[WorkflowRecord]:
        return list(self._workflow_records)

    def add_workflow_record(
        self,
        record: WorkflowRecord,
        max_records: int = 400,
    ) -> None:
        """Append a workflow record. Keeps at most *max_records* (FIFO trim)."""
        self._workflow_records.append(record)
        if len(self._workflow_records) > max_records:
            self._workflow_records = self._workflow_records[-max_records:]

    def retrieve_sync_workflows(
        self,
        query: str,
        top_k: int = 3,
    ) -> List[WorkflowRecord]:
        """TF-IDF retrieve workflow records most similar to *query*."""
        if not self._workflow_records:
            return []
        q = _tokenize(query)
        scored: List[tuple] = []
        for rec in self._workflow_records:
            doc = " ".join([
                rec.query, rec.workflow_summary, rec.workflow_plan,
                rec.source_problem, " ".join(rec.retrieved_skills),
            ])
            sim = _cosine(q, _tokenize(doc))
            scored.append((sim, rec))
        scored.sort(key=lambda t: t[0], reverse=True)
        return [r for s, r in scored[:top_k] if s > 0.0]

    def build_workflow_prompt(
        self,
        records: Optional[List[WorkflowRecord]] = None,
        limit: int = 3,
    ) -> str:
        """Render workflow records into a prompt block."""
        target = records if records is not None else self._workflow_records[-limit:]
        if not target:
            return "(no past workflows recorded yet)"
        parts = []
        for rec in target:
            header = f"### past task: {rec.source_problem or rec.query[:80]}"
            if rec.workflow_decision:
                header += f"  [decision: {rec.workflow_decision}]"
            body = []
            if rec.workflow_plan:
                body.append(f"plan:\n{rec.workflow_plan}")
            if rec.workflow_summary:
                body.append(f"summary:\n{rec.workflow_summary}")
            if rec.final_answer:
                body.append(f"final: {rec.final_answer[:200]}")
            parts.append(header + "\n" + "\n".join(body))
        return "\n\n".join(parts)

    # ── Persistence ───────────────────────────────────────────────────────
    def save(self, path: Path) -> None:
        """Persist skills + workflow records to JSON.

        New schema (v4):
            {"skills": [...], "workflow_records": [...], "schema_version": 4}
        Old v1/v2/v3 readers see a legacy bare-list / minimal dict — we
        keep `load` backward-compatible (see `load`)."""
        path = Path(path)
        skill_dicts = []
        for s in self._skills.values():
            d = asdict(s)
            # Drop embedding from disk if it's None (saves space) but keep when set
            if d.get("embedding") is None:
                d.pop("embedding", None)
            skill_dicts.append(d)
        payload = {
            "schema_version": 4,
            "skills": skill_dicts,
            "workflow_records": [asdict(r) for r in self._workflow_records],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))

    @classmethod
    def load(cls, path: Path) -> "SkillStore":
        """Load skills and workflow records.

        Accepts:
          - new schema `{"skills": [...], "workflow_records": [...], "schema_version": ...}`
          - legacy v3 schema `{"skills": [...], "workflow_records": [...]}`
          - legacy bare-list `[skill_dict, ...]`

        Old skills (no `status` field) default to status="active" so existing
        stores keep working unchanged.
        """
        path = Path(path)
        store = cls()
        if path.exists():
            raw = json.loads(path.read_text())
            if isinstance(raw, list):
                skill_items: List[Dict[str, Any]] = raw
                workflow_items: List[Dict[str, Any]] = []
            elif isinstance(raw, dict):
                skill_items = list(raw.get("skills", []))
                workflow_items = list(raw.get("workflow_records", []))
            else:
                skill_items, workflow_items = [], []

            for d in skill_items:
                store._skills[d["name"]] = _skill_from_dict(d)
            for d in workflow_items:
                store._workflow_records.append(WorkflowRecord(**{
                    k: v for k, v in d.items()
                    if k in WorkflowRecord.__dataclass_fields__
                }))
        store.refresh_all_dependencies()
        return store

    def build_skills_prompt(self, skills: Optional[List[Skill]] = None) -> str:
        """Format skills into a prompt block the agent can reference.
        Code skills get a ```python``` fence; note skills render as plain text."""
        target = skills if skills is not None else self.skills
        if not target:
            return "(no skills available — solve from scratch)"
        parts = []
        for sk in target:
            deps_str = f", depends on: {', '.join(sk.dependencies)}" if sk.dependencies else ""
            stale_str = " [STALE]" if sk.stale else ""
            status_str = "" if sk.status == STATUS_ACTIVE else f" [{sk.status}]"
            header = (
                f"### [{sk.kind}] {sk.name} (v{sk.version}, "
                f"{sk.scope}{deps_str}{stale_str}{status_str})\n"
                f"{sk.description}"
            )
            if sk.kind == "code":
                fence = "javascript" if sk.lang == "js" else "python"
                parts.append(f"{header}\n```{fence}\n{sk.code}\n```")
            else:
                parts.append(f"{header}\n{sk.code}")
        return "\n\n".join(parts)


# ── helpers ───────────────────────────────────────────────────────────────────


def _bundle_from_dict(payload: Any) -> SkillBundle:
    if not isinstance(payload, dict):
        return SkillBundle()
    def _cases(items: Any) -> List[BundleCase]:
        out: List[BundleCase] = []
        for item in (items or []):
            if not isinstance(item, dict):
                continue
            out.append(BundleCase(**{
                k: v for k, v in item.items()
                if k in BundleCase.__dataclass_fields__
            }))
        return out
    return SkillBundle(
        positive_cases=_cases(payload.get("positive_cases")),
        negative_cases=_cases(payload.get("negative_cases")),
        integration_cases=_cases(payload.get("integration_cases")),
        bundle_version=int(payload.get("bundle_version") or 1),
    )


def _skill_from_dict(d: Dict[str, Any]) -> Skill:
    """Backward-compatible Skill loader.

    - Missing `status` → "active" (legacy stores)
    - Missing v4 fields → defaults
    - `bundle` (a nested dict) is parsed via `_bundle_from_dict`
    """
    fields = {k: v for k, v in d.items() if k in Skill.__dataclass_fields__}
    fields.setdefault("status", STATUS_ACTIVE)
    if fields["status"] not in ALL_STATUSES:
        fields["status"] = STATUS_ACTIVE
    # bundle is a nested dict on disk
    bundle_payload = fields.get("bundle")
    if isinstance(bundle_payload, dict):
        fields["bundle"] = _bundle_from_dict(bundle_payload)
    elif bundle_payload is None or not isinstance(bundle_payload, SkillBundle):
        fields["bundle"] = SkillBundle()
    # retrieval_guard must be a dict
    if not isinstance(fields.get("retrieval_guard"), dict):
        fields["retrieval_guard"] = {}
    return Skill(**fields)


def _tokenize(text: str) -> Dict[str, float]:
    """Cheap bag-of-words with TF weighting."""
    words = re.findall(r"[a-z_][a-z0-9_]*", text.lower())
    tf: Dict[str, float] = {}
    for w in words:
        tf[w] = tf.get(w, 0) + 1
    total = sum(tf.values()) or 1
    return {w: c / total for w, c in tf.items()}


def _cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
    dot = sum(a.get(k, 0) * v for k, v in b.items())
    na = math.sqrt(sum(v * v for v in a.values())) or 1
    nb = math.sqrt(sum(v * v for v in b.values())) or 1
    return dot / (na * nb)


def make_case_id(*, skill_name: str, polarity: str, source_task_id: str = "") -> str:
    """Stable-ish case id; uniqueness comes from the uuid suffix."""
    parts = [skill_name, polarity]
    if source_task_id:
        parts.append(source_task_id)
    parts.append(uuid.uuid4().hex[:8])
    return "_".join(parts)
