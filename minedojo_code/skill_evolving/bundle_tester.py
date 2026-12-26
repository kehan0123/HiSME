"""Check skill code, dependencies and recorded calls with mock arguments."""

from __future__ import annotations

import ast
import builtins
import inspect
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock

from minedojo_code.skill_evolving.skill_manager.skill_store import (
    BundleCase,
    Skill,
    SkillStore,
)


@dataclass
class BundleTestResult:
    skill_name: str
    passed: bool = False
    syntax_ok: bool = True
    load_ok: bool = True
    cases_total: int = 0
    cases_passed: int = 0
    failed_cases: List[BundleCase] = field(default_factory=list)
    failure_reasons: Dict[str, str] = field(default_factory=dict)
    layer_results: Dict[str, Any] = field(default_factory=dict)
    error: str = ""
    duration_s: float = 0.0

    def aggregate(self) -> Dict[str, Any]:
        return {
            "skill_name": self.skill_name,
            "passed": self.passed,
            "syntax_ok": self.syntax_ok,
            "load_ok": self.load_ok,
            "cases_total": self.cases_total,
            "cases_passed": self.cases_passed,
            "duration_s": round(self.duration_s, 3),
        }


# ── Public API ───────────────────────────────────────────────────────────────


def bundle_test_minedojo(
    skill: Skill,
    store: SkillStore,
    *,
    case_timeout_s: float = 2.0,
) -> BundleTestResult:
    t0 = time.time()
    result = BundleTestResult(skill_name=skill.name)

    # NOTE: notes (kind=note) are not executable — they pass trivially.
    if skill.kind != "code":
        result.passed = True
        result.duration_s = time.time() - t0
        return result

    # ── Layer 1: syntax ─────────────────────────────────────────────────
    try:
        ast.parse(skill.code)
    except SyntaxError as exc:
        result.syntax_ok = False
        result.passed = False
        result.error = f"SyntaxError: {exc}"
        result.duration_s = time.time() - t0
        return result

    # ── Layer 2: load with dependencies in a fresh namespace ────────────
    namespace, load_err = _load_skill_with_deps(skill, store)
    if load_err:
        result.load_ok = False
        result.passed = False
        result.error = f"LoadError: {load_err}"
        result.duration_s = time.time() - t0
        return result

    # The skill function is now bound in `namespace[skill.name]` (assuming
    # the LLM produced something resembling `def <skill_name>(...): ...`).
    fn = namespace.get(skill.name)
    if not callable(fn):
        result.load_ok = False
        result.error = f"Missing callable {skill.name}"
        result.duration_s = time.time() - t0
        return result

    if skill.test_code:
        try:
            exec(skill.test_code, namespace)
        except Exception as exc:
            result.error = f"Unit test failed: {type(exc).__name__}: {exc}"
            result.duration_s = time.time() - t0
            return result

    # ── Layer 3: case execution ─────────────────────────────────────────
    cases = list(skill.bundle.all_cases() if skill.bundle else [])
    result.cases_total = len(cases)
    if not cases:
        # No bundle yet → just pass (Layers 1-2 are enough).
        result.passed = True
        result.duration_s = time.time() - t0
        return result

    for case in cases:
        ok, reason = _check_case(fn, case, timeout_s=case_timeout_s)
        if ok:
            result.cases_passed += 1
        else:
            result.failed_cases.append(case)
            result.failure_reasons[case.case_id] = reason

    result.passed = len(result.failed_cases) == 0
    result.duration_s = time.time() - t0
    return result


# ── Layer 2 helpers ─────────────────────────────────────────────────────────


def _load_skill_with_deps(
    skill: Skill,
    store: SkillStore,
) -> Tuple[Dict[str, Any], str]:
    """Build a namespace with all transitive code dependencies loaded.

    Returns (namespace, error_msg). error_msg is "" on success.
    """
    namespace: Dict[str, Any] = {"__builtins__": builtins.__dict__.copy()}
    try:
        # collect deps via store.resolve_with_deps if available, else BFS.
        skill.dependencies = store._detect_dependencies(skill)
        deps_iter = store.resolve_with_deps([skill])
    except Exception as exc:
        return namespace, f"dep resolution: {exc}"

    for sk in deps_iter:
        if sk.kind != "code":
            continue
        try:
            exec(sk.code, namespace)
        except Exception as exc:
            return namespace, f"loading {sk.name}: {type(exc).__name__}: {exc}"
    return namespace, ""


def _check_case(fn: Any, case: BundleCase, *, timeout_s: float) -> Tuple[bool, str]:
    """Check all recorded calls, including calls to a merged skill's former name."""
    polarity = (case.polarity or "").lower()
    if polarity not in {"positive", "negative", "integration"}:
        return False, "unknown polarity"
    target = case.fragment.get("source_callable") or fn.__name__
    signature = inspect.signature(fn)
    calls = []
    for turn in case.fragment.get("turns") or []:
        try:
            tree = ast.parse(str(turn.get("code") or ""))
        except SyntaxError:
            # Trace fragments can be incomplete programs.
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name != target:
                continue
            if any(isinstance(arg, ast.Starred) for arg in node.args) or any(
                kw.arg is None for kw in node.keywords
            ):
                return False, f"cannot validate unpacked arguments to {target}"
            args = [MagicMock() for _ in node.args]
            kwargs = {kw.arg: MagicMock() for kw in node.keywords}
            try:
                signature.bind(*args, **kwargs)
            except TypeError as exc:
                return False, f"incompatible call to {target}: {exc}"
            calls.append((args, kwargs))

    # Extraction evidence can predate the very first call of the new skill.
    # In that case only load and unit checks are available.
    if not calls or polarity == "positive":
        return True, ""
    errors = []

    def run_calls():
        try:
            for args, kwargs in calls:
                fn(*args, **kwargs)
        except BaseException as exc:
            errors.append(f"{type(exc).__name__}: {str(exc)[:300]}")

    worker = threading.Thread(target=run_calls, daemon=True)
    worker.start()
    worker.join(timeout=timeout_s)
    if worker.is_alive():
        return False, f"timeout (>{timeout_s}s)"
    return (False, errors[0]) if errors else (True, "")
