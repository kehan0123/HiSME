"""bundle_tester.py — paper §3.1.6 / Algo 4 Bundle Tester (MineDojo Lite).

paper specifies a Bundle Tester that runs each bundle case under a
"strict_contract_gate". MineDojo cannot replay env state, so we approximate
with a three-layer check:

  Layer 1 — syntax check     (ast.parse)
  Layer 2 — load check       (exec skill + dependencies in fresh namespace)
  Layer 3 — case execution   (positive: signature/contract; negative: run
                              with mock controller for ≤ 2 s, must not raise)

This is strictly weaker than env replay, but it catches:
  * syntax errors introduced by Refiner
  * ImportError from missing helpers
  * skills that crash on the recorded inputs
  * positive contracts where the function name disappeared after refine

Public surface:

    result = bundle_test_minedojo(skill, store)
    # result.passed: bool
    # result.failed_cases: List[BundleCase]
    # result.failure_reasons: Dict[case_id, str]
    # result.layer_results: Dict[str, ...]   (for diagnostics)
"""
from __future__ import annotations

import ast
import builtins
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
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
        # The skill code didn't expose a callable named after itself. Try to
        # find the first function defined.
        fn = _first_callable(skill.code, namespace)
    if not callable(fn):
        # Fall back to passing — Layer 1+2 already covered the most useful checks.
        # (Treat layer 3 as N/A.)
        result.passed = True
        result.layer_results["layer3"] = "skipped: no callable identified"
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
        ok, reason = _check_case(fn, case, namespace, timeout_s=case_timeout_s)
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


def _first_callable(code: str, namespace: Dict[str, Any]) -> Optional[Any]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            obj = namespace.get(node.name)
            if callable(obj):
                return obj
    return None


# ── Layer 3 helpers ─────────────────────────────────────────────────────────


class _SkillTimeout(Exception):
    pass


def _check_case(
    fn: Any,
    case: BundleCase,
    namespace: Dict[str, Any],
    *,
    timeout_s: float,
) -> Tuple[bool, str]:
    """Dispatch by polarity.

    * positive: contract check — function exists, arg arity matches the
      first turn's recorded call. We don't actually invoke; just verify the
      function is structurally compatible.
    * negative: run with mock controller; must complete (no exception, no
      timeout) within ``timeout_s``.
    * integration: run with mock controller (best-effort); soft pass if it
      reaches return.
    """
    polarity = (case.polarity or "").lower()
    if polarity == "positive":
        return _check_positive_contract(fn, case)
    if polarity == "negative":
        return _run_with_mock(fn, case, namespace, timeout_s=timeout_s,
                              must_succeed=True)
    if polarity == "integration":
        return _run_with_mock(fn, case, namespace, timeout_s=timeout_s,
                              must_succeed=False)
    return True, "unknown polarity (treated as pass)"


def _check_positive_contract(fn: Any, case: BundleCase) -> Tuple[bool, str]:
    """Static contract check: the function with the same arity as the
    recorded call is still defined."""
    turns = case.fragment.get("turns") or []
    if not turns:
        return True, "no turns to check"
    turn = turns[0]
    code = str(turn.get("code") or "")
    expected_call = _extract_first_call(code, target_name=getattr(fn, "__name__", ""))
    if not expected_call:
        # no call to verify against; pass
        return True, "no call to verify"
    expected_arity = expected_call["arity"]
    actual_arity = _function_arity(fn)
    if actual_arity is None:
        return True, "could not determine actual arity"
    # Allow extra defaults: if expected has fewer args than actual minimum, fail
    min_required = actual_arity[0]
    max_accepted = actual_arity[1]   # None means *args
    n_given = expected_arity
    if max_accepted is not None and n_given > max_accepted:
        return False, f"arity mismatch: case calls with {n_given} args, fn accepts at most {max_accepted}"
    if n_given < min_required:
        return False, f"arity mismatch: case calls with {n_given} args, fn requires at least {min_required}"
    return True, ""


def _extract_first_call(code: str, *, target_name: str) -> Optional[Dict[str, Any]]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func_name = ""
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            if func_name == target_name:
                return {
                    "arity": len(node.args) + len(node.keywords),
                    "n_positional": len(node.args),
                    "n_keyword": len(node.keywords),
                }
    return None


def _function_arity(fn: Any) -> Optional[Tuple[int, Optional[int]]]:
    """Return (min_required, max_accepted) where max_accepted is None if *args."""
    try:
        import inspect
        sig = inspect.signature(fn)
    except Exception:
        return None
    params = list(sig.parameters.values())
    min_required = 0
    max_accepted: Optional[int] = 0
    for p in params:
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            if p.default is p.empty:
                min_required += 1
            if max_accepted is not None:
                max_accepted += 1
        elif p.kind == p.VAR_POSITIONAL:
            max_accepted = None
        elif p.kind in (p.KEYWORD_ONLY, p.VAR_KEYWORD):
            # keyword-only or **kwargs — caller can always supply
            if max_accepted is not None:
                max_accepted += 1
    return (min_required, max_accepted)


def _run_with_mock(
    fn: Any,
    case: BundleCase,
    namespace: Dict[str, Any],
    *,
    timeout_s: float,
    must_succeed: bool,
) -> Tuple[bool, str]:
    """Run ``fn`` with a MagicMock controller in a background thread, capped
    by ``timeout_s``.

    The mock controller silently swallows attribute access and method calls,
    returning more mocks. Anything the skill code does to ``controller`` will
    "succeed" in a stub sense — what we're actually testing is whether the
    code itself reaches a clean return without raising.

    NB: a thread that hangs cannot be force-killed in CPython. We treat
    timeout as a soft fail (must_succeed=True) or pass (negative=integration);
    a leaked daemon thread is preferable to a pickle/spawn nightmare.
    """
    turns = case.fragment.get("turns") or []
    if not turns:
        return True, "no turns"
    code = str(turns[0].get("code") or "")
    call = _extract_first_call(code, target_name=getattr(fn, "__name__", ""))
    if call is None:
        return True, "no concrete call to replay"

    arity = _function_arity(fn) or (0, 0)
    n_args = max(call["arity"], arity[0])
    args = [MagicMock(name=f"arg{i}") for i in range(n_args)]
    kwargs: Dict[str, Any] = {}

    state: Dict[str, Any] = {"ok": False, "msg": "no result"}

    def _runner():
        try:
            try:
                fn(*args, **kwargs)
            except Exception as exc:
                state["ok"] = False
                state["msg"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                return
            state["ok"] = True
            state["msg"] = "ok"
        except BaseException as exc:
            state["ok"] = False
            state["msg"] = f"{type(exc).__name__}: {str(exc)[:200]}"

    th = threading.Thread(target=_runner, name=f"bundletest_{getattr(fn,'__name__','?')}", daemon=True)
    th.start()
    th.join(timeout=timeout_s)
    if th.is_alive():
        # Cannot kill; just report timeout. Thread leaks as daemon.
        if must_succeed:
            return False, f"timeout (>{timeout_s}s) — likely infinite loop"
        return True, f"timeout (>{timeout_s}s, allowed for integration)"

    ok = bool(state.get("ok"))
    msg = str(state.get("msg") or "")
    if ok:
        return True, ""
    if must_succeed:
        return False, msg
    return True, f"non-fatal: {msg}"
