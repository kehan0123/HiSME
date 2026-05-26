#!/usr/bin/env python3
"""train.py — HiSME MineDojo training loop.

Schedule per task:
  1. retrieve relevant skills (TF-IDF over the local SkillStore)        # via .env path
  2. run the CodeAct client in a subprocess
  3. read the latest trace, extract skills *in-process* into the same
     SkillStore so the next task can see them immediately
  4. test_stale_skills() to roll back any broken upgrades                # cheap, no env
  5. record a RoundMetrics entry; persist store + summary to disk        # crash-safe

Resume:
  Re-running with the same --experiment will skip task_ids that already have
  a completed round in results/<experiment>.json (so you can ctrl-C and
  continue without redoing finished work).

Usage:
    python -m minedojo_code.run.train --category all --epochs 1
    python -m minedojo_code.run.train --category harvest --limit 1 --dry-run

Outputs:
    results/<experiment>.json   — full RoundMetrics list + summary
    skills_store.json           — evolved store (path comes from .env)
    agent_traces/*.json         — per-task traces (untouched)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = ROOT.parent
PROJECT_ROOT = PACKAGE_ROOT.parent
TRACE_DIR = ROOT / "agent_traces"
RESULTS_DIR = ROOT / "results"


# ── .env loader (parity with extract_skills.py) ──────────────────────────────

def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(ROOT))

from minedojo_code.skill_evolving.skill_manager.skill_store import SkillStore  # noqa: E402
from minedojo_code.skill_evolving.skill_manager.tester import test_stale_skills  # noqa: E402
from minedojo_code.skill_evolving.extract_skills import (  # noqa: E402
    extract_skills_into_store,
    load_trace,
    normalize_rounds,
    productive_round_ids,
)

# paper §3 alignment modules
from minedojo_code.skill_evolving.credit_assigner import assign_credit, retrieved_or_used_skills  # noqa: E402
from minedojo_code.skill_evolving.bundle_cases import (  # noqa: E402
    build_focused_bundle_cases,
    append_cases_to_store,
    build_initial_bundle,
)
from minedojo_code.skill_evolving.extractor_feedback import ExtractorFeedbackRules  # noqa: E402
from minedojo_code.skill_evolving.macro_maintenance import (  # noqa: E402
    MaintenanceWindow,
    run_macro_maintenance,
)
from minedojo_code.skill_evolving.micro_maintenance import run_micro_maintenance  # noqa: E402


# ── Dataclasses ──────────────────────────────────────────────────────────────



def _build_trace_segments(
    *,
    trace: Dict[str, Any],
    rounds_norm: List[Any],
    task_id: str,
    current_round: int,
):
    """paper Algo 1 line 181: ExtractTraceSegments(trace).

    Each productive round becomes a SegmentNode whose text is the
    concatenation of the round's obs / code / exec_log so the OverlapGraph
    can wire lexical / tool edges to skill nodes that share the same
    operations. Tools are extracted from controller.<x>(...) calls in the
    code body.
    """
    from minedojo_code.skill_evolving.overlap_graph import SegmentNode
    import re as _re

    segments = []
    steps = trace.get("steps", []) or []
    productive_idxs = [r.round_idx for r in rounds_norm if getattr(r, "productive", False)]
    if not productive_idxs:
        return segments

    for chunk_start in range(0, len(productive_idxs), 3):
        chunk = productive_idxs[chunk_start:chunk_start + 3]
        if not chunk:
            continue
        text_parts: List[str] = []
        tools: set = set()
        for idx in chunk:
            if idx >= len(steps):
                continue
            step = steps[idx] or {}
            obs = str(step.get("obs_text") or "")[:300]
            exec_block = step.get("execution") or {}
            if not isinstance(exec_block, dict):
                exec_block = {}
            code = str(exec_block.get("code") or "")
            log = str(exec_block.get("exec_log") or "")[:200]
            text_parts.append(f"obs: {obs}")
            text_parts.append(f"code: {code[:600]}")
            text_parts.append(f"log: {log}")
            for m in _re.finditer(r"controller\.(\w+)\s*\(", code):
                tools.add(m.group(1))
        if not text_parts:
            continue
        segments.append(SegmentNode(
            segment_id=f"{task_id}::r{chunk[0]}-{chunk[-1]}",
            text=" ".join(text_parts),
            tools=tools,
            source_task_id=task_id,
        ))
    return segments


@dataclass
class RoundMetrics:
    """Per-task record for the learn → extract → verify cycle.

    Each task is run twice in a row:
      learn  pass: agent uses whatever skills exist at the moment, writes
                   a trace, and we extract new skills from that trace
      verify pass: re-run the SAME task with the (possibly updated)
                   skill store, no further extraction

    `improved` is True iff verify_success and not learn_success — that's
    the local evidence that newly-extracted skills helped on this task.
    """
    round_idx: int
    epoch: int
    task_id: str
    tier: str

    # learn pass
    learn_success: bool
    learn_duration_s: float
    learn_exit_code: int
    learn_trace_path: Optional[str]
    learn_rounds_recorded: int
    learn_skills_used: int

    # extraction
    new_skills_extracted: int
    productive_rounds: int

    # verify pass (may be skipped if learn already succeeded — we still
    # run verify so we get a paired data point, unless --skip-verify-on-success)
    verify_success: bool
    verify_duration_s: float
    verify_exit_code: int
    verify_trace_path: Optional[str]
    verify_rounds_recorded: int
    verify_skills_used: int
    verify_skipped: bool

    # delta + bookkeeping
    improved: bool                  # verify ok ∧ learn not ok
    regressed: bool                 # learn ok ∧ verify not ok
    skills_total_after: int
    total_duration_s: float
    # legacy compat — keep these so existing analysers don't break
    success: bool                   # = verify_success if verify ran else learn_success
    duration_s: float               # = total_duration_s
    exit_code: int                  # = verify_exit_code if verify ran else learn_exit_code
    trace_path: Optional[str]       # = verify_trace_path or learn_trace_path
    skills_used: int                # = verify_skills_used or learn_skills_used
    skills_total: int               # = skills_total_after
    total_rounds_attempted: int     # = verify_rounds_recorded or learn_rounds_recorded
    # ── paper §3 alignment additions (default = "") ───────────────────────
    relevant_skills: List[str] = field(default_factory=list)
    injected_skills: List[str] = field(default_factory=list)
    credit_events: List[Dict[str, Any]] = field(default_factory=list)
    credit_fallback_used: bool = False
    bundle_cases_created: List[Dict[str, Any]] = field(default_factory=list)
    micro_report: Optional[Dict[str, Any]] = None
    pending_count_after: int = 0
    active_count_after: int = 0
    disabled_count_after: int = 0
    promotions_this_task: List[str] = field(default_factory=list)
    disablements_this_task: List[str] = field(default_factory=list)
    skill_versions_after: List[List[Any]] = field(default_factory=list)


# ── Task loading ─────────────────────────────────────────────────────────────


def load_tasks(category: str, *, split: str = "train") -> List[Dict[str, Any]]:
    from minedojo_code.run.tasks import TRAIN_CATEGORIES, TEST_CATEGORIES

    CATEGORIES = TEST_CATEGORIES if split == "test" else TRAIN_CATEGORIES
    if category not in CATEGORIES:
        print(f"unknown category: {category}. available: {list(CATEGORIES)}")
        sys.exit(1)
    return list(CATEGORIES[category])


# ── Runtime helpers ──────────────────────────────────────────────────────────


def latest_trace_path() -> Optional[Path]:
    if not TRACE_DIR.exists():
        return None
    traces = sorted(TRACE_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)
    return traces[-1] if traces else None


def trace_is_success(trace: Dict[str, Any]) -> bool:
    if trace.get("final_status") == "success":
        return True
    final = str(trace.get("final_answer", "")).lower()
    return "status: success" in final


def run_one_task(
    task_id: str,
    prompt: str,
    rounds: int,
    model: Optional[str],
    *,
    wall_time_s: int = 45,
    api_url: str = "",
    case_dir: Optional[Path] = None,
    breaker: Optional["CircuitBreaker"] = None,
    subprocess_timeout_s: int = 0,
    max_retries: int = 2,
    retry_wait: float = 300.0,
    fast_fail_seconds: float = 10.0,
    case_label: str = "",
    store_path_override: Optional[Path] = None,
    api_key_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Spawn the CodeAct client with retry/circuit-breaker handling,
    and a per-case dir so trace lookups don't pick up stale files.

    If ``store_path_override`` is given, the subprocess sees that path via
    ``SKILL_LOCAL_STORE_JSON`` instead of the global one. This is what lets
    pipeline mode pin verify(N) to the snapshot taken right after learn(N)
    extracted, immune to learn(N+1) writing new skills.

    Returns dict with success / duration / trace_path / attempts.
    """
    if case_dir is None:
        case_dir = ROOT / "agent_traces"          # legacy fallback
        trace_dir = case_dir
        log_dir = ROOT / "dynamic_logs"
        process_log = None
    else:
        trace_dir = case_dir / "agent_traces"
        log_dir = case_dir / "dynamic_logs"
        trace_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        process_log = case_dir / "process.log"

    label = case_label or task_id
    max_attempts = max(1, int(max_retries) + 1)
    # Hard subprocess wall time. Default derived from wall_time_s (in minutes;
    # the dynamic_client agent's per-LLM-round budget) — we give it 1.3× of
    # `wall_time_s * rounds` for soft margin, capped at 90 min so
    # RNG-bound tasks (apple_forest, glass smelt) don't burn 6h on retries.
    if subprocess_timeout_s and subprocess_timeout_s > 0:
        subproc_timeout = int(subprocess_timeout_s)
    else:
        # User policy: round 50 (or args.rounds) is the ONLY hard cap.
        # Subprocess timeout is just a sanity net (e.g. agent infinite-loop in
        # Python that doesn't hit env). Set to 6h — plenty of headroom for any
        # reasonable round budget × per-execute wall-time. Env override still
        # honored for ablations.
        env_override = os.environ.get("EVOLVE_SUBPROCESS_TIMEOUT_SEC", "").strip()
        if env_override.isdigit():
            subproc_timeout = int(env_override)
        else:
            subproc_timeout = 6 * 60 * 60   # 6h sanity net (round 50 caps real work)
    attempts: List[Dict[str, Any]] = []
    success = False
    duration_s = 0.0
    exit_code = -1
    trace_path: Optional[Path] = None

    for attempt in range(1, max_attempts + 1):
        if breaker is not None:
            breaker.wait_if_cooling(label)

        attempt_tag = f"{label} attempt {attempt}/{max_attempts}"
        print(f"\n{'='*70}\n[evolve] {attempt_tag}\n{'='*70}", flush=True)

        cmd = [
            sys.executable,
            str(PACKAGE_ROOT / "client" / "dynamic_client.py"),
            "--task-id", task_id,
            "--task", prompt,
            "--max-rounds", str(rounds),
            "--max-wall-time-s", str(wall_time_s),
        ]
        if api_url:
            cmd.extend(["--api-url", api_url])
        # Always pass per-case dirs so the trace file we read back is the one
        # this attempt produced (not some other concurrent or earlier run).
        if case_dir is not None:
            cmd.extend(["--trace-dir", str(trace_dir), "--log-dir", str(log_dir)])

        env = dict(os.environ)
        pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            str(PROJECT_ROOT) if not pythonpath
            else str(PROJECT_ROOT) + os.pathsep + pythonpath
        )
        env.setdefault("OPENAI_MODEL", "claude-sonnet-4-5")
        env.setdefault("OPENAI_TEMPERATURE", "0")
        env.setdefault("OPENAI_TIMEOUT", "240")
        env.setdefault("OPENAI_MAX_RETRIES", "5")
        env.setdefault("OPENAI_RETRY_INITIAL_DELAY", "2.0")
        env.setdefault("OPENAI_RETRY_MAX_DELAY", "30.0")
        env.setdefault("OPENAI_STREAM", "0")
        env.setdefault("MINEDOJO_API_URL", "http://127.0.0.1:10000")
        env.setdefault("MINEDOJO_API_WAIT_TIMEOUT", "420")
        env.setdefault("MINEDOJO_API_HTTP_TIMEOUT", "90")
        env.setdefault("SKILL_LOCAL_STORE_JSON", str(ROOT / "skills_store.json"))
        env.setdefault("SKILL_EVOLVING_ROOT", str(PACKAGE_ROOT))
        env.setdefault("SKILL_RETRIEVAL_TOP_K", "5")
        if model:
            env["OPENAI_MODEL"] = model
        if api_url:
            env["MINEDOJO_API_URL"] = api_url
        if store_path_override is not None:
            env["SKILL_LOCAL_STORE_JSON"] = str(store_path_override)
        if api_key_override:
            # Vendor-aware injection. Anthropic native keys start with
            # sk-ant- and want the native API + a real model name; the
            # gateway model alias "claude-sonnet-4-6-thinking" doesn't
            # exist on Anthropic native, so we override OPENAI_MODEL too.
            # OPENAI_API_BASE is left intact; AnthropicClient ignores it.
            env["OPENAI_API_KEY"] = api_key_override
            if api_key_override.startswith("sk-ant-"):
                env["OPENAI_MODEL"] = os.environ.get(
                    "ANTHROPIC_MODEL_OVERRIDE", "claude-sonnet-4-5")

        t0 = time.time()
        timed_out = False
        if process_log is not None:
            mode = "w" if attempt == 1 else "a"
            with process_log.open(mode, encoding="utf-8") as out:
                out.write(f"\n[evolve] === attempt {attempt}/{max_attempts} ===\n")
                out.write(f"[evolve] command: {' '.join(cmd)}\n")
                out.flush()
                try:
                    proc = subprocess.run(
                        cmd, cwd=ROOT, env=env,
                        stdout=out, stderr=subprocess.STDOUT,
                        timeout=subproc_timeout,
                    )
                    exit_code = int(proc.returncode)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    exit_code = -1
                    out.write(f"\n[evolve] TIMEOUT after {subproc_timeout//60}min\n")
        else:
            try:
                proc = subprocess.run(cmd, cwd=ROOT, env=env, timeout=subproc_timeout)
                exit_code = int(proc.returncode)
            except subprocess.TimeoutExpired:
                timed_out = True
                exit_code = -1
                print("[evolve] task wall timeout (2h)", flush=True)
        duration_s = round(time.time() - t0, 1)

        # Find the trace this attempt produced
        if case_dir is not None:
            trace_path = latest_file_in(trace_dir, "agent_trace_*.json")
        else:
            trace_path = latest_trace_path()

        attempt_success = False
        rounds_recorded = 0
        if trace_path is not None and exit_code == 0:
            try:
                tr = load_trace(trace_path)
                attempt_success = trace_is_success(tr)
                rounds_recorded = len(tr.get("steps", []))
            except Exception:
                attempt_success = False
        elif trace_path is not None:
            try:
                tr = load_trace(trace_path)
                rounds_recorded = len(tr.get("steps", []))
            except Exception:
                pass

        # "exhausted_rounds": the agent ran ~all the way to --rounds and
        # still didn't win.  This is a legitimate negative result, not a
        # transient error — do NOT retry it.
        exhausted_rounds = (not attempt_success) and rounds_recorded >= max(1, int(rounds * 0.9))

        transient = (not attempt_success) and (not exhausted_rounds) and (
            (process_log is not None and is_transient_failure(
                process_log, exit_code, duration_s, fast_fail_seconds
            )) or (duration_s < fast_fail_seconds and exit_code != 0)
            or timed_out
        )

        attempts.append({
            "attempt": attempt,
            "duration_s": duration_s,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "exhausted_rounds": exhausted_rounds,
            "rounds_recorded": rounds_recorded,
            "transient": transient,
            "success": attempt_success,
        })
        if breaker is not None:
            breaker.record(success=attempt_success, transient=transient)

        status = "SUCCESS" if attempt_success else ("TRANSIENT" if transient else "FAILED")
        print(f"[evolve] {attempt_tag}: {status} in {duration_s}s", flush=True)

        if attempt_success:
            success = True
            break
        if attempt >= max_attempts:
            break
        if transient and retry_wait > 0:
            print(f"[evolve] {attempt_tag}: transient → sleeping {retry_wait:.0f}s", flush=True)
            time.sleep(retry_wait)
        elif not transient:
            break

    return {
        "task_id": task_id,
        "exit_code": exit_code,
        "duration_s": duration_s,
        "success": bool(success),
        "trace_path": str(trace_path) if trace_path else None,
        "attempts": attempts,
    }


def latest_file_in(directory: Path, pattern: str) -> Optional[Path]:
    if not directory.exists():
        return None
    files = sorted(directory.glob(pattern), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


# ── Transient-failure heuristics + circuit breaker ─────────────────────────

_TRANSIENT_LOG_PATTERNS = [
    "HTTP Error 400", "HTTP Error 429", "HTTP Error 5",
    "Connection refused", "Connection reset", "Read timed out",
    "Temporary failure", "rate_limit", "rate limit", "Too Many Requests",
    "无效的令牌", "AuthenticationError: Error code: 401",
    "URLError", "TimeoutError", "Bad Request",
    "env limit reached",   # MineDojo-specific
]


def is_transient_failure(stdout_log: Path, returncode: int, duration_s: float, fast_fail_seconds: float) -> bool:
    if returncode == 0:
        return False
    if duration_s < fast_fail_seconds:
        return True
    if not stdout_log.exists():
        return False
    try:
        with stdout_log.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 16384))
            tail = f.read().decode("utf-8", errors="ignore")
    except Exception:
        return False
    for pat in _TRANSIENT_LOG_PATTERNS:
        if pat in tail:
            return True
    return False


class CircuitBreaker:
    """Pause the whole run when too many consecutive transient failures
    pile up."""

    def __init__(self, threshold: int, cooldown_s: float) -> None:
        import threading
        self.threshold = max(1, int(threshold))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.lock = threading.Lock()
        self.consecutive = 0
        self.cooling_until = 0.0

    def record(self, *, success: bool, transient: bool) -> None:
        with self.lock:
            if success:
                self.consecutive = 0
                return
            self.consecutive += 1
            if self.consecutive >= self.threshold and self.cooldown_s > 0:
                until = time.time() + self.cooldown_s
                if until > self.cooling_until:
                    self.cooling_until = until
                    print(
                        f"[evolve] CIRCUIT BREAK: {self.consecutive} consecutive failures, "
                        f"pausing batch for {self.cooldown_s:.0f}s",
                        flush=True,
                    )
                self.consecutive = 0

    def wait_if_cooling(self, label: str) -> None:
        while True:
            with self.lock:
                remaining = self.cooling_until - time.time()
            if remaining <= 0:
                return
            print(
                f"[evolve] [{label}] cooling, sleeping {min(remaining, 30):.0f}s "
                f"(remaining {remaining:.0f}s)",
                flush=True,
            )
            time.sleep(min(remaining, 30))


# ── Resume support ───────────────────────────────────────────────────────────


def load_existing_summary(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def already_done_keys(summary: Optional[Dict[str, Any]], *, retry_failed: bool = False) -> set:
    """Return the set of (epoch, task_id) tuples to skip on resume.

    By default we skip anything that has *any* recorded round (preserves
    historical behaviour: nothing already on disk gets re-run).  With
    retry_failed=True we only skip success cases — failed/transient
    rounds are eligible for re-execution but the prior success rounds
    are NEVER re-run (we don't want to overwrite a success with a
    transient failure on a flaky network).
    """
    if not summary:
        return set()
    done = set()
    for r in summary.get("rounds", []):
        try:
            key = (int(r["epoch"]), str(r["task_id"]))
        except Exception:
            continue
        if retry_failed and not r.get("success"):
            continue
        done.add(key)
    return done


# ── Main ─────────────────────────────────────────────────────────────────────


def run_train(args: argparse.Namespace) -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks(args.category, split="train")
    if args.filter:
        tasks = [t for t in tasks if args.filter in t["task_id"]]
    if args.start > 0:
        tasks = tasks[args.start:]
    if args.limit > 0:
        tasks = tasks[: args.limit]
    if not tasks:
        print("[evolve] no tasks selected, abort")
        return 1

    experiment_name = args.experiment or f"hisme_minedojo_{args.category}_{args.epochs}ep"
    summary_path = RESULTS_DIR / f"{experiment_name}.json"
    if getattr(args, "store_path", ""):
        os.environ["SKILL_LOCAL_STORE_JSON"] = args.store_path
    store_path = Path(os.environ.get("SKILL_LOCAL_STORE_JSON", str(ROOT / "skills_store.json"))).resolve()

    # Per-experiment cases dir under results/ — keeps each task's trace +
    # process.log isolated so retries / concurrent runs don't pollute each
    # other.
    cases_root = RESULTS_DIR / experiment_name / "cases"
    cases_root.mkdir(parents=True, exist_ok=True)

    # Resume
    prev_summary = load_existing_summary(summary_path)
    done_keys = already_done_keys(prev_summary, retry_failed=args.retry_failed)
    if prev_summary and not args.fresh:
        if args.retry_failed:
            n_total = sum(1 for r in prev_summary.get("rounds", []))
            n_success = len(done_keys)
            print(f"[evolve] resuming from {summary_path} "
                  f"({n_success} success kept, {n_total - n_success} failed will be re-run)")
        else:
            print(f"[evolve] resuming from {summary_path} ({len(done_keys)} rounds already done)")

    store = SkillStore.load(store_path)
    print(f"[evolve] starting | tasks={len(tasks)} epochs={args.epochs} "
          f"rounds/task={args.rounds} model={args.model or '(env)'}")
    print(f"[evolve] store path: {store_path} ({len(store)} skills, "
          f"{len(store.workflow_records)} workflows)")
    print(f"[evolve] summary path: {summary_path}")
    print(f"[evolve] cases dir  : {cases_root}")
    print(f"[evolve] retry      : max_retries={args.max_retries} "
          f"retry_wait={args.retry_wait}s fast_fail<{args.fast_fail_seconds}s "
          f"breaker={args.breaker_threshold}@{args.breaker_cooldown}s")

    # paper §3 alignment state (paper §3.1.1 M / §3.1.3 W).
    # M is rebuilt from prev_summary if present so resume keeps feedback rules.
    extractor_feedback = ExtractorFeedbackRules.from_dict(
        (prev_summary or {}).get("extractor_feedback") or {}
    )
    macro_window = MaintenanceWindow(window_idx=0)
    if prev_summary:
        macro_window.window_idx = int(
            (prev_summary.get("macro_windows") or [{"window_idx": -1}])[-1].get("window_idx", -1)
        ) + 1
    macro_step = max(1, int(os.environ.get("EVOLVE_MACRO_STEP", "10")))
    print(f"[evolve] paper §3   : K_macro={macro_step} "
          f"(M revoked={len(extractor_feedback.recently_revoked)} "
          f"disabled={len(extractor_feedback.recently_disabled)})")

    # paper §3.1.2 G — Heterogeneous Overlap Graph. Trace segments + active
    # + pending skill nodes, with lexical/embedding/tool edges. Drives the
    # clique-based refactor in macro_maintenance (paper §3.1.8).
    from minedojo_code.skill_evolving.overlap_graph import OverlapGraph, SegmentNode  # noqa: E402
    overlap_graph = OverlapGraph()
    print(f"[evolve] paper §3.1.2: G initialized (heterogeneous overlap graph)")

    # paper §3.1.5 clique refactoring (Tier-B). Off by default so the v2
    # experiment is unaffected; opt-in via EVOLVE_REFACTOR_ENABLED=1.
    refactor_hook = None
    if os.environ.get("EVOLVE_REFACTOR_ENABLED", "").strip().lower() in (
        "1", "true", "yes", "on",
    ):
        try:
            from minedojo_code.skill_evolving.refactor import build_clique_refactor_hook
            from minedojo_code.client.llm_sdk import build_llm_client
            _refactor_threshold = float(
                os.environ.get("EVOLVE_REFACTOR_THRESHOLD", "0.78"))
            _refactor_max_cluster = int(
                os.environ.get("EVOLVE_REFACTOR_MAX_CLUSTER", "5"))
            # Use build_llm_client so sk-ant- keys auto-route to AnthropicClient.
            _refactor_llm = build_llm_client(
                model=os.environ.get("OPENAI_MODEL", "claude-sonnet-4-6"),
                base_url=os.environ.get("OPENAI_API_BASE", ""),
                api_key=os.environ.get("OPENAI_API_KEY", ""),
                temperature=0.0,
                timeout=int(os.environ.get("OPENAI_TIMEOUT", "240")),
            )
            refactor_hook = build_clique_refactor_hook(
                llm_client=_refactor_llm,
                threshold=_refactor_threshold,
                max_cluster_size=_refactor_max_cluster,
            )
            print(f"[evolve] refactor   : ENABLED "
                  f"(threshold={_refactor_threshold}, "
                  f"max_cluster={_refactor_max_cluster})")
        except Exception as _exc:
            print(f"[evolve] refactor   : init FAILED: {_exc}; "
                  "macro will run without refactor")
            refactor_hook = None
    else:
        print("[evolve] refactor   : disabled "
              "(set EVOLVE_REFACTOR_ENABLED=1 to enable)")

    # paper §3.1.8 ``Trl()`` — LLM-based extractor rule updater. Optional,
    # opt-in via EVOLVE_TRL_LLM_ENABLED=1. We reuse the refactor LLM client
    # if available (same gateway / Anthropic key); otherwise build a fresh
    # one. Keeps token cost bounded by the macro step.
    trl_llm_client = None
    if os.environ.get("EVOLVE_TRL_LLM_ENABLED", "").strip().lower() in (
        "1", "true", "yes", "on",
    ):
        try:
            if refactor_hook is not None and "_refactor_llm" in dir():
                trl_llm_client = _refactor_llm  # type: ignore[name-defined]
            else:
                from minedojo_code.client.llm_sdk import build_llm_client
                trl_llm_client = build_llm_client(
                    model=os.environ.get("EVOLVE_TRL_MODEL")
                          or os.environ.get("OPENAI_MODEL", "claude-sonnet-4-6"),
                    base_url=os.environ.get("OPENAI_API_BASE", ""),
                    api_key=os.environ.get("OPENAI_API_KEY", ""),
                    temperature=0.0,
                    timeout=int(os.environ.get("OPENAI_TIMEOUT", "240")),
                )
            print(f"[evolve] TRL (M)    : LLM ENABLED "
                  f"(max_rules={os.environ.get('EVOLVE_TRL_MAX_RULES', '5')})")
        except Exception as _exc:
            print(f"[evolve] TRL (M)    : init FAILED: {_exc}; "
                  "falling back to statistical M")
            trl_llm_client = None
    else:
        print("[evolve] TRL (M)    : statistical only "
              "(set EVOLVE_TRL_LLM_ENABLED=1 to enable LLM Trl())")

    breaker = CircuitBreaker(args.breaker_threshold, args.breaker_cooldown)

    # Build the schedule.  Curated terrain ships tasks pre-ordered easy →
    # hard via `tier`, so the natural curriculum (`--no-shuffle`) lets the
    # agent build up basic skills on T1 before hitting T5 stress tasks.
    # Shuffle is opt-in via --shuffle (or by setting --shuffle-seed != 0
    # with --shuffle).
    epoch_orders: List[List[Dict[str, Any]]] = []
    for ep in range(args.epochs):
        order = list(tasks)
        if args.shuffle:
            random.Random(args.shuffle_seed + ep).shuffle(order)
        epoch_orders.append(order)

    if args.dry_run:
        print("\n[evolve] DRY RUN — would run:")
        idx = 0
        for ep, order in enumerate(epoch_orders):
            for t in order:
                tag = "(skip-done)" if (ep, t["task_id"]) in done_keys else ""
                print(f"  ep{ep} #{idx:03d} [{t.get('tier','?')}] {t['task_id']} {tag}")
                idx += 1
        return 0

    # Live summary, append-only on rounds
    summary: Dict[str, Any] = prev_summary or {
        "experiment_name": experiment_name,
        "category": args.category,
        "task_split": "train",
        "epochs": args.epochs,
        "n_tasks": len(tasks),
        "rounds": [],
        "macro_windows": [],
        "extractor_feedback": extractor_feedback.to_dict(),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    summary.setdefault("macro_windows", [])
    summary.setdefault("extractor_feedback", extractor_feedback.to_dict())
    if args.fresh:
        summary["rounds"] = []
        summary["macro_windows"] = []
        summary["extractor_feedback"] = extractor_feedback.to_dict()
        done_keys = set()

    round_idx = len(summary["rounds"])

    # ── pipeline state ──────────────────────────────────────────────────
    # In pipeline mode we overlap learn(N+1) with verify(N).  We don't
    # touch the API except for the existing run_one_task signature; we
    # just use a 2-slot ThreadPoolExecutor and pin verify(N) to a frozen
    # snapshot of the store (so learn(N+1) writing new skills does NOT
    # leak into verify(N)).
    from concurrent.futures import ThreadPoolExecutor
    pool: Optional[ThreadPoolExecutor] = None
    if args.pipeline:
        pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="evolve-pipe")
    snapshots_root = cases_root / "_store_snapshots"
    snapshots_root.mkdir(parents=True, exist_ok=True)

    def _take_store_snapshot(tag: str) -> Path:
        """Atomically copy current main store -> a per-task frozen file
        that the verify subprocess will read.  Verify is immune to any
        further main-store mutations after this snapshot is taken."""
        snap_path = snapshots_root / f"{tag}.json"
        # store.save uses a tmp+rename internally; just call save() to
        # serialise current in-memory state, then copy the bytes.
        store.save(store_path)  # ensure main store is up to date
        snap_path.write_bytes(store_path.read_bytes())
        return snap_path

    def _record_round(
        ep: int,
        round_idx_local: int,
        t: Dict[str, Any],
        case_root: Path,
        learn_result: Dict[str, Any],
        new_skills: List[Any],
        n_productive: int,
        learn_skills_used: int,
        learn_rounds_recorded: int,
        verify_result: Dict[str, Any],
        verify_skipped: bool,
        elapsed_s: float,
    ) -> None:
        verify_rounds_recorded = 0
        verify_skills_used = 0
        verify_trace_obj: Optional[Dict[str, Any]] = None
        if (not verify_skipped) and verify_result.get("trace_path"):
            try:
                verify_trace_obj = load_trace(Path(verify_result["trace_path"]))
                verify_rounds_recorded = len(verify_trace_obj.get("steps", []))
                seen_v: set = set()
                for step in verify_trace_obj.get("steps", []) or []:
                    for s in step.get("retrieved_skills", []) or []:
                        seen_v.add(s)
                verify_skills_used = len(seen_v)
            except Exception:
                pass

        improved = (not learn_result["success"]) and verify_result["success"]
        regressed = learn_result["success"] and (not verify_skipped) and (not verify_result["success"])

        # ── paper §3 alignment: credit + bundle + micro ───────────────────
        # We use the **verify trace** for credit (it reflects actual reuse of
        # the post-extract store). When verify is skipped, we use the learn
        # trace and fall back to verify_success = learn_success.
        learn_trace_obj: Optional[Dict[str, Any]] = None
        if learn_result.get("trace_path"):
            try:
                learn_trace_obj = load_trace(Path(learn_result["trace_path"]))
            except Exception:
                pass

        credit_trace = verify_trace_obj if verify_trace_obj is not None else learn_trace_obj
        verify_success_for_credit = (
            bool(verify_result["success"])
            if not verify_skipped
            else bool(learn_result["success"])
        )
        relevant_skills = retrieved_or_used_skills(credit_trace) if credit_trace else []

        # paper §3.1.5 Algo 3: Credit Assigner
        try:
            credit_report = assign_credit(
                task=t,
                learn_trace=learn_trace_obj or {},
                verify_trace=verify_trace_obj,
                verify_success=verify_success_for_credit,
                relevant_skills=relevant_skills,
                store=store,
            )
        except Exception as exc:
            print(f"[evolve]   credit failed: {exc}")
            credit_report = None

        # Update reuse counters from verify trace (paper §3.1.5)
        used_in_task: set = set()
        if credit_trace:
            for step in credit_trace.get("steps", []) or []:
                for n in step.get("retrieved_skills", []) or []:
                    used_in_task.add(n)
        for name in used_in_task:
            store.credit_increment(
                name,
                helpful=verify_success_for_credit,
                round_idx=round_idx_local,
            )

        # paper §3.1.5 Algo 3 lower half: build bundle cases
        bundle_cases_appended: Dict[str, List[str]] = {}
        bundle_case_summaries: List[Dict[str, Any]] = []
        if credit_report is not None and credit_trace is not None:
            try:
                cases = build_focused_bundle_cases(
                    credit=credit_report, learn_trace=credit_trace
                )
                bundle_cases_appended = append_cases_to_store(store, cases)
                for c in cases:
                    bundle_case_summaries.append({
                        "case_id": c.case_id,
                        "polarity": c.polarity,
                        "skill_name": c.fragment.get("skill_name"),
                        "reason": c.reason[:160],
                    })
            except Exception as exc:
                print(f"[evolve]   bundle case build failed: {exc}")

        # paper §3.1.6 Algo 4: Micro Maintenance
        micro_report: Optional[Dict[str, Any]] = None
        promotions: List[str] = []
        disablements: List[str] = []
        if credit_report is not None:
            try:
                micro_report = run_micro_maintenance(
                    store=store,
                    task=t,
                    credit=credit_report,
                    credit_cases_appended=bundle_cases_appended,
                    relevant_skill_names=relevant_skills,
                    round_idx=round_idx_local,
                )
                promotions = list(micro_report.get("promotions_this_call") or [])
                disablements = list(micro_report.get("disablements_this_call") or [])
            except Exception as exc:
                print(f"[evolve]   micro maintenance failed: {exc}")

        # Add this task to the macro window for later (Algo 5).
        if credit_report is not None:
            macro_window.add_task(
                task_id=str(t.get("task_id") or ""),
                credit_events=credit_report.skill_events,
                round_idx=round_idx_local,
            )

        if verify_skipped:
            final_success = bool(learn_result["success"])
            final_exit = int(learn_result["exit_code"])
            final_trace = learn_result.get("trace_path")
            final_skills_used = learn_skills_used
            final_rounds_recorded = learn_rounds_recorded
        else:
            final_success = bool(verify_result["success"])
            final_exit = int(verify_result["exit_code"])
            final_trace = verify_result.get("trace_path")
            final_skills_used = verify_skills_used
            final_rounds_recorded = verify_rounds_recorded

        # injected = first-time-injected names across the credit trace
        injected_set: set = set()
        if credit_trace:
            for step in credit_trace.get("steps", []) or []:
                for n in step.get("step_injected_skills", []) or []:
                    injected_set.add(n)

        rm = RoundMetrics(
            round_idx=round_idx_local,
            epoch=ep,
            task_id=t["task_id"],
            tier=str(t.get("tier", "")),
            learn_success=bool(learn_result["success"]),
            learn_duration_s=round(float(learn_result["duration_s"]), 1),
            learn_exit_code=int(learn_result["exit_code"]),
            learn_trace_path=learn_result.get("trace_path"),
            learn_rounds_recorded=learn_rounds_recorded,
            learn_skills_used=learn_skills_used,
            new_skills_extracted=len(new_skills),
            productive_rounds=n_productive,
            verify_success=bool(verify_result["success"]),
            verify_duration_s=round(float(verify_result["duration_s"]), 1),
            verify_exit_code=int(verify_result["exit_code"]),
            verify_trace_path=verify_result.get("trace_path"),
            verify_rounds_recorded=verify_rounds_recorded,
            verify_skills_used=verify_skills_used,
            verify_skipped=verify_skipped,
            improved=improved,
            regressed=regressed,
            skills_total_after=len(store),
            total_duration_s=round(elapsed_s, 1),
            success=final_success,
            duration_s=round(elapsed_s, 1),
            exit_code=final_exit,
            trace_path=final_trace,
            skills_used=final_skills_used,
            skills_total=len(store),
            total_rounds_attempted=final_rounds_recorded,
            # paper §3 alignment fields
            relevant_skills=list(relevant_skills),
            injected_skills=sorted(injected_set),
            credit_events=(
                [ev.as_dict() for ev in credit_report.skill_events]
                if credit_report else []
            ),
            credit_fallback_used=bool(credit_report.fallback_used) if credit_report else False,
            bundle_cases_created=bundle_case_summaries,
            micro_report=micro_report,
            pending_count_after=len(store.pending_skills()),
            active_count_after=len(store.active_skills()),
            disabled_count_after=len(store.disabled_skills()),
            promotions_this_task=promotions,
            disablements_this_task=disablements,
            skill_versions_after=[[sk.name, sk.version, sk.status] for sk in store.skills],
        )
        summary["rounds"].append(asdict(rm))
        store.save(store_path)

        # paper §3.1.8 Algo 5: macro maintenance every K_macro tasks
        completed = len(summary["rounds"])
        if completed > 0 and completed % macro_step == 0:
            try:
                macro_report = run_macro_maintenance(
                    store=store,
                    window=macro_window,
                    extractor_feedback=extractor_feedback,
                    refactor_hook=refactor_hook,
                    overlap_graph=overlap_graph,
                    trl_llm_client=trl_llm_client,
                )
                summary["macro_windows"].append(macro_report)
                summary["extractor_feedback"] = extractor_feedback.to_dict()
                store.save(store_path)
                print(f"[evolve]   ⟲ macro #{macro_window.window_idx}: "
                      f"disabled={macro_report.get('credit_filter_disabled')} "
                      f"revoked={macro_report.get('pending_revoked')} "
                      f"promoted={macro_report.get('promoted_pending')} "
                      f"refactor={len(macro_report.get('refactor_attempts') or [])} "
                      f"G={macro_report.get('graph_stats')}")
                macro_window.clear()
                macro_window.window_idx += 1
            except Exception as exc:
                print(f"[evolve]   macro maintenance failed: {exc}")

        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tag = "IMPROVED" if improved else ("REGRESSED" if regressed else
              ("SUCCESS" if final_success else "FAIL"))
        print(f"[evolve]   ✓ recorded round_idx={rm.round_idx}  "
              f"learn={rm.learn_success} → verify={rm.verify_success}  "
              f"[{tag}]  +skills={rm.new_skills_extracted}  store={rm.skills_total}")

    # holds the in-flight verify (only used in pipeline mode)
    pending_verify: Optional[Dict[str, Any]] = None

    for ep, order in enumerate(epoch_orders):
        for t in order:
            key = (ep, t["task_id"])
            if key in done_keys:
                continue

            t0 = time.time()
            print(f"\n[evolve] [ep{ep}][{round_idx + 1}] "
                  f"[{t.get('tier','?')}] {t['task_id']}  — learn → extract → verify"
                  + ("  (pipelined)" if args.pipeline else ""))

            # per-task case dir under results/<experiment>/cases/
            safe_tid = re.sub(r"[^A-Za-z0-9_.-]+", "_", t["task_id"]).strip("._")
            case_root = cases_root / f"ep{ep:02d}_{round_idx:03d}_{safe_tid}"

            # ── PASS 1: learn ────────────────────────────────────────────
            learn_dir = case_root / "learn"
            print(f"[evolve]   pass 1/2: learn  ({len(store)} skills available)"
                  + ("  [in parallel with previous verify]" if (args.pipeline and pending_verify) else ""))

            if args.pipeline and pool is not None:
                # Launch learn(N) in a worker; we will join verify(N-1) below
                # while learn(N) is still running.
                learn_future = pool.submit(
                    run_one_task,
                    task_id=t["task_id"],
                    prompt=t["prompt"],
                    rounds=args.rounds,
                    model=args.model or None,
                    wall_time_s=args.wall_time,
                    api_url=args.api_url,
                    case_dir=learn_dir,
                    breaker=breaker,
                    max_retries=args.max_retries,
                    retry_wait=args.retry_wait,
                    fast_fail_seconds=args.fast_fail_seconds,
                    case_label=f"ep{ep}/{round_idx + 1}/learn",
                    # learn ALWAYS reads the live main store (it should see
                    # the latest skills extracted from earlier tasks).
                    store_path_override=None,
                )

                # If a previous verify is in flight, finish + record it now.
                # Verify is reading a frozen snapshot, so any extraction
                # we do here from learn(N) won't reach it.
                if pending_verify is not None:
                    pv = pending_verify
                    pending_verify = None
                    pv_result = pv["future"].result()
                    _record_round(
                        ep=pv["ep"],
                        round_idx_local=pv["round_idx"],
                        t=pv["task"],
                        case_root=pv["case_root"],
                        learn_result=pv["learn_result"],
                        new_skills=pv["new_skills"],
                        n_productive=pv["n_productive"],
                        learn_skills_used=pv["learn_skills_used"],
                        learn_rounds_recorded=pv["learn_rounds_recorded"],
                        verify_result=pv_result,
                        verify_skipped=False,
                        elapsed_s=time.time() - pv["t0"],
                    )

                # Now wait for learn(N) to finish (it may have finished
                # already, or still be running).
                learn_result = learn_future.result()
            else:
                learn_result = run_one_task(
                    task_id=t["task_id"],
                    prompt=t["prompt"],
                    rounds=args.rounds,
                    model=args.model or None,
                    wall_time_s=args.wall_time,
                    api_url=args.api_url,
                    case_dir=learn_dir,
                    breaker=breaker,
                    max_retries=args.max_retries,
                    retry_wait=args.retry_wait,
                    fast_fail_seconds=args.fast_fail_seconds,
                    case_label=f"ep{ep}/{round_idx + 1}/learn",
                )

            # ── extract from learn trace ─────────────────────────────────
            new_skills: List[Any] = []
            n_productive = 0
            n_total = 0
            learn_skills_used = 0
            learn_rounds_recorded = 0
            if learn_result["trace_path"]:
                try:
                    trace = load_trace(Path(learn_result["trace_path"]))
                    learn_rounds_recorded = len(trace.get("steps", []))
                    rounds_norm = normalize_rounds(trace)
                    n_total = len(rounds_norm)
                    n_productive = len(productive_round_ids(rounds_norm))
                    # paper §3.1.7: new skills enter as `pending`. paper §3.1.1
                    # M is fed into the extractor's system prompt.
                    new_skills, _record = extract_skills_into_store(
                        trace, store,
                        segment_size=args.segment_size,
                        max_segments=args.max_segments,
                        only_productive=True,
                        as_pending=True,
                        current_round=round_idx,
                        extractor_feedback_rules=extractor_feedback,
                    )
                    # Build initial bundles for newly-extracted skills.
                    for new_sk in new_skills:
                        if new_sk.bundle is None or new_sk.bundle.total_count() == 0:
                            new_sk.bundle = build_initial_bundle(new_sk, source_trace=trace)
                    seen: set = set()
                    for step in trace.get("steps", []) or []:
                        for s in step.get("retrieved_skills", []) or []:
                            seen.add(s)
                    learn_skills_used = len(seen)
                    # paper §3.1.2 / Algo 1 line 181-182: extract trace segments
                    # and feed them + active+pending skills into G.
                    try:
                        segments = _build_trace_segments(
                            trace=trace,
                            rounds_norm=rounds_norm,
                            task_id=task["task_id"],
                            current_round=round_idx,
                        )
                        graph_report = overlap_graph.incremental_update(
                            trace_segments=segments,
                            active_skills=store.active_skills(),
                            pending_skills=store.pending_skills(),
                            current_round=round_idx,
                        )
                        if graph_report.get("added_segments") or graph_report.get("added_skills"):
                            print(
                                f"[evolve] G updated: +{graph_report['added_segments']} segments "
                                f"+{graph_report['added_skills']} skills "
                                f"+{graph_report['edges_added']} edges "
                                f"(stats={overlap_graph.stats()})",
                                flush=True,
                            )
                    except Exception as exc:
                        print(f"[evolve] G incremental_update failed: {exc}")
                except Exception as exc:
                    print(f"[evolve] extract failed: {exc}")

            # Lazy-update: rollback any broken stale skills
            try:
                stale_results = test_stale_skills(store)
                for sr in stale_results:
                    if not sr.passed:
                        print(f"  stale '{sr.skill_name}' rolled back: {sr.error[:120]}")
            except Exception as exc:
                print(f"[evolve] stale check error: {exc}")

            store.save(store_path)
            print(f"[evolve]   learn={learn_result['success']}  "
                  f"+skills={len(new_skills)}  store={len(store)}")

            # ── PASS 2: verify ───────────────────────────────────────────
            verify_skipped = False
            verify_result: Dict[str, Any] = {
                "success": False, "duration_s": 0.0, "exit_code": -1,
                "trace_path": None, "attempts": [],
            }

            if args.skip_verify_on_success and learn_result["success"]:
                verify_skipped = True
                print(f"[evolve]   pass 2/2: verify SKIPPED (learn already succeeded)")
                _record_round(
                    ep=ep,
                    round_idx_local=round_idx,
                    t=t,
                    case_root=case_root,
                    learn_result=learn_result,
                    new_skills=new_skills,
                    n_productive=n_productive,
                    learn_skills_used=learn_skills_used,
                    learn_rounds_recorded=learn_rounds_recorded,
                    verify_result=verify_result,
                    verify_skipped=True,
                    elapsed_s=time.time() - t0,
                )
                round_idx += 1
                continue

            verify_dir = case_root / "verify"

            if args.pipeline and pool is not None:
                # Snapshot store NOW — verify reads this frozen file, so
                # whatever learn(N+1) extracts later won't change it.
                snap_tag = f"ep{ep:02d}_{round_idx:03d}_{safe_tid}_postlearn"
                snap_path = _take_store_snapshot(snap_tag)
                print(f"[evolve]   pass 2/2: verify QUEUED ({len(store)} skills "
                      f"frozen at {snap_path.name}) — will overlap with next learn")

                v_future = pool.submit(
                    run_one_task,
                    task_id=t["task_id"],
                    prompt=t["prompt"],
                    rounds=args.rounds,
                    model=args.model or None,
                    wall_time_s=args.wall_time,
                    api_url=args.api_url,
                    case_dir=verify_dir,
                    breaker=breaker,
                    max_retries=args.max_retries,
                    retry_wait=args.retry_wait,
                    fast_fail_seconds=args.fast_fail_seconds,
                    case_label=f"ep{ep}/{round_idx + 1}/verify",
                    store_path_override=snap_path,    # ← pinned to snapshot
                )
                pending_verify = {
                    "future": v_future,
                    "ep": ep,
                    "round_idx": round_idx,
                    "task": t,
                    "case_root": case_root,
                    "learn_result": learn_result,
                    "new_skills": new_skills,
                    "n_productive": n_productive,
                    "learn_skills_used": learn_skills_used,
                    "learn_rounds_recorded": learn_rounds_recorded,
                    "snap_path": snap_path,
                    "t0": t0,
                }
                round_idx += 1
                # don't record yet; we'll record when this verify drains
                continue

            # ── non-pipeline path: synchronous verify ───────────────────
            print(f"[evolve]   pass 2/2: verify ({len(store)} skills available)")
            verify_result = run_one_task(
                task_id=t["task_id"],
                prompt=t["prompt"],
                rounds=args.rounds,
                model=args.model or None,
                wall_time_s=args.wall_time,
                api_url=args.api_url,
                case_dir=verify_dir,
                breaker=breaker,
                max_retries=args.max_retries,
                retry_wait=args.retry_wait,
                fast_fail_seconds=args.fast_fail_seconds,
                case_label=f"ep{ep}/{round_idx + 1}/verify",
            )
            _record_round(
                ep=ep,
                round_idx_local=round_idx,
                t=t,
                case_root=case_root,
                learn_result=learn_result,
                new_skills=new_skills,
                n_productive=n_productive,
                learn_skills_used=learn_skills_used,
                learn_rounds_recorded=learn_rounds_recorded,
                verify_result=verify_result,
                verify_skipped=False,
                elapsed_s=time.time() - t0,
            )
            round_idx += 1

    # Drain any in-flight verify after the main loop finishes
    if pending_verify is not None:
        pv = pending_verify
        pending_verify = None
        print(f"\n[evolve]   draining final pending verify "
              f"(round_idx={pv['round_idx']}, task={pv['task']['task_id']}) ...")
        pv_result = pv["future"].result()
        _record_round(
            ep=pv["ep"],
            round_idx_local=pv["round_idx"],
            t=pv["task"],
            case_root=pv["case_root"],
            learn_result=pv["learn_result"],
            new_skills=pv["new_skills"],
            n_productive=pv["n_productive"],
            learn_skills_used=pv["learn_skills_used"],
            learn_rounds_recorded=pv["learn_rounds_recorded"],
            verify_result=pv_result,
            verify_skipped=False,
            elapsed_s=time.time() - pv["t0"],
        )

    if pool is not None:
        pool.shutdown(wait=True)

    # paper §3.1.3: "if W is not empty: MacroMaintenance(S, G, W, M)"
    if not macro_window.is_empty():
        try:
            macro_report = run_macro_maintenance(
                store=store,
                window=macro_window,
                extractor_feedback=extractor_feedback,
                refactor_hook=refactor_hook,
                overlap_graph=overlap_graph,
                trl_llm_client=trl_llm_client,
            )
            summary["macro_windows"].append(macro_report)
            summary["extractor_feedback"] = extractor_feedback.to_dict()
            store.save(store_path)
            print(f"[evolve]   ⟲ final macro: "
                  f"disabled={macro_report.get('credit_filter_disabled')} "
                  f"revoked={macro_report.get('pending_revoked')} "
                  f"promoted={macro_report.get('promoted_pending')}")
            macro_window.clear()
        except Exception as exc:
            print(f"[evolve]   final macro maintenance failed: {exc}")

    summary["extractor_feedback"] = extractor_feedback.to_dict()
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Final aggregate stats
    total = len(summary["rounds"])
    rounds_data = summary["rounds"]
    learn_succ = sum(1 for r in rounds_data if r.get("learn_success"))
    verify_succ = sum(1 for r in rounds_data if r.get("verify_success"))
    improved = sum(1 for r in rounds_data if r.get("improved"))
    regressed = sum(1 for r in rounds_data if r.get("regressed"))
    verify_skipped = sum(1 for r in rounds_data if r.get("verify_skipped"))
    summary["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary["learn_success_rate"] = learn_succ / total if total else 0.0
    summary["verify_success_rate"] = verify_succ / total if total else 0.0
    summary["improved_count"] = improved
    summary["regressed_count"] = regressed
    summary["verify_skipped_count"] = verify_skipped
    summary["success_rate"] = (verify_succ + sum(
        1 for r in rounds_data if r.get("verify_skipped") and r.get("learn_success")
    )) / total if total else 0.0
    summary["avg_duration_s"] = (
        sum(r.get("total_duration_s", r.get("duration_s", 0)) for r in rounds_data) / total
        if total else 0.0
    )
    summary["skills_evolved"] = len(store)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── paper §3.1.9: Held-Out Evaluation (optional) ────────────────────
    if args.test_category:
        try:
            run_held_out_eval(
                args=args,
                store=store,
                store_path=store_path,
                cases_root=cases_root,
                summary=summary,
                summary_path=summary_path,
                breaker=breaker,
            )
        except Exception as exc:
            print(f"[evolve] held-out eval failed: {exc}")

    print("\n" + "=" * 70)
    print(f"[evolve] DONE  experiment={experiment_name}")
    print(f"  rounds total       : {total}")
    print(f"  learn  success rate: {summary['learn_success_rate']:.1%}  ({learn_succ}/{total})")
    print(f"  verify success rate: {summary['verify_success_rate']:.1%}  ({verify_succ}/{total - verify_skipped} ran)")
    print(f"  improved (verify ok ∧ learn fail): {improved}")
    print(f"  regressed (learn ok ∧ verify fail): {regressed}")
    print(f"  verify skipped (learn already ok) : {verify_skipped}")
    print(f"  avg duration / task: {summary['avg_duration_s']:.1f}s")
    print(f"  skills now         : {len(store)}  (workflows={len(store.workflow_records)})")
    print(f"  summary            : {summary_path}")
    print(f"  store              : {store_path}")
    if args.test_category and "test_results" in summary:
        tr = summary["test_results"]
        print(f"  held-out test      : {tr.get('success_rate', 0):.1%} "
              f"({tr.get('n_success', 0)}/{tr.get('n_tasks', 0)}) "
              f"category={tr.get('category')}")
    return 0


# ── Held-Out Evaluation (paper §3.1.9) ──────────────────────────────────────


def run_held_out_eval(
    *,
    args: argparse.Namespace,
    store: SkillStore,
    store_path: Path,
    cases_root: Path,
    summary: Dict[str, Any],
    summary_path: Path,
    breaker: "CircuitBreaker",
) -> None:
    """paper §3.1.9 Held-Out Evaluation.

    After training/evolve completes:
      1. freeze the current store to a snapshot file
      2. iterate the held-out task set
      3. for each task, run the CodeAct client once with the frozen store as
         SKILL_LOCAL_STORE_JSON — verify-style behavior, no learn pass,
         no extraction, no credit assignment, no micro/macro maintenance,
         no reuse-counter increments
      4. write per-task results into summary["test_results"]

    Why a snapshot? Even though we don't call store.save in the test loop,
    pinning the subprocess to a frozen file (a) makes the test reproducible
    if you re-run later, and (b) documents exactly which skills were used.
    """
    test_tasks = load_tasks(args.test_category, split="test")
    if args.test_filter:
        test_tasks = [t for t in test_tasks if args.test_filter in t["task_id"]]
    if args.test_limit > 0:
        test_tasks = test_tasks[: args.test_limit]
    if not test_tasks:
        print(f"[evolve] held-out eval: no tasks selected for category="
              f"{args.test_category!r} (filter={args.test_filter!r})")
        return

    # Freeze store
    store.save(store_path)
    test_root = cases_root.parent / "test"
    test_root.mkdir(parents=True, exist_ok=True)
    frozen_snap = test_root / "store_frozen.json"
    frozen_snap.write_bytes(store_path.read_bytes())
    print(f"\n[evolve] ── HELD-OUT EVAL ─────────────────────────────────────")
    print(f"[evolve]   category : {args.test_category}")
    print(f"[evolve]   tasks    : {len(test_tasks)}")
    print(f"[evolve]   frozen   : {frozen_snap}")
    print(f"[evolve]   skills   : {len(store)} ({len(store.active_skills())} active)")

    test_rounds_per_task = int(args.test_rounds or args.rounds)
    summary.setdefault("test_results", {
        "category": args.test_category,
        "frozen_store_path": str(frozen_snap),
        "n_tasks": len(test_tasks),
        "rounds_per_task": test_rounds_per_task,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rounds": [],
    })
    test_results = summary["test_results"]
    test_results["rounds"] = []   # always re-run held-out fresh

    for idx, t in enumerate(test_tasks):
        safe_tid = re.sub(r"[^A-Za-z0-9_.-]+", "_", t["task_id"]).strip("._")
        case_dir = test_root / f"{idx:03d}_{safe_tid}"
        print(f"\n[evolve] [test {idx + 1}/{len(test_tasks)}] "
              f"[{t.get('tier','?')}] {t['task_id']}")

        t0 = time.time()
        result = run_one_task(
            task_id=t["task_id"],
            prompt=t["prompt"],
            rounds=test_rounds_per_task,
            model=args.model or None,
            wall_time_s=args.wall_time,
            api_url=args.api_url,
            case_dir=case_dir,
            breaker=breaker,
            max_retries=args.max_retries,
            retry_wait=args.retry_wait,
            fast_fail_seconds=args.fast_fail_seconds,
            case_label=f"test/{idx + 1}",
            store_path_override=frozen_snap,   # ← eval against frozen store
        )
        elapsed_s = time.time() - t0

        # paper §3.1.9: eval-only — DO NOT extract, credit, mutate counters,
        # or run micro/macro. Just record the test outcome.
        rounds_recorded = 0
        skills_used = 0
        if result.get("trace_path"):
            try:
                tr = load_trace(Path(result["trace_path"]))
                rounds_recorded = len(tr.get("steps", []))
                seen: set = set()
                for step in tr.get("steps", []) or []:
                    for s in step.get("retrieved_skills", []) or []:
                        seen.add(s)
                skills_used = len(seen)
            except Exception:
                pass

        test_results["rounds"].append({
            "test_idx": idx,
            "task_id": t["task_id"],
            "tier": str(t.get("tier", "")),
            "success": bool(result["success"]),
            "exit_code": int(result["exit_code"]),
            "duration_s": round(elapsed_s, 1),
            "rounds_recorded": rounds_recorded,
            "skills_used": skills_used,
            "trace_path": result.get("trace_path"),
        })
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[evolve]   ✓ test#{idx} {result['success']} in {elapsed_s:.1f}s "
              f"(skills_used={skills_used}, rounds={rounds_recorded})")

    n = len(test_results["rounds"])
    n_succ = sum(1 for r in test_results["rounds"] if r["success"])
    test_results["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    test_results["success_rate"] = (n_succ / n) if n else 0.0
    test_results["n_success"] = n_succ
    test_results["avg_duration_s"] = (
        sum(r["duration_s"] for r in test_results["rounds"]) / n if n else 0.0
    )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n[evolve] HELD-OUT EVAL DONE  category={args.test_category}")
    print(f"[evolve]   success rate : {test_results['success_rate']:.1%} ({n_succ}/{n})")
    print(f"[evolve]   avg duration : {test_results['avg_duration_s']:.1f}s")
    print(f"[evolve]   summary      : {summary_path}")


# ── CLI ──────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HiSME MineDojo training loop")
    p.add_argument("--category", default="all", help="all | harvest | techtree")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--shuffle", action="store_true",
                   help="shuffle task order each epoch (default: keep curated tier-ordered "
                        "easy→hard order so basic skills get learned first)")
    p.add_argument("--shuffle-seed", type=int, default=0,
                   help="seed for --shuffle (each epoch uses seed+epoch_idx)")
    p.add_argument("--rounds", type=int, default=50, help="dynamic_client max rounds per task")
    p.add_argument("--wall-time", type=int, default=45, help="server wall-time per execute")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--filter", default="")
    p.add_argument("--model", default="")
    p.add_argument("--experiment", default="", help="output name")
    p.add_argument("--store-path", default="",
                   help="Path to the JSON skill store (default: minedojo_code/run/skills_store.json)")
    p.add_argument("--segment-size", type=int, default=3)
    p.add_argument("--max-segments", type=int, default=6)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--fresh", action="store_true",
                   help="ignore existing summary, restart from scratch (still appends to skill store)")
    p.add_argument("--retry-failed", action="store_true",
                   help="when resuming, also re-run cases previously recorded as failed "
                        "(success cases are NEVER re-run; they stay sticky)")
    p.add_argument("--skip-verify-on-success", action="store_true",
                   help="if the learn pass already succeeded, skip the verify pass "
                        "(saves time but loses the paired comparison)")
    p.add_argument("--api-url", default=os.environ.get("MINEDOJO_API_URL", ""),
                   help="MineDojo API URL (default: $MINEDOJO_API_URL)")
    p.add_argument("--max-retries", type=int, default=0,
                   help="per-task retry count for transient errors. Default 0 — "
                        "RNG-bound MineDojo tasks (apple drop, etc.) don't get "
                        "more reliable on retry; just costs hours. Was 2.")
    p.add_argument("--retry-wait", type=float, default=300.0,
                   help="seconds to sleep before retrying after a transient failure")
    p.add_argument("--fast-fail-seconds", type=float, default=10.0,
                   help="treat any non-zero exit faster than this as transient")
    p.add_argument("--breaker-threshold", type=int, default=3,
                   help="consecutive transient failures before pausing the whole run")
    p.add_argument("--breaker-cooldown", type=float, default=300.0,
                   help="how long the circuit breaker pauses the run (seconds)")
    p.add_argument("--pipeline", action="store_true",
                   help="overlap learn(N+1) with verify(N) in a 2-slot pipeline. "
                        "verify(N) is pinned to the skill snapshot taken right after "
                        "learn(N) extraction, so learn(N+1) can write new skills "
                        "without affecting verify(N).")
    # paper §3.1.9 Held-Out Evaluation
    p.add_argument("--test-category", default="",
                   help="paper §3.1.9: after evolve, run a held-out task set in "
                        "eval-only mode (no extract / credit / micro / macro / "
                        "counter updates). The store is frozen to a snapshot file "
                        "before the test loop starts. Pass a category name "
                        "from the test split.")
    p.add_argument("--test-filter", default="",
                   help="substring filter on test task_id (default: all)")
    p.add_argument("--test-limit", type=int, default=0,
                   help="max # held-out tasks to run (0 = all)")
    p.add_argument("--test-rounds", type=int, default=0,
                   help="dynamic_client rounds per held-out task; 0 = use --rounds")
    return p.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_train(parse_args()))
