#!/usr/bin/env python3
"""run_evolve_parallel.py — paper §3 evolve with WAVE-LEVEL parallelism.

This is a sibling runner to ``run_evolve.py``. The differences:

  * Runs ``--workers N`` cases per wave concurrently via ThreadPoolExecutor.
  * Static API-key partitioning: ``--keys "K1,K2"`` splits workers evenly,
    so 10 workers + 2 keys → slots 0-4 use K1, slots 5-9 use K2.
  * Each case's L+V subprocesses see the master store as a read-only
    snapshot taken at wave start. Extract / credit / micro / macro run
    SERIALLY in the parent process between waves. This is how we keep
    the master store consistent without per-slot lock contention.
  * Every wave is a barrier: parent waits for all 10 cases to finish L+V
    before starting macro phase, before the next wave.

Trade-off vs ``run_evolve.py --pipeline``: within a single case, the
verify pass uses the wave-start snapshot — it does NOT see skills
extracted from the same case's learn pass. Subsequent waves see all
extracts. We chose this so the wave can be fully parallel (otherwise
each case would need its own private store snapshot, which makes
extraction noisy).

Designed to be run alongside ``run_evolve.py paper3_v2_28``: pass
``--api-url http://127.0.0.1:10003`` so this runner uses a separate
env_server.

USAGE:
  python3 run_evolve_parallel.py \\
    --category all --curated-terrain --epochs 1 --rounds 50 \\
    --wall-time 45 --workers 10 --keys "KEY_A,KEY_B" \\
    --experiment paper3_v3_refactor_p10 \\
    --api-url http://127.0.0.1:10003 --fresh
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = ROOT.parent
PROJECT_ROOT = PACKAGE_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(ROOT))

# Reuse the canonical run_evolve infrastructure.
from minedojo_code.run.run_evolve import (  # noqa: E402
    RoundMetrics,
    _load_dotenv,
    load_existing_summary,
    load_tasks,
    run_one_task,
)
from minedojo_code.skill_evolving.skill_manager.skill_store import SkillStore  # noqa: E402
from minedojo_code.skill_evolving.extract_skills import (  # noqa: E402
    extract_skills_into_store,
    load_trace,
    normalize_rounds,
    productive_round_ids,
)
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
from minedojo_code.skill_evolving.skill_manager.tester import test_stale_skills  # noqa: E402

_load_dotenv()


# ── Helpers ─────────────────────────────────────────────────────────────────


def _parse_env_steps(case_dir: Path) -> int:
    """Sum steps_used across all dynamic_run_*.jsonl rounds."""
    log_dir = case_dir / "dynamic_logs"
    if not log_dir.exists():
        return 0
    total = 0
    for p in sorted(log_dir.glob("dynamic_run_*.jsonl")):
        try:
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    try:
                        d = json.loads(line)
                    except Exception:
                        continue
                    total += int(d.get("steps_used") or 0)
        except Exception:
            continue
    return total


def _trace_token_usage(trace: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract token_usage block from a trace JSON. Trace's top-level
    aggregates {prompt_tokens, completion_tokens, total_tokens} across
    all LLM calls in that subprocess (Anthropic native records there
    too, since AnthropicClient pipes into GLOBAL_TOKEN_STATS used by the
    trace writer)."""
    if not trace:
        return {}
    tu = trace.get("token_usage") or {}
    return tu if isinstance(tu, dict) else {}


def _safe_load_trace(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    try:
        return load_trace(Path(path))
    except Exception as exc:
        print(f"[parallel] trace load failed {path}: {exc}", flush=True)
        return None


def _resolve_checkpoint_dir(raw: str) -> Optional[Path]:
    raw = (raw or os.environ.get("EVOLVE_STORE_CKPT_DIR", "")).strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p.resolve()


def _save_store_checkpoint(
    *,
    store_path: Path,
    checkpoint_dir: Optional[Path],
    experiment: str,
    tag: str,
) -> Optional[Path]:
    if checkpoint_dir is None:
        return None
    if not store_path.exists():
        return None
    safe_experiment = "".join(
        ch if ch.isalnum() or ch in "._-" else "_" for ch in experiment
    ).strip("._") or "evolve"
    safe_tag = "".join(
        ch if ch.isalnum() or ch in "._-" else "_" for ch in tag
    ).strip("._") or "ckpt"
    dst = checkpoint_dir / f"{safe_experiment}_{safe_tag}.json"
    shutil.copy2(store_path, dst)
    print(f"[parallel] checkpoint saved: {dst}", flush=True)
    return dst


def _trace_skills_used(trace: Optional[Dict[str, Any]]) -> List[str]:
    if not trace:
        return []
    try:
        return retrieved_or_used_skills(trace)
    except Exception:
        return []


def _case_dir(experiment: str, epoch: int, idx: int, task_id: str) -> Path:
    base = ROOT / "results" / experiment / "cases"
    base.mkdir(parents=True, exist_ok=True)
    name = f"ep{epoch:02d}_{idx:03d}_{task_id}"
    case = base / name
    (case / "learn").mkdir(parents=True, exist_ok=True)
    (case / "verify").mkdir(parents=True, exist_ok=True)
    return case


def _run_learn_only(
    *,
    task: Dict[str, Any],
    epoch: int,
    global_idx: int,
    api_url: str,
    api_key: str,
    snapshot_store_path: Path,
    rounds: int,
    wall_time_s: int,
    model: Optional[str],
    experiment: str,
    subprocess_timeout_s: int,
    max_retries: int,
) -> Dict[str, Any]:
    """Phase 1: run ONLY the learn subprocess. Returns a dict that
    Phase 3 (verify) consumes to know which case_dir to write into."""
    task_id = str(task.get("task_id") or "")
    prompt = str(task.get("task") or task.get("prompt") or "")
    case_dir = _case_dir(experiment, epoch, global_idx, task_id)
    case_label = f"ep{epoch}/{global_idx}/{task_id[:30]}"

    print(f"[parallel] L→ start {case_label} (api_key=...{api_key[-6:]})",
          flush=True)
    t0 = time.time()
    learn_result = run_one_task(
        task_id=task_id, prompt=prompt, rounds=rounds, model=model,
        wall_time_s=wall_time_s, api_url=api_url,
        case_dir=case_dir / "learn",
        breaker=None,
        subprocess_timeout_s=subprocess_timeout_s,
        max_retries=max_retries,
        retry_wait=300.0,
        case_label=f"{case_label}/learn",
        store_path_override=snapshot_store_path,
        api_key_override=api_key,
    )
    elapsed = time.time() - t0
    print(f"[parallel] L← done  {case_label} in {elapsed:.0f}s "
          f"(L={learn_result.get('success')})",
          flush=True)

    return {
        "task": task,
        "epoch": epoch,
        "global_idx": global_idx,
        "case_label": case_label,
        "case_dir": str(case_dir),
        "learn": learn_result,
        "learn_elapsed_s": elapsed,
    }


# Phase 3 (parallel verify) and _run_verify_only intentionally removed.
# paper3_v3 design dropped same-task verify in favor of cross-case credit:
# we use learn_success + retrieved_or_used_skills as the credit signal,
# which lets micro/macro/refactor still drive on real evidence without
# paying for a duplicate run per task.


# ── Phase 2 / Phase 4 serial helpers ────────────────────────────────────────


def _phase2_serial_per_case(
    *,
    case_record: Dict[str, Any],
    store: SkillStore,
    summary: Dict[str, Any],
    extractor_feedback: ExtractorFeedbackRules,
    macro_window: MaintenanceWindow,
    enable_credit_llm: bool,
    enable_micro: bool,
) -> RoundMetrics:
    """Phase 2 (serial after parallel learn): full per-case maintenance
    pipeline for paper3_v3 = paper §3 minus same-task verify.

    Per case order (mirrors run_evolve.py:1011-1041 + 762-806, with verify
    pass surgically removed):
      ① extract_skills_into_store (as_pending=True)
      ② build_initial_bundle for each new skill
      ③ assign_credit (verify_trace=None, verify_success=learn_success)
         — LLM judges from learn alone; fallback path uses learn outcome
      ④ build_focused_bundle_cases + append_cases_to_store
      ⑤ run_micro_maintenance (refine + bundle test repair)
      ⑥ macro_window.add_task (consumed at K_macro by macro_maintenance)

    test_stale_skills runs once per wave at the caller level (not here).
    """
    task = case_record["task"]
    learn = case_record["learn"]
    epoch = case_record["epoch"]
    global_idx = case_record["global_idx"]
    task_id = str(task.get("task_id") or "")
    tier = str(task.get("tier") or "?")
    learn_success = bool(learn.get("success"))

    learn_trace = _safe_load_trace(learn.get("trace_path"))

    # ── ① extract + ② build_initial_bundle ──────────────────────────
    new_skills: List = []
    productive: List[Any] = []
    if learn_trace is not None:
        try:
            new_skills, _record = extract_skills_into_store(
                trace=learn_trace, store=store,
                as_pending=True, current_round=global_idx,
                extractor_feedback_rules=extractor_feedback,
            )
            productive = list(productive_round_ids(normalize_rounds(learn_trace)))
            for new_sk in new_skills:
                if new_sk.bundle is None or new_sk.bundle.total_count() == 0:
                    try:
                        new_sk.bundle = build_initial_bundle(
                            new_sk, source_trace=learn_trace)
                    except Exception as exc:
                        print(f"[parallel]   build_initial_bundle({new_sk.name}) "
                              f"failed: {exc}", flush=True)
        except Exception as exc:
            print(f"[parallel]   extract failed {task_id}: {exc}",
                  flush=True)

    # ── ③ Credit assignment (no verify; uses learn signal alone) ────
    # paper §3.1.5 contract: relevant_skills = retrieved_or_used in trace.
    relevant_skills = retrieved_or_used_skills(learn_trace) if learn_trace else []
    credit_report = None
    if learn_trace is not None and enable_credit_llm:
        try:
            credit_report = assign_credit(
                task=task, learn_trace=learn_trace,
                verify_trace=None,                    # paper3_v3: no verify
                verify_success=learn_success,         # learn outcome stands in
                relevant_skills=relevant_skills, store=store,
            )
        except Exception as exc:
            print(f"[parallel]   credit failed {task_id}: {exc}",
                  flush=True)

    # ── ③.5 Bump reuse counters from learn trace (paper §3.1.5/§3.1.6)
    # CRITICAL: this is the same pass run_evolve.py:762-773 does in single-
    # process mode. Without it `used_count` / `helpful_count` stay 0 → the
    # §3.1.7 fast-path (`used>=2 and ratio>=0.5`) never promotes pending
    # → macro refactor sees 0 active candidates → §3.1.5 clique merge
    # never triggers (wave 2 hit exactly that dead end).
    #
    # `helpful` flag uses the learn outcome as a stand-in for verify
    # (paper3_v3 has no verify pass).
    used_in_task: set = set()
    if learn_trace:
        for step in learn_trace.get("steps", []) or []:
            for n in step.get("retrieved_skills", []) or []:
                if n:
                    used_in_task.add(n)
    bumped: List[str] = []
    for name in used_in_task:
        post = store.credit_increment(
            name, helpful=learn_success, round_idx=global_idx,
        )
        if post is not None:
            bumped.append(name)
    if bumped:
        print(
            f"[parallel]   credit_increment {task_id}: bumped {len(bumped)} "
            f"skill(s) (helpful={learn_success})",
            flush=True,
        )

    # ── ④ Build focused bundle cases (paper §3.1.5 Algo 3 lower half)─
    bundle_cases_appended: Dict[str, List[str]] = {}
    bundle_case_summaries: List[Dict[str, Any]] = []
    if credit_report is not None and learn_trace is not None:
        try:
            cases = build_focused_bundle_cases(
                credit=credit_report, learn_trace=learn_trace)
            bundle_cases_appended = append_cases_to_store(store, cases)
            for c in cases:
                bundle_case_summaries.append({
                    "case_id": c.case_id,
                    "polarity": c.polarity,
                    "skill_name": c.fragment.get("skill_name"),
                    "reason": c.reason[:160],
                })
        except Exception as exc:
            print(f"[parallel]   bundle case build failed {task_id}: {exc}",
                  flush=True)

    # ── ⑤ Micro maintenance ─────────────────────────────────────────
    micro_report = None
    if credit_report is not None and enable_micro:
        try:
            micro_report = run_micro_maintenance(
                store=store, task=task, credit=credit_report,
                credit_cases_appended=bundle_cases_appended,
                relevant_skill_names=relevant_skills,
                round_idx=global_idx,
            )
        except Exception as exc:
            print(f"[parallel]   micro failed {task_id}: {exc}",
                  flush=True)

    # ── ⑥ macro_window.add_task ─────────────────────────────────────
    if credit_report is not None:
        try:
            macro_window.add_task(
                task_id=task_id,
                credit_events=credit_report.skill_events,
                round_idx=global_idx,
            )
        except Exception as exc:
            print(f"[parallel]   macro_window.add_task failed: {exc}",
                  flush=True)

    # ── injected_skills from learn_trace ─────────────────────────────
    injected_set: set = set()
    if learn_trace:
        for step in learn_trace.get("steps", []) or []:
            for n in step.get("step_injected_skills", []) or []:
                injected_set.add(n)

    # ── Build RoundMetrics (verify_skipped=True for downstream parity)─
    final_success = learn_success
    final_duration = float(learn.get("duration_s", 0))
    final_exit = int(learn.get("exit_code", -1))
    final_trace = learn.get("trace_path")

    rm = RoundMetrics(
        round_idx=global_idx, epoch=epoch, task_id=task_id, tier=tier,
        learn_success=learn_success,
        learn_duration_s=float(learn.get("duration_s", 0)),
        learn_exit_code=int(learn.get("exit_code", -1)),
        learn_trace_path=learn.get("trace_path"),
        learn_rounds_recorded=int(learn.get("rounds_recorded", 0) or 0),
        learn_skills_used=len(_trace_skills_used(learn_trace)),
        new_skills_extracted=len(new_skills),
        productive_rounds=len(productive),
        # verify fields zeroed out — verify_skipped=True flags this is paper3_v3.
        verify_success=False,
        verify_duration_s=0.0,
        verify_exit_code=-1,
        verify_trace_path=None,
        verify_rounds_recorded=0,
        verify_skills_used=0,
        verify_skipped=True,
        improved=False,           # no verify, can't compute "L→V improvement"
        regressed=False,
        skills_total_after=len(store.skills),
        total_duration_s=final_duration,
        success=final_success,
        duration_s=final_duration,
        exit_code=final_exit,
        trace_path=final_trace,
        skills_used=len(_trace_skills_used(learn_trace)),
        skills_total=len(store.skills),
        total_rounds_attempted=int(learn.get("rounds_recorded", 0) or 0),
        relevant_skills=relevant_skills,
        injected_skills=sorted(injected_set),
        credit_events=([e.as_dict() for e in (credit_report.skill_events or [])]
                       if credit_report is not None else []),
        credit_fallback_used=bool(
            credit_report.fallback_used if credit_report is not None else False),
        bundle_cases_created=bundle_case_summaries,
        micro_report=micro_report,
    )
    summary["rounds"].append(asdict(rm))
    # Attach token_usage + env_steps_total to the just-appended round dict
    # (these aren't part of RoundMetrics dataclass but are picked up by the
    # monitor / parse_compare scripts).
    last_round = summary["rounds"][-1]
    last_round["token_usage"] = _trace_token_usage(learn_trace)
    case_dir = Path(case_record.get("case_dir", "")) if case_record.get("case_dir") else None
    last_round["env_steps_total"] = (
        _parse_env_steps(case_dir / "learn") if case_dir else 0
    )
    print(f"[parallel]   ✓ recorded round_idx={global_idx} "
          f"L={learn_success} +skills={len(new_skills)} "
          f"store={len(store.skills)} "
          f"tok={(last_round['token_usage'] or {}).get('total_tokens', 0)} "
          f"env_steps={last_round['env_steps_total']}", flush=True)
    return rm


# ── Main wave loop ──────────────────────────────────────────────────────────


def run_parallel(args: argparse.Namespace) -> int:
    keys = [k.strip() for k in args.keys.split(",") if k.strip()]
    if len(keys) < 1:
        print("[parallel] need at least 1 key in --keys", file=sys.stderr)
        return 2
    if args.workers % len(keys) != 0:
        print(f"[parallel] --workers ({args.workers}) must be divisible by "
              f"#keys ({len(keys)})", file=sys.stderr)
        return 2
    per_key = args.workers // len(keys)

    # ── Resolve api_urls (multi-server or single) ──────────────────────────
    # MineDojo gradle build corrupts the shared workspace when many env
    # instances spawn at once. Solution: 5 separate env_servers (one per
    # 2 slots), each with its own gradle workspace. Pass either:
    #   --api-urls "http://127.0.0.1:10003,http://127.0.0.1:10004,..."
    #   --api-url  http://127.0.0.1:10003   (single-server fallback)
    if getattr(args, "api_urls", None):
        api_urls = [u.strip() for u in args.api_urls.split(",") if u.strip()]
    else:
        api_urls = [args.api_url]
    print(f"[parallel] workers={args.workers}  keys={len(keys)}  "
          f"per_key={per_key}  api_urls={len(api_urls)} "
          f"({', '.join(api_urls)})")

    # Task set: v2 (28-task curated_terrain, default) or v3 (30-task with
    # 2 iron-armor extras for clean 10×3 wave split).
    if args.task_set == "v3":
        from minedojo_code.run.programmatic_tasks_curated_terrain_v3 import CATEGORIES as _V3_CATS
        tasks = list(_V3_CATS.get(args.category, _V3_CATS["all"]))
        print(f"[parallel] task-set=v3 ({len(tasks)} tasks, "
              f"category={args.category})")
    else:
        tasks = load_tasks(args.category, args.curated_terrain)
        print(f"[parallel] task-set=v2 ({len(tasks)} tasks, "
              f"category={args.category}, curated={args.curated_terrain})")
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"[parallel] effective task list size: {len(tasks)} (limit={args.limit})")

    store_path = Path(args.store_path).resolve()
    if args.fresh and store_path.exists():
        backup = store_path.with_suffix(store_path.suffix + f".bak.{int(time.time())}")
        store_path.rename(backup)
        print(f"[parallel] --fresh: backed up old store to {backup}")
    store = SkillStore.load(store_path) if store_path.exists() else SkillStore()
    print(f"[parallel] store @ {store_path}: {len(store.skills)} skills")

    checkpoint_dir = _resolve_checkpoint_dir(args.checkpoint_dir)
    if checkpoint_dir:
        print(f"[parallel] checkpoints -> {checkpoint_dir}")

    summary_path = ROOT / "results" / f"{args.experiment}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    prev_summary = None if args.fresh else load_existing_summary(summary_path)
    if prev_summary:
        done = {(r.get("epoch", 0), r.get("task_id"))
                for r in prev_summary.get("rounds", [])}
        tasks_remaining = []
        for ep in range(args.epochs):
            for t in tasks:
                if (ep, str(t.get("task_id"))) not in done:
                    tasks_remaining.append((ep, t))
        summary = prev_summary
        print(f"[parallel] RESUME: {len(prev_summary.get('rounds', []))} rounds done, "
              f"{len(tasks_remaining)} cases left")
    else:
        tasks_remaining = [(ep, t) for ep in range(args.epochs) for t in tasks]
        summary = {
            "experiment": args.experiment,
            "config": vars(args),
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "rounds": [],
            "macro_windows": [],
            "extractor_feedback": {},
        }

    extractor_feedback = ExtractorFeedbackRules.from_dict(
        summary.get("extractor_feedback") or {})
    macro_window = MaintenanceWindow(window_idx=int(
        (summary.get("macro_windows") or [{"window_idx": -1}])[-1].get(
            "window_idx", -1)) + 1)

    macro_step = max(1, int(os.environ.get("EVOLVE_MACRO_STEP", "10")))
    print(f"[parallel] K_macro={macro_step} (every {macro_step} cases)")

    # Build refactor hook (same as run_evolve.py main path).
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
            print(f"[parallel] refactor ENABLED threshold={_refactor_threshold}")
        except Exception as exc:
            print(f"[parallel] refactor init FAILED: {exc}; running without refactor")
    else:
        print("[parallel] refactor disabled (set EVOLVE_REFACTOR_ENABLED=1 to enable)")

    # paper §3.1.8 Trl() — LLM-based extractor rule updater. Optional,
    # opt-in via EVOLVE_TRL_LLM_ENABLED=1. We reuse the refactor LLM client
    # if available; otherwise build a fresh one.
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
            print(f"[parallel] TRL (M) LLM ENABLED "
                  f"(max_rules={os.environ.get('EVOLVE_TRL_MAX_RULES', '5')})")
        except Exception as exc:
            print(f"[parallel] TRL init FAILED: {exc}; falling back to statistical M")
            trl_llm_client = None
    else:
        print("[parallel] TRL (M) statistical only (set EVOLVE_TRL_LLM_ENABLED=1)")

    enable_credit_llm = os.environ.get(
        "CREDIT_ASSIGNER_ENABLE_LLM", "1").strip() != "0"
    enable_micro = os.environ.get(
        "EVOLVE_MICRO_ENABLED", "1").strip() != "0"

    # ── Optional: reuse prior experiment's traces for first N cases ───
    # When EVOLVE_REUSE_FROM points at an existing summary JSON (e.g. a
    # noskill run on the same task set), wave 1's `learn` phase is replaced
    # with that existing experiment's traces — we skip run.sh / dynamic_client
    # and feed each trace directly through extract→credit→micro. This
    # bootstraps the skill store from completed runs without wasting env
    # spawns on tasks already executed elsewhere.
    reuse_from = os.environ.get("EVOLVE_REUSE_FROM", "").strip()
    reuse_count = int(os.environ.get("EVOLVE_REUSE_COUNT", "5") or 0)
    if reuse_from and reuse_count > 0 and Path(reuse_from).exists():
        print(f"\n=== REUSE PREFILL: {reuse_count} cases from {reuse_from} ===",
              flush=True)
        try:
            ns_summary = json.loads(Path(reuse_from).read_text())
            ns_by_id = {r["task_id"]: r for r in ns_summary.get("rounds", [])
                        if r.get("task_id")}
        except Exception as exc:
            print(f"[parallel] REUSE: failed to load {reuse_from}: {exc}; skipping")
            ns_by_id = {}

        # Take first N tasks (in task list order) from tasks_remaining.
        n_take = min(reuse_count, len(tasks_remaining))
        prefill_subset = tasks_remaining[:n_take]
        # Build prefill records first; only consume tasks we successfully
        # processed (otherwise leave them in tasks_remaining for normal run).
        consumed_indices = []
        for slot, (epoch, task) in enumerate(prefill_subset):
            task_id = str(task.get("task_id") or "")
            ns_round = ns_by_id.get(task_id)
            if ns_round is None:
                print(f"[parallel] REUSE [{slot}] {task_id}: NO MATCH in "
                      f"{Path(reuse_from).name}; falling back to live learn")
                continue
            global_idx = len(summary["rounds"])
            learn_record = {
                "task": task,
                "epoch": epoch,
                "global_idx": global_idx,
                "case_label": f"ep{epoch}/{global_idx}/{task_id[:30]}",
                "case_dir": str(_case_dir(args.experiment, epoch,
                                          global_idx, task_id)),
                "learn": {
                    "success": bool(ns_round.get("success")),
                    "trace_path": ns_round.get("trace_path"),
                    "duration_s": float(ns_round.get("duration_s", 0)),
                    "exit_code": int(ns_round.get("exit_code", -1)),
                    "rounds_recorded": int(ns_round.get("rounds_recorded", 0) or 0),
                },
                "learn_elapsed_s": float(ns_round.get("duration_s", 0)),
            }
            try:
                _phase2_serial_per_case(
                    case_record=learn_record, store=store, summary=summary,
                    extractor_feedback=extractor_feedback,
                    macro_window=macro_window,
                    enable_credit_llm=enable_credit_llm,
                    enable_micro=enable_micro,
                )
                consumed_indices.append(slot)
                print(f"[parallel] REUSE [{global_idx}] {task_id}: "
                      f"extracted+credited (success={ns_round.get('success')}, "
                      f"store={len(store.skills)})")
            except Exception as exc:
                print(f"[parallel] REUSE [{slot}] {task_id}: phase2 FAILED {exc}; "
                      f"falling back to live learn")
        # Drop consumed tasks from remaining (in reverse order to keep indices stable).
        for slot in sorted(consumed_indices, reverse=True):
            tasks_remaining.pop(slot)
        store.save(store_path)
        print(f"[parallel] REUSE done: {len(consumed_indices)} prefilled, "
              f"{len(tasks_remaining)} cases remaining, "
              f"store={len(store.skills)} skills",
              flush=True)
    elif reuse_from:
        print(f"[parallel] REUSE: {reuse_from} not found OR count=0; skipping prefill")

    # ── Main wave loop (4 phases per wave: L → build → V → credit) ──
    completed = len(summary["rounds"])

    wave_idx = 0
    while tasks_remaining:
        wave = tasks_remaining[: args.workers]
        tasks_remaining = tasks_remaining[args.workers :]
        wave_idx += 1
        wave_size = len(wave)
        print(f"\n=== WAVE {wave_idx}: {wave_size} cases (idx {completed}.."
              f"{completed + wave_size - 1}) | store={len(store.skills)} ===")

        # ──────────────── Phase 1: parallel learn (10 cases) ────────
        # Snapshot store BEFORE learn → all slots see the same state.
        store.save(store_path)
        learn_snapshot = store_path.with_suffix(store_path.suffix + ".learn_snap")
        shutil.copy(store_path, learn_snapshot)

        learn_records: List[Optional[Dict[str, Any]]] = [None] * wave_size
        with ThreadPoolExecutor(max_workers=wave_size) as pool:
            future_to_slot = {}
            spawn_stagger_s = max(0, int(args.spawn_stagger_s))
            for slot, (epoch, task) in enumerate(wave):
                key = keys[slot // per_key] if slot // per_key < len(keys) \
                    else keys[-1]
                # Round-robin slots across env_servers. With 10 slots / 5 URLs,
                # each server gets exactly 2 concurrent envs (well under the
                # gradle-corruption threshold).
                slot_url = api_urls[slot % len(api_urls)]
                future = pool.submit(
                    _run_learn_only,
                    task=task, epoch=epoch,
                    global_idx=completed + slot,
                    api_url=slot_url, api_key=key,
                    snapshot_store_path=learn_snapshot,
                    rounds=args.rounds, wall_time_s=args.wall_time,
                    model=args.model, experiment=args.experiment,
                    subprocess_timeout_s=args.subprocess_timeout,
                    max_retries=args.max_retries,
                )
                future_to_slot[future] = slot
                # Stagger env spawns to avoid gradle workspace race conditions
                # (parallel applyBinaryPatches → ZLIB EOF). 30s gives each env
                # time to finish gradle build before the next one starts. The
                # last slot doesn't sleep (no point waiting after last submit).
                if spawn_stagger_s > 0 and slot < wave_size - 1:
                    print(f"[parallel] stagger sleep {spawn_stagger_s}s "
                          f"after submitting slot {slot}", flush=True)
                    time.sleep(spawn_stagger_s)
            for fut in as_completed(future_to_slot):
                slot = future_to_slot[fut]
                try:
                    learn_records[slot] = fut.result()
                except Exception as exc:
                    print(f"[parallel] L slot {slot} crashed: {exc}",
                          flush=True)
                    learn_records[slot] = None

        # ──────────── Phase 2: serial extract+credit+micro per case ──
        # paper3_v3 (paper §3 minus same-task verify): for each case run
        # extract → initial bundle → credit (verify_trace=None) → bundle
        # cases → micro_maintenance → macro_window. Stale rollback runs
        # ONCE per wave at the end. Order mirrors run_evolve.py canonical.
        print(f"\n[parallel] === Phase 2: serial maintenance for "
              f"{sum(1 for r in learn_records if r)} learn traces ===",
              flush=True)
        for slot, lr in enumerate(learn_records):
            if lr is None:
                # Crashed in learn; record placeholder so resume skips it
                epoch, task = wave[slot]
                summary["rounds"].append({
                    "round_idx": completed + slot, "epoch": epoch,
                    "task_id": str(task.get("task_id") or ""),
                    "tier": str(task.get("tier") or "?"),
                    "success": False, "duration_s": 0.0, "exit_code": -1,
                    "skipped_due_to_crash": True,
                    "skills_total_after": len(store.skills),
                })
                continue
            try:
                _phase2_serial_per_case(
                    case_record=lr, store=store, summary=summary,
                    extractor_feedback=extractor_feedback,
                    macro_window=macro_window,
                    enable_credit_llm=enable_credit_llm,
                    enable_micro=enable_micro,
                )
            except Exception as exc:
                print(f"[parallel]   P2 slot {slot} crashed: {exc}",
                      flush=True)

        # Stale rollback once per wave (cheap, no env).
        try:
            stale_results = test_stale_skills(store)
            for sr in stale_results:
                if not sr.passed:
                    print(f"[parallel]   stale '{sr.skill_name}' rolled back: "
                          f"{(sr.error or '')[:120]}", flush=True)
        except Exception as exc:
            print(f"[parallel]   stale check error: {exc}", flush=True)

        completed += wave_size

        # ──────────────── Phase 3: macro_maintenance (refactor) ─────
        if completed > 0 and completed % macro_step == 0 \
                and not macro_window.is_empty():
            try:
                macro_report = run_macro_maintenance(
                    store=store, window=macro_window,
                    extractor_feedback=extractor_feedback,
                    refactor_hook=refactor_hook,
                    trl_llm_client=trl_llm_client,
                )
                summary["macro_windows"].append(macro_report)
                summary["extractor_feedback"] = extractor_feedback.to_dict()
                refactor_summary = macro_report.get("refactor_summary") or ""
                refactor_attempts = macro_report.get("refactor_attempts") or []
                print(f"[parallel] ⟲ macro #{macro_window.window_idx}: "
                      f"disabled={macro_report.get('credit_filter_disabled')} "
                      f"revoked={macro_report.get('pending_revoked')} "
                      f"refactor_attempts={len(refactor_attempts)} "
                      f"({refactor_summary})", flush=True)
                macro_window.clear()
                macro_window.window_idx += 1
            except Exception as exc:
                print(f"[parallel] macro failed: {exc}", flush=True)

        # ── Persist after each wave ──────────────────────────────────
        store.save(store_path)
        _save_store_checkpoint(
            store_path=store_path,
            checkpoint_dir=checkpoint_dir,
            experiment=args.experiment,
            tag=f"wave{wave_idx:03d}_round{completed:03d}",
        )
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8")
        # Clean per-wave snapshot
        try:
            if learn_snapshot.exists():
                learn_snapshot.unlink()
        except Exception:
            pass
        print(f"[parallel] wave {wave_idx} persisted: "
              f"{completed} cases, store={len(store.skills)}",
              flush=True)

    # ── Final macro pass (paper §3.1.3 contract) ──────────────────────
    if not macro_window.is_empty():
        try:
            macro_report = run_macro_maintenance(
                store=store, window=macro_window,
                extractor_feedback=extractor_feedback,
                refactor_hook=refactor_hook,
                trl_llm_client=trl_llm_client,
            )
            summary["macro_windows"].append(macro_report)
            summary["extractor_feedback"] = extractor_feedback.to_dict()
            print(f"[parallel] ⟲ FINAL macro: "
                  f"disabled={macro_report.get('credit_filter_disabled')} "
                  f"revoked={macro_report.get('pending_revoked')} "
                  f"refactor_attempts={len(macro_report.get('refactor_attempts') or [])}",
                  flush=True)
        except Exception as exc:
            print(f"[parallel] final macro failed: {exc}", flush=True)

    store.save(store_path)
    _save_store_checkpoint(
        store_path=store_path,
        checkpoint_dir=checkpoint_dir,
        experiment=args.experiment,
        tag="final",
    )
    summary["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8")
    # Per-wave snapshots are cleaned inside the loop; nothing to do here.

    succ = sum(1 for r in summary["rounds"]
               if r.get("success") or r.get("verify_success"))
    print(f"\n[parallel] DONE: {len(summary['rounds'])} rounds, "
          f"{succ} successes, store={len(store.skills)}")
    return 0


# ── CLI ─────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--category", default="all")
    p.add_argument("--curated-terrain", action="store_true", default=False)
    p.add_argument("--task-set", choices=["v2", "v3"], default="v3",
                    help="v2 = 28-task curated_terrain set; v3 = 30-task "
                         "(adds 2 iron-armor tasks for clean 10×3 waves). "
                         "Default v3.")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--rounds", type=int, default=50,
                    help="LLM-rounds budget per pass (matches run_evolve.py)")
    p.add_argument("--wall-time", type=int, default=45,
                    help="Wall-time minutes per learn or verify pass")
    p.add_argument("--workers", type=int, default=10,
                    help="Concurrent cases per wave")
    p.add_argument("--keys", required=True,
                    help="Comma-separated API keys; workers round-robined")
    p.add_argument("--experiment", required=True,
                    help="Experiment name; results/<name>.json")
    p.add_argument("--api-url", default="http://127.0.0.1:10003",
                    help="env_server URL (single-server fallback). Use "
                         "--api-urls for multi-server routing.")
    p.add_argument("--api-urls", default="",
                    help="Comma-separated env_server URLs; slots are "
                         "round-robined across them. Overrides --api-url. "
                         "Example: 'http://127.0.0.1:10003,http://127.0.0.1:10004,"
                         "http://127.0.0.1:10005,http://127.0.0.1:10006,"
                         "http://127.0.0.1:10007' for 5 servers × 2 slots = 10.")
    p.add_argument("--model", default=os.environ.get("OPENAI_MODEL", ""))
    p.add_argument("--store-path",
                    default=str(ROOT / "skills_store_v3.json"))
    p.add_argument("--fresh", action="store_true",
                    help="Backup + start with empty store")
    p.add_argument("--limit", type=int, default=0,
                    help="Truncate task list for smoke runs (0 = no limit)")
    p.add_argument("--max-retries", type=int, default=0,
                    help="Per-case subprocess retries (0 = no retry)")
    p.add_argument("--subprocess-timeout", type=int,
                    default=int(os.environ.get("EVOLVE_SUBPROCESS_TIMEOUT_SEC",
                                                "3600")),
                    help="Hard wall-clock timeout per subprocess in seconds")
    p.add_argument("--spawn-stagger-s", type=int,
                    default=int(os.environ.get("EVOLVE_SPAWN_STAGGER_S", "30")),
                    help="Seconds to wait between submitting consecutive cases "
                         "in a wave. Avoids gradle-workspace race conditions "
                         "(parallel applyBinaryPatches → ZLIB EOF). Default 30s "
                         "→ 10-case wave takes ~4.5min extra to fully spawn but "
                         "0%% TRANSIENT failures. Set to 0 to disable stagger.")
    p.add_argument("--checkpoint-dir", default=os.environ.get("EVOLVE_STORE_CKPT_DIR", ""),
                    help="Optional directory for persistent skill-store "
                         "checkpoints after each wave and at final. Relative "
                         "paths are resolved under the repo root. Can also be "
                         "set via EVOLVE_STORE_CKPT_DIR.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    return run_parallel(args)


if __name__ == "__main__":
    sys.exit(main())
