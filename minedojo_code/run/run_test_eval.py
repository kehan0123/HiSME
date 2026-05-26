#!/usr/bin/env python3
"""run_test_eval.py — evaluate noskill or HiSME retrieval on test tasks.

Modes:
  --mode noskill   : DYNAMIC_NO_SKILLS=1, no skill retrieval
  --mode evolve    : pass --store-path <frozen evolve store>, paper §3
                     SkillEvolvingRetriever active, NO extraction/credit/
                     micro/macro (pure inference)

The only difference is what the subprocess sees as its retriever.

Uses --keys to split workers across multiple API keys.

USAGE (noskill test):
  python3 run_test_eval.py --mode noskill --category all \\
      --rounds 50 --wall-time 45 --workers 15 \\
      --keys "KEY_A,KEY_B" \\
      --api-urls "http://127.0.0.1:10003,...,http://127.0.0.1:10007" \\
      --experiment noskill_test_v1

USAGE (evolve test with frozen library):
  python3 run_test_eval.py --mode evolve --category all \\
      --rounds 50 --wall-time 45 --workers 15 \\
      --keys "KEY_A,KEY_B" \\
      --api-urls "http://127.0.0.1:10003,...,http://127.0.0.1:10007" \\
      --store-path skills_store_v3_postfix3.json \\
      --experiment evolve_test_v1

"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = ROOT.parent
PROJECT_ROOT = PACKAGE_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(ROOT))

from minedojo_code.run.run_evolve import (  # noqa: E402
    CircuitBreaker,
    load_existing_summary,
    run_one_task,
)


# ── trace parsing helpers ──────────────────────────────────────────────────


def _parse_trace(trace_path: Optional[str]) -> Dict[str, Any]:
    out = {"rounds_recorded": 0, "token_usage": {}, "final_status": ""}
    if not trace_path:
        return out
    try:
        with open(trace_path, "r", encoding="utf-8") as f:
            t = json.load(f)
    except Exception:
        return out
    out["rounds_recorded"] = len(t.get("steps") or [])
    out["token_usage"] = t.get("token_usage") or {}
    out["final_status"] = str(t.get("final_status") or "")
    return out


def _parse_env_steps(case_dir: Path) -> int:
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


# ── round metrics ──────────────────────────────────────────────────────────


@dataclass
class TestRoundMetrics:
    round_idx: int
    epoch: int
    task_id: str
    tier: str

    success: bool
    duration_s: float
    exit_code: int
    trace_path: Optional[str]

    rounds_recorded: int
    env_steps_total: int
    token_usage: Dict[str, Any]
    final_status: str
    skills_used: List[str]


# ── main ───────────────────────────────────────────────────────────────────


def run_test_eval(args: argparse.Namespace) -> int:
    # ── task list ──────────────────────────────────────────────────────────
    from minedojo_code.run.programmatic_tasks_test_v2 import CATEGORIES as TEST_CATS
    tasks = list(TEST_CATS.get(args.category, TEST_CATS["all"]))
    if args.limit > 0:
        tasks = tasks[:args.limit]
    if args.start > 0:
        tasks = tasks[args.start:]
    if not tasks:
        print("[test_eval] no tasks selected, abort")
        return 1

    print(f"[test_eval] mode={args.mode} tasks={len(tasks)} "
          f"workers={args.workers}")

    # ── keys / api_urls ────────────────────────────────────────────────────
    keys = [k.strip() for k in args.keys.split(",") if k.strip()]
    if not keys:
        # Fallback to env
        k = os.environ.get("OPENAI_API_KEY", "")
        if k:
            keys = [k]
        else:
            print("[test_eval] ERROR: need --keys or OPENAI_API_KEY", file=sys.stderr)
            return 2
    per_key = max(1, args.workers // len(keys))

    if args.api_urls:
        api_urls = [u.strip() for u in args.api_urls.split(",") if u.strip()]
    elif args.api_url:
        api_urls = [args.api_url]
    else:
        api_urls = ["http://127.0.0.1:10003"]

    print(f"[test_eval] keys={len(keys)} per_key={per_key} "
          f"api_urls={len(api_urls)} ({', '.join(api_urls)})")

    # ── Decouple embedding API from LLM API ────────────────────────────────
    # Configure SKILL_EMBEDDING_API_KEY / SKILL_EMBEDDING_BASE_URL in the
    # environment when the retrieval backend needs a separate embedding model.
    os.environ.setdefault("SKILL_EMBEDDING_MODEL", "text-embedding-3-small")
    os.environ.setdefault("SKILL_EMBEDDING_BATCH", "64")
    print("[test_eval] embedding: configured by SKILL_EMBEDDING_* env vars")

    # ── mode-specific config ───────────────────────────────────────────────
    store_path: Optional[Path] = None
    if args.mode == "noskill":
        os.environ["DYNAMIC_NO_SKILLS"] = "1"
        os.environ.pop("SKILL_RETRIEVER_MODULE", None)
        os.environ.pop("SKILL_LOCAL_STORE_JSON", None)
        print("[test_eval] noskill mode: DYNAMIC_NO_SKILLS=1, no store")
    elif args.mode == "evolve":
        os.environ.pop("DYNAMIC_NO_SKILLS", None)
        os.environ.pop("SKILL_RETRIEVER_MODULE", None)
        if not args.store_path:
            print("[test_eval] ERROR: --mode evolve requires --store-path",
                  file=sys.stderr)
            return 2
        store_path = Path(args.store_path).resolve()
        if not store_path.exists():
            print(f"[test_eval] ERROR: store not found: {store_path}",
                  file=sys.stderr)
            return 2
        # Set env var so run_one_task's subprocess inherits it
        os.environ["SKILL_LOCAL_STORE_JSON"] = str(store_path)
        print(f"[test_eval] evolve mode: frozen store @ {store_path}")
    else:
        print(f"[test_eval] ERROR: unknown mode '{args.mode}'", file=sys.stderr)
        return 2

    # ── output paths ───────────────────────────────────────────────────────
    experiment_name = args.experiment or f"{args.mode}_test_v1"
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / f"{experiment_name}.json"
    cases_root = results_dir / experiment_name / "cases"
    cases_root.mkdir(parents=True, exist_ok=True)

    # ── resume ─────────────────────────────────────────────────────────────
    prev_summary = load_existing_summary(summary_path) if not args.fresh else None
    done_keys_set = set()
    if prev_summary:
        for r in prev_summary.get("rounds", []):
            try:
                done_keys_set.add((int(r["epoch"]), str(r["task_id"])))
            except Exception:
                continue
        print(f"[test_eval] resume: {len(done_keys_set)} rounds done")

    summary: Dict[str, Any] = prev_summary or {
        "experiment_name": experiment_name,
        "experiment_kind": f"test_eval_{args.mode}",
        "mode": args.mode,
        "category": args.category,
        "n_tasks": len(tasks),
        "store_path": str(store_path) if store_path else None,
        "api_urls": api_urls,
        "rounds": [],
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if args.fresh:
        summary["rounds"] = []
        done_keys_set = set()

    # ── build job list ─────────────────────────────────────────────────────
    @dataclass
    class _Job:
        ep: int
        round_idx: int
        task: Dict[str, Any]
        key: str
        api_url: str

    existing_round_indices = []
    for r in summary.get("rounds", []):
        try:
            existing_round_indices.append(int(r.get("round_idx", 0)))
        except Exception:
            pass
    next_idx = (
        max(existing_round_indices) + 1
        if existing_round_indices else len(summary["rounds"])
    )
    jobs: List[_Job] = []
    slot_counter = 0
    for ep in range(args.epochs):
        for t in tasks:
            if (ep, t["task_id"]) in done_keys_set:
                continue
            key = keys[slot_counter % len(keys)]
            url = api_urls[slot_counter % len(api_urls)]
            jobs.append(_Job(ep=ep, round_idx=next_idx, task=t,
                             key=key, api_url=url))
            next_idx += 1
            slot_counter += 1

    print(f"[test_eval] dispatch {len(jobs)} job(s) over {args.workers} workers")
    if not jobs:
        print("[test_eval] nothing to do (all done)")
        return 0

    # ── parallel execution ─────────────────────────────────────────────────
    summary_lock = threading.Lock()
    breaker = CircuitBreaker(args.breaker_threshold, args.breaker_cooldown)

    def _run_job(job: _Job) -> Dict[str, Any]:
        t = job.task
        safe_tid = re.sub(r"[^A-Za-z0-9_.-]+", "_", t["task_id"]).strip("._")
        case_dir = cases_root / f"ep{job.ep:02d}_{job.round_idx:03d}_{safe_tid}"

        print(f"[test_eval] → [{job.round_idx:03d}] {t['task_id'][:45]} "
              f"(key=...{job.key[-6:]}, url={job.api_url})",
              flush=True)

        result = run_one_task(
            task_id=t["task_id"],
            prompt=str(t.get("task") or t.get("prompt") or ""),
            rounds=args.rounds,
            model=args.model or None,
            wall_time_s=args.wall_time,
            api_url=job.api_url,
            case_dir=case_dir,
            breaker=breaker,
            max_retries=args.max_retries,
            retry_wait=300.0,
            fast_fail_seconds=args.fast_fail_seconds,
            case_label=f"ep{job.ep}/{job.round_idx}/{args.mode}",
            store_path_override=store_path,  # None for noskill, Path for evolve
            api_key_override=job.key,
        )

        trace_info = _parse_trace(result.get("trace_path"))
        env_steps = _parse_env_steps(case_dir)

        # Parse skills used from trace (only relevant for evolve mode)
        skills_used = []
        if store_path and result.get("trace_path"):
            try:
                with open(result["trace_path"], "r") as f:
                    tr = json.load(f)
                for step in tr.get("steps", []) or []:
                    for n in step.get("retrieved_skills", []) or []:
                        if n and n not in skills_used:
                            skills_used.append(n)
            except Exception:
                pass

        rm = TestRoundMetrics(
            round_idx=job.round_idx,
            epoch=job.ep,
            task_id=t["task_id"],
            tier=str(t.get("tier", "")),
            success=bool(result["success"]),
            duration_s=round(float(result["duration_s"]), 1),
            exit_code=int(result["exit_code"]),
            trace_path=result.get("trace_path"),
            rounds_recorded=trace_info["rounds_recorded"],
            env_steps_total=env_steps,
            token_usage=trace_info["token_usage"],
            final_status=trace_info["final_status"],
            skills_used=skills_used,
        )

        with summary_lock:
            summary["rounds"].append(asdict(rm))
            summary["rounds"].sort(key=lambda r: int(r.get("round_idx", 0)))
            summary_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        tag = "SUCCESS" if rm.success else "FAIL"
        print(f"[test_eval]   ✓ [{job.round_idx:03d}] [{tag}] {t['task_id'][:40]} "
              f"{rm.duration_s:.0f}s llm_rounds={rm.rounds_recorded} "
              f"skills_used={len(skills_used)}",
              flush=True)
        return asdict(rm)

    # Execute with ThreadPoolExecutor + stagger (spawn-safe servers handle
    # gradle internally, but we still stagger to avoid overwhelming env slots)
    spawn_stagger_s = args.spawn_stagger_s
    with ThreadPoolExecutor(max_workers=args.workers,
                            thread_name_prefix="test_eval") as pool:
        futures = {}
        for i, j in enumerate(jobs):
            fut = pool.submit(_run_job, j)
            futures[fut] = j
            if spawn_stagger_s > 0 and i < len(jobs) - 1 and i < args.workers - 1:
                time.sleep(spawn_stagger_s)
        for fut in as_completed(futures):
            job = futures[fut]
            try:
                fut.result()
            except Exception as exc:
                print(f"[test_eval]   ✗ [{job.round_idx:03d}] "
                      f"{job.task['task_id']} crashed: {exc}", flush=True)

    # ── final summary ──────────────────────────────────────────────────────
    rounds_data = summary["rounds"]
    n = len(rounds_data)
    succ = sum(1 for r in rounds_data if r.get("success"))
    summary["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary["success_rate"] = (succ / n) if n else 0.0
    summary["avg_duration_s"] = (
        sum(r.get("duration_s", 0) for r in rounds_data) / n
    ) if n else 0.0
    summary["total_env_steps"] = sum(r.get("env_steps_total", 0) for r in rounds_data)
    summary["total_tokens"] = sum(
        (r.get("token_usage") or {}).get("total_tokens", 0) for r in rounds_data
    )
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                            encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"[test_eval] DONE  mode={args.mode}  experiment={experiment_name}")
    print(f"  tasks              : {n}")
    print(f"  success rate       : {summary['success_rate']:.1%} ({succ}/{n})")
    print(f"  avg duration       : {summary['avg_duration_s']:.1f}s")
    print(f"  total env steps    : {summary['total_env_steps']}")
    print(f"  total tokens       : {summary['total_tokens']}")
    print(f"  summary            : {summary_path}")
    return 0


# ── CLI ────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--mode", required=True, choices=["noskill", "evolve"],
                   help="noskill = no skills; evolve = HiSME frozen store retrieval")
    p.add_argument("--category", default="all")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--wall-time", type=int, default=45)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--keys", default="",
                   help="Comma-separated API keys (round-robined across jobs)")
    p.add_argument("--api-url", default="")
    p.add_argument("--api-urls", default="",
                   help="Comma-separated env server URLs (round-robined)")
    p.add_argument("--store-path", default="",
                   help="Path to frozen skill store (required for --mode evolve)")
    p.add_argument("--model", default="")
    p.add_argument("--experiment", default="")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--fast-fail-seconds", type=float, default=10.0)
    p.add_argument("--breaker-threshold", type=int, default=5)
    p.add_argument("--breaker-cooldown", type=float, default=300.0)
    p.add_argument("--spawn-stagger-s", type=int, default=30,
                   help="Seconds between submitting initial batch of workers")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    return run_test_eval(args)


if __name__ == "__main__":
    sys.exit(main())
