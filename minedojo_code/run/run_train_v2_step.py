#!/usr/bin/env python3
"""run_train_v2_step.py — invoke run_test_eval with the train_v2 task list.

Mirrors run_test_v2_step.py but for the noskill TRAIN run (30 cases of
programmatic_tasks_train_v2). Differs from the test variant only by
rounds (100 vs 50) and the injected task module.

Env vars (same as test):
  V2_MODE        - noskill | evolve
  V2_KEYS        - comma-separated API keys
  V2_APIS        - comma-separated env server URLs
  V2_STORE       - skill store path (evolve mode only)
  V2_EXPERIMENT  - experiment name (e.g. noskill_train_v2)
  V2_ROUNDS      - per-case round budget (default 100 for train)
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(ROOT, "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, ROOT)

# Inject train_v2 task module under the test module name so run_test_eval picks it up.
spec = importlib.util.spec_from_file_location(
    "minedojo_code.run.programmatic_tasks_test_v2",
    os.path.join(ROOT, "programmatic_tasks_train_v2.py"),
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sys.modules["minedojo_code.run.programmatic_tasks_test_v2"] = mod

from minedojo_code.run import run_test_eval

mode = os.environ["V2_MODE"]
rounds = os.environ.get("V2_ROUNDS", "100")
workers = os.environ.get("V2_WORKERS", "10")
wall_time = os.environ.get("V2_WALL_TIME", "60")
argv = [
    "run_test_eval",
    "--mode", mode,
    "--category", "all",
    "--rounds", rounds,
    "--wall-time", wall_time,
    "--workers", workers,
    "--keys", os.environ["V2_KEYS"],
    "--api-urls", os.environ["V2_APIS"],
    "--experiment", os.environ["V2_EXPERIMENT"],
    "--spawn-stagger-s", "30",
]
if mode == "evolve":
    argv.extend(["--store-path", os.environ["V2_STORE"]])

sys.argv = argv
sys.exit(run_test_eval.main())
