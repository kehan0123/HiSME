#!/usr/bin/env python3
"""Run run_evolve_parallel.py on the dep-ordered train_v2 subset.

The existing launcher scripts pass ``--task-set v3``.  This wrapper preserves
that CLI contract by installing programmatic_tasks_train_v2_dep as the module
that run_evolve_parallel imports for task-set v3.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minedojo_code.run.programmatic_tasks_train_v2_dep import CATEGORIES

shim = types.ModuleType("minedojo_code.run.programmatic_tasks_curated_terrain_v3")
shim.CATEGORIES = CATEGORIES
sys.modules["minedojo_code.run.programmatic_tasks_curated_terrain_v3"] = shim

from minedojo_code.run.run_evolve_parallel import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
