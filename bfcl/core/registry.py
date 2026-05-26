"""Benchmark registry for HiSME."""
from __future__ import annotations

from typing import Dict

from bfcl.core.types import BenchmarkMetadata


BENCHMARK_REGISTRY: Dict[str, BenchmarkMetadata] = {
    "bfcl_v3": BenchmarkMetadata(
        name="bfcl_v3",
        display_name="BFCL-v3 multi-turn base",
        source_url=(
            "https://huggingface.co/datasets/gorilla-llm/"
            "Berkeley-Function-Calling-Leaderboard"
        ),
        introduced="BFCL initial release 2024; v3 multi-turn setting 2025",
        task_type="multi-turn function/tool calling",
        primary_metric="task success plus turn-level function-call correctness",
        skill_format="tool_rule_card + workflow_card",
        recommended_models=["glm-4.7", "claude-sonnet-4-6", "qwen3-32b"],
        saturation_note=(
            "Official multi-turn base top is high but not saturated; failures are "
            "interpretable as missing function, parameter, state, or long-context errors."
        ),
        engineering_cost="low",
        runnable_stage="implemented_adapter",
        notes="Aligned with SkillX-style 50 train / 150 test experiments.",
    ),
}


def get_benchmark(name: str) -> BenchmarkMetadata:
    try:
        return BENCHMARK_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown benchmark {name!r}. Available: {sorted(BENCHMARK_REGISTRY)}"
        ) from exc
