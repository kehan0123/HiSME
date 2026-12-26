import asyncio
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

import bfcl
from bfcl import experiment as exp
from bfcl.call_utils import parse_call, call_to_source
from bfcl.manifest import (
    validate_curated_manifest,
    build_curated_related_task_manifest,
    tasks_from_manifest,
)
from bfcl.models import BFCLToolCall
from bfcl.scoring import score_bfcl_official
from bfcl.skill_repository import llm_maintenance
from bfcl.skill_repository.store import ArtifactStore
from bfcl.skill_repository.types import SkillArtifact
from common.runtime import SkillRetriever, RuntimeConfig

SPLIT = Path(bfcl.__file__).parent / "splits/related_150_50.json"


def test_paper_split_and_duplicates():
    manifest = json.loads(SPLIT.read_text())
    assert validate_curated_manifest(manifest)["ok"]
    manifest["train_task_ids"][0] = manifest["train_task_ids"][1]
    assert not validate_curated_manifest(manifest)["ok"]


def test_roundtrip_arguments():
    src = "post_tweet('trip', tags=['one'], mentions=[])"
    assert (
        call_to_source(*parse_call(src))
        == "post_tweet('trip',tags=['one'],mentions=[])"
    )


def test_filter_counts_and_version(monkeypatch):
    monkeypatch.setenv("BFCL_CREDIT_POSITIVE_PROTECT_THRESHOLD", "2")
    store = ArtifactStore(
        [SkillArtifact(n, "workflow", "desc", "body") for n in ("a", "b")]
    )
    exp._apply_skill_credit_filter(
        store=store,
        threshold=2,
        credit_summary=[
            {
                "skill_name": "a",
                "harmful_count": 2,
                "helpful_count": 1,
                "negative_margin": 1,
            },
            {
                "skill_name": "b",
                "harmful_count": 5,
                "helpful_count": 2,
                "negative_margin": 3,
            },
        ],
    )
    assert store.get("a").is_disabled()
    assert not store.get("b").is_disabled()
    rows = []
    exp._record_versioned_events(store, rows, [{"skill_name": "b"}])
    store.get("b").version += 1
    assert not exp._current_version_events(store, rows)


def test_separate_replay(monkeypatch):
    monkeypatch.delenv("BFCL_TRL_EXTRACTOR_REFINER_REPLAY_PROB", raising=False)
    buffer = {"extractor": [{"id": 1}], "refiner_revision": [{"id": 2}]}
    assert exp._sample_replay_rows_for_role(buffer, "extractor") == [{"id": 1}]
    assert exp._sample_replay_rows_for_role(buffer, "refiner") == [{"id": 2}]


def test_strict_embeddings_and_key_separation(monkeypatch):
    from common import runtime

    for key in (
        "OPENAI_API_TYPE",
        "OPENAI_API_KEY",
        "OPENAI_EMBEDDING_API_KEY",
        "OPENAI_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
    cfg = RuntimeConfig()
    assert not cfg.llm["embedding"].api_key
    monkeypatch.setattr(runtime, "config", cfg)
    with pytest.raises(RuntimeError):
        SkillRetriever().generate_embedding("hello", strict=True)


def test_incomplete_update_keeps_old_rules(monkeypatch):
    monkeypatch.setenv("MAINTENANCE_ROLE_RULE_USE_JSON", "0")
    reply = AsyncMock(return_value='{"rules":[{"text":"bad"}]}')
    monkeypatch.setattr(llm_maintenance, "_ask_text", reply)
    result = asyncio.run(
        llm_maintenance.update_role_rules_from_feedback_llm(
            role_name="extractor",
            current_rules=[{"text": "keep"}],
            feedback_rows=[{"id": "t"}],
            llm_config="default",
            model_name=None,
        )
    )
    assert [r["text"] for r in result["rules"]] == ["keep"]


@pytest.mark.skipif(
    not os.getenv("BFCL_OFFICIAL_UNPACK"), reason="requires unpacked bfcl-eval wheel"
)
def test_official_reference_replay(tmp_path):
    packaged = json.loads(SPLIT.read_text())
    rebuilt = build_curated_related_task_manifest(cache_dir=tmp_path)
    for k in ("train_task_ids", "test_task_ids"):
        assert packaged[k] == rebuilt[k]
    train, test = tasks_from_manifest(
        packaged, cache_dir=tmp_path, data_source="bfcl_eval_bundle"
    )
    for task in train + test:
        calls = [
            BFCLToolCall(*parse_call(call), i)
            for i, turn in enumerate(task.expected)
            for call in turn
        ]
        check = score_bfcl_official(calls, task)
        assert check.get("valid") is True, (task.task_id, check)


@pytest.mark.skipif(
    not os.getenv("BFCL_OFFICIAL_UNPACK"), reason="requires unpacked bfcl-eval wheel"
)
def test_evolve_cli_with_offline_executor(monkeypatch, tmp_path):
    import sys
    from bfcl import adapter
    from bfcl.tool_clients import ToolApiClient, ToolModelResponse
    from common import runtime

    class OfflineExecutor(ToolApiClient):
        async def ask(self, **kwargs):
            return ToolModelResponse(
                "done", [], {"role": "assistant", "content": "done"}
            )

    monkeypatch.setattr(
        adapter, "_make_tool_api_client", lambda **kw: OfflineExecutor()
    )
    monkeypatch.setattr(runtime.config.llm["default"], "api_key", "offline")
    monkeypatch.setattr(runtime.config.llm["embedding"], "api_key", "")
    monkeypatch.setenv("BFCL_ENABLE_REFACTOR", "0")
    extract = AsyncMock(return_value=[])
    monkeypatch.setattr(exp, "extract_bfcl_skill_artifacts_llm", extract)
    output = tmp_path / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bfcl",
            "--mode",
            "evolve",
            "--expected-train-size",
            "5",
            "--expected-test-size",
            "1",
            "--manifest",
            str(tmp_path / "split.json"),
            "--cache-dir",
            str(tmp_path / "data"),
            "--output",
            str(output),
        ],
    )
    exp.main()
    result = json.loads(output.read_text())
    assert result["benchmark"] == "bfcl_v4"
    assert extract.await_count == 15
    assert result["config_summary"]["macro_maintenance_step"] == 5
    assert result["test_summary"]["official_valid_rate"] == 0
    assert result["test_summary"]["avg_score_source"] == "call_f1"
    assert result["test_summary"]["avg_score"] == result["test_summary"]["avg_call_f1"]
    # Reusing a tag across methods must not carry a trained library into a static run.
    monkeypatch.setattr(sys, "argv", sys.argv + ["--static"])
    with pytest.raises(ValueError, match="Checkpoint split"):
        exp.main()


def test_key_routing(monkeypatch):
    from minedojo_code.skill_evolving.embedding_config import embedding_credentials

    for name in (
        "ANTHROPIC_BASE_URL",
        "SKILL_EMBEDDING_API_KEY",
        "OPENAI_EMBEDDING_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_BASE", "https://example.invalid")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "native-key")
    monkeypatch.setenv("OPENAI_API_KEY", "compatible-key")
    monkeypatch.setenv("OPENAI_API_TYPE", "anthropic")
    assert not RuntimeConfig().llm["default"].base_url
    monkeypatch.setenv("OPENAI_API_TYPE", "openai")
    monkeypatch.setenv("OPENAI_EMBEDDING_API_BASE", "https://embedding.invalid")
    cfg = RuntimeConfig()
    assert cfg.llm["default"].api_key == "compatible-key"
    assert not cfg.llm["embedding"].api_key
    monkeypatch.setenv("SKILL_EMBEDDING_BASE_URL", "https://embedding.invalid")
    assert not embedding_credentials()[0]


def test_missing_official_verdict_marks_result_incomplete():
    from bfcl.core.runner import _aggregate

    summary = _aggregate(
        "bfcl_v4",
        "test",
        "offline",
        "default",
        0,
        [
            {
                "runs": [
                    {"metrics": {"official_valid": True}, "score": 1.0},
                    {"metrics": {"exception": "timeout"}},
                ]
            }
        ],
    )
    assert summary["official_valid_rate"] is None
    assert summary["official_scored_runs"] == summary["official_missing_runs"] == 1
