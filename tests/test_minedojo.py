import copy
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from minedojo_code.client.dynamic_client import verify_outcome, _parse_task_target
from minedojo_code.client.llm_sdk.anthropic_client import _resolve_model
from minedojo_code.run import train, test as evaluate
from minedojo_code.run.tasks import TRAIN_TASKS, TEST_TASKS, DEP25_TASKS
from minedojo_code.skill_evolving import extract_skills, micro_maintenance, refactor
from minedojo_code.skill_evolving.credit_assigner import (
    CreditEvent,
    assign_credit,
    retrieved_or_used_skills,
)
from minedojo_code.skill_evolving.extractor_feedback import ExtractorFeedbackRules
from minedojo_code.skill_evolving.skill_manager.skill_store import (
    Skill,
    SkillStore,
    BundleCase,
)
from minedojo_code.skill_evolving.skill_refiner import RefineDecision
from minedojo_code.skill_evolving.macro_maintenance import (
    MaintenanceWindow,
    apply_conservative_credit_filter,
    run_macro_maintenance,
)
from minedojo_code.skill_evolving.overlap_graph import OverlapGraph, SegmentNode


def skill(name="cut", **kwargs):
    return Skill(
        name,
        "chop a log",
        f"def {name}(controller):\n    controller.attack()",
        **kwargs,
    )


def example_trace():
    return {
        "steps": [
            {"execution": {}},
            {
                "execution": {
                    "code": "def run(controller, obs): controller.attack()",
                    "steps_used": 7,
                    "result": {"status": "success"},
                },
            },
        ],
        "query": "harvest wood",
        "final_status": "success",
        "token_usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
    }


def test_split():
    train_ids = {t["task_id"] for t in TRAIN_TASKS}
    test_ids = {t["task_id"] for t in TEST_TASKS}
    assert len(train_ids) == len(test_ids) == 30
    assert len(DEP25_TASKS) == 25 and not train_ids & test_ids
    assert all(_parse_task_target(i) for i in train_ids | test_ids)
    assert (
        _parse_task_target("harvest_1_stone_pressure_plate")[0][0]
        == "stone_pressure_plate"
    )
    assert (
        _parse_task_target("harvest_1_furnace_with_crafting_table")[0][0] == "furnace"
    )


def test_verification_requires_evidence():
    resp = {
        "done": False,
        "result": {"status": "success"},
        "observation": {"inventory": {"name": ["cobblestone"], "quantity": [8]}},
    }
    task = "harvest_1_stone_forest"
    assert not verify_outcome(resp, task)[0]
    resp["done"] = True
    assert not verify_outcome(resp, task)[0]
    resp["observation"]["inventory"]["name"] = ["stone"]
    assert verify_outcome(resp, task)[0]
    resp["task_success"] = False
    assert not verify_outcome(resp, task)[0]
    resp["task_success"] = True
    assert verify_outcome(resp, "techtree_from_wood_to_stone_axe")[0]
    resp["observation"]["life_stats"] = {"life": 0}
    assert not verify_outcome(resp, task)[0]


def test_model_no_downgrade():
    assert _resolve_model("claude-sonnet-4-6") == ("claude-sonnet-4-6", False)
    assert _resolve_model("claude-opus-4-6")[0] == "claude-opus-4-6"


def test_sampling_and_indices(monkeypatch):
    trace = example_trace()
    monkeypatch.setattr(extract_skills, "build_llm_client", Mock())
    generate = Mock(return_value=[skill()])
    monkeypatch.setattr(extract_skills, "_llm_extract_segment", generate)
    store = SkillStore()
    new, _ = extract_skills.extract_skills_into_store(trace, store, as_pending=True)
    assert generate.call_count == 3 and len(new) == 1
    assert new[0].source_segments == ["1"] and store.get("cut").status == "pending"
    assert new[0].bundle.positive_cases[0].fragment["turns"][0]["turn_idx"] == 1


def test_credit_is_local_and_protected():
    store = SkillStore()
    store.add(skill())
    trace = {"steps": [{"step_injected_skills": ["cut"], "retrieved_skills": ["cut"]}]}
    assert retrieved_or_used_skills(trace) == ["cut"]
    report = assign_credit(
        task={"task_id": "x"},
        learn_trace=trace,
        verify_trace=None,
        verify_success=False,
        relevant_skills=["cut"],
        store=store,
        enable_llm=False,
    )
    assert report.for_skill("cut").judgment == "uncertain"
    events = [
        CreditEvent("cut", judgment=j)
        for j in ("harmful", "harmful", "helpful", "helpful")
    ]
    for event in events:
        store.credit_increment("cut", judgment=event.judgment, used=False, round_idx=0)
    assert store.get("cut").exposure_count == 4 and store.get("cut").used_count == 0
    assert not apply_conservative_credit_filter(store=store, credit_events=events)[0]
    assert apply_conservative_credit_filter(store=store, credit_events=events[:3])[
        0
    ] == ["cut"]


@pytest.mark.parametrize("good", [False, True])
def test_revision_gate(monkeypatch, good, tmp_path):
    parent = skill(used_count=3, helpful_count=2)
    parent.bundle.positive_cases.append(
        BundleCase("case", "positive", {"turns": [{"code": "cut(c)"}]})
    )
    store = SkillStore()
    store.add(parent)
    proposal = copy.deepcopy(parent)
    proposal.code = "def cut(c): return 1" if good else "def cut(): return 1"
    decision = RefineDecision("cut", "refine_minor", new_skill=proposal)
    monkeypatch.setattr(
        micro_maintenance, "refine_skill_llm", Mock(return_value=decision)
    )
    micro_maintenance._maintain_one(
        store=store,
        name="cut",
        failed_cases_seed=[],
        round_idx=1,
        credit_event=CreditEvent("cut", refinement_required=True),
    )
    store.save(tmp_path / "store.json")
    current = SkillStore.load(tmp_path / "store.json").get("cut")
    if good:
        assert current.version == 2 and current.used_count == current.helpful_count == 0
        assert current.rollback()
    assert (
        current.code == parent.code and current.used_count == 3 and current.version == 1
    )


def test_cross_task_graph_and_refactor():
    store = SkillStore()
    graph = OverlapGraph()
    for i, name in enumerate(("a", "z")):
        store.add(skill(name, source_task_id=name))
        graph.incremental_update(
            trace_segments=[SegmentNode(name, "chop log", {"attack"}, name)],
            active_skills=store.active_skills(),
            pending_skills=[],
            current_round=i,
        )
    assert ("seg::a", "seg::z") in graph.edges
    client = Mock()
    client.generate.return_value = json.dumps(
        {
            "action": "merge",
            "name": "a",
            "description": "chop",
            "code": skill("a").code,
        }
    )
    bank = ExtractorFeedbackRules(
        role="refactorer", llm_rules=[{"text": "combine carefully"}]
    )
    hook = refactor.build_clique_refactor_hook(llm_client=client, role_feedback=bank)
    result = hook(store, MaintenanceWindow(0, ["a", "z"]), overlap_graph=graph)
    assert result["attempts"][0]["passed"]
    assert store.get("z").status == "disabled" and store.get("a").version == 2
    assert store.get("a").source_role == "refactorer"
    assert "combine carefully" in client.generate.call_args.kwargs["system"]
    assert "chop log" in client.generate.call_args.kwargs["user"]


def test_role_replay_and_fallback():
    store = SkillStore()
    banks = {
        role: ExtractorFeedbackRules(role=role)
        for role in ("extractor", "refiner", "refactorer")
    }
    events = []
    for role in banks:
        store.add(skill(role, source_role=role, helpful_count=1))
        events.append(CreditEvent(role, "helpful"))
    client = Mock()
    client.generate.return_value = json.dumps(
        {
            "analysis": "useful",
            "summary": "stable",
            "rules": [{"text": f"rule {i}"} for i in range(9)],
        }
    )
    run_macro_maintenance(
        store=store,
        window=MaintenanceWindow(0, ["x"], events, 1),
        extractor_feedback=banks["extractor"],
        role_feedback=banks,
        trl_llm_client=client,
    )
    assert client.generate.call_count == 3
    for role, bank in banks.items():
        assert len(bank.llm_rules) == 5
        assert [r["skill_name"] for r in bank.replay] == [role]
        client.generate.return_value = '{"rules":[{"text":"invalid"}]}'
        bank.refresh_llm_rules(bank.replay, llm_client=client)
        assert bank.llm_rules[0]["text"] == "rule 0"


def test_train_then_frozen_evaluation(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(evaluate, "RESULTS_DIR", tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setenv("SKILL_LOCAL_STORE_JSON", str(tmp_path / "store.json"))
    monkeypatch.setattr(train, "build_llm_client", Mock())
    monkeypatch.setattr(extract_skills, "build_llm_client", Mock())
    monkeypatch.setattr(
        extract_skills, "_llm_extract_segment", Mock(return_value=[skill()])
    )

    def rollout(**kwargs):
        path = Path(kwargs["case_dir"]) / "trace.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(example_trace()))
        if kwargs.get("held_out"):
            assert kwargs["store_path_override"] != tmp_path / "store.json"
        return dict(trace_path=str(path), success=True, exit_code=0, duration_s=1.0)

    monkeypatch.setattr(train, "run_one_task", rollout)
    monkeypatch.setattr(evaluate, "run_one_task", rollout)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--limit",
            "5",
            "--test-category",
            "all",
            "--test-limit",
            "1",
            "--fresh",
            "--experiment",
            "test",
        ],
    )
    assert train.run_train(train.parse_args()) == 0
    data = json.loads((tmp_path / "test.json").read_text())
    assert data["macro_windows"][0]["graph_stats"]["n_segments"] == 5
    assert data["train_tokens"]["total_tokens"] == 110
    assert data["test_results"]["test_tokens"]["total_tokens"] == 11
    original = (tmp_path / "store.json").read_bytes()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "test",
            "--mode",
            "evolve",
            "--store-path",
            str(tmp_path / "store.json"),
            "--limit",
            "1",
            "--experiment",
            "eval",
        ],
    )
    assert evaluate.main() == 0
    summary = json.loads((tmp_path / "eval.json").read_text())
    assert summary["success_rate"] == 1 and summary["total_env_steps"] == 7
    assert (tmp_path / "store.json").read_bytes() == original
    assert not SkillStore.load(tmp_path / "eval/frozen_store.json").skills


def test_merge_respects_nonleader_contracts_and_dependents():
    store = SkillStore()
    leader, other = skill("chop"), skill("cut")
    case = BundleCase(
        "prior",
        "positive",
        {"turns": [{"code": "obs = {}"}, {"code": "cut(c, count=3)"}]},
    )
    other.bundle.positive_cases.append(case)
    store.add(leader)
    store.add(other)
    client = Mock()
    client.generate.return_value = json.dumps(
        {"action": "merge", "name": "chop", "code": leader.code}
    )
    merged, _ = refactor._llm_merge([leader, other], llm_client=client)
    assert not refactor._gate_bundle_test(merged, store)[0]
    assert not leader.bundle.all_cases() and "source_callable" not in case.fragment
    merged.code = "def chop(c, *, count=1): return count"
    assert refactor._gate_bundle_test(merged, store)[0]
    store.add(Skill("collect", "get log", "def collect(c): cut(c)"))
    assert not refactor._gate_bundle_test(merged, store)[0]


def test_weighted_graph_and_purity():
    graph = OverlapGraph()
    nodes = [
        SegmentNode(
            name, "craft planks", {"craft"}, name, [1.0, 0.0], {"error": "missing wood"}
        )
        for name in ("a", "b")
    ]
    graph.incremental_update(
        trace_segments=nodes, active_skills=[], pending_skills=[], current_round=0
    )
    (edge,) = graph.edges["seg::a", "seg::b"]
    assert edge.weight == pytest.approx(1.0)
    assert set(edge.metadata["purity"]) == {"tool", "embedding", "error"}
    nodes[1].text, nodes[1].embedding, nodes[1].metadata = (
        "collect stone",
        [0.0, 1.0],
        {},
    )
    graph.incremental_update(
        trace_segments=nodes[1:], active_skills=[], pending_skills=[], current_round=1
    )
    assert not graph.edges


def test_bad_state_cannot_silently_restart(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="Invalid experiment summary"):
        train.load_existing_summary(path)
    with pytest.raises(ValueError, match="Invalid skill store"):
        SkillStore.load(path)
    train.save_summary(path, {"rounds": []})
    assert train.load_existing_summary(path) == {"rounds": []}
