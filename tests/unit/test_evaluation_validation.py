"""Offline cross-language validation using real platform datasets and evaluators.

Set NODE_BINARY if Node is not on PATH. Missing Node is a failure, not a skip.
Provider transport is mocked; production scoring and ranking are exercised.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.decision import recommend
from app.evaluators.deterministic_json import evaluate_json_output
from app.evaluators.judge import LLMJudge
from app.registry import load_registry

ROOT = Path(__file__).resolve().parents[2]


def browser_results(batch: dict) -> dict:
    node = os.environ.get("NODE_BINARY") or shutil.which("node")
    assert node, "Node is required for evaluation validation; set NODE_BINARY or add Node to PATH."
    result = subprocess.run(
        [node, str(ROOT / "tests/evaluation_bridge.mjs")],
        input=json.dumps({"batch": batch}),
        capture_output=True,
        text=True,
        timeout=20,
        cwd=ROOT,
        check=True,
    )
    return json.loads(result.stdout)


async def dataset(usecase: str) -> dict:
    registry = load_registry(ROOT / "config", api_keys={"DO_MODEL_ACCESS_KEY": "offline"})
    uc = registry.usecases[usecase]
    source = registry.datasets[uc.dataset_id]
    examples = [e for e in source.examples if e.usecase_id == usecase][:10]
    assert len(examples) == 10
    batch = {
        "usecase_id": usecase,
        "criteria": uc.criteria,
        "model_ids": ["A", "B"],
        "status": "completed",
        "children": [],
    }
    for index, example in enumerate(examples):
        run = {
            "prompt": example.prompt,
            "invocations": [],
            "evaluations": [],
            "evaluator_id": uc.default_evaluator_id,
            "evaluator_version": "1.0",
        }
        for model in batch["model_ids"]:
            invocation = {
                "id": f"{index}-{model}",
                "model_id": model,
                "status": "completed",
                "output_text": json.dumps(example.reference_answer),
                "cost_usd": 0.02 if model == "A" else 0.01,
                "total_ms": 100 if model == "A" else 200,
            }
            run["invocations"].append(invocation)
            if usecase == "extract-json":
                ev = evaluate_json_output(
                    invocation_id=invocation["id"],
                    model_id=model,
                    output=invocation["output_text"],
                    schema=example.json_schema,
                    reference_answer=example.reference_answer,
                )
            else:
                config = registry.evaluators["judge-v1"].model_copy(
                    update={"criteria": uc.criteria}
                )
                scores = dict.fromkeys(uc.criteria, 9 if model == "A" else 8)
                response = SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(scores)))]
                )
                client = SimpleNamespace(
                    chat=SimpleNamespace(
                        completions=SimpleNamespace(create=AsyncMock(return_value=response))
                    )
                )
                ev = (
                    await LLMJudge(config, client, "offline-judge").evaluate(
                        {**run, "invocations": [invocation]}
                    )
                )[0]
            assert ev.error is None
            run["evaluations"].append(ev.model_dump())
        batch["children"].append(
            {
                "example": {"id": example.id, "reference_answer": example.reference_answer},
                "run": run,
            }
        )
    return batch


@pytest.mark.asyncio
@pytest.mark.parametrize("usecase", ["general", "summarise", "extract-json"])
@pytest.mark.parametrize(
    "scenario",
    [
        "baseline",
        "one_response_missing",
        "three_responses_missing",
        "two_reviews_missing",
        "three_reviews_missing",
        "cost_missing",
        "latency_missing",
        "recovered",
        "order_invariance",
    ],
)
async def test_real_dataset_evidence_pipeline(usecase: str, scenario: str) -> None:
    batch = await dataset(usecase)
    baseline = copy.deepcopy(batch)
    if "response" in scenario:
        count = 1 if scenario == "one_response_missing" else 3
        for child in batch["children"][:count]:
            child["run"]["invocations"][1]["status"] = "failed"
    if "reviews_missing" in scenario or scenario == "recovered":
        count = 3 if scenario == "three_reviews_missing" else 2
        for child in batch["children"][:count]:
            child["run"]["evaluations"][1] = {
                "invocation_id": child["run"]["invocations"][1]["id"],
                "error": "Evaluator unavailable",
                "scores": {},
            }
    if scenario in {"cost_missing", "latency_missing"}:
        key = "cost_usd" if scenario == "cost_missing" else "total_ms"
        for child in batch["children"]:
            child["run"]["invocations"][1][key] = None
    if scenario == "recovered":
        before = browser_results(batch)
        assert before["rows"][0]["common_quality"] == 8
        batch = baseline
    if scenario == "order_invariance":
        expected = browser_results(batch)
        batch["children"].reverse()
        batch["model_ids"].reverse()
        actual = browser_results(batch)
        assert actual["decisions"] == expected["decisions"]
        return
    result = browser_results(batch)
    rows, decisions = result["rows"], result["decisions"]
    missing = {
        "one_response_missing": 1,
        "three_responses_missing": 3,
        "two_reviews_missing": 2,
        "three_reviews_missing": 3,
    }.get(scenario, 0)
    assert all(row["common_quality"] == 10 - missing for row in rows)
    if missing == 3:
        assert all(not decision["winners"] for decision in decisions.values())
        return
    if scenario == "cost_missing":
        assert rows[0]["comparable_cost"] is None
        assert not decisions["cost"]["winners"]
        assert decisions["quality"]["winners"] == ["A"]
        return
    if scenario == "latency_missing":
        assert rows[0]["comparable_latency"] is None
        assert not decisions["latency"]["winners"]
        assert decisions["quality"]["winners"] == (["B"] if usecase == "extract-json" else ["A"])
        return
    if scenario == "two_reviews_missing" and usecase == "extract-json":
        # Missing deterministic results reduce schema evidence to 8/10.
        assert rows[1]["schema_percent"] == 80
        assert decisions["quality"]["winners"] == ["B"]
        assert decisions["cost"]["winners"] == ["B"]
        assert decisions["latency"]["winners"] == ["A"]
        return
    assert decisions["cost"]["winners"] == ["B"]
    assert decisions["latency"]["winners"] == ["A"]
    assert decisions["quality"]["winners"] == (["B"] if usecase == "extract-json" else ["A"])
    operational_count = 9 if scenario == "one_response_missing" else 10
    assert rows[0]["comparable_cost"] == pytest.approx(operational_count * 0.02)
    assert rows[1]["comparable_cost"] == pytest.approx(operational_count * 0.01)
    assert rows[0]["comparable_latency"] == 100
    assert rows[1]["comparable_latency"] == 200
    if usecase != "extract-json":
        assert rows[0]["comparable_advisory_mean"] == 9
        assert rows[1]["comparable_advisory_mean"] == 8


@pytest.mark.asyncio
@pytest.mark.parametrize("usecase", ["general", "summarise", "extract-json"])
@pytest.mark.parametrize("objective", ["quality", "cost", "latency"])
async def test_single_example_matches_one_row_dataset(usecase: str, objective: str) -> None:
    batch = await dataset(usecase)
    batch["children"] = batch["children"][:1]
    run = batch["children"][0]["run"]
    order = {
        "quality": ["cost", "speed"],
        "cost": ["quality", "speed"],
        "latency": ["quality", "cost"],
    }
    result = recommend(
        run,
        priority="speed" if objective == "latency" else objective,
        minimum_score=9 if usecase == "extract-json" else 7,
        require_schema_pass=usecase == "extract-json",
        require_common_evidence=True,
        tie_breakers=order[objective],
    )
    assert browser_results(batch)["decisions"][objective]["winners"] == [result["recommendation"]]
    run["invocations"][1]["status"] = "failed"
    result = recommend(
        run,
        priority="speed" if objective == "latency" else objective,
        require_common_evidence=True,
    )
    assert result["recommendation"] is None
    assert browser_results(batch)["decisions"][objective]["winners"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failures", [1, 2])
@pytest.mark.parametrize("failure", ["invalid_json", "missing_field", "wrong_value"])
async def test_json_negative_evidence_thresholds(failures: int, failure: str) -> None:
    batch = await dataset("extract-json")
    registry = load_registry(ROOT / "config", api_keys={"DO_MODEL_ACCESS_KEY": "offline"})
    examples = [
        e for e in registry.datasets["starter"].examples if e.usecase_id == "extract-json"
    ][:10]
    for index in range(failures):
        child = batch["children"][index]
        example = examples[index]
        value = dict(example.reference_answer)
        key = next(iter(value))
        if failure == "missing_field":
            del value[key]
        elif failure == "wrong_value":
            value[key] = "wrong"
        output = "not json" if failure == "invalid_json" else json.dumps(value)
        child["run"]["evaluations"][1] = evaluate_json_output(
            invocation_id=child["run"]["invocations"][1]["id"],
            model_id="B",
            output=output,
            schema=example.json_schema,
            reference_answer=example.reference_answer,
        ).model_dump()
    result = browser_results(batch)
    row = result["rows"][1]
    assert row["common_quality"] == 10  # Bad responses are still evidence.
    expected_fields = sum(len(e.reference_answer) for e in examples)
    lost = (
        sum(len(e.reference_answer) for e in examples[:failures])
        if failure == "invalid_json"
        else failures
    )
    assert row["comparable_field_percent"] == pytest.approx(
        100 * (expected_fields - lost) / expected_fields
    )
    assert row["schema_percent"] == (100 if failure == "wrong_value" else 100 - failures * 10)
    assert result["decisions"]["cost"]["winners"] == ["B"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size,missing,eligible",
    [(1, 1, False), (3, 1, False), (5, 1, True), (10, 2, True), (10, 3, False)],
)
async def test_coverage_boundary(size: int, missing: int, eligible: bool) -> None:
    batch = await dataset("general")
    batch["children"] = batch["children"][:size]
    for child in batch["children"][:missing]:
        child["run"]["evaluations"].pop()
    result = browser_results(batch)
    assert bool(result["decisions"]["quality"]["winners"]) is eligible


@pytest.mark.asyncio
async def test_judge_version_mismatch_abstains_and_threshold_is_inclusive() -> None:
    batch = await dataset("summarise")
    for child in batch["children"]:
        for index, ev in enumerate(child["run"]["evaluations"]):
            ev["scores"] = dict.fromkeys(batch["criteria"], 7 if index == 0 else 6)
    result = browser_results(batch)
    assert all(d["winners"] == ["A"] for d in result["decisions"].values())
    batch["children"][0]["run"]["evaluator_version"] = "different"
    result = browser_results(batch)
    assert all(d["winners"] == [] for d in result["decisions"].values())


@pytest.mark.asyncio
async def test_four_models_use_global_intersection_not_pairwise_survivors() -> None:
    batch = await dataset("general")
    batch["model_ids"] += ["C", "D"]
    for index, child in enumerate(batch["children"]):
        run = child["run"]
        for model in ["C", "D"]:
            inv = {**run["invocations"][0], "id": f"{index}-{model}", "model_id": model}
            run["invocations"].append(inv)
            run["evaluations"].append(
                {**run["evaluations"][0], "invocation_id": inv["id"], "model_id": model}
            )
    for index, model_index in enumerate([1, 2, 3]):
        batch["children"][index]["run"]["invocations"][model_index]["status"] = "failed"
    result = browser_results(batch)
    assert all(row["common_quality"] == 7 for row in result["rows"])
    assert all(d["winners"] == [] for d in result["decisions"].values())


@pytest.mark.asyncio
async def test_micro_average_uses_field_counts_not_mean_percentages() -> None:
    batch = await dataset("extract-json")
    batch["children"] = batch["children"][:2]
    for index, child in enumerate(batch["children"]):
        count = 1 if index == 0 else 9
        child["example"]["reference_answer"] = dict.fromkeys(range(count), "value")
        for ev in child["run"]["evaluations"]:
            ev["scores"]["reference_fields_correct"] = count
    batch["children"][0]["run"]["evaluations"][1]["scores"]["reference_fields_correct"] = 0
    result = browser_results(batch)
    assert result["rows"][1]["comparable_field_percent"] == 90  # Not (0 + 100) / 2.
    assert result["decisions"]["cost"]["winners"] == ["B"]


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [0, 11, -1, 8.5, True])
async def test_judge_rejects_invalid_score_values(value: object) -> None:
    reg = load_registry(ROOT / "config", api_keys={"DO_MODEL_ACCESS_KEY": "offline"})
    config = reg.evaluators["judge-v1"].model_copy(
        update={"criteria": reg.usecases["general"].criteria}
    )
    scores = dict.fromkeys(config.criteria, 8)
    scores[config.criteria[0]] = value
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(scores)))]
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=response)))
    )
    result = await LLMJudge(config, client, "offline").evaluate(
        {
            "prompt": "Question",
            "invocations": [
                {"id": "test", "model_id": "A", "status": "completed", "output_text": "Answer"}
            ],
        }
    )
    assert result[0].error is not None
    assert result[0].scores == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["empty_then_valid", "invalid_twice", "transport_failure"])
async def test_judge_failure_and_recovery_preserve_evidence(mode: str) -> None:
    reg = load_registry(ROOT / "config", api_keys={"DO_MODEL_ACCESS_KEY": "offline"})
    config = reg.evaluators["judge-v1"].model_copy(
        update={"criteria": reg.usecases["general"].criteria}
    )

    def response(text: str) -> SimpleNamespace:
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    good = response(json.dumps(dict.fromkeys(config.criteria, 9)))
    effects = {
        "empty_then_valid": [response(""), good],
        "invalid_twice": [response("invalid"), response("invalid")],
        "transport_failure": [TimeoutError("offline injected timeout")],
    }
    create = AsyncMock(side_effect=effects[mode])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    results = await LLMJudge(config, client, "offline").evaluate(
        {
            "prompt": "Question",
            "invocations": [
                {"id": "test", "model_id": "A", "status": "completed", "output_text": "Answer"}
            ],
        }
    )
    assert create.call_count == (1 if mode == "transport_failure" else 2)
    assert all(call.kwargs["max_tokens"] == 4096 for call in create.call_args_list)
    if mode == "empty_then_valid":
        assert results[0].error is None
        assert set(results[0].scores.values()) == {9}
    else:
        assert results[0].error
        assert results[0].scores == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("objective", ["quality", "cost", "latency"])
async def test_exact_ties_abstain_without_identity_bias(objective: str) -> None:
    batch = await dataset("general")
    for child in batch["children"]:
        child["run"]["invocations"][1].update(cost_usd=0.02, total_ms=100)
        child["run"]["evaluations"][1]["scores"] = dict.fromkeys(batch["criteria"], 9)
    result = browser_results(batch)
    assert set(result["decisions"][objective]["winners"]) == {"A", "B"}
    assert "tied" in result["decisions"][objective]["reason"]
