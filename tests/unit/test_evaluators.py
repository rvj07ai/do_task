from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.evaluators.base import Evaluation
from app.evaluators.judge import LLMJudge, _extract_json
from app.registry.models import EvaluatorConfig


def _eval_config() -> EvaluatorConfig:
    return EvaluatorConfig(
        id="judge-v1",
        type="llm_judge",
        judge_model_id="test-model",
        rubric_version="1.0",
    )


def _comparison(invocations: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    if invocations is None:
        invocations = [
            {
                "id": "inv-1",
                "model_id": "model-a",
                "status": "completed",
                "output_text": "The answer is 42.",
            },
            {
                "id": "inv-2",
                "model_id": "model-b",
                "status": "failed",
                "output_text": "",
            },
        ]
    return {
        "prompt": "What is the answer?",
        "system_prompt": "Be concise.",
        "invocations": invocations,
    }


def _mock_client(response_content: str) -> AsyncMock:
    client = AsyncMock()
    choice = MagicMock()
    choice.message.content = response_content
    resp = MagicMock()
    resp.choices = [choice]
    client.chat.completions.create = AsyncMock(return_value=resp)
    return client


@pytest.mark.asyncio
async def test_judge_evaluates_completed_only() -> None:
    scores = {
        "helpfulness": 8,
        "correctness": 9,
        "instruction_following": 7,
        "concision": 8,
        "rationale": "Good response.",
    }
    client = _mock_client(json.dumps(scores))
    judge = LLMJudge(_eval_config(), client, "test-model")
    results = await judge.evaluate(_comparison())

    assert len(results) == 1
    assert results[0].invocation_id == "inv-1"
    assert results[0].model_id == "model-a"
    assert results[0].scores["helpfulness"] == 8
    assert results[0].rationale == "Good response."
    assert results[0].error is None


@pytest.mark.asyncio
async def test_judge_invalid_json_returns_error() -> None:
    client = _mock_client("not valid json at all")
    judge = LLMJudge(_eval_config(), client, "test-model")
    results = await judge.evaluate(_comparison())

    assert len(results) == 1
    assert results[0].error == "Judge returned invalid JSON"
    assert results[0].scores == {}


@pytest.mark.asyncio
async def test_judge_api_error_returns_error() -> None:
    client = AsyncMock()
    client.chat.completions.create = AsyncMock(side_effect=RuntimeError("API down"))
    judge = LLMJudge(_eval_config(), client, "test-model")
    results = await judge.evaluate(_comparison())

    assert len(results) == 1
    assert results[0].error == "Judge could not evaluate this response; retry the review."


@pytest.mark.asyncio
async def test_judge_skips_non_completed() -> None:
    invocations = [
        {"id": "inv-1", "model_id": "a", "status": "failed", "output_text": ""},
        {"id": "inv-2", "model_id": "b", "status": "cancelled", "output_text": ""},
    ]
    client = _mock_client("{}")
    judge = LLMJudge(_eval_config(), client, "test-model")
    results = await judge.evaluate(_comparison(invocations))

    assert results == []


@pytest.mark.asyncio
async def test_judge_uses_temperature_zero() -> None:
    scores = {
        "helpfulness": 5,
        "correctness": 5,
        "instruction_following": 5,
        "concision": 5,
        "rationale": "ok",
    }
    client = _mock_client(json.dumps(scores))
    judge = LLMJudge(_eval_config(), client, "test-model")
    await judge.evaluate(_comparison())

    call_kwargs = client.chat.completions.create.call_args
    assert call_kwargs.kwargs["temperature"] == 0.0
    assert call_kwargs.kwargs["max_tokens"] == 4096
    assert call_kwargs.kwargs["response_format"] == {"type": "json_object"}


@pytest.mark.asyncio
async def test_judge_strips_markdown_fences() -> None:
    scores_obj = {
        "helpfulness": 7,
        "correctness": 8,
        "instruction_following": 6,
        "concision": 9,
        "rationale": "ok",
    }
    scores_json = json.dumps(scores_obj)
    fenced = f"```json\n{scores_json}\n```"
    client = _mock_client(fenced)
    judge = LLMJudge(_eval_config(), client, "test-model")
    results = await judge.evaluate(_comparison())

    assert len(results) == 1
    assert results[0].error is None
    assert results[0].scores["helpfulness"] == 7


# ── _extract_json parser tests (real LLM response formats) ──


VALID_SCORES = {
    "helpfulness": 8,
    "correctness": 9,
    "instruction_following": 7,
    "concision": 8,
    "rationale": "Good response.",
}


def test_extract_json_plain() -> None:
    raw = json.dumps(VALID_SCORES)
    assert _extract_json(raw) == VALID_SCORES


def test_extract_json_fenced_with_json_tag() -> None:
    raw = f"```json\n{json.dumps(VALID_SCORES)}\n```"
    assert _extract_json(raw) == VALID_SCORES


def test_extract_json_fenced_without_json_tag() -> None:
    raw = f"```\n{json.dumps(VALID_SCORES)}\n```"
    assert _extract_json(raw) == VALID_SCORES


def test_extract_json_prose_before_json() -> None:
    raw = "Here is my evaluation:\n\n" + json.dumps(VALID_SCORES)
    assert _extract_json(raw) == VALID_SCORES


def test_extract_json_prose_before_and_after() -> None:
    raw = (
        "Based on my analysis, here are the scores:\n"
        + json.dumps(VALID_SCORES)
        + "\n\nI hope this helps!"
    )
    assert _extract_json(raw) == VALID_SCORES


def test_extract_json_prose_with_fenced_block() -> None:
    raw = (
        "Here is the evaluation result:\n\n"
        f"```json\n{json.dumps(VALID_SCORES)}\n```\n\n"
        "Let me know if you need anything else."
    )
    assert _extract_json(raw) == VALID_SCORES


def test_extract_json_whitespace_around() -> None:
    raw = f"\n\n  {json.dumps(VALID_SCORES)}  \n\n"
    assert _extract_json(raw) == VALID_SCORES


def test_extract_json_pretty_printed() -> None:
    raw = json.dumps(VALID_SCORES, indent=2)
    assert _extract_json(raw) == VALID_SCORES


def test_extract_json_pretty_printed_in_fence() -> None:
    raw = f"```json\n{json.dumps(VALID_SCORES, indent=2)}\n```"
    assert _extract_json(raw) == VALID_SCORES


def test_extract_json_no_json_at_all() -> None:
    with pytest.raises(json.JSONDecodeError):
        _extract_json("This response has no JSON at all.")


def test_extract_json_no_braces() -> None:
    with pytest.raises(json.JSONDecodeError):
        _extract_json("helpfulness: 8, correctness: 9")


def test_extract_json_broken_json_in_fence() -> None:
    raw = "```json\n{helpfulness: 8, broken}\n```"
    with pytest.raises(json.JSONDecodeError):
        _extract_json(raw)


def test_extract_json_thinking_tags_then_json() -> None:
    raw = "<think>Let me evaluate this carefully...</think>\n\n" + json.dumps(VALID_SCORES)
    assert _extract_json(raw) == VALID_SCORES


def test_extract_json_multiple_fences_uses_first() -> None:
    other = {"note": "not this one"}
    raw = f"```json\n{json.dumps(VALID_SCORES)}\n```\n\n```json\n{json.dumps(other)}\n```"
    assert _extract_json(raw) == VALID_SCORES


def test_extract_json_trailing_comma() -> None:
    raw = '{"helpfulness": 9, "correctness": 8, "rationale": "good",}'
    result = _extract_json(raw)
    assert result["helpfulness"] == 9


def test_extract_json_think_tags_with_fence() -> None:
    raw = (
        "<think>\nLet me think step by step...\nThe response is correct.\n</think>\n\n"
        "```json\n"
        + json.dumps(VALID_SCORES)
        + "\n```"
    )
    assert _extract_json(raw) == VALID_SCORES


def test_extract_json_deepseek_long_think() -> None:
    raw = (
        "<think>\n"
        "First, let me analyze the response...\n"
        "The helpfulness is high because...\n"
        "Correctness: the facts are accurate...\n"
        "Instruction following: fully compliant...\n"
        "Concision: appropriately brief.\n"
        "</think>\n\n"
        + json.dumps(VALID_SCORES)
    )
    assert _extract_json(raw) == VALID_SCORES


# ── Full judge flow with realistic LLM responses ──


@pytest.mark.asyncio
async def test_judge_handles_prose_wrapped_json() -> None:
    response = (
        "Here is my evaluation:\n\n" + json.dumps(VALID_SCORES) + "\n\nThis response was helpful."
    )
    client = _mock_client(response)
    judge = LLMJudge(_eval_config(), client, "test-model")
    results = await judge.evaluate(_comparison())

    assert len(results) == 1
    assert results[0].error is None
    assert results[0].scores["helpfulness"] == 8
    assert results[0].rationale == "Good response."


@pytest.mark.asyncio
async def test_judge_handles_fenced_no_json_tag() -> None:
    response = f"```\n{json.dumps(VALID_SCORES)}\n```"
    client = _mock_client(response)
    judge = LLMJudge(_eval_config(), client, "test-model")
    results = await judge.evaluate(_comparison())

    assert len(results) == 1
    assert results[0].error is None
    assert results[0].scores["correctness"] == 9


@pytest.mark.asyncio
async def test_judge_handles_thinking_prefix() -> None:
    response = (
        "<think>Analyzing the response quality...</think>\n"
        f"```json\n{json.dumps(VALID_SCORES)}\n```"
    )
    client = _mock_client(response)
    judge = LLMJudge(_eval_config(), client, "test-model")
    results = await judge.evaluate(_comparison())

    assert len(results) == 1
    assert results[0].error is None
    assert results[0].scores["concision"] == 8


@pytest.mark.asyncio
async def test_judge_handles_pretty_printed_response() -> None:
    response = json.dumps(VALID_SCORES, indent=2)
    client = _mock_client(response)
    judge = LLMJudge(_eval_config(), client, "test-model")
    results = await judge.evaluate(_comparison())

    assert len(results) == 1
    assert results[0].error is None
    assert len(results[0].scores) == 4


@pytest.mark.asyncio
async def test_judge_pure_prose_no_json_returns_error() -> None:
    response = (
        "The response was very helpful and accurate. I would rate it highly on all criteria."
    )
    client = _mock_client(response)
    judge = LLMJudge(_eval_config(), client, "test-model")
    results = await judge.evaluate(_comparison())

    assert len(results) == 1
    assert results[0].error == "Judge returned invalid JSON"


def test_evaluation_model() -> None:
    e = Evaluation(invocation_id="i1", model_id="m1", scores={"helpfulness": 8}, rationale="good")
    assert e.error is None
    d = e.model_dump()
    assert d["scores"]["helpfulness"] == 8

    e2 = Evaluation(invocation_id="i2", model_id="m2", error="failed")
    assert e2.scores == {}
    assert e2.rationale == ""
