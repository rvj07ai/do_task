"""Live smoke tests for the active DigitalOcean Inference catalog."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.evaluators.judge import LLMJudge
from app.providers.base import Delta, Done, Failed, InferenceRequest, Message, Usage
from app.providers.openai_compat import OpenAICompatProvider
from app.registry.loader import load_registry
from app.settings import settings

ACTIVE_MODELS = (
    "deepseek-v4-flash-0731",
    "deepseek-v4-pro-0813",
    "deepseek-v4.1-flash",
    "glm-5.3-flash",
    "kimi-k2.6",
)
PROMPTS = (
    "Reply with exactly OK.",
    "Return a JSON object with the keys city and country for Paris, France. No markdown.",
)


def _provider() -> OpenAICompatProvider:
    return OpenAICompatProvider(
        base_url="https://inference.do-ai.run/v1",
        api_key=settings.do_model_access_key or "",
    )


@pytest.mark.live
@pytest.mark.asyncio
@pytest.mark.parametrize("model", ACTIVE_MODELS)
@pytest.mark.parametrize("prompt", PROMPTS)
async def test_active_model_stream_is_non_empty_and_complete(model: str, prompt: str) -> None:
    if not settings.do_model_access_key:
        pytest.skip("No API key set")

    events = []
    async for event in _provider().stream(
        InferenceRequest(
            messages=[Message(role="user", content=prompt)],
            model=model,
            max_tokens=128,
        )
    ):
        events.append(event)

    failures = [event for event in events if isinstance(event, Failed)]
    if failures:
        pytest.xfail(f"{model} unavailable: {[event.message for event in failures]}")
    deltas = [event for event in events if isinstance(event, Delta)]
    assert deltas, f"{model} returned no response text"
    assert "".join(event.text for event in deltas).strip(), f"{model} returned blank text"
    assert len([event for event in events if isinstance(event, Done)]) == 1
    usages = [event for event in events if isinstance(event, Usage)]
    assert len(usages) == 1, f"{model} did not return exactly one usage event"
    assert usages[0].input_tokens > 0
    assert usages[0].output_tokens > 0


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_catalog_contains_active_models() -> None:
    if not settings.do_model_access_key:
        pytest.skip("No API key set")
    available = set(await _provider().list_models())
    missing = [model for model in ACTIVE_MODELS if model not in available]
    if missing:
        pytest.xfail(f"Models unavailable to this account: {missing}")


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_advisory_judge_returns_valid_scores() -> None:
    if not settings.do_model_access_key:
        pytest.skip("No API key set")
    registry = load_registry(
        Path("config"),
        api_keys={"DO_MODEL_ACCESS_KEY": settings.do_model_access_key},
    )
    config = registry.evaluators["judge-v1"]
    assert config.judge_model_id
    judge = LLMJudge(config, _provider()._client, config.judge_model_id)
    results = await judge.evaluate(
        {
            "prompt": "What is an API? Answer in one sentence.",
            "system_prompt": "",
            "invocations": [
                {
                    "id": "live-judge-invocation",
                    "model_id": "deepseek-v4-flash",
                    "status": "completed",
                    "output_text": (
                        "An API is a defined interface that lets software systems communicate."
                    ),
                }
            ],
        }
    )
    assert len(results) == 1
    assert results[0].error is None, results[0].error
    assert set(results[0].scores) >= {
        "helpfulness",
        "correctness",
        "instruction_following",
        "concision",
    }
