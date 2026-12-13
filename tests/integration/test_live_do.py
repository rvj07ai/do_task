"""Live integration test against DigitalOcean Inference API."""

from __future__ import annotations

import pytest

from app.providers.base import Delta, Done, InferenceRequest, Message, Usage
from app.providers.openai_compat import OpenAICompatProvider
from app.settings import settings


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_stream_has_usage() -> None:
    if not settings.do_model_access_key:
        pytest.skip("No API key set")

    provider = OpenAICompatProvider(
        base_url="https://inference.do-ai.run/v1",
        api_key=settings.do_model_access_key,
    )

    req = InferenceRequest(
        messages=[Message(role="user", content="Say hello in one word.")],
        model="deepseek-v4-flash-0731",
        max_tokens=10,
    )

    events = []
    async for event in provider.stream(req):
        events.append(event)

    deltas = [e for e in events if isinstance(e, Delta)]
    assert len(deltas) >= 1, "Expected at least one Delta"

    usages = [e for e in events if isinstance(e, Usage)]
    assert len(usages) == 1, "Expected exactly one Usage event"
    assert usages[0].input_tokens > 0
    assert usages[0].output_tokens > 0

    dones = [e for e in events if isinstance(e, Done)]
    assert len(dones) == 1, "Expected exactly one Done event"


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_list_models() -> None:
    if not settings.do_model_access_key:
        pytest.skip("No API key set")

    provider = OpenAICompatProvider(
        base_url="https://inference.do-ai.run/v1",
        api_key=settings.do_model_access_key,
    )

    models = await provider.list_models()
    assert len(models) > 0
    assert all(isinstance(m, str) for m in models)


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_mistral_stream() -> None:
    if not settings.do_model_access_key:
        pytest.skip("No API key set")

    provider = OpenAICompatProvider(
        base_url="https://inference.do-ai.run/v1",
        api_key=settings.do_model_access_key,
    )

    req = InferenceRequest(
        messages=[Message(role="user", content="Say hi in one word.")],
        model="mistral-3-14B",
        max_tokens=10,
    )

    events = []
    async for event in provider.stream(req):
        events.append(event)

    deltas = [e for e in events if isinstance(e, Delta)]
    assert len(deltas) >= 1
    dones = [e for e in events if isinstance(e, Done)]
    assert len(dones) == 1
