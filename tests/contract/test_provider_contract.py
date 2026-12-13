"""Provider contract suite: any provider must pass these tests."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from app.providers.base import (
    Delta,
    Done,
    Failed,
    InferenceEvent,
    InferenceRequest,
    Message,
    Provider,
    Usage,
)
from app.providers.fake import FakeProvider


def _req() -> InferenceRequest:
    return InferenceRequest(
        messages=[Message(role="user", content="hello")],
        model="fake-fast",
    )


async def _collect(stream: AsyncIterator[InferenceEvent]) -> list[InferenceEvent]:
    return [event async for event in stream]


def provider_instances() -> list[Provider]:
    return [
        FakeProvider(ttft_ms=0, tokens_per_s=0, fail_rate=0.0),
    ]


@pytest.fixture(params=provider_instances(), ids=lambda p: type(p).__name__)
def provider(request: pytest.FixtureRequest) -> Provider:
    return request.param  # type: ignore[return-value]


@pytest.mark.asyncio
async def test_at_least_one_delta(provider: Provider) -> None:
    events = await _collect(provider.stream(_req()))
    deltas = [e for e in events if isinstance(e, Delta)]
    assert len(deltas) >= 1, "Provider must emit at least one Delta"


@pytest.mark.asyncio
async def test_exactly_one_terminal_event(provider: Provider) -> None:
    events = await _collect(provider.stream(_req()))
    terminals = [e for e in events if isinstance(e, (Done, Failed))]
    assert len(terminals) == 1, f"Expected exactly one terminal event, got {len(terminals)}"


@pytest.mark.asyncio
async def test_usage_before_done(provider: Provider) -> None:
    events = await _collect(provider.stream(_req()))
    usage_idx = None
    done_idx = None
    for i, e in enumerate(events):
        if isinstance(e, Usage) and usage_idx is None:
            usage_idx = i
        if isinstance(e, Done) and done_idx is None:
            done_idx = i
    if done_idx is not None:
        assert usage_idx is not None, "Usage must appear before Done"
        assert usage_idx < done_idx, "Usage must come before Done"


@pytest.mark.asyncio
async def test_failed_is_sole_terminal() -> None:
    prov = FakeProvider(fail_rate=1.0)
    events = await _collect(prov.stream(_req()))
    assert len(events) == 1
    assert isinstance(events[0], Failed)


@pytest.mark.asyncio
async def test_list_models(provider: Provider) -> None:
    models = await provider.list_models()
    assert isinstance(models, list)
    assert len(models) > 0
    assert all(isinstance(m, str) for m in models)
