from __future__ import annotations

import pytest

from app.providers.base import (
    Delta,
    ErrorCategory,
    Failed,
    InferenceRequest,
    Message,
)
from app.providers.fake import FakeProvider


def _req(prompt: str = "hello world") -> InferenceRequest:
    return InferenceRequest(
        messages=[Message(role="user", content=prompt)],
        model="fake-fast",
    )


async def _collect(provider: FakeProvider, req: InferenceRequest) -> list:  # type: ignore[type-arg]
    events = []
    async for event in provider.stream(req):
        events.append(event)
    return events


@pytest.mark.asyncio
async def test_deterministic_output() -> None:
    prov = FakeProvider(ttft_ms=0, tokens_per_s=0)
    events1 = await _collect(prov, _req("test prompt"))
    events2 = await _collect(prov, _req("test prompt"))
    deltas1 = [e.text for e in events1 if isinstance(e, Delta)]
    deltas2 = [e.text for e in events2 if isinstance(e, Delta)]
    assert deltas1 == deltas2
    assert len(deltas1) > 0


@pytest.mark.asyncio
async def test_different_seed_different_output() -> None:
    prov = FakeProvider(ttft_ms=0, tokens_per_s=0)
    events1 = await _collect(prov, _req("prompt A"))
    events2 = await _collect(prov, _req("prompt B"))
    text1 = "".join(e.text for e in events1 if isinstance(e, Delta))
    text2 = "".join(e.text for e in events2 if isinstance(e, Delta))
    assert text1 != text2


@pytest.mark.asyncio
async def test_emits_usage_then_done() -> None:
    prov = FakeProvider(ttft_ms=0, tokens_per_s=0)
    events = await _collect(prov, _req())
    types = [type(e).__name__ for e in events]
    assert "Usage" in types
    assert "Done" in types
    assert types.index("Usage") < types.index("Done")


@pytest.mark.asyncio
async def test_fail_rate_one_yields_failed() -> None:
    prov = FakeProvider(fail_rate=1.0, fail_kind=ErrorCategory.upstream_error)
    events = await _collect(prov, _req())
    assert len(events) == 1
    assert isinstance(events[0], Failed)
    assert events[0].category == ErrorCategory.upstream_error
    assert events[0].retryable is True


@pytest.mark.asyncio
async def test_fail_rate_zero_no_failure() -> None:
    prov = FakeProvider(ttft_ms=0, tokens_per_s=0, fail_rate=0.0)
    events = await _collect(prov, _req())
    failures = [e for e in events if isinstance(e, Failed)]
    assert len(failures) == 0
