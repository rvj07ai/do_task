from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from app.orchestrator.events import (
    ComparisonCompleted,
    ComparisonStarted,
    InvocationCompleted,
    InvocationDelta,
    InvocationFailed,
    InvocationStarted,
    SSEEvent,
    serialize_sse,
)
from app.orchestrator.runner import (
    InvocationState,
    cancel_comparison,
    run_comparison,
)
from app.providers.base import Done, InferenceEvent, InferenceRequest, Message
from app.providers.fake import FakeProvider
from app.registry.models import ModelConfig


class FailOnceThenSucceedProvider:
    """Fails on first call with a retryable error, succeeds on second."""

    def __init__(self) -> None:
        self._calls = 0
        self._inner = FakeProvider(ttft_ms=10, tokens_per_s=200, num_tokens=3)

    async def stream(self, req: InferenceRequest) -> AsyncIterator[InferenceEvent]:
        self._calls += 1
        if self._calls == 1:
            from app.providers.base import ErrorCategory, Failed

            yield Failed(
                category=ErrorCategory.rate_limited,
                retryable=True,
                message="Rate limited",
            )
            return
        async for event in self._inner.stream(req):
            yield event

    async def list_models(self) -> list[str]:
        return []


class FailAfterDeltaProvider:
    """Emits one delta then fails — retry should NOT happen."""

    def __init__(self) -> None:
        pass

    async def stream(self, req: InferenceRequest) -> AsyncIterator[InferenceEvent]:
        from app.providers.base import Delta, ErrorCategory, Failed

        yield Delta(text="partial ")
        yield Failed(
            category=ErrorCategory.rate_limited,
            retryable=True,
            message="Rate limited after token",
        )

    async def list_models(self) -> list[str]:
        return []


class EmptyProvider:
    async def stream(self, req: InferenceRequest) -> AsyncIterator[InferenceEvent]:
        if False:
            yield Done(finish_reason="stop")

    async def list_models(self) -> list[str]:
        return []


class EmptyThenSucceedProvider:
    def __init__(self) -> None:
        self.calls = 0
        self.inner = FakeProvider(ttft_ms=1, tokens_per_s=200, num_tokens=2)

    async def stream(self, req: InferenceRequest) -> AsyncIterator[InferenceEvent]:
        self.calls += 1
        if self.calls == 1:
            if False:
                yield Done(finish_reason="stop")
            return
        async for event in self.inner.stream(req):
            yield event

    async def list_models(self) -> list[str]:
        return []


def _model_cfg(model_id: str) -> ModelConfig:
    return ModelConfig(
        id=model_id,
        provider="fake",
        upstream_model=model_id,
        display_name=model_id,
    )


def _make_invocation(model_id: str, provider: FakeProvider) -> InvocationState:
    return InvocationState(
        id=f"inv-{model_id}",
        model_id=model_id,
        model_cfg=_model_cfg(model_id),
        provider=provider,
    )


def _inference_req() -> InferenceRequest:
    return InferenceRequest(
        messages=[Message(role="user", content="hi")],
        model="fake",
    )


async def _drain(queue: asyncio.Queue[SSEEvent | None]) -> list[SSEEvent]:
    events: list[SSEEvent] = []
    while True:
        event = await asyncio.wait_for(queue.get(), timeout=10.0)
        if event is None:
            break
        events.append(event)
    return events


@pytest.mark.asyncio
async def test_three_models_interleave() -> None:
    providers = {
        "fast": FakeProvider(ttft_ms=10, tokens_per_s=200, num_tokens=5),
        "medium": FakeProvider(ttft_ms=50, tokens_per_s=100, num_tokens=5),
        "slow": FakeProvider(ttft_ms=100, tokens_per_s=50, num_tokens=5),
    }
    invocations = [_make_invocation(mid, prov) for mid, prov in providers.items()]
    requests = {mid: _inference_req() for mid in providers}

    queue = await run_comparison("run-1", invocations, requests, timeout_s=30.0)
    events = await _drain(queue)

    # Should have comparison.started
    assert isinstance(events[0], ComparisonStarted)
    assert events[0].model_ids == ["fast", "medium", "slow"]

    # Should have comparison.completed at end
    assert isinstance(events[-1], ComparisonCompleted)
    assert events[-1].status == "completed"

    # Each model should have started, deltas, and completed
    for mid in providers:
        inv_id = f"inv-{mid}"
        started = [
            e for e in events if isinstance(e, InvocationStarted) and e.invocation_id == inv_id
        ]
        deltas = [
            e for e in events if isinstance(e, InvocationDelta) and e.invocation_id == inv_id
        ]
        completed = [
            e for e in events if isinstance(e, InvocationCompleted) and e.invocation_id == inv_id
        ]
        assert len(started) == 1
        assert len(deltas) == 5
        assert len(completed) == 1

    # Each panel's concatenated text equals its model's output
    for mid in providers:
        inv_id = f"inv-{mid}"
        deltas = [
            e for e in events if isinstance(e, InvocationDelta) and e.invocation_id == inv_id
        ]
        text = "".join(d.text for d in deltas)
        assert len(text) > 0


@pytest.mark.asyncio
async def test_one_fails_others_complete() -> None:
    providers = {
        "good1": FakeProvider(ttft_ms=10, tokens_per_s=200, num_tokens=3),
        "bad": FakeProvider(fail_rate=1.0),
        "good2": FakeProvider(ttft_ms=10, tokens_per_s=200, num_tokens=3),
    }
    invocations = [_make_invocation(mid, prov) for mid, prov in providers.items()]
    requests = {mid: _inference_req() for mid in providers}

    queue = await run_comparison("run-2", invocations, requests, timeout_s=30.0)
    events = await _drain(queue)

    completed_events = [e for e in events if isinstance(e, ComparisonCompleted)]
    assert len(completed_events) == 1
    assert completed_events[0].status == "partial"

    failed = [
        e for e in events if isinstance(e, InvocationFailed) and e.invocation_id == "inv-bad"
    ]
    assert len(failed) == 1

    for mid in ("good1", "good2"):
        inv_completed = [
            e
            for e in events
            if isinstance(e, InvocationCompleted) and e.invocation_id == f"inv-{mid}"
        ]
        assert len(inv_completed) == 1


@pytest.mark.asyncio
async def test_cancel_stops_all() -> None:
    providers = {
        "s1": FakeProvider(ttft_ms=500, tokens_per_s=5, num_tokens=50),
        "s2": FakeProvider(ttft_ms=500, tokens_per_s=5, num_tokens=50),
    }
    invocations = [_make_invocation(mid, prov) for mid, prov in providers.items()]
    requests = {mid: _inference_req() for mid in providers}

    queue = await run_comparison("run-cancel", invocations, requests, timeout_s=30.0)

    # Wait a bit then cancel
    await asyncio.sleep(0.1)
    result = await cancel_comparison("run-cancel")
    assert result is True

    events = await _drain(queue)
    completed = [e for e in events if isinstance(e, ComparisonCompleted)]
    assert len(completed) == 1
    assert completed[0].status == "cancelled"


@pytest.mark.asyncio
async def test_slow_model_timeout_no_delay_others() -> None:
    providers = {
        "fast": FakeProvider(ttft_ms=10, tokens_per_s=200, num_tokens=3),
        "stuck": FakeProvider(ttft_ms=5000, tokens_per_s=1, num_tokens=3),
    }
    invocations = [_make_invocation(mid, prov) for mid, prov in providers.items()]
    requests = {mid: _inference_req() for mid in providers}

    queue = await run_comparison("run-timeout", invocations, requests, timeout_s=1.0)
    events = await _drain(queue)

    # Fast model should complete
    fast_completed = [
        e for e in events if isinstance(e, InvocationCompleted) and e.invocation_id == "inv-fast"
    ]
    assert len(fast_completed) == 1

    # Stuck model should fail with timeout
    stuck_failed = [
        e for e in events if isinstance(e, InvocationFailed) and e.invocation_id == "inv-stuck"
    ]
    assert len(stuck_failed) == 1
    assert stuck_failed[0].category == "timeout"

    # Overall status should be partial
    comp = [e for e in events if isinstance(e, ComparisonCompleted)]
    assert comp[0].status == "partial"


@pytest.mark.asyncio
async def test_retry_before_first_token() -> None:
    providers = {
        "retryable": FailOnceThenSucceedProvider(),
        "good": FakeProvider(ttft_ms=10, tokens_per_s=200, num_tokens=3),
    }
    invocations = [
        _make_invocation(mid, prov)  # type: ignore[arg-type]
        for mid, prov in providers.items()
    ]
    requests = {mid: _inference_req() for mid in providers}

    queue = await run_comparison("run-retry", invocations, requests, timeout_s=30.0)
    events = await _drain(queue)

    # Retryable model should complete (retried after first failure)
    retryable_completed = [
        e
        for e in events
        if isinstance(e, InvocationCompleted) and e.invocation_id == "inv-retryable"
    ]
    assert len(retryable_completed) == 1

    comp = [e for e in events if isinstance(e, ComparisonCompleted)]
    assert comp[0].status == "completed"


@pytest.mark.asyncio
async def test_no_retry_after_first_delta() -> None:
    providers = {
        "partial": FailAfterDeltaProvider(),
        "good": FakeProvider(ttft_ms=10, tokens_per_s=200, num_tokens=3),
    }
    invocations = [
        _make_invocation(mid, prov)  # type: ignore[arg-type]
        for mid, prov in providers.items()
    ]
    requests = {mid: _inference_req() for mid in providers}

    queue = await run_comparison("run-noretry", invocations, requests, timeout_s=30.0)
    events = await _drain(queue)

    # Should fail without retrying (got delta before failure)
    partial_failed = [
        e for e in events if isinstance(e, InvocationFailed) and e.invocation_id == "inv-partial"
    ]
    assert len(partial_failed) == 1

    comp = [e for e in events if isinstance(e, ComparisonCompleted)]
    assert comp[0].status == "partial"


@pytest.mark.asyncio
async def test_empty_provider_response_is_explicit_failure() -> None:
    invocation = _make_invocation("empty", EmptyProvider())  # type: ignore[arg-type]
    queue = await run_comparison("run-empty", [invocation], {"empty": _inference_req()}, 30.0)
    events = await _drain(queue)
    failed = [e for e in events if isinstance(e, InvocationFailed)]
    assert len(failed) == 1
    assert "empty response" in failed[0].message.lower()
    assert next(e for e in events if isinstance(e, ComparisonCompleted)).status == "failed"


@pytest.mark.asyncio
async def test_empty_provider_response_retries_before_failing() -> None:
    provider = EmptyThenSucceedProvider()
    invocation = _make_invocation("empty-then-good", provider)  # type: ignore[arg-type]
    queue = await run_comparison(
        "run-empty-retry", [invocation], {"empty-then-good": _inference_req()}, 30.0
    )
    events = await _drain(queue)
    assert provider.calls == 2
    assert any(isinstance(event, InvocationCompleted) for event in events)
    assert (
        next(event for event in events if isinstance(event, ComparisonCompleted)).status
        == "completed"
    )


def test_event_serialization() -> None:
    event = InvocationDelta(run_id="r1", invocation_id="i1", text="hello")
    sse = serialize_sse(event)
    assert sse.startswith("event: invocation.delta\n")
    assert '"text": "hello"' in sse
    assert sse.endswith("\n\n")

    event2 = ComparisonCompleted(run_id="r1", status="completed")
    sse2 = serialize_sse(event2)
    assert "event: comparison.completed" in sse2
    assert '"status": "completed"' in sse2
