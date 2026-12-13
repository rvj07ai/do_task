"""Test OpenAICompatProvider against canned responses."""

from __future__ import annotations

from collections.abc import AsyncIterator

from app.providers.base import (
    ErrorCategory,
    InferenceEvent,
    InferenceRequest,
    Message,
)
from app.providers.openai_compat import _map_status_error


def _req(prompt: str = "hello") -> InferenceRequest:
    return InferenceRequest(messages=[Message(role="user", content=prompt)], model="test-model")


async def _collect(it: AsyncIterator[InferenceEvent]) -> list[InferenceEvent]:
    return [event async for event in it]


def test_map_status_401() -> None:
    """401 maps to auth, not retryable."""
    import httpx

    resp = httpx.Response(
        401, json={"error": {"message": "Unauthorized"}}, request=httpx.Request("POST", "http://x")
    )
    from openai import APIStatusError

    err = APIStatusError(message="Unauthorized", response=resp, body=None)
    failed = _map_status_error(err)
    assert failed.category == ErrorCategory.auth
    assert failed.retryable is False


def test_map_status_404() -> None:
    import httpx
    from openai import APIStatusError

    resp = httpx.Response(
        404, json={"error": {"message": "Not found"}}, request=httpx.Request("POST", "http://x")
    )
    err = APIStatusError(message="Not found", response=resp, body=None)
    failed = _map_status_error(err)
    assert failed.category == ErrorCategory.invalid_param
    assert failed.retryable is False


def test_map_status_429_with_retry_after() -> None:
    import httpx
    from openai import APIStatusError

    resp = httpx.Response(
        429,
        json={"error": {"message": "Rate limited"}},
        headers={"Retry-After": "30"},
        request=httpx.Request("POST", "http://x"),
    )
    err = APIStatusError(message="Rate limited", response=resp, body=None)
    failed = _map_status_error(err)
    assert failed.category == ErrorCategory.rate_limited
    assert failed.retryable is True
    assert "Retry-After: 30" in failed.message


def test_map_status_500() -> None:
    import httpx
    from openai import APIStatusError

    resp = httpx.Response(
        500, json={"error": {"message": "Server error"}}, request=httpx.Request("POST", "http://x")
    )
    err = APIStatusError(message="Server error", response=resp, body=None)
    failed = _map_status_error(err)
    assert failed.category == ErrorCategory.upstream_error
    assert failed.retryable is True


def test_map_status_400_context_too_long() -> None:
    import httpx
    from openai import APIStatusError

    resp = httpx.Response(
        400,
        json={"error": {"message": "context length exceeded"}},
        request=httpx.Request("POST", "http://x"),
    )
    err = APIStatusError(message="context length exceeded", response=resp, body=None)
    failed = _map_status_error(err)
    assert failed.category == ErrorCategory.context_too_long
    assert failed.retryable is False
