from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

from app.providers.base import (
    Delta,
    Done,
    ErrorCategory,
    Failed,
    InferenceEvent,
    InferenceRequest,
    Usage,
)

logger = logging.getLogger(__name__)


def _map_status_error(e: APIStatusError) -> Failed:
    status = e.status_code
    headers = e.response.headers
    retry_after = headers.get("Retry-After")

    if status in (401, 403):
        return Failed(category=ErrorCategory.auth, retryable=False, message=str(e))
    if status == 404:
        return Failed(category=ErrorCategory.invalid_param, retryable=False, message=str(e))
    if status == 429:
        msg = str(e)
        if retry_after:
            msg += f" (Retry-After: {retry_after})"
        return Failed(category=ErrorCategory.rate_limited, retryable=True, message=msg)
    if status == 400:
        msg_lower = str(e).lower()
        if "context" in msg_lower or "length" in msg_lower or "too long" in msg_lower:
            return Failed(category=ErrorCategory.context_too_long, retryable=False, message=str(e))
        return Failed(category=ErrorCategory.invalid_param, retryable=False, message=str(e))
    if status >= 500:
        return Failed(category=ErrorCategory.upstream_error, retryable=True, message=str(e))

    return Failed(category=ErrorCategory.unknown, retryable=False, message=str(e))


class OpenAICompatProvider:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        max_concurrency: int = 8,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        kwargs: dict[str, object] = {"base_url": base_url, "api_key": api_key}
        if http_client is not None:
            kwargs["http_client"] = http_client
        self._client = AsyncOpenAI(**kwargs)  # type: ignore[arg-type]
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def stream(self, req: InferenceRequest) -> AsyncIterator[InferenceEvent]:
        messages: list[dict[str, str]] = [
            {"role": m.role, "content": m.content} for m in req.messages
        ]

        async with self._semaphore:
            try:
                finish_reason: str | None = None
                saw_content = False
                response = await self._client.chat.completions.create(  # type: ignore[call-overload]
                    model=req.model,
                    messages=messages,
                    stream=True,
                    stream_options={"include_usage": True},
                    temperature=req.temperature,
                    top_p=req.top_p,
                    max_tokens=req.max_tokens,
                )
                async for chunk in response:
                    if chunk.choices and chunk.choices[0].delta.content:
                        saw_content = True
                        yield Delta(text=chunk.choices[0].delta.content)

                    if chunk.choices and chunk.choices[0].finish_reason:
                        finish_reason = chunk.choices[0].finish_reason

                    if chunk.usage:
                        yield Usage(
                            input_tokens=chunk.usage.prompt_tokens,
                            output_tokens=chunk.usage.completion_tokens,
                        )

                if finish_reason:
                    yield Done(finish_reason=finish_reason)
                elif saw_content:
                    yield Done(finish_reason="stop")
                else:
                    yield Failed(
                        category=ErrorCategory.upstream_error,
                        retryable=True,
                        message="Provider stream ended without a completion response",
                    )

            except APITimeoutError as e:
                yield Failed(category=ErrorCategory.timeout, retryable=True, message=str(e))
            except APIConnectionError as e:
                yield Failed(category=ErrorCategory.upstream_error, retryable=True, message=str(e))
            except APIStatusError as e:
                yield _map_status_error(e)
            except httpx.ReadTimeout as e:
                yield Failed(category=ErrorCategory.timeout, retryable=True, message=str(e))

    async def list_models(self) -> list[str]:
        models = await self._client.models.list()
        return [m.id for m in models.data]
