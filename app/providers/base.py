from __future__ import annotations

import enum
from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from pydantic import BaseModel


class Message(BaseModel):
    role: str
    content: str


class InferenceRequest(BaseModel):
    messages: list[Message]
    model: str
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None


class ErrorCategory(enum.StrEnum):
    rate_limited = "rate_limited"
    timeout = "timeout"
    context_too_long = "context_too_long"
    invalid_param = "invalid_param"
    auth = "auth"
    upstream_error = "upstream_error"
    cancelled = "cancelled"
    unknown = "unknown"


class Delta(BaseModel):
    text: str


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class Done(BaseModel):
    finish_reason: str


class Failed(BaseModel):
    category: ErrorCategory
    retryable: bool
    message: str


type InferenceEvent = Delta | Usage | Done | Failed


@runtime_checkable
class Provider(Protocol):
    def stream(self, req: InferenceRequest) -> AsyncIterator[InferenceEvent]: ...
    async def list_models(self) -> list[str]: ...
