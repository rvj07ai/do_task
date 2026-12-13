from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel


class ComparisonStarted(BaseModel):
    type: Literal["comparison.started"] = "comparison.started"
    run_id: str
    model_ids: list[str] | list[str | None]


class InvocationStarted(BaseModel):
    type: Literal["invocation.started"] = "invocation.started"
    run_id: str
    invocation_id: str
    model_id: str | None
    ignored_params: list[str] = []


class InvocationDelta(BaseModel):
    type: Literal["invocation.delta"] = "invocation.delta"
    run_id: str
    invocation_id: str
    text: str


class InvocationCompleted(BaseModel):
    type: Literal["invocation.completed"] = "invocation.completed"
    run_id: str
    invocation_id: str
    ttft_ms: float
    total_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float | None


class InvocationFailed(BaseModel):
    type: Literal["invocation.failed"] = "invocation.failed"
    run_id: str
    invocation_id: str
    category: str
    retryable: bool
    message: str


class ComparisonCompleted(BaseModel):
    type: Literal["comparison.completed"] = "comparison.completed"
    run_id: str
    status: Literal["completed", "partial", "failed", "cancelled"]
    summary: dict[str, str | None] | None = None


class Heartbeat(BaseModel):
    type: Literal["heartbeat"] = "heartbeat"


SSEEvent = (
    ComparisonStarted
    | InvocationStarted
    | InvocationDelta
    | InvocationCompleted
    | InvocationFailed
    | ComparisonCompleted
    | Heartbeat
)


def serialize_sse(event: SSEEvent) -> str:
    data = event.model_dump()
    event_type = data.pop("type")
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
