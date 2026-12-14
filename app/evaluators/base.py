from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class Evaluation(BaseModel):
    invocation_id: str
    model_id: str
    scores: dict[str, int] = {}
    rationale: str = ""
    error: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class Evaluator(Protocol):
    async def evaluate(self, comparison: dict[str, Any]) -> list[Evaluation]: ...
