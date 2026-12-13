from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel


class Evaluation(BaseModel):
    invocation_id: str
    model_id: str
    scores: dict[str, int] = {}
    rationale: str = ""
    error: str | None = None


@runtime_checkable
class Evaluator(Protocol):
    async def evaluate(self, comparison: dict[str, Any]) -> list[Evaluation]: ...
