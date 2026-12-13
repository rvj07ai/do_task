from __future__ import annotations

import asyncio
import hashlib
import random
from collections.abc import AsyncIterator

from app.providers.base import (
    Delta,
    Done,
    ErrorCategory,
    Failed,
    InferenceEvent,
    InferenceRequest,
    Usage,
)

WORDS = [
    "the",
    "quick",
    "brown",
    "fox",
    "jumps",
    "over",
    "lazy",
    "dog",
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "lorem",
    "ipsum",
    "dolor",
    "sit",
    "amet",
    "consectetur",
    "adipiscing",
]


class FakeProvider:
    def __init__(
        self,
        ttft_ms: float = 50.0,
        tokens_per_s: float = 100.0,
        fail_rate: float = 0.0,
        fail_kind: ErrorCategory = ErrorCategory.upstream_error,
        num_tokens: int = 20,
    ) -> None:
        self.ttft_ms = ttft_ms
        self.tokens_per_s = tokens_per_s
        self.fail_rate = fail_rate
        self.fail_kind = fail_kind
        self.num_tokens = num_tokens

    async def stream(self, req: InferenceRequest) -> AsyncIterator[InferenceEvent]:
        seed = int(hashlib.sha256(req.messages[-1].content.encode()).hexdigest(), 16)
        rng = random.Random(seed)

        if rng.random() < self.fail_rate:
            yield Failed(
                category=self.fail_kind,
                retryable=self.fail_kind
                in (ErrorCategory.rate_limited, ErrorCategory.upstream_error),
                message=f"Fake failure: {self.fail_kind.value}",
            )
            return

        await asyncio.sleep(self.ttft_ms / 1000.0)

        words = [rng.choice(WORDS) for _ in range(self.num_tokens)]
        delay = 1.0 / self.tokens_per_s if self.tokens_per_s > 0 else 0

        for word in words:
            yield Delta(text=word + " ")
            if delay > 0:
                await asyncio.sleep(delay)

        input_tokens = sum(len(m.content.split()) for m in req.messages)
        yield Usage(input_tokens=input_tokens, output_tokens=self.num_tokens)
        yield Done(finish_reason="stop")

    async def list_models(self) -> list[str]:
        return ["fake-fast", "fake-slow", "fake-flaky"]
