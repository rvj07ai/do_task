from __future__ import annotations

import time
from collections import defaultdict


class TokenBucket:
    def __init__(self, rate: float, capacity: float) -> None:
        self._rate = rate
        self._capacity = capacity
        self._tokens = capacity
        self._last = time.monotonic()

    def consume(self) -> float | None:
        now = time.monotonic()
        elapsed = now - self._last
        self._last = now
        self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return None
        wait = (1.0 - self._tokens) / self._rate
        return wait


class RateLimiter:
    def __init__(self, rpm: int) -> None:
        self._rate = rpm / 60.0
        self._capacity = float(rpm)
        self._buckets: dict[str, TokenBucket] = defaultdict(
            lambda: TokenBucket(self._rate, self._capacity)
        )

    def check(self, client_ip: str) -> float | None:
        return self._buckets[client_ip].consume()
