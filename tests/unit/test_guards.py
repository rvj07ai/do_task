from __future__ import annotations

import time
from unittest.mock import patch

from app.guards.limits import check_input_length, check_model_count
from app.guards.ratelimit import RateLimiter, TokenBucket


def test_token_bucket_allows_within_capacity() -> None:
    bucket = TokenBucket(rate=1.0, capacity=5.0)
    for _ in range(5):
        assert bucket.consume() is None
    wait = bucket.consume()
    assert wait is not None
    assert wait > 0


def test_token_bucket_refills_over_time() -> None:
    bucket = TokenBucket(rate=10.0, capacity=10.0)
    for _ in range(10):
        bucket.consume()
    wait = bucket.consume()
    assert wait is not None

    with patch("app.guards.ratelimit.time.monotonic", side_effect=[time.monotonic() + 1.0]):
        result = bucket.consume()
        assert result is None


def test_rate_limiter_per_ip() -> None:
    limiter = RateLimiter(rpm=2)
    assert limiter.check("1.1.1.1") is None
    assert limiter.check("1.1.1.1") is None
    wait = limiter.check("1.1.1.1")
    assert wait is not None

    assert limiter.check("2.2.2.2") is None


def test_rate_limiter_different_ips_independent() -> None:
    limiter = RateLimiter(rpm=1)
    assert limiter.check("a") is None
    assert limiter.check("b") is None
    assert limiter.check("a") is not None
    assert limiter.check("b") is not None


def test_check_input_length_ok() -> None:
    assert check_input_length("hello", 100) is None


def test_check_input_length_too_long() -> None:
    err = check_input_length("x" * 101, 100)
    assert err is not None
    assert "exceeds" in err


def test_check_model_count_ok() -> None:
    assert check_model_count(2, 4) is None


def test_check_model_count_too_many() -> None:
    err = check_model_count(5, 4)
    assert err is not None
    assert "Max" in err
