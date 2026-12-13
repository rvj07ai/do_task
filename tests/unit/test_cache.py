from __future__ import annotations

from pathlib import Path

import pytest

from app.cache import CachedProvider, InferenceCache, _request_key
from app.providers.base import Delta, Done, InferenceRequest, Message, Usage


def _make_req(prompt: str = "hello", model: str = "test-model") -> InferenceRequest:
    return InferenceRequest(
        messages=[Message(role="user", content=prompt)],
        model=model,
    )


@pytest.mark.asyncio
async def test_cache_miss_then_hit(tmp_path: Path) -> None:
    cache = InferenceCache(tmp_path)
    req = _make_req()

    assert not cache.has(req)

    events = [Delta(text="hi"), Usage(input_tokens=5, output_tokens=1), Done(finish_reason="stop")]
    await cache.store(req, events)

    assert cache.has(req)
    replayed = [e async for e in cache.replay(req)]
    assert len(replayed) == 3
    assert isinstance(replayed[0], Delta)
    assert replayed[0].text == "hi"
    assert isinstance(replayed[1], Usage)
    assert replayed[1].input_tokens == 5
    assert isinstance(replayed[2], Done)


@pytest.mark.asyncio
async def test_cache_different_prompts(tmp_path: Path) -> None:
    cache = InferenceCache(tmp_path)
    req1 = _make_req("hello")
    req2 = _make_req("goodbye")

    await cache.store(req1, [Delta(text="a"), Done(finish_reason="stop")])

    assert cache.has(req1)
    assert not cache.has(req2)


@pytest.mark.asyncio
async def test_cache_replay_empty(tmp_path: Path) -> None:
    cache = InferenceCache(tmp_path)
    req = _make_req()
    replayed = [e async for e in cache.replay(req)]
    assert replayed == []


def test_request_key_deterministic() -> None:
    req1 = _make_req("test")
    req2 = _make_req("test")
    assert _request_key(req1) == _request_key(req2)


def test_request_key_varies_by_model() -> None:
    req1 = _make_req("test", model="model-a")
    req2 = _make_req("test", model="model-b")
    assert _request_key(req1) != _request_key(req2)


@pytest.mark.asyncio
async def test_cached_provider_miss_then_hit(tmp_path: Path) -> None:
    from app.providers.fake import FakeProvider

    fake = FakeProvider(ttft_ms=10, tokens_per_s=1000)
    cache = InferenceCache(tmp_path)
    cached = CachedProvider(fake, cache)

    req = _make_req("hello")

    # First call — cache miss, streams from fake provider
    events1 = [e async for e in cached.stream(req)]
    assert any(isinstance(e, Delta) for e in events1)
    assert any(isinstance(e, Done) for e in events1)

    # Second call — cache hit, replayed
    events2 = [e async for e in cached.stream(req)]
    assert len(events2) > 0
    deltas1 = [e for e in events1 if isinstance(e, Delta)]
    deltas2 = [e for e in events2 if isinstance(e, Delta)]
    assert "".join(d.text for d in deltas1) == "".join(d.text for d in deltas2)


@pytest.mark.asyncio
async def test_cached_provider_list_models(tmp_path: Path) -> None:
    from app.providers.fake import FakeProvider

    fake = FakeProvider()
    cache = InferenceCache(tmp_path)
    cached = CachedProvider(fake, cache)

    models = await cached.list_models()
    assert isinstance(models, list)


@pytest.mark.asyncio
async def test_cache_malformed_lines_skipped(tmp_path: Path) -> None:
    cache = InferenceCache(tmp_path)
    req = _make_req()
    key = _request_key(req)
    path = tmp_path / f"{key}.jsonl"
    path.write_text('not json\n{"type":"delta","text":"ok"}\n', encoding="utf-8")

    replayed = [e async for e in cache.replay(req)]
    assert len(replayed) == 1
    assert isinstance(replayed[0], Delta)
    assert replayed[0].text == "ok"
