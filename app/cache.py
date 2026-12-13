"""Append-only inference cache.

Stores provider events (Delta, Usage, Done) as JSONL keyed by a hash of
(model, messages, temperature, top_p, max_tokens).  On cache hit the events
are replayed without touching the network.

Cache directory layout::

    cache/inference/<request-hash>.jsonl

Each line is a JSON object: ``{"type": "delta", "text": "..."}``, etc.
The cache is off by default for interactive runs; enable it via the
``use_cache`` flag on a per-run basis.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path

from app.providers.base import (
    Delta,
    Done,
    Failed,
    InferenceEvent,
    InferenceRequest,
    Provider,
    Usage,
)

logger = logging.getLogger(__name__)

CACHE_DIR = Path("cache/inference")


def _request_key(req: InferenceRequest) -> str:
    blob = json.dumps(
        {
            "model": req.model,
            "messages": [{"role": m.role, "content": m.content} for m in req.messages],
            "temperature": req.temperature,
            "top_p": req.top_p,
            "max_tokens": req.max_tokens,
        },
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _serialize_event(event: InferenceEvent) -> dict[str, object]:
    if isinstance(event, Delta):
        return {"type": "delta", "text": event.text}
    if isinstance(event, Usage):
        return {
            "type": "usage",
            "input_tokens": event.input_tokens,
            "output_tokens": event.output_tokens,
        }
    if isinstance(event, Done):
        return {"type": "done", "finish_reason": event.finish_reason}
    if isinstance(event, Failed):
        return {
            "type": "failed",
            "category": event.category.value,
            "retryable": event.retryable,
            "message": event.message,
        }
    return {}


def _deserialize_event(data: dict[str, object]) -> InferenceEvent | None:
    t = data.get("type")
    if t == "delta":
        return Delta(text=str(data["text"]))
    if t == "usage":
        return Usage(
            input_tokens=int(data["input_tokens"]),  # type: ignore[call-overload]
            output_tokens=int(data["output_tokens"]),  # type: ignore[call-overload]
        )
    if t == "done":
        return Done(finish_reason=str(data["finish_reason"]))
    if t == "failed":
        return Failed(
            category=str(data["category"]),  # type: ignore[arg-type]
            retryable=bool(data["retryable"]),
            message=str(data["message"]),
        )
    return None


class InferenceCache:
    """Read/write cache for provider-level inference events."""

    def __init__(self, cache_dir: Path = CACHE_DIR) -> None:
        self.cache_dir = cache_dir

    def _path_for(self, key: str) -> Path:
        return self.cache_dir / f"{key}.jsonl"

    def has(self, req: InferenceRequest) -> bool:
        return self._path_for(_request_key(req)).exists()

    async def replay(self, req: InferenceRequest) -> AsyncIterator[InferenceEvent]:
        path = self._path_for(_request_key(req))
        if not path.exists():
            return
        text = await asyncio.to_thread(path.read_text, encoding="utf-8")
        for line in text.strip().splitlines():
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            event = _deserialize_event(data)
            if event is not None:
                yield event

    async def store(self, req: InferenceRequest, events: list[InferenceEvent]) -> None:
        key = _request_key(req)
        path = self._path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(_serialize_event(e)) + "\n" for e in events]
        await asyncio.to_thread(path.write_text, "".join(lines), encoding="utf-8")
        logger.debug("Cached %d events for %s", len(events), key)


class CachedProvider:
    """Wraps a Provider; serves from cache on hit, writes cache on miss."""

    def __init__(self, provider: Provider, cache: InferenceCache) -> None:
        self._provider = provider
        self._cache = cache

    async def stream(self, req: InferenceRequest) -> AsyncIterator[InferenceEvent]:
        if self._cache.has(req):
            logger.debug("Cache hit for %s", req.model)
            async for event in self._cache.replay(req):
                yield event
            return

        collected: list[InferenceEvent] = []
        async for event in self._provider.stream(req):
            collected.append(event)
            yield event

        if collected and isinstance(collected[-1], Done):
            await self._cache.store(req, collected)

    async def list_models(self) -> list[str]:
        return await self._provider.list_models()
