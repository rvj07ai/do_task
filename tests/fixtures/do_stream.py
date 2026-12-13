"""Canned SSE responses shaped like real DigitalOcean output."""

import json


def _chunk(choices: list[dict], usage: dict | None = None) -> str:  # type: ignore[type-arg]
    obj: dict[str, object] = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "choices": choices,
    }
    if usage is not None:
        obj["usage"] = usage
    return f"data: {json.dumps(obj)}\n\n"


STREAM_SUCCESS = (
    _chunk([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
    + _chunk([{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}])
    + _chunk([{"index": 0, "delta": {"content": " world"}, "finish_reason": None}])
    + _chunk([{"index": 0, "delta": {}, "finish_reason": "stop"}])
    + _chunk([], {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12})
    + "data: [DONE]\n\n"
).encode()
