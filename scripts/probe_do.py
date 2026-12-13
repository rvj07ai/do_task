"""Probe the DigitalOcean Inference API: list models and test streaming."""

from __future__ import annotations

import asyncio
import time

from openai import AsyncOpenAI

from app.settings import settings

TARGET_MODELS = [
    "mistral-3-14B",
    "qwen3.8-max",
    "deepseek-v4-flash-0731",
]


async def main() -> None:
    if not settings.do_model_access_key:
        print("ERROR: No API key. Set MODEL_ACCESS_KEY or DO_MODEL_ACCESS_KEY in .env")
        return

    client = AsyncOpenAI(
        base_url="https://inference.do-ai.run/v1",
        api_key=settings.do_model_access_key,
    )

    print("=== Listing models ===")
    models = await client.models.list()
    available = {m.id for m in models.data}

    for target in TARGET_MODELS:
        status = "FOUND" if target in available else "MISSING"
        print(f"  {target}: {status}")

    print(f"\n  Total models on API: {len(available)}")

    print("\n=== Streaming test ===")
    test_model = "deepseek-v4-flash-0731"
    if test_model not in available:
        print(f"  {test_model} not available, skipping stream test")
        return

    t0 = time.monotonic()
    ttft = None
    stream = await client.chat.completions.create(
        model=test_model,
        messages=[{"role": "user", "content": "Say hello in one sentence."}],
        max_tokens=50,
        stream=True,
        stream_options={"include_usage": True},
    )

    full_text = ""
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            if ttft is None:
                ttft = (time.monotonic() - t0) * 1000
            text = chunk.choices[0].delta.content
            full_text += text

        if chunk.usage:
            total_ms = (time.monotonic() - t0) * 1000
            print(f"  Model: {test_model}")
            print(f"  Response: {full_text.strip()}")
            print(f"  TTFT: {ttft:.0f} ms")
            print(f"  Total: {total_ms:.0f} ms")
            print(f"  Input tokens: {chunk.usage.prompt_tokens}")
            print(f"  Output tokens: {chunk.usage.completion_tokens}")
            print("  stream_options usage: PRESENT")


if __name__ == "__main__":
    asyncio.run(main())
