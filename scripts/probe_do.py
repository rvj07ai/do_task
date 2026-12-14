"""Probe the DigitalOcean Inference API: list models and test streaming."""

from __future__ import annotations

import asyncio
import time

from app.providers.base import Delta, Done, Failed, InferenceRequest, Message, Usage
from app.providers.openai_compat import OpenAICompatProvider
from app.settings import settings

TARGET_MODELS = [
    "deepseek-v4-flash-0731",
    "deepseek-v4-pro-0813",
    "deepseek-v4.1-flash",
    "glm-5.3-flash",
    "kimi-k2.6",
]


async def main() -> None:
    if not settings.do_model_access_key:
        print("ERROR: No API key. Set MODEL_ACCESS_KEY or DO_MODEL_ACCESS_KEY in .env")
        return

    print("=== Listing models ===")
    provider = OpenAICompatProvider(
        base_url="https://inference.do-ai.run/v1",
        api_key=settings.do_model_access_key,
    )
    available = set(await provider.list_models())

    for target in TARGET_MODELS:
        status = "FOUND" if target in available else "MISSING"
        print(f"  {target}: {status}")

    print(f"\n  Total models on API: {len(available)}")
    print("\n=== Active model smoke tests ===")
    for test_model in TARGET_MODELS:
        if test_model not in available:
            print(f"  {test_model}: NOT IN CATALOG")
            continue
        started = time.monotonic()
        events = []
        async for event in provider.stream(
            InferenceRequest(
                messages=[Message(role="user", content="Reply with the single word OK.")],
                model=test_model,
                max_tokens=128,
            )
        ):
            events.append(event)
        failures = [event for event in events if isinstance(event, Failed)]
        text = "".join(event.text for event in events if isinstance(event, Delta)).strip()
        usage = [event for event in events if isinstance(event, Usage)]
        complete = any(isinstance(event, Done) for event in events)
        state = "PASS" if text and complete and not failures else "FAIL"
        detail = failures[0].message if failures else text[:40]
        print(f"  {test_model}: {state} ({(time.monotonic() - started) * 1000:.0f} ms) — {detail}")
        if usage:
            print(f"    usage: input={usage[-1].input_tokens}, output={usage[-1].output_tokens}")


if __name__ == "__main__":
    asyncio.run(main())
