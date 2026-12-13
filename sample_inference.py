"""Sample script: send a prompt to a DigitalOcean model and stream the response."""

from __future__ import annotations

import asyncio

from openai import AsyncOpenAI

from app.registry import load_registry
from app.registry.models import ModelConfig
from app.settings import settings


async def run_inference(model_cfg: ModelConfig, prompt: str) -> None:
    registry = load_registry(settings.config_dir)
    provider_cfg = registry.providers[model_cfg.provider]

    if not settings.do_model_access_key:
        print("ERROR: No API key found. Set MODEL_ACCESS_KEY or DO_MODEL_ACCESS_KEY in .env")
        return

    client = AsyncOpenAI(
        base_url=provider_cfg.base_url,
        api_key=settings.do_model_access_key,
    )

    print(f"\n{'=' * 60}")
    print(f"Model: {model_cfg.display_name} ({model_cfg.upstream_model})")
    print(f"Prompt: {prompt}")
    print(f"{'=' * 60}\n")

    stream = await client.chat.completions.create(
        model=model_cfg.upstream_model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=256,
        temperature=0.7,
        stream=True,
        stream_options={"include_usage": True},
    )

    full_text = ""
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            text = chunk.choices[0].delta.content
            full_text += text
            print(text, end="", flush=True)

        if chunk.usage:
            print("\n\n--- Usage ---")
            print(f"Input tokens:  {chunk.usage.prompt_tokens}")
            print(f"Output tokens: {chunk.usage.completion_tokens}")

    print(f"\n{'=' * 60}\n")


async def main() -> None:
    api_keys = {"DO_MODEL_ACCESS_KEY": settings.do_model_access_key}
    registry = load_registry(settings.config_dir, api_keys=api_keys)
    enabled = registry.enabled_models()

    model_id = "deepseek-v4-flash"
    if model_id not in enabled:
        print(f"Model '{model_id}' is not enabled. Available: {list(enabled.keys())}")
        return

    model_cfg = enabled[model_id]
    prompt = "What is Apple company about? Give a brief summary."

    await run_inference(model_cfg, prompt)


if __name__ == "__main__":
    asyncio.run(main())
