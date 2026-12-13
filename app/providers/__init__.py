from __future__ import annotations

from app.providers.base import Provider
from app.providers.fake import FakeProvider
from app.providers.openai_compat import OpenAICompatProvider
from app.registry.models import ModelConfig, ProviderConfig


def build_provider(
    provider_cfg: ProviderConfig,
    *,
    api_key: str | None = None,
) -> Provider:
    if provider_cfg.type == "fake":
        return FakeProvider()

    if provider_cfg.type == "openai_compat":
        return OpenAICompatProvider(
            base_url=provider_cfg.base_url or "",
            api_key=api_key or "",
            max_concurrency=provider_cfg.max_concurrency,
        )

    raise ValueError(f"Unknown provider type: {provider_cfg.type}")


def build_provider_for_model(
    model_cfg: ModelConfig,
    provider_cfg: ProviderConfig,
    *,
    api_key: str | None = None,
) -> Provider:
    if provider_cfg.type == "fake":
        if model_cfg.id == "fake-slow":
            return FakeProvider(ttft_ms=500, tokens_per_s=10)
        if model_cfg.id == "fake-flaky":
            return FakeProvider(fail_rate=0.5)
        return FakeProvider(ttft_ms=50, tokens_per_s=100)

    return build_provider(provider_cfg, api_key=api_key)
