from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from app.metrics import (
    InvocationMetrics,
    compute_cost,
    compute_summary,
    compute_tokens_per_s,
    estimate_input_tokens,
)
from app.orchestrator.events import (
    InvocationCompleted,
    InvocationStarted,
    SSEEvent,
)
from app.orchestrator.runner import InvocationState, run_comparison
from app.providers.base import InferenceEvent, InferenceRequest, Message
from app.providers.fake import FakeProvider
from app.registry.models import ModelConfig, UseCaseConfig, UseCasesFile

# --- Cost math ---


def test_cost_basic() -> None:
    cost = compute_cost(1000, 500, input_price_per_m=2.0, output_price_per_m=6.0)
    assert cost is not None
    assert abs(cost - (1000 * 2.0 / 1e6 + 500 * 6.0 / 1e6)) < 1e-12


def test_cost_zero_tokens() -> None:
    cost = compute_cost(0, 0, input_price_per_m=2.0, output_price_per_m=6.0)
    assert cost == 0.0


def test_cost_null_price() -> None:
    assert compute_cost(1000, 500, None, 6.0) is None
    assert compute_cost(1000, 500, 2.0, None) is None
    assert compute_cost(1000, 500, None, None) is None


# --- Tokens per second ---


def test_tokens_per_s() -> None:
    tps = compute_tokens_per_s(output_tokens=100, total_ms=2000, ttft_ms=500)
    assert tps is not None
    assert abs(tps - (100 / 1.5)) < 0.01


def test_tokens_per_s_zero_decode() -> None:
    assert compute_tokens_per_s(100, 500, 500) is None


# --- Summary strip ---


def _metric(inv_id: str, model_id: str, **kwargs: object) -> InvocationMetrics:
    defaults = {
        "ttft_ms": 100.0,
        "total_ms": 1000.0,
        "input_tokens": 10,
        "output_tokens": 50,
        "cost_usd": 0.001,
        "output_length": 200,
    }
    defaults.update(kwargs)
    return InvocationMetrics(invocation_id=inv_id, model_id=model_id, **defaults)  # type: ignore[arg-type]


def test_summary_strip_basic() -> None:
    metrics = [
        _metric("i1", "fast", total_ms=500, ttft_ms=50, cost_usd=0.01, output_length=100),
        _metric("i2", "cheap", total_ms=1000, ttft_ms=200, cost_usd=0.001, output_length=300),
        _metric("i3", "slow", total_ms=2000, ttft_ms=100, cost_usd=0.005, output_length=200),
    ]
    s = compute_summary(metrics)
    assert s.fastest_total == "fast"
    assert s.quickest_ttft == "fast"
    assert s.cheapest == "cheap"
    assert s.longest_output == "cheap"


def test_summary_strip_tie() -> None:
    metrics = [
        _metric("i1", "a", total_ms=500, ttft_ms=100),
        _metric("i2", "b", total_ms=500, ttft_ms=100),
    ]
    s = compute_summary(metrics)
    assert s.fastest_total in ("a", "b")


def test_summary_strip_no_cost() -> None:
    metrics = [
        _metric("i1", "a", cost_usd=None),
        _metric("i2", "b", cost_usd=None),
    ]
    s = compute_summary(metrics)
    assert s.cheapest is None


def test_summary_strip_empty() -> None:
    s = compute_summary([])
    assert s.fastest_total is None
    assert s.cheapest is None


# --- Ignored params ---


def _model_cfg(model_id: str, params: list[str] | None = None) -> ModelConfig:
    return ModelConfig(
        id=model_id,
        provider="fake",
        upstream_model=model_id,
        display_name=model_id,
        params=params or ["temperature", "top_p", "max_tokens"],
    )


@pytest.mark.asyncio
async def test_ignored_params_reported() -> None:
    cfg_no_top_p = _model_cfg("limited", params=["temperature", "max_tokens"])
    provider = FakeProvider(ttft_ms=10, tokens_per_s=200, num_tokens=3)

    inv = InvocationState(
        id="inv-limited",
        model_id="limited",
        model_cfg=cfg_no_top_p,
        provider=provider,
        ignored_params=["top_p"],
    )
    req = InferenceRequest(
        messages=[Message(role="user", content="hi")],
        model="limited",
        temperature=0.5,
        max_tokens=100,
    )

    queue = await run_comparison(
        "run-ign",
        [inv, _make_full_inv()],
        {"limited": req, "full": _full_req()},
        timeout_s=30.0,
    )
    events = await _drain(queue)

    started = [
        e for e in events if isinstance(e, InvocationStarted) and e.invocation_id == "inv-limited"
    ]
    assert len(started) == 1
    assert started[0].ignored_params == ["top_p"]


def _make_full_inv() -> InvocationState:
    return InvocationState(
        id="inv-full",
        model_id="full",
        model_cfg=_model_cfg("full"),
        provider=FakeProvider(ttft_ms=10, tokens_per_s=200, num_tokens=3),
    )


def _full_req() -> InferenceRequest:
    return InferenceRequest(
        messages=[Message(role="user", content="hi")],
        model="full",
    )


# --- Pre-flight context window skip ---


class SpyProvider:
    """Provider that records whether stream() was called."""

    def __init__(self) -> None:
        self.called = False
        self._inner = FakeProvider(ttft_ms=10, tokens_per_s=200, num_tokens=3)

    async def stream(self, req: InferenceRequest) -> AsyncIterator[InferenceEvent]:
        self.called = True
        async for event in self._inner.stream(req):
            yield event

    async def list_models(self) -> list[str]:
        return []


def test_estimate_input_tokens() -> None:
    assert estimate_input_tokens("hello world") == 2
    assert estimate_input_tokens("abcd", "efgh") == 2


# --- Use case validation ---


def test_usecase_yaml_valid() -> None:
    data = UseCasesFile(
        usecases=[
            UseCaseConfig(
                id="test",
                label="Test",
                system_prompt="sys",
                sample_prompt="sample",
                default_params={"temperature": 0.5},
            )
        ]
    )
    assert len(data.usecases) == 1


def test_starter_dataset_covers_all_configured_usecases() -> None:
    from app.registry.loader import load_registry

    registry = load_registry(Path("config"), api_keys={"DO_MODEL_ACCESS_KEY": "test-key"})
    assert set(registry.usecases) == {
        "general",
        "summarise",
        "extract-json",
        "code-generation",
        "nl2sql",
        "retrieval",
    }
    assert all(
        sum(
            example.usecase_id == usecase_id
            for example in registry.datasets["starter"].examples
        )
        == 20
        for usecase_id in ("general", "summarise", "extract-json")
    )


def test_all_models_load_with_pricing() -> None:
    from app.registry.loader import load_registry

    reg = load_registry(Path("config"), api_keys={"DO_MODEL_ACCESS_KEY": "test-key"})
    enabled = reg.enabled_models()
    real_models = {k: v for k, v in enabled.items() if v.provider != "fake"}
    assert len(real_models) == 4

    for mid, m in real_models.items():
        assert m.input_price_per_m is not None, f"{mid} missing input price"
        assert m.output_price_per_m is not None, f"{mid} missing output price"
        assert m.input_price_per_m > 0, f"{mid} has zero input price"
        assert m.output_price_per_m > 0, f"{mid} has zero output price"

    defaults = [m for m in real_models.values() if m.default]
    assert len(defaults) == 2
    default_ids = {m.id for m in defaults}
    assert default_ids == {"deepseek-v4-flash", "deepseek-v4-pro"}


def test_model_cost_values() -> None:
    from app.registry.loader import load_registry

    reg = load_registry(Path("config"), api_keys={"DO_MODEL_ACCESS_KEY": "test-key"})
    enabled = reg.enabled_models()

    expected = {
        "deepseek-v4-flash": (0.14, 0.28),
        "deepseek-v4-pro": (1.32, 3.96),
        "deepseek-v4.1-flash": (0.30, 1.20),
        "glm-5.3-flash": (0.15, 0.50),
    }
    for mid, (inp, out) in expected.items():
        m = enabled[mid]
        assert m.input_price_per_m == pytest.approx(inp), mid
        assert m.output_price_per_m == pytest.approx(out), mid


def test_usecase_loads_from_config() -> None:
    from app.registry.loader import load_registry

    reg = load_registry(Path("config"))
    assert len(reg.usecases) == 6
    for uc_id in ("general", "summarise", "extract-json", "code-generation", "nl2sql", "retrieval"):
        assert uc_id in reg.usecases


def test_usecase_unknown_evaluator_rejected_via_loader(tmp_path: Path) -> None:
    import yaml

    from app.registry.loader import load_registry

    providers_yaml = tmp_path / "providers.yaml"
    providers_yaml.write_text(yaml.dump({"providers": [{"id": "fake", "type": "fake"}]}))

    models_yaml = tmp_path / "models.yaml"
    models_yaml.write_text(
        yaml.dump(
            {
                "models": [
                    {
                        "id": "m1",
                        "provider": "fake",
                        "upstream_model": "m1",
                        "display_name": "M1",
                    },
                    {
                        "id": "m2",
                        "provider": "fake",
                        "upstream_model": "m2",
                        "display_name": "M2",
                    },
                ]
            }
        )
    )

    usecases_yaml = tmp_path / "usecases.yaml"
    usecases_yaml.write_text(
        yaml.dump(
            {
                "usecases": [
                    {
                        "id": "bad-usecase",
                        "label": "Bad",
                        "default_evaluator_id": "ghost",
                    }
                ]
            }
        )
    )

    evals_yaml = tmp_path / "evaluators.yaml"
    evals_yaml.write_text(yaml.dump({"evaluators": []}))

    with pytest.raises(ValueError, match="unknown evaluator"):
        load_registry(tmp_path)


# --- TTFT monotonic clock test ---


@pytest.mark.asyncio
async def test_ttft_uses_monotonic_clock() -> None:
    provider = FakeProvider(ttft_ms=50, tokens_per_s=200, num_tokens=5)
    inv = InvocationState(
        id="inv-clock",
        model_id="clock",
        model_cfg=_model_cfg("clock"),
        provider=provider,
    )
    req = InferenceRequest(
        messages=[Message(role="user", content="test clock")],
        model="clock",
    )
    inv2 = InvocationState(
        id="inv-clock2",
        model_id="clock2",
        model_cfg=_model_cfg("clock2"),
        provider=FakeProvider(ttft_ms=10, tokens_per_s=200, num_tokens=3),
    )
    req2 = InferenceRequest(
        messages=[Message(role="user", content="test clock")],
        model="clock2",
    )

    queue = await run_comparison(
        "run-clock", [inv, inv2], {"clock": req, "clock2": req2}, timeout_s=30.0
    )
    events = await _drain(queue)

    completed = [e for e in events if isinstance(e, InvocationCompleted)]
    assert len(completed) == 2

    for c in completed:
        assert c.ttft_ms > 0
        assert c.total_ms >= c.ttft_ms


# --- helpers ---


async def _drain(queue: asyncio.Queue[SSEEvent | None]) -> list[SSEEvent]:
    events: list[SSEEvent] = []
    while True:
        event = await asyncio.wait_for(queue.get(), timeout=10.0)
        if event is None:
            break
        events.append(event)
    return events
