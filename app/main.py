from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.responses import StreamingResponse

from app.providers import build_provider_for_model
from app.providers.base import Delta, Done, Failed, InferenceRequest, Message, Usage
from app.registry import Registry, load_registry
from app.settings import settings

logger = logging.getLogger(__name__)

registry: Registry | None = None


def get_registry() -> Registry:
    assert registry is not None, "Registry not loaded"
    return registry


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    global registry
    api_keys = {"DO_MODEL_ACCESS_KEY": settings.do_model_access_key}
    registry = load_registry(settings.config_dir, api_keys=api_keys)
    enabled = registry.enabled_models()
    logger.info("Loaded %d models (%d enabled)", len(registry.models), len(enabled))
    yield


app = FastAPI(title="Model FOMO Playground", lifespan=lifespan)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/sse-test")
async def sse_test() -> StreamingResponse:
    async def generate() -> AsyncGenerator[str]:
        for i in range(30):
            yield f"data: event {i}\n\n"
            await asyncio.sleep(1)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/config")
async def get_config() -> JSONResponse:
    reg = get_registry()
    models = [
        {
            "id": m.id,
            "display_name": m.display_name,
            "provider": m.provider,
            "params": m.params,
            "context_window": m.context_window,
            "input_price_per_m": m.input_price_per_m,
            "output_price_per_m": m.output_price_per_m,
        }
        for m in reg.enabled_models().values()
    ]
    presets = [
        {
            "id": p.id,
            "label": p.label,
            "system_prompt": p.system_prompt,
            "sample_prompt": p.sample_prompt,
            "default_params": p.default_params,
        }
        for p in reg.presets.values()
    ]
    return JSONResponse(
        content={
            "models": models,
            "presets": presets,
            "limits": {
                "max_models": settings.max_models,
                "max_input_chars": settings.max_input_chars,
                "model_timeout_s": settings.model_timeout_s,
            },
            "has_api_key": settings.do_model_access_key is not None,
        }
    )


@app.get("/api/models")
async def list_models() -> JSONResponse:
    reg = get_registry()
    models = [
        {
            "id": m.id,
            "display_name": m.display_name,
            "provider": m.provider,
            "params": m.params,
            "context_window": m.context_window,
            "input_price_per_m": m.input_price_per_m,
            "output_price_per_m": m.output_price_per_m,
        }
        for m in reg.enabled_models().values()
    ]
    return JSONResponse(content={"models": models})


class RunRequest(BaseModel):
    model_id: str
    prompt: str
    system_prompt: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None


def _sse_event(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/api/runs")
async def create_run(body: RunRequest, request: Request) -> StreamingResponse:
    reg = get_registry()
    enabled = reg.enabled_models()

    if body.model_id not in enabled:
        return JSONResponse(  # type: ignore[return-value]
            content={"error": f"Unknown model: {body.model_id}"},
            status_code=400,
        )

    if len(body.prompt) > settings.max_input_chars:
        return JSONResponse(  # type: ignore[return-value]
            content={"error": "Input too long"},
            status_code=413,
        )

    model_cfg = enabled[body.model_id]
    provider_cfg = reg.providers[model_cfg.provider]
    provider = build_provider_for_model(
        model_cfg, provider_cfg, api_key=settings.do_model_access_key
    )

    run_id = str(uuid.uuid4())
    invocation_id = str(uuid.uuid4())

    messages = []
    if body.system_prompt:
        messages.append(Message(role="system", content=body.system_prompt))
    messages.append(Message(role="user", content=body.prompt))

    inference_req = InferenceRequest(
        messages=messages,
        model=model_cfg.upstream_model,
        temperature=body.temperature,
        top_p=body.top_p,
        max_tokens=body.max_tokens,
    )

    async def generate() -> AsyncGenerator[str]:
        yield _sse_event(
            "comparison.started",
            {"run_id": run_id, "model_ids": [body.model_id]},
        )
        yield _sse_event(
            "invocation.started",
            {"run_id": run_id, "invocation_id": invocation_id, "model_id": body.model_id},
        )

        t0 = time.monotonic()
        ttft_ms: float | None = None
        input_tokens = 0
        output_tokens = 0

        try:
            async with asyncio.timeout(settings.model_timeout_s):
                async for event in provider.stream(inference_req):
                    if await request.is_disconnected():
                        yield _sse_event(
                            "invocation.failed",
                            {
                                "run_id": run_id,
                                "invocation_id": invocation_id,
                                "category": "cancelled",
                                "message": "Client disconnected",
                            },
                        )
                        return

                    if isinstance(event, Delta):
                        if ttft_ms is None:
                            ttft_ms = (time.monotonic() - t0) * 1000
                        yield _sse_event(
                            "invocation.delta",
                            {
                                "run_id": run_id,
                                "invocation_id": invocation_id,
                                "text": event.text,
                            },
                        )

                    elif isinstance(event, Usage):
                        input_tokens = event.input_tokens
                        output_tokens = event.output_tokens

                    elif isinstance(event, Done):
                        total_ms = (time.monotonic() - t0) * 1000
                        cost_usd = None
                        if (
                            model_cfg.input_price_per_m is not None
                            and model_cfg.output_price_per_m is not None
                        ):
                            cost_usd = (
                                input_tokens * model_cfg.input_price_per_m / 1_000_000
                                + output_tokens * model_cfg.output_price_per_m / 1_000_000
                            )
                        yield _sse_event(
                            "invocation.completed",
                            {
                                "run_id": run_id,
                                "invocation_id": invocation_id,
                                "ttft_ms": round(ttft_ms or 0, 1),
                                "total_ms": round(total_ms, 1),
                                "input_tokens": input_tokens,
                                "output_tokens": output_tokens,
                                "cost_usd": cost_usd,
                            },
                        )

                    elif isinstance(event, Failed):
                        yield _sse_event(
                            "invocation.failed",
                            {
                                "run_id": run_id,
                                "invocation_id": invocation_id,
                                "category": event.category.value,
                                "retryable": event.retryable,
                                "message": event.message,
                            },
                        )

        except TimeoutError:
            yield _sse_event(
                "invocation.failed",
                {
                    "run_id": run_id,
                    "invocation_id": invocation_id,
                    "category": "timeout",
                    "retryable": True,
                    "message": f"Timed out after {settings.model_timeout_s}s",
                },
            )

        status = "completed"
        yield _sse_event(
            "comparison.completed",
            {"run_id": run_id, "status": status},
        )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


app.mount("/", StaticFiles(directory="static", html=True), name="static")
