from __future__ import annotations

import asyncio
import datetime
import json
import logging
import logging.config
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from starlette.responses import StreamingResponse

from app.cache import CachedProvider, InferenceCache
from app.decision import recommend
from app.evaluators.deterministic_json import evaluate_json_output
from app.evaluators.judge import LLMJudge
from app.guards.limits import check_input_length, check_model_count
from app.guards.ratelimit import RateLimiter
from app.metrics import estimate_input_tokens
from app.orchestrator.events import (
    InvocationFailed,
    InvocationStarted,
    serialize_sse,
)
from app.orchestrator.runner import (
    ComparisonState,
    InvocationState,
    cancel_comparison,
    get_invocation,
    run_comparison,
    run_single_retry,
)
from app.providers import build_provider_for_model
from app.providers.base import InferenceRequest, Message
from app.registry import Registry, load_registry
from app.settings import settings
from app.store import JSONLStore

LOGGING_CONFIG: dict[str, Any] = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "json": {
            "()": "logging.Formatter",
            "format": json.dumps(
                {
                    "time": "%(asctime)s",
                    "level": "%(levelname)s",
                    "logger": "%(name)s",
                    "message": "%(message)s",
                }
            ),
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "json",
        },
    },
    "root": {
        "level": "INFO",
        "handlers": ["console"],
    },
}

logging.config.dictConfig(LOGGING_CONFIG)
logger = logging.getLogger(__name__)

registry: Registry | None = None
store: JSONLStore | None = None
rate_limiter: RateLimiter | None = None


def get_registry() -> Registry:
    assert registry is not None, "Registry not loaded"
    return registry


def get_store() -> JSONLStore:
    assert store is not None, "Store not loaded"
    return store


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    global registry, store, rate_limiter
    api_keys = {"DO_MODEL_ACCESS_KEY": settings.do_model_access_key}
    registry = load_registry(settings.config_dir, api_keys=api_keys)
    enabled = registry.enabled_models()
    logger.info("Loaded %d models (%d enabled)", len(registry.models), len(enabled))

    store = JSONLStore(settings.data_dir)
    store.load()

    rate_limiter = RateLimiter(settings.rate_limit_rpm)
    yield


app = FastAPI(title="ModelLens", lifespan=lifespan)


def _get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _check_rate_limit(request: Request) -> JSONResponse | None:
    if rate_limiter is None:
        return None
    ip = _get_client_ip(request)
    wait = rate_limiter.check(ip)
    if wait is not None:
        return JSONResponse(
            content={"error": "Rate limit exceeded"},
            status_code=429,
            headers={"Retry-After": str(int(wait) + 1)},
        )
    return None


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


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
            "default": m.default,
        }
        for m in reg.enabled_models().values()
        if m.provider != "fake" and not m.judge_only
    ]
    usecases = [
        {
            "id": uc.id,
            "label": uc.label,
            "description": uc.description,
            "system_prompt": uc.system_prompt,
            "sample_prompt": uc.sample_prompt,
            "default_params": uc.default_params,
            "dataset_id": uc.dataset_id,
            "input_kind": uc.input_kind,
            "renderer_kind": uc.renderer_kind,
            "criteria": uc.criteria,
            "coming_soon": uc.coming_soon,
            "examples": [
                {
                    "id": example.id,
                    "title": example.title,
                    "prompt": example.prompt,
                    "schema": example.json_schema,
                    "reference_answer": example.reference_answer,
                    "metadata": example.metadata,
                    "dataset_version": dataset.version,
                }
                for dataset in reg.datasets.values()
                if dataset.id == uc.dataset_id
                for example in [item for item in dataset.examples if item.usecase_id == uc.id][
                    : dataset.max_examples_per_usecase
                ]
            ],
        }
        for uc in reg.usecases.values()
    ]
    return JSONResponse(
        content={
            "models": models,
            "judge_model": (
                {
                    "id": reg.evaluators["judge-v1"].judge_model_id,
                    "display_name": reg.models[
                        reg.evaluators["judge-v1"].judge_model_id
                    ].display_name,
                }
                if reg.evaluators.get("judge-v1")
                and reg.evaluators["judge-v1"].judge_model_id in reg.models
                else None
            ),
            "usecases": usecases,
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
        if m.provider != "fake" and not m.judge_only
    ]
    return JSONResponse(content={"models": models})


class RunRequest(BaseModel):
    model_ids: list[str] = Field(min_length=2, max_length=4)
    prompt: str
    system_prompt: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=1, le=16384)
    blind: bool = False
    use_cache: bool = False
    usecase_id: str | None = None
    dataset_id: str | None = None
    example_id: str | None = None
    reference_answer: object | None = None


SHARED_PARAMS = ("temperature", "top_p", "max_tokens")


def _serialize_run(
    run_id: str,
    body: RunRequest,
    invocations: list[InvocationState],
    status: str,
    blind: bool = False,
    reference_schema: dict[str, Any] | None = None,
    reference_answer: dict[str, Any] | str | None = None,
) -> dict[str, Any]:
    return {
        "id": run_id,
        "prompt": body.prompt,
        "system_prompt": body.system_prompt,
        "model_ids": body.model_ids,
        "params": {p: getattr(body, p) for p in SHARED_PARAMS if getattr(body, p) is not None},
        "blind": blind,
        "usecase_id": body.usecase_id,
        "dataset_id": body.dataset_id,
        "example_id": body.example_id,
        "dataset_version": (
            get_registry().datasets[body.dataset_id].version
            if body.dataset_id in get_registry().datasets
            else None
        ),
        "reference_schema": reference_schema,
        "reference_answer": reference_answer,
        "status": status,
        "created_at": datetime.datetime.now(tz=datetime.UTC).isoformat(),
        "invocations": [
            {
                "id": inv.id,
                "model_id": inv.model_id,
                "upstream_model": inv.model_cfg.upstream_model,
                "effective_params": (
                    inv.request.model_dump(exclude={"messages", "model"}, exclude_none=True)
                    if inv.request
                    else {}
                ),
                "status": inv.status,
                "error_message": inv.error_message,
                "ttft_ms": inv.ttft_ms,
                "total_ms": inv.total_ms,
                "input_tokens": inv.input_tokens,
                "output_tokens": inv.output_tokens,
                "cost_usd": inv.cost_usd,
                "output_text": inv.output_text,
                "error_category": inv.error_category,
                "price_snapshot": {
                    "input_price_per_m": inv.model_cfg.input_price_per_m,
                    "output_price_per_m": inv.model_cfg.output_price_per_m,
                },
            }
            for inv in invocations
        ],
    }


@app.post("/api/runs")
async def create_run(body: RunRequest, request: Request) -> StreamingResponse:
    rl = _check_rate_limit(request)
    if rl:
        return rl  # type: ignore[return-value]

    reg = get_registry()
    enabled = reg.enabled_models()

    reference_schema: dict[str, Any] | None = None
    reference_answer: dict[str, Any] | str | None = None
    if body.usecase_id is not None:
        usecase = reg.usecases.get(body.usecase_id)
        if usecase is None:
            return JSONResponse(content={"error": "Unknown use case"}, status_code=400)  # type: ignore[return-value]
        if body.dataset_id is not None and body.dataset_id != usecase.dataset_id:
            return JSONResponse(
                content={"error": "Dataset does not match use case"}, status_code=400
            )  # type: ignore[return-value]
        if body.example_id is not None and usecase.dataset_id is not None:
            dataset = reg.datasets[usecase.dataset_id]
            example = next((item for item in dataset.examples if item.id == body.example_id), None)
            if example is None or example.usecase_id != body.usecase_id:
                return JSONResponse(content={"error": "Unknown starter example"}, status_code=400)  # type: ignore[return-value]
            # Reference checks are only valid while the user retains the exact example prompt.
            if body.prompt.strip() == example.prompt.strip():
                reference_schema = example.json_schema
                if isinstance(example.reference_answer, dict) or (
                    body.usecase_id == "summarise" and isinstance(example.reference_answer, str)
                ):
                    reference_answer = example.reference_answer

    if body.reference_answer is not None:
        if isinstance(body.reference_answer, dict):
            reference_answer = body.reference_answer
            if reference_schema is None:
                _type_map = {str: "string", int: "number", float: "number", bool: "boolean"}
                reference_schema = {
                    "type": "object",
                    "properties": {
                        k: {"type": _type_map.get(type(v), "string")}
                        for k, v in body.reference_answer.items()
                    },
                    "required": list(body.reference_answer.keys()),
                }
        elif isinstance(body.reference_answer, str):
            reference_answer = body.reference_answer if body.usecase_id == "summarise" else None

    for mid in body.model_ids:
        if mid not in enabled or enabled[mid].judge_only:
            return JSONResponse(  # type: ignore[return-value]
                content={"error": f"Unknown or disabled model: {mid}"},
                status_code=400,
            )

    model_err = check_model_count(len(body.model_ids), settings.max_models)
    if model_err:
        return JSONResponse(  # type: ignore[return-value]
            content={"error": model_err},
            status_code=400,
        )

    input_err = check_input_length(body.prompt, settings.max_input_chars)
    if input_err:
        return JSONResponse(  # type: ignore[return-value]
            content={"error": input_err},
            status_code=413,
        )

    messages: list[Message] = []
    if body.system_prompt:
        messages.append(Message(role="system", content=body.system_prompt))
    messages.append(Message(role="user", content=body.prompt))

    requested_params: dict[str, float | int | None] = {}
    for p in SHARED_PARAMS:
        val = getattr(body, p)
        if val is not None:
            requested_params[p] = val

    estimated_tokens = estimate_input_tokens(body.prompt, body.system_prompt)

    run_id = str(uuid.uuid4())
    invocations: list[InvocationState] = []
    requests_map: dict[str, InferenceRequest] = {}
    skipped_models: list[tuple[str, str]] = []

    for mid in body.model_ids:
        model_cfg = enabled[mid]

        if model_cfg.context_window is not None and estimated_tokens > model_cfg.context_window:
            skipped_models.append((mid, str(uuid.uuid4())))
            continue

        ignored = [p for p in requested_params if p not in model_cfg.params]
        effective_params: dict[str, float | int | None] = {
            p: v for p, v in requested_params.items() if p in model_cfg.params
        }

        provider_cfg = reg.providers[model_cfg.provider]
        provider = build_provider_for_model(
            model_cfg,
            provider_cfg,
            api_key=settings.do_model_access_key,
        )
        if body.use_cache or settings.enable_cache:
            provider = CachedProvider(provider, InferenceCache(settings.cache_dir))
        inv = InvocationState(
            id=str(uuid.uuid4()),
            model_id=mid,
            model_cfg=model_cfg,
            provider=provider,
            ignored_params=ignored,
        )
        invocations.append(inv)
        req_temperature = effective_params.get("temperature")
        req_top_p = effective_params.get("top_p")
        req_max_tokens = effective_params.get("max_tokens")
        requests_map[mid] = InferenceRequest(
            messages=messages,
            model=model_cfg.upstream_model,
            temperature=float(req_temperature) if req_temperature is not None else None,
            top_p=float(req_top_p) if req_top_p is not None else None,
            max_tokens=int(req_max_tokens) if req_max_tokens is not None else None,
        )
        inv.request = requests_map[mid]

    queue = await run_comparison(run_id, invocations, requests_map, settings.model_timeout_s)

    for mid, inv_id in skipped_models:
        await queue.put(
            InvocationStarted(
                run_id=run_id,
                invocation_id=inv_id,
                model_id=None if body.blind else mid,
            )
        )
        await queue.put(
            InvocationFailed(
                run_id=run_id,
                invocation_id=inv_id,
                category="context_too_long",
                retryable=False,
                message=f"Estimated input ({estimated_tokens} tokens) exceeds context window",
            )
        )

    blind = body.blind
    all_invocations = list(invocations)

    async def generate() -> AsyncGenerator[str]:
        while True:
            if await request.is_disconnected():
                await cancel_comparison(run_id)
                return
            try:
                event = await asyncio.wait_for(queue.get(), timeout=1.0)
            except TimeoutError:
                continue
            if event is None:
                s = get_store()
                comp = _active_comparisons_ref().get(run_id)
                status = comp.status if comp else "completed"
                run_record = _serialize_run(
                    run_id,
                    body,
                    all_invocations,
                    status,
                    blind,
                    reference_schema,
                    reference_answer,
                )
                if body.usecase_id:
                    configured_usecase = get_registry().usecases.get(body.usecase_id)
                    if configured_usecase:
                        run_record["evaluator_id"] = configured_usecase.default_evaluator_id
                        if (
                            configured_usecase.default_evaluator_id == "deterministic-json-v1"
                            and reference_schema is not None
                        ):
                            run_record["evaluations"] = [
                                evaluate_json_output(
                                    invocation_id=invocation.get("id", ""),
                                    model_id=invocation.get("model_id", ""),
                                    output=invocation.get("output_text", ""),
                                    schema=reference_schema,
                                    reference_answer=(
                                        reference_answer
                                        if isinstance(reference_answer, dict)
                                        else None
                                    ),
                                ).model_dump()
                                for invocation in run_record["invocations"]
                                if invocation.get("status") == "completed"
                            ]
                            run_record["evaluator_version"] = (
                                get_registry().evaluators["deterministic-json-v1"].rubric_version
                            )
                        elif configured_usecase.default_evaluator_id == "deterministic-json-v1":
                            run_record["evaluations"] = []
                await s.save_run(run_record)
                return
            if blind and hasattr(event, "model_id"):
                event = event.model_copy(update={"model_id": None})
            if blind and hasattr(event, "model_ids"):
                event = event.model_copy(update={"model_ids": [None] * len(event.model_ids)})
            yield serialize_sse(event)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/runs/{run_id}/cancel")
async def cancel_run(run_id: str) -> JSONResponse:
    cancelled = await cancel_comparison(run_id)
    if not cancelled:
        return JSONResponse(
            content={"error": "Run not found or already finished"},
            status_code=404,
        )
    return JSONResponse(content={"status": "cancelled"})


@app.post("/api/invocations/{invocation_id}/retry")
async def retry_invocation(invocation_id: str, request: Request) -> StreamingResponse:
    inv = get_invocation(invocation_id)
    if not inv or inv.status not in ("failed", "cancelled"):
        return JSONResponse(  # type: ignore[return-value]
            content={"error": "Invocation not found or not retryable"},
            status_code=404,
        )

    run_id = ""
    for comp in list(_active_comparisons_ref().values()):
        if invocation_id in comp.invocations:
            run_id = comp.id
            break

    if not run_id:
        return JSONResponse(  # type: ignore[return-value]
            content={"error": "Parent comparison not found"},
            status_code=404,
        )

    req = inv.request
    if req is None:
        return JSONResponse(
            content={"error": "Original inference request is unavailable"}, status_code=409
        )  # type: ignore[return-value]

    queue = await run_single_retry(inv, req, run_id, settings.model_timeout_s)

    async def generate() -> AsyncGenerator[str]:
        while True:
            if await request.is_disconnected():
                return
            try:
                event = await asyncio.wait_for(queue.get(), timeout=1.0)
            except TimeoutError:
                continue
            if event is None:
                return
            yield serialize_sse(event)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/runs/{run_id}")
async def get_run(run_id: str) -> JSONResponse:
    s = get_store()
    run = s.get_run(run_id)
    if not run:
        comp = _active_comparisons_ref().get(run_id)
        if comp:
            return JSONResponse(
                content={
                    "id": run_id,
                    "status": comp.status,
                    "model_ids": comp.model_ids,
                    "invocations": [
                        {
                            "id": inv.id,
                            "model_id": inv.model_id,
                            "status": inv.status,
                            "output_text": inv.output_text,
                        }
                        for inv in comp.invocations.values()
                    ],
                }
            )
        return JSONResponse(content={"error": "Run not found"}, status_code=404)

    vote = s.get_vote(run_id)
    result = dict(run)
    if vote:
        result["vote"] = vote
    if run.get("blind") and not vote:
        result["invocations"] = [
            {**inv, "model_id": None} for inv in result.get("invocations", [])
        ]
        result["model_ids"] = [None] * len(result.get("model_ids", []))
    return JSONResponse(content=result)


@app.get("/api/runs")
async def list_runs(cursor: str | None = None, limit: int = 20) -> JSONResponse:
    s = get_store()
    runs, next_cursor = s.list_runs(cursor=cursor, limit=limit)
    items = []
    for r in runs:
        vote = s.get_vote(r["id"])
        items.append(
            {
                "id": r["id"],
                "prompt": r.get("prompt", "")[:100],
                "usecase_id": r.get("usecase_id"),
                "dataset_id": r.get("dataset_id"),
                "model_ids": r.get("model_ids", []),
                "status": r.get("status", "unknown"),
                "created_at": r.get("created_at"),
                "vote": vote.get("outcome") if vote else None,
                "blind": r.get("blind", False),
            }
        )
    return JSONResponse(content={"runs": items, "next_cursor": next_cursor})


class VoteRequest(BaseModel):
    outcome: str = Field(pattern=r"^(winner|tie|all_bad)$")
    winner_invocation_id: str | None = None
    reason: str | None = None
    sample_id: str | None = None


class DecisionRequest(BaseModel):
    require_common_evidence: bool = False
    priority: str = Field(default="cost", pattern=r"^(cost|speed|quality)$")
    tie_breakers: list[str] = Field(default_factory=list, max_length=2)
    minimum_score: float | None = Field(default=None, ge=0)
    require_schema_pass: bool = False
    monthly_volume: int = Field(default=100_000, ge=0, le=10_000_000_000)


@app.post("/api/runs/{run_id}/vote")
async def vote_run(run_id: str, body: VoteRequest, request: Request) -> JSONResponse:
    rl = _check_rate_limit(request)
    if rl:
        return rl

    s = get_store()
    run = s.get_run(run_id)
    if not run:
        return JSONResponse(content={"error": "Run not found"}, status_code=404)
    if run.get("status") not in ("completed", "partial"):
        return JSONResponse(
            content={"error": "Cannot vote on unfinished comparison"},
            status_code=400,
        )

    vote = {
        "sample_id": body.sample_id or run.get("example_id") or "custom",
        "run_id": run_id,
        "outcome": body.outcome,
        "winner_invocation_id": body.winner_invocation_id,
        "reason": body.reason,
        "created_at": datetime.datetime.now(tz=datetime.UTC).isoformat(),
    }
    await s.save_vote(vote)
    return JSONResponse(content={"status": "ok", "vote": vote})


@app.post("/api/runs/{run_id}/decision")
async def decide_run(run_id: str, body: DecisionRequest) -> JSONResponse:
    run = get_store().get_run(run_id)
    if not run:
        return JSONResponse(content={"error": "Run not found"}, status_code=404)
    if run.get("status") not in ("completed", "partial"):
        return JSONResponse(
            content={"error": "Cannot decide on unfinished comparison"}, status_code=400
        )
    return JSONResponse(
        content=recommend(
            run,
            priority=body.priority,
            tie_breakers=body.tie_breakers,
            minimum_score=body.minimum_score,
            require_schema_pass=body.require_schema_pass,
            monthly_volume=body.monthly_volume,
            require_common_evidence=body.require_common_evidence,
        )
    )


@app.post("/api/runs/{run_id}/evaluate")
async def evaluate_run(run_id: str, request: Request) -> JSONResponse:
    rl = _check_rate_limit(request)
    if rl:
        return rl

    s = get_store()
    run = s.get_run(run_id)
    if not run:
        return JSONResponse(content={"error": "Run not found"}, status_code=404)
    if run.get("status") not in ("completed", "partial"):
        return JSONResponse(
            content={"error": "Cannot evaluate unfinished comparison"},
            status_code=400,
        )

    reg = get_registry()
    evaluator_id = run.get("evaluator_id")
    if evaluator_id == "deterministic-json-v1":
        eval_cfg = reg.evaluators.get(evaluator_id)
        if eval_cfg is None:
            return JSONResponse(
                content={"error": "No deterministic evaluator configured"}, status_code=500
            )
        if run.get("reference_schema") is None:
            run["evaluations"] = []
            await s.save_run(run)
            return JSONResponse(
                content={
                    "evaluations": [],
                    "evaluator_id": eval_cfg.id,
                    "evaluator_version": eval_cfg.rubric_version,
                    "notice": (
                        "Deterministic JSON checks require a reference schema "
                        "from a starter example."
                    ),
                }
            )
        evaluations = []
        for inv in run.get("invocations", []):
            if inv.get("status") != "completed":
                continue
            evaluations.append(
                evaluate_json_output(
                    invocation_id=inv.get("id", ""),
                    model_id=inv.get("model_id", ""),
                    output=inv.get("output_text", ""),
                    schema=run.get("reference_schema"),
                    reference_answer=run.get("reference_answer"),
                )
            )
        run["evaluations"] = [e.model_dump() for e in evaluations]
        run["evaluator_id"] = eval_cfg.id
        run["evaluator_version"] = eval_cfg.rubric_version
        await s.save_run(run)
        return JSONResponse(
            content={
                "evaluations": [e.model_dump() for e in evaluations],
                "evaluator_id": eval_cfg.id,
                "evaluator_version": eval_cfg.rubric_version,
            }
        )

    eval_cfg = reg.evaluators.get("judge-v1")
    usecase_cfg = reg.usecases.get(run.get("usecase_id", ""))
    if eval_cfg and usecase_cfg and usecase_cfg.criteria:
        rubric_lines = "\n".join(f"- {criterion}" for criterion in usecase_cfg.criteria)
        eval_cfg = eval_cfg.model_copy(
            update={
                "criteria": usecase_cfg.criteria,
                "rubric_text": (
                    "Evaluate the response on these criteria from 1-10 each:\n"
                    f"{rubric_lines}\nReturn valid JSON with these score keys and "
                    "a short rationale."
                ),
            }
        )
    if not eval_cfg or not eval_cfg.judge_model_id:
        return JSONResponse(
            content={"error": "No judge evaluator configured"},
            status_code=500,
        )

    if run.get("usecase_id") == "summarise":
        evidence_mode = "reference" if run.get("reference_answer") else "source"
        eval_cfg = eval_cfg.model_copy(
            update={"rubric_version": f"{eval_cfg.rubric_version}-summary-v2-{evidence_mode}"}
        )

    judge_model = reg.models.get(eval_cfg.judge_model_id or "")
    if not judge_model:
        return JSONResponse(
            content={"error": f"Judge model {eval_cfg.judge_model_id} not found"},
            status_code=500,
        )

    provider_cfg = reg.providers.get(judge_model.provider)
    if not provider_cfg or not provider_cfg.base_url:
        return JSONResponse(
            content={"error": "Judge provider not configured"},
            status_code=500,
        )

    client = AsyncOpenAI(
        base_url=provider_cfg.base_url,
        api_key=settings.do_model_access_key or "",
    )
    judge = LLMJudge(eval_cfg, client, judge_model.upstream_model)
    evaluations = await judge.evaluate(run)

    run["evaluations"] = [e.model_dump() for e in evaluations]
    run["evaluator_id"] = eval_cfg.id
    run["evaluator_version"] = eval_cfg.rubric_version
    await s.save_run(run)

    return JSONResponse(
        content={
            "evaluations": [e.model_dump() for e in evaluations],
            "evaluator_id": eval_cfg.id,
            "evaluator_version": eval_cfg.rubric_version,
        }
    )


def _active_comparisons_ref() -> dict[str, ComparisonState]:
    from app.orchestrator.runner import _active_comparisons

    return _active_comparisons


app.mount("/", StaticFiles(directory="static", html=True), name="static")
