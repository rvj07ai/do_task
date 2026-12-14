from __future__ import annotations

import asyncio
import logging
import random
import time
from dataclasses import dataclass, field

from app.metrics import InvocationMetrics, compute_cost, compute_summary
from app.orchestrator.events import (
    ComparisonCompleted,
    ComparisonStarted,
    Heartbeat,
    InvocationCompleted,
    InvocationDelta,
    InvocationFailed,
    InvocationStarted,
    SSEEvent,
)
from app.providers.base import (
    Delta,
    Done,
    Failed,
    InferenceRequest,
    Provider,
    Usage,
)
from app.registry.models import ModelConfig

logger = logging.getLogger(__name__)

MAX_RETRIES = 2
HEARTBEAT_INTERVAL_S = 15.0


@dataclass
class InvocationState:
    id: str
    model_id: str
    model_cfg: ModelConfig
    provider: Provider
    status: str = "pending"
    ttft_ms: float | None = None
    total_ms: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    output_text: str = ""
    error_category: str | None = None
    error_message: str | None = None
    ignored_params: list[str] = field(default_factory=list)
    request: InferenceRequest | None = field(default=None, repr=False)
    usage_received: bool = False


@dataclass
class ComparisonState:
    id: str
    model_ids: list[str]
    invocations: dict[str, InvocationState] = field(default_factory=dict)
    status: str = "running"
    cancelled: bool = False
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)


_active_comparisons: dict[str, ComparisonState] = {}
_active_invocations: dict[str, InvocationState] = {}


def get_comparison(run_id: str) -> ComparisonState | None:
    return _active_comparisons.get(run_id)


def get_invocation(inv_id: str) -> InvocationState | None:
    return _active_invocations.get(inv_id)


async def _run_one_invocation(
    invocation: InvocationState,
    req: InferenceRequest,
    queue: asyncio.Queue[SSEEvent | None],
    run_id: str,
    timeout_s: float,
    cancel_event: asyncio.Event,
) -> None:
    invocation.status = "streaming"
    await queue.put(
        InvocationStarted(
            run_id=run_id,
            invocation_id=invocation.id,
            model_id=invocation.model_id,
            ignored_params=invocation.ignored_params,
        )
    )

    t0 = time.monotonic()
    got_first_token = False
    retries = 0

    while True:
        try:
            async with asyncio.timeout(timeout_s):
                async for event in invocation.provider.stream(req):
                    if cancel_event.is_set():
                        invocation.status = "cancelled"
                        invocation.error_category = "cancelled"
                        await queue.put(
                            InvocationFailed(
                                run_id=run_id,
                                invocation_id=invocation.id,
                                category="cancelled",
                                retryable=False,
                                message="Cancelled by user",
                            )
                        )
                        return

                    if isinstance(event, Delta):
                        if not got_first_token:
                            invocation.ttft_ms = (time.monotonic() - t0) * 1000
                            got_first_token = True
                        invocation.output_text += event.text
                        await queue.put(
                            InvocationDelta(
                                run_id=run_id,
                                invocation_id=invocation.id,
                                text=event.text,
                            )
                        )

                    elif isinstance(event, Usage):
                        invocation.usage_received = True
                        invocation.input_tokens = event.input_tokens
                        invocation.output_tokens = event.output_tokens

                    elif isinstance(event, Done):
                        invocation.total_ms = (time.monotonic() - t0) * 1000
                        cfg = invocation.model_cfg
                        invocation.cost_usd = compute_cost(
                            invocation.input_tokens,
                            invocation.output_tokens,
                            cfg.input_price_per_m,
                            cfg.output_price_per_m,
                        )
                        invocation.status = "completed"
                        if not invocation.usage_received:
                            invocation.cost_usd = None
                        await queue.put(
                            InvocationCompleted(
                                run_id=run_id,
                                invocation_id=invocation.id,
                                ttft_ms=round(invocation.ttft_ms or 0, 1),
                                total_ms=round(invocation.total_ms, 1),
                                input_tokens=invocation.input_tokens,
                                output_tokens=invocation.output_tokens,
                                cost_usd=invocation.cost_usd,
                            )
                        )
                        return

                    elif isinstance(event, Failed):
                        if not got_first_token and event.retryable and retries < MAX_RETRIES:
                            retries += 1
                            delay = (2**retries) * 0.5 + random.uniform(0, 0.5)
                            logger.info(
                                "Retrying %s (attempt %d) after %.1fs",
                                invocation.model_id,
                                retries,
                                delay,
                            )
                            await asyncio.sleep(delay)
                            break  # break inner loop to retry
                        invocation.status = "failed"
                        invocation.error_category = event.category.value
                        invocation.error_message = event.message
                        await queue.put(
                            InvocationFailed(
                                run_id=run_id,
                                invocation_id=invocation.id,
                                category=event.category.value,
                                retryable=event.retryable,
                                message=event.message,
                            )
                        )
                        return
                else:
                    # A stream can end cleanly without content when an upstream
                    # capacity slot closes before the first token. Retry it like
                    # the provider's explicit retryable failure event.
                    if got_first_token:
                        invocation.total_ms = (time.monotonic() - t0) * 1000
                        invocation.status = "completed"
                        await queue.put(
                            InvocationCompleted(
                                run_id=run_id,
                                invocation_id=invocation.id,
                                ttft_ms=round(invocation.ttft_ms or 0, 1),
                                total_ms=round(invocation.total_ms, 1),
                                input_tokens=invocation.input_tokens,
                                output_tokens=invocation.output_tokens,
                                cost_usd=invocation.cost_usd,
                            )
                        )
                    else:
                        if retries < MAX_RETRIES:
                            retries += 1
                            delay = (2**retries) * 0.5 + random.uniform(0, 0.5)
                            logger.info(
                                "Retrying empty response for %s (attempt %d) after %.1fs",
                                invocation.model_id,
                                retries,
                                delay,
                            )
                            await asyncio.sleep(delay)
                            continue
                        invocation.status = "failed"
                        invocation.error_category = "upstream_error"
                        invocation.error_message = "Provider returned an empty response"
                        await queue.put(
                            InvocationFailed(
                                run_id=run_id,
                                invocation_id=invocation.id,
                                category="upstream_error",
                                retryable=True,
                                message="Provider returned an empty response",
                            )
                        )
                    return

        except TimeoutError:
            if not got_first_token and retries < MAX_RETRIES:
                retries += 1
                delay = (2**retries) * 0.5 + random.uniform(0, 0.5)
                await asyncio.sleep(delay)
                continue
            invocation.status = "failed"
            invocation.error_category = "timeout"
            invocation.error_message = f"Timed out after {timeout_s}s"
            await queue.put(
                InvocationFailed(
                    run_id=run_id,
                    invocation_id=invocation.id,
                    category="timeout",
                    retryable=True,
                    message=f"Timed out after {timeout_s}s",
                )
            )
            return

        except Exception:
            invocation.status = "failed"
            invocation.error_category = "unknown"
            invocation.error_message = "Unexpected error"
            logger.exception("Unexpected error in invocation %s", invocation.id)
            await queue.put(
                InvocationFailed(
                    run_id=run_id,
                    invocation_id=invocation.id,
                    category="unknown",
                    retryable=False,
                    message="Unexpected error",
                )
            )
            return


async def run_comparison(
    run_id: str,
    invocations: list[InvocationState],
    requests: dict[str, InferenceRequest],
    timeout_s: float,
) -> asyncio.Queue[SSEEvent | None]:
    queue: asyncio.Queue[SSEEvent | None] = asyncio.Queue()

    comparison = ComparisonState(
        id=run_id,
        model_ids=[inv.model_id for inv in invocations],
    )
    for inv in invocations:
        comparison.invocations[inv.id] = inv
        _active_invocations[inv.id] = inv
    _active_comparisons[run_id] = comparison

    await queue.put(
        ComparisonStarted(
            run_id=run_id,
            model_ids=comparison.model_ids,
        )
    )

    async def fan_out() -> None:
        try:
            async with asyncio.TaskGroup() as tg:
                for inv in invocations:
                    tg.create_task(
                        _run_one_invocation(
                            inv,
                            requests[inv.model_id],
                            queue,
                            run_id,
                            timeout_s,
                            comparison.cancel_event,
                        )
                    )
        except ExceptionGroup:
            pass

        statuses = [inv.status for inv in invocations]
        if comparison.cancelled:
            status = "cancelled"
        elif all(s == "completed" for s in statuses):
            status = "completed"
        elif all(s == "failed" for s in statuses):
            status = "failed"
        else:
            status = "partial"

        completed_invs = [
            inv
            for inv in invocations
            if inv.status == "completed" and inv.ttft_ms is not None and inv.total_ms is not None
        ]
        inv_metrics = [
            InvocationMetrics(
                invocation_id=inv.id,
                model_id=inv.model_id,
                ttft_ms=inv.ttft_ms,  # type: ignore[arg-type]
                total_ms=inv.total_ms,  # type: ignore[arg-type]
                input_tokens=inv.input_tokens,
                output_tokens=inv.output_tokens,
                cost_usd=inv.cost_usd,
                output_length=len(inv.output_text),
            )
            for inv in completed_invs
        ]
        summary_strip = compute_summary(inv_metrics)
        summary_dict = {
            "fastest_total": summary_strip.fastest_total,
            "quickest_ttft": summary_strip.quickest_ttft,
            "cheapest": summary_strip.cheapest,
            "longest_output": summary_strip.longest_output,
        }

        comparison.status = status
        await queue.put(
            ComparisonCompleted(run_id=run_id, status=status, summary=summary_dict)  # type: ignore[arg-type]
        )
        await queue.put(None)  # sentinel

        for inv in invocations:
            _active_invocations.pop(inv.id, None)
        _active_comparisons.pop(run_id, None)

    async def heartbeat() -> None:
        while run_id in _active_comparisons:
            await asyncio.sleep(HEARTBEAT_INTERVAL_S)
            if run_id in _active_comparisons:
                await queue.put(Heartbeat())

    t1 = asyncio.create_task(fan_out())
    t1.add_done_callback(_bg_tasks.discard)
    _bg_tasks.add(t1)
    t2 = asyncio.create_task(heartbeat())
    t2.add_done_callback(_bg_tasks.discard)
    _bg_tasks.add(t2)

    return queue


_bg_tasks: set[asyncio.Task[None]] = set()


async def cancel_comparison(run_id: str) -> bool:
    comparison = _active_comparisons.get(run_id)
    if not comparison:
        return False
    comparison.cancelled = True
    comparison.cancel_event.set()
    return True


async def run_single_retry(
    invocation: InvocationState,
    req: InferenceRequest,
    run_id: str,
    timeout_s: float,
) -> asyncio.Queue[SSEEvent | None]:
    queue: asyncio.Queue[SSEEvent | None] = asyncio.Queue()
    cancel_event = asyncio.Event()

    invocation.status = "pending"
    invocation.output_text = ""
    invocation.ttft_ms = None
    invocation.total_ms = None
    invocation.input_tokens = 0
    invocation.output_tokens = 0
    invocation.cost_usd = None
    invocation.usage_received = False
    invocation.error_category = None
    invocation.error_message = None

    async def run() -> None:
        await _run_one_invocation(
            invocation,
            req,
            queue,
            run_id,
            timeout_s,
            cancel_event,
        )
        await queue.put(None)

    t = asyncio.create_task(run())
    t.add_done_callback(_bg_tasks.discard)
    _bg_tasks.add(t)
    return queue
