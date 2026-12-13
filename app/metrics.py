from __future__ import annotations

from dataclasses import dataclass


def compute_cost(
    input_tokens: int,
    output_tokens: int,
    input_price_per_m: float | None,
    output_price_per_m: float | None,
) -> float | None:
    if input_price_per_m is None or output_price_per_m is None:
        return None
    return (
        input_tokens * input_price_per_m / 1_000_000
        + output_tokens * output_price_per_m / 1_000_000
    )


def compute_tokens_per_s(
    output_tokens: int,
    total_ms: float,
    ttft_ms: float,
) -> float | None:
    decode_ms = total_ms - ttft_ms
    if decode_ms <= 0 or output_tokens <= 0:
        return None
    return output_tokens / (decode_ms / 1000)


def estimate_input_tokens(prompt: str, system_prompt: str | None = None) -> int:
    total_chars = len(prompt)
    if system_prompt:
        total_chars += len(system_prompt)
    return total_chars // 4


@dataclass
class InvocationMetrics:
    invocation_id: str
    model_id: str
    ttft_ms: float
    total_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    output_length: int


@dataclass
class SummaryStrip:
    fastest_total: str | None = None
    quickest_ttft: str | None = None
    cheapest: str | None = None
    longest_output: str | None = None


def compute_summary(metrics: list[InvocationMetrics]) -> SummaryStrip:
    if not metrics:
        return SummaryStrip()

    fastest = min(metrics, key=lambda m: m.total_ms)
    quickest = min(metrics, key=lambda m: m.ttft_ms)

    priced = [m for m in metrics if m.cost_usd is not None]
    cheapest = min(priced, key=lambda m: m.cost_usd or 0.0) if priced else None

    longest = max(metrics, key=lambda m: m.output_length)

    return SummaryStrip(
        fastest_total=fastest.model_id,
        quickest_ttft=quickest.model_id,
        cheapest=cheapest.model_id if cheapest else None,
        longest_output=longest.model_id,
    )
