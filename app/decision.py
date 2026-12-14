from __future__ import annotations

from typing import Any


def recommend(
    run: dict[str, Any],
    *,
    priority: str = "cost",
    tie_breakers: list[str] | None = None,
    minimum_score: float | None = None,
    require_schema_pass: bool = False,
    monthly_volume: int = 100_000,
    require_common_evidence: bool = False,
) -> dict[str, Any]:
    if priority not in {"cost", "speed", "quality"}:
        raise ValueError("priority must be cost, speed, or quality")
    tie_breakers = tie_breakers or []
    if any(item not in {"cost", "speed", "quality"} for item in tie_breakers):
        raise ValueError("tie_breakers must contain only cost, speed, or quality")
    tie_breakers = list(dict.fromkeys(item for item in tie_breakers if item != priority))
    if monthly_volume < 0 or monthly_volume > 10_000_000_000:
        raise ValueError("monthly_volume must be between 0 and 10000000000")

    evaluations = {
        item.get("invocation_id"): item
        for item in run.get("evaluations", [])
        if not item.get("error") or "json_parse" in item.get("scores", {})
    }
    if require_common_evidence and any(
        inv.get("status") != "completed"
        or _quality_score(evaluations.get(inv.get("id"), {}).get("scores", {})) is None
        or (priority == "cost" and inv.get("cost_usd") is None)
        or (priority == "speed" and inv.get("total_ms") is None)
        for inv in run.get("invocations", [])
    ):
        return {
            "recommendation": None,
            "reason": "Not enough comparable evidence. Retry the missing response or review.",
            "excluded": [],
            "projected_cost_usd": None,
        }
    candidates: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    for invocation in run.get("invocations", []):
        model_id = invocation.get("model_id", "")
        if invocation.get("status") != "completed":
            excluded.append({"model_id": model_id, "reason": "not completed"})
            continue
        evaluation = evaluations.get(invocation.get("id"), {})
        scores = evaluation.get("scores", {})
        if require_schema_pass and scores.get("schema_valid") != 1:
            excluded.append({"model_id": model_id, "reason": "schema pass evidence missing"})
            continue
        quality = _quality_score(scores)
        if minimum_score is not None and (quality is None or quality < minimum_score):
            excluded.append({"model_id": model_id, "reason": "minimum quality score not met"})
            continue
        metric = invocation.get("cost_usd") if priority == "cost" else invocation.get("total_ms")
        if priority == "quality":
            metric = quality
        if metric is None:
            excluded.append({"model_id": model_id, "reason": "required metric is unknown"})
            continue
        candidates.append({"invocation": invocation, "evaluation": evaluation, "metric": metric})

    if not candidates:
        return {
            "recommendation": None,
            "reason": "No completed model has the required comparable evidence.",
            "excluded": excluded,
            "decision_basis": _decision_basis(
                [], priority, tie_breakers, require_schema_pass, minimum_score
            ),
            "projected_cost_usd": None,
            "limitations": ["Run or evaluate the comparison before deciding."],
        }
    candidates.sort(key=lambda item: item["metric"], reverse=priority == "quality")
    best_metric = candidates[0]["metric"]
    winners = [item for item in candidates if item["metric"] == best_metric]
    applied_tie_breaker = None
    for criterion in tie_breakers:
        if len(winners) <= 1:
            break
        scored = [(item, _decision_metric(item, criterion)) for item in winners]
        if any(metric is None for _, metric in scored):
            continue
        best = (
            max(metric for _, metric in scored if metric is not None)
            if criterion == "quality"
            else min(metric for _, metric in scored if metric is not None)
        )
        winners = [item for item, metric in scored if metric == best]
        applied_tie_breaker = criterion
    winner_ids = [item["invocation"]["model_id"] for item in winners]
    if len(winner_ids) > 1:
        recommendation: str | None = None
        reason = f"Tie on measured {priority} among: {', '.join(winner_ids)}."
        if tie_breakers:
            reason += " The selected tie-breakers had no decisive comparable evidence."
    else:
        recommendation = winner_ids[0]
        evidence = "evaluated quality" if priority == "quality" else f"lowest observed {priority}"
        reason = f"Selected by {evidence} for this run; this is not a global model ranking."
        if applied_tie_breaker:
            reason = (
                f"Primary metric tied; resolved using {applied_tie_breaker}, "
                f"then {reason[0].lower() + reason[1:]}"
            )
        if len(candidates) == 1:
            reason += " Only one eligible model remains, so there is no comparative evidence."
    selected = winners[0]["invocation"]
    cost = selected.get("cost_usd")
    integration = {
        "model_id": selected.get("model_id"),
        "upstream_model": selected.get("upstream_model"),
        "params": run.get("params", {}),
    }
    return {
        "recommendation": recommendation,
        "reason": reason,
        "observed_metric": best_metric,
        "tie_breaker_used": applied_tie_breaker,
        "quality_evidence": winners[0]["evaluation"] if priority == "quality" else "unverified",
        "excluded": excluded,
        "decision_basis": _decision_basis(
            candidates,
            priority,
            tie_breakers,
            require_schema_pass,
            minimum_score,
            applied_tie_breaker,
        ),
        "projected_cost_usd": cost * monthly_volume if cost is not None else None,
        "monthly_volume": monthly_volume,
        "integration": integration,
        "limitations": ["Single-run evidence; use a representative workload before deployment."],
    }


def _quality_score(scores: dict[str, Any]) -> float | None:
    if "reference_field_accuracy_percent" in scores:
        return float(scores["reference_field_accuracy_percent"]) / 10
    values = [
        value
        for key, value in scores.items()
        if key
        not in {
            "json_parse",
            "schema_valid",
            "reference_fields_correct",
            "reference_field_accuracy_percent",
        }
    ]
    numeric = [float(value) for value in values if isinstance(value, (int, float))]
    return sum(numeric) / len(numeric) if numeric else None


def _decision_metric(item: dict[str, Any], criterion: str) -> float | None:
    if criterion == "quality":
        return _quality_score(item["evaluation"].get("scores", {}))
    key = "cost_usd" if criterion == "cost" else "total_ms"
    value = item["invocation"].get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _decision_basis(
    candidates: list[dict[str, Any]],
    priority: str,
    tie_breakers: list[str],
    require_schema_pass: bool,
    minimum_score: float | None,
    applied_tie_breaker: str | None = None,
) -> dict[str, Any]:
    formula = {
        "quality": "Average of evaluation scores across all criteria; higher is better.",
        "speed": "Total response latency; lower is better.",
        "cost": "Estimated inference cost per request; lower is better.",
    }[priority]
    values = []
    for item in candidates:
        invocation = item["invocation"]
        scores = item["evaluation"].get("scores", {})
        values.append(
            {
                "model_id": invocation.get("model_id"),
                "quality_score": _quality_score(scores),
                "latency_ms": invocation.get("total_ms"),
                "cost_usd": invocation.get("cost_usd"),
                "schema_valid": scores.get("schema_valid"),
                "field_accuracy_percent": scores.get("reference_field_accuracy_percent"),
                "primary_value": item["metric"],
            }
        )
    return {
        "primary": priority,
        "tie_breakers": tie_breakers,
        "tie_breaker_used": applied_tie_breaker,
        "formula": formula,
        "constraints": {
            "schema_pass_required": require_schema_pass,
            "minimum_quality_score": minimum_score,
        },
        "inputs": values,
    }
