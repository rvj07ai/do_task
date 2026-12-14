from __future__ import annotations

import pytest

from app.decision import recommend


def _run() -> dict:
    return {
        "invocations": [
            {
                "id": "i1",
                "model_id": "cheap",
                "status": "completed",
                "cost_usd": 0.01,
                "total_ms": 100,
            },
            {
                "id": "i2",
                "model_id": "fast",
                "status": "completed",
                "cost_usd": 0.02,
                "total_ms": 50,
            },
            {
                "id": "i3",
                "model_id": "failed",
                "status": "failed",
                "cost_usd": 0.0,
                "total_ms": 10,
            },
        ],
        "evaluations": [
            {"invocation_id": "i1", "scores": {"schema_valid": 1, "quality": 8}},
            {"invocation_id": "i2", "scores": {"schema_valid": 1, "quality": 6}},
        ],
    }


def test_cost_decision_projects_observed_cost() -> None:
    result = recommend(_run(), priority="cost", monthly_volume=1000)
    assert result["recommendation"] == "cheap"
    assert result["projected_cost_usd"] == pytest.approx(10.0)


def test_quality_decision_can_require_schema_pass() -> None:
    result = recommend(_run(), priority="quality", require_schema_pass=True)
    assert result["recommendation"] == "cheap"


def test_tie_breaker_resolves_primary_tie_and_exposes_inputs() -> None:
    run = _run()
    run["invocations"][1]["cost_usd"] = 0.01
    result = recommend(run, priority="cost", tie_breakers=["quality"])
    assert result["recommendation"] == "cheap"
    assert result["decision_basis"]["tie_breaker_used"] == "quality"
    assert result["decision_basis"]["inputs"][0]["cost_usd"] == 0.01
    assert "lower is better" in result["decision_basis"]["formula"]


def test_decision_abstains_when_metric_unknown() -> None:
    run = {"invocations": [{"id": "i1", "model_id": "m", "status": "completed"}]}
    result = recommend(run, priority="cost")
    assert result["recommendation"] is None


def test_volume_is_bounded() -> None:
    with pytest.raises(ValueError):
        recommend(_run(), monthly_volume=-1)


def test_common_evidence_abstains_on_infrastructure_failure() -> None:
    result = recommend(_run(), priority="quality", require_common_evidence=True)
    assert result["recommendation"] is None
    assert "comparable evidence" in result["reason"]
