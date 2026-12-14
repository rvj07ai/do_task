"""
Thorough user-journey tests covering the customer paths described in
AGENTS.md and PRODUCT_ACCEPTANCE.md.

Tracks:
  Track 1 — Invoice extraction (primary acceptance scenario)
  Track 2 — General free-form prompt → advisory judge → decision
  Track 3 — Decision assistant edge cases
  Track 4 — Deterministic JSON evaluator edge cases
  Track 5 — Blind mode end-to-end
  Track 6 — Use-case configuration wiring
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from app.decision import recommend
from app.evaluators.deterministic_json import evaluate_json_output
from app.guards.ratelimit import RateLimiter
from app.store import JSONLStore

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def _setup_app(tmp_path: Path) -> None:
    import app.main as main_mod

    store = JSONLStore(tmp_path / "data")
    store.load()
    main_mod.store = store
    main_mod.rate_limiter = RateLimiter(rpm=100)

    from app.registry import load_registry

    reg = load_registry(Path("config"), api_keys={"DO_MODEL_ACCESS_KEY": "test-key"})
    main_mod.registry = reg


@pytest.fixture()
async def client(_setup_app: None) -> AsyncClient:
    from app.main import app

    transport = ASGITransport(app=app)  # type: ignore[arg-type]
    return AsyncClient(transport=transport, base_url="http://test")


_A_OUTPUT = (
    '{"invoice_id":"INV-102","vendor":"ABC Technologies",'
    '"amount":1250,"currency":"USD"}'
)
_B_OUTPUT = (
    '{"invoice_id":"INV-102","vendor":"ABC Tech",'
    '"amount":1250,"currency":"USD"}'
)


def _invoice_run(
    *,
    model_a_output: str = _A_OUTPUT,
    model_b_output: str = _B_OUTPUT,
    model_a_cost: float = 0.00003,
    model_b_cost: float = 0.000015,
    model_a_ms: float = 2100,
    model_b_ms: float = 1800,
    model_b_status: str = "completed",
) -> dict[str, Any]:
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "invoice_id": {"type": "string"},
            "vendor": {"type": "string"},
            "amount": {"type": "number"},
            "currency": {"type": "string"},
        },
        "required": ["invoice_id", "vendor", "amount", "currency"],
    }
    reference = {
        "invoice_id": "INV-102",
        "vendor": "ABC Technologies",
        "amount": 1250,
        "currency": "USD",
    }
    return {
        "id": "r-invoice",
        "prompt": "Extract the invoice...",
        "status": "completed",
        "created_at": "2026-01-01T00:00:00Z",
        "usecase_id": "extract-json",
        "reference_schema": schema,
        "reference_answer": reference,
        "evaluator_id": "deterministic-json-v1",
        "params": {"temperature": 0},
        "invocations": [
            {
                "id": "inv-a",
                "model_id": "model-a",
                "upstream_model": "a-upstream",
                "status": "completed",
                "output_text": model_a_output,
                "cost_usd": model_a_cost,
                "total_ms": model_a_ms,
                "ttft_ms": 500,
                "input_tokens": 86,
                "output_tokens": 61,
            },
            {
                "id": "inv-b",
                "model_id": "model-b",
                "upstream_model": "b-upstream",
                "status": model_b_status,
                "output_text": model_b_output,
                "cost_usd": model_b_cost,
                "total_ms": model_b_ms,
                "ttft_ms": 400,
                "input_tokens": 86,
                "output_tokens": 71,
            },
        ],
    }


# ===========================================================================
# Track 1 — Invoice extraction journey (PRODUCT_ACCEPTANCE.md primary)
# ===========================================================================


class TestTrack1InvoiceExtraction:
    """
    Primary acceptance: open Extract JSON → starter invoice → compare →
    deterministic evidence → decision with schema constraint → cost projection.
    """

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_setup_app")
    async def test_config_exposes_invoice_example(self, client: AsyncClient) -> None:
        resp = await client.get("/api/config")
        data = resp.json()
        extract = next(uc for uc in data["usecases"] if uc["id"] == "extract-json")
        assert extract["input_kind"] == "schema"
        assert extract["renderer_kind"] == "json"
        invoice = next(ex for ex in extract["examples"] if ex["id"] == "extract-invoice-102")
        assert invoice["schema"]["required"] == ["invoice_id", "vendor", "amount", "currency"]
        assert invoice["reference_answer"]["amount"] == 1250
        assert invoice["dataset_version"] == "2.0"

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_setup_app")
    async def test_deterministic_evaluation_persisted_on_completion(
        self, client: AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When running extract-json with an unchanged starter example,
        deterministic evaluation should run automatically at SSE close."""
        import app.main as main_mod
        from app.providers.base import Delta, Done

        example = next(
            e
            for e in main_mod.get_registry().datasets["starter"].examples
            if e.id == "extract-invoice-102"
        )

        class PerfectProvider:
            async def stream(self, req):
                yield Delta(text=json.dumps(example.reference_answer))
                yield Done(finish_reason="stop")

        monkeypatch.setattr(
            main_mod, "build_provider_for_model", lambda *a, **k: PerfectProvider()
        )

        resp = await client.post(
            "/api/runs",
            json={
                "model_ids": ["fake-fast", "fake-slow"],
                "prompt": example.prompt.strip(),
                "usecase_id": "extract-json",
                "dataset_id": "starter",
                "example_id": example.id,
            },
        )
        assert resp.status_code == 200
        first_data = next(line[6:] for line in resp.text.splitlines() if line.startswith("data: "))
        run_id = json.loads(first_data)["run_id"]
        run = (await client.get(f"/api/runs/{run_id}")).json()
        assert len(run["evaluations"]) == 2
        for ev in run["evaluations"]:
            assert ev["scores"]["json_parse"] == 1
            assert ev["scores"]["schema_valid"] == 1
            assert ev["scores"]["reference_field_accuracy_percent"] == 100

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_setup_app")
    async def test_decision_schema_constraint_excludes_failing_model(
        self, client: AsyncClient
    ) -> None:
        """Model B fails schema → excluded under require_schema_pass,
        even though it's cheaper."""
        import app.main as main_mod

        run = _invoice_run()
        # Give B a schema-failing output (missing required field)
        ev_a = evaluate_json_output(
            invocation_id="inv-a",
            model_id="model-a",
            output=run["invocations"][0]["output_text"],
            schema=run["reference_schema"],
            reference_answer=run["reference_answer"],
        )
        ev_b = evaluate_json_output(
            invocation_id="inv-b",
            model_id="model-b",
            output='{"invoice_id":"INV-102","vendor":"ABC Tech"}',
            schema=run["reference_schema"],
            reference_answer=run["reference_answer"],
        )
        run["evaluations"] = [ev_a.model_dump(), ev_b.model_dump()]
        assert ev_b.scores.get("schema_valid") == 0

        s = main_mod.store
        assert s is not None
        await s.save_run(run)

        resp = await client.post(
            "/api/runs/r-invoice/decision",
            json={"priority": "cost", "require_schema_pass": True, "monthly_volume": 100_000},
        )
        data = resp.json()
        assert data["recommendation"] == "model-a"
        assert any(ex["model_id"] == "model-b" for ex in data["excluded"])
        assert data["projected_cost_usd"] == pytest.approx(0.00003 * 100_000)

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_setup_app")
    async def test_decision_priority_change_no_new_inference(self, client: AsyncClient) -> None:
        """Changing priority from cost to speed should recompute without
        new inference — just re-POST the decision endpoint."""
        import app.main as main_mod

        run = _invoice_run()
        ev_a = evaluate_json_output(
            invocation_id="inv-a",
            model_id="model-a",
            output=run["invocations"][0]["output_text"],
            schema=run["reference_schema"],
            reference_answer=run["reference_answer"],
        )
        ev_b = evaluate_json_output(
            invocation_id="inv-b",
            model_id="model-b",
            output=run["invocations"][1]["output_text"],
            schema=run["reference_schema"],
            reference_answer=run["reference_answer"],
        )
        run["evaluations"] = [ev_a.model_dump(), ev_b.model_dump()]

        s = main_mod.store
        assert s is not None
        await s.save_run(run)

        cost_resp = await client.post(
            "/api/runs/r-invoice/decision",
            json={"priority": "cost", "monthly_volume": 1000},
        )
        speed_resp = await client.post(
            "/api/runs/r-invoice/decision",
            json={"priority": "speed", "monthly_volume": 1000},
        )
        cost_data = cost_resp.json()
        speed_data = speed_resp.json()
        # B is cheaper and faster
        assert cost_data["recommendation"] == "model-b"
        assert speed_data["recommendation"] == "model-b"


# ===========================================================================
# Track 2 — General free-form prompt → judge → decision
# ===========================================================================


class TestTrack2GeneralJourney:
    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_setup_app")
    async def test_general_usecase_config(self, client: AsyncClient) -> None:
        resp = await client.get("/api/config")
        general = next(uc for uc in resp.json()["usecases"] if uc["id"] == "general")
        assert general["input_kind"] == "text"
        assert general["renderer_kind"] == "markdown"
        assert "helpfulness" in general["criteria"]

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_setup_app")
    async def test_streaming_comparison_produces_valid_sse(self, client: AsyncClient) -> None:
        resp = await client.post(
            "/api/runs",
            json={
                "model_ids": ["fake-fast", "fake-slow"],
                "prompt": "What is caching?",
                "usecase_id": "general",
            },
        )
        assert resp.status_code == 200
        body = resp.text
        assert "event: comparison.started" in body
        assert "event: invocation.started" in body
        assert "event: invocation.delta" in body
        assert "event: comparison.completed" in body

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_setup_app")
    async def test_decision_without_evaluation_abstains_on_quality(
        self, client: AsyncClient
    ) -> None:
        """Quality priority with no evaluations should abstain."""
        import app.main as main_mod

        s = main_mod.store
        assert s is not None
        await s.save_run(
            {
                "id": "r-general-no-eval",
                "status": "completed",
                "created_at": "2026-01-01T00:00:00Z",
                "invocations": [
                    {
                        "id": "i1",
                        "model_id": "a",
                        "status": "completed",
                        "cost_usd": 0.01,
                        "total_ms": 100,
                    },
                    {
                        "id": "i2",
                        "model_id": "b",
                        "status": "completed",
                        "cost_usd": 0.02,
                        "total_ms": 200,
                    },
                ],
            }
        )
        resp = await client.post(
            "/api/runs/r-general-no-eval/decision",
            json={"priority": "quality"},
        )
        data = resp.json()
        assert data["recommendation"] is None


# ===========================================================================
# Track 3 — Decision assistant edge cases
# ===========================================================================


class TestTrack3DecisionEdgeCases:
    def test_tie_remains_tie(self) -> None:
        run: dict[str, Any] = {
            "invocations": [
                {
                    "id": "i1",
                    "model_id": "a",
                    "status": "completed",
                    "cost_usd": 0.01,
                    "total_ms": 100,
                },
                {
                    "id": "i2",
                    "model_id": "b",
                    "status": "completed",
                    "cost_usd": 0.01,
                    "total_ms": 100,
                },
            ],
        }
        result = recommend(run, priority="cost")
        assert result["recommendation"] is None
        assert "Tie" in result["reason"]

    def test_single_eligible_model_notes_no_comparative_evidence(self) -> None:
        run: dict[str, Any] = {
            "invocations": [
                {
                    "id": "i1",
                    "model_id": "only-one",
                    "status": "completed",
                    "cost_usd": 0.01,
                    "total_ms": 100,
                },
                {"id": "i2", "model_id": "failed", "status": "failed"},
            ],
        }
        result = recommend(run, priority="cost")
        assert result["recommendation"] == "only-one"
        assert "no comparative evidence" in result["reason"].lower()

    def test_all_failed_models_abstains(self) -> None:
        run: dict[str, Any] = {
            "invocations": [
                {"id": "i1", "model_id": "a", "status": "failed"},
                {"id": "i2", "model_id": "b", "status": "cancelled"},
            ],
        }
        result = recommend(run, priority="cost")
        assert result["recommendation"] is None
        assert len(result["excluded"]) == 2

    def test_minimum_score_filters_low_quality(self) -> None:
        run: dict[str, Any] = {
            "invocations": [
                {
                    "id": "i1",
                    "model_id": "good",
                    "status": "completed",
                    "cost_usd": 0.03,
                    "total_ms": 200,
                },
                {
                    "id": "i2",
                    "model_id": "bad",
                    "status": "completed",
                    "cost_usd": 0.01,
                    "total_ms": 100,
                },
            ],
            "evaluations": [
                {"invocation_id": "i1", "scores": {"helpfulness": 9, "correctness": 8}},
                {"invocation_id": "i2", "scores": {"helpfulness": 3, "correctness": 2}},
            ],
        }
        result = recommend(run, priority="cost", minimum_score=5.0)
        assert result["recommendation"] == "good"
        assert any(ex["model_id"] == "bad" for ex in result["excluded"])

    def test_speed_priority_picks_fastest(self) -> None:
        run: dict[str, Any] = {
            "invocations": [
                {
                    "id": "i1",
                    "model_id": "slow",
                    "status": "completed",
                    "cost_usd": 0.01,
                    "total_ms": 2000,
                },
                {
                    "id": "i2",
                    "model_id": "fast",
                    "status": "completed",
                    "cost_usd": 0.03,
                    "total_ms": 500,
                },
            ],
        }
        result = recommend(run, priority="speed")
        assert result["recommendation"] == "fast"

    def test_cost_projection_missing_when_no_cost(self) -> None:
        run: dict[str, Any] = {
            "invocations": [
                {"id": "i1", "model_id": "m", "status": "completed", "total_ms": 100},
            ],
        }
        result = recommend(run, priority="speed", monthly_volume=100_000)
        assert result["projected_cost_usd"] is None

    def test_quality_priority_uses_average_advisory_scores(self) -> None:
        run: dict[str, Any] = {
            "invocations": [
                {
                    "id": "i1",
                    "model_id": "a",
                    "status": "completed",
                    "cost_usd": 0.01,
                    "total_ms": 100,
                },
                {
                    "id": "i2",
                    "model_id": "b",
                    "status": "completed",
                    "cost_usd": 0.02,
                    "total_ms": 200,
                },
            ],
            "evaluations": [
                {"invocation_id": "i1", "scores": {"helpfulness": 7, "correctness": 7}},
                {"invocation_id": "i2", "scores": {"helpfulness": 9, "correctness": 9}},
            ],
        }
        result = recommend(run, priority="quality")
        assert result["recommendation"] == "b"

    def test_quality_with_reference_accuracy_prefers_higher(self) -> None:
        run: dict[str, Any] = {
            "invocations": [
                {
                    "id": "i1",
                    "model_id": "a",
                    "status": "completed",
                    "cost_usd": 0.01,
                    "total_ms": 100,
                },
                {
                    "id": "i2",
                    "model_id": "b",
                    "status": "completed",
                    "cost_usd": 0.02,
                    "total_ms": 200,
                },
            ],
            "evaluations": [
                {
                    "invocation_id": "i1",
                    "scores": {
                        "reference_field_accuracy_percent": 100,
                        "schema_valid": 1,
                        "json_parse": 1,
                    },
                },
                {
                    "invocation_id": "i2",
                    "scores": {
                        "reference_field_accuracy_percent": 75,
                        "schema_valid": 1,
                        "json_parse": 1,
                    },
                },
            ],
        }
        result = recommend(run, priority="quality")
        assert result["recommendation"] == "a"

    def test_integration_includes_upstream_model(self) -> None:
        run: dict[str, Any] = {
            "invocations": [
                {
                    "id": "i1",
                    "model_id": "m1",
                    "upstream_model": "do-model-v1",
                    "status": "completed",
                    "cost_usd": 0.01,
                    "total_ms": 100,
                },
            ],
            "params": {"temperature": 0.3},
        }
        result = recommend(run, priority="cost")
        assert result["integration"]["upstream_model"] == "do-model-v1"
        assert result["integration"]["params"]["temperature"] == 0.3

    def test_invalid_priority_raises(self) -> None:
        with pytest.raises(ValueError, match="priority"):
            recommend({"invocations": []}, priority="balanced")


# ===========================================================================
# Track 4 — Deterministic JSON evaluator edge cases
# ===========================================================================


INVOICE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "invoice_id": {"type": "string"},
        "vendor": {"type": "string"},
        "amount": {"type": "number"},
        "currency": {"type": "string"},
    },
    "required": ["invoice_id", "vendor", "amount", "currency"],
}
INVOICE_REFERENCE: dict[str, Any] = {
    "invoice_id": "INV-102",
    "vendor": "ABC Technologies",
    "amount": 1250,
    "currency": "USD",
}


class TestTrack4DeterministicJSON:
    def test_perfect_match(self) -> None:
        result = evaluate_json_output(
            invocation_id="i1",
            model_id="m",
            output=json.dumps(INVOICE_REFERENCE),
            schema=INVOICE_SCHEMA,
            reference_answer=INVOICE_REFERENCE,
        )
        assert result.error is None
        assert result.scores["json_parse"] == 1
        assert result.scores["schema_valid"] == 1
        assert result.scores["reference_fields_correct"] == 4
        assert result.scores["reference_field_accuracy_percent"] == 100

    def test_extra_fields_flagged(self) -> None:
        output = {**INVOICE_REFERENCE, "extra_field": "oops"}
        result = evaluate_json_output(
            invocation_id="i1",
            model_id="m",
            output=json.dumps(output),
            schema=INVOICE_SCHEMA,
            reference_answer=INVOICE_REFERENCE,
        )
        assert result.scores["schema_valid"] == 0
        assert "additional" in (result.error or "").lower()

    def test_wrong_type_detected(self) -> None:
        output = {"invoice_id": "INV-102", "vendor": "ABC", "amount": "1250", "currency": "USD"}
        result = evaluate_json_output(
            invocation_id="i1",
            model_id="m",
            output=json.dumps(output),
            schema=INVOICE_SCHEMA,
            reference_answer=INVOICE_REFERENCE,
        )
        assert result.scores["schema_valid"] == 0

    def test_missing_required_field(self) -> None:
        output = {"invoice_id": "INV-102", "vendor": "ABC"}
        result = evaluate_json_output(
            invocation_id="i1",
            model_id="m",
            output=json.dumps(output),
            schema=INVOICE_SCHEMA,
            reference_answer=INVOICE_REFERENCE,
        )
        assert result.scores["schema_valid"] == 0
        assert "missing" in (result.error or "").lower()

    def test_partial_reference_match(self) -> None:
        output = {"invoice_id": "INV-102", "vendor": "WRONG", "amount": 1250, "currency": "EUR"}
        result = evaluate_json_output(
            invocation_id="i1",
            model_id="m",
            output=json.dumps(output),
            schema=INVOICE_SCHEMA,
            reference_answer=INVOICE_REFERENCE,
        )
        assert result.scores["reference_fields_correct"] == 2
        assert result.scores["reference_field_accuracy_percent"] == 50

    def test_nan_infinity_rejected(self) -> None:
        result = evaluate_json_output(
            invocation_id="i1",
            model_id="m",
            output='{"invoice_id":"INV-102","vendor":"ABC","amount":NaN,"currency":"USD"}',
            schema=INVOICE_SCHEMA,
        )
        assert result.error == "Invalid JSON"

    def test_no_schema_returns_error(self) -> None:
        result = evaluate_json_output(
            invocation_id="i1",
            model_id="m",
            output='{"hello":"world"}',
            schema=None,
        )
        assert result.error == "No reference schema supplied"

    def test_code_fence_wrapped_json_still_fails(self) -> None:
        """The deterministic evaluator does strict parse — markdown fences
        mean invalid JSON, unlike the LLM judge parser."""
        result = evaluate_json_output(
            invocation_id="i1",
            model_id="m",
            output='```json\n{"invoice_id":"INV-102","amount":1250}\n```',
            schema=INVOICE_SCHEMA,
        )
        assert result.error == "Invalid JSON"

    def test_boolean_not_treated_as_number(self) -> None:
        schema = {
            "type": "object",
            "properties": {"count": {"type": "integer"}},
            "required": ["count"],
        }
        result = evaluate_json_output(
            invocation_id="i1",
            model_id="m",
            output='{"count": true}',
            schema=schema,
        )
        assert result.scores.get("schema_valid") == 0

    def test_reference_details_show_per_field(self) -> None:
        result = evaluate_json_output(
            invocation_id="i1",
            model_id="m",
            output=json.dumps(
                {"invoice_id": "INV-102", "vendor": "WRONG", "amount": 1250, "currency": "USD"}
            ),
            schema=INVOICE_SCHEMA,
            reference_answer=INVOICE_REFERENCE,
        )
        details = result.details
        assert details["reference_fields"]["vendor"]["correct"] is False
        assert details["reference_fields"]["invoice_id"]["correct"] is True


# ===========================================================================
# Track 5 — Blind mode end-to-end
# ===========================================================================


class TestTrack5BlindMode:
    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_setup_app")
    async def test_blind_run_hides_model_ids_in_sse(self, client: AsyncClient) -> None:
        resp = await client.post(
            "/api/runs",
            json={
                "model_ids": ["fake-fast", "fake-slow"],
                "prompt": "hello",
                "blind": True,
            },
        )
        body = resp.text
        for line in body.splitlines():
            if line.startswith("data: "):
                data = json.loads(line[6:])
                if "model_id" in data:
                    assert data["model_id"] is None

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_setup_app")
    async def test_blind_get_run_hides_until_vote(self, client: AsyncClient) -> None:
        import app.main as main_mod

        s = main_mod.store
        assert s is not None
        await s.save_run(
            {
                "id": "r-blind-journey",
                "prompt": "test",
                "status": "completed",
                "blind": True,
                "model_ids": ["model-a", "model-b"],
                "invocations": [
                    {"id": "i1", "model_id": "model-a", "status": "completed"},
                    {"id": "i2", "model_id": "model-b", "status": "completed"},
                ],
                "created_at": "2026-01-01T00:00:00Z",
            }
        )

        # Before vote: models hidden
        resp = await client.get("/api/runs/r-blind-journey")
        assert all(inv["model_id"] is None for inv in resp.json()["invocations"])

        # Vote
        await client.post(
            "/api/runs/r-blind-journey/vote",
            json={"outcome": "tie"},
        )

        # After vote: models revealed
        resp = await client.get("/api/runs/r-blind-journey")
        assert resp.json()["invocations"][0]["model_id"] == "model-a"


# ===========================================================================
# Track 6 — Use-case configuration wiring
# ===========================================================================


class TestTrack6UsecaseConfig:
    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_setup_app")
    async def test_all_three_usecases_exposed(self, client: AsyncClient) -> None:
        resp = await client.get("/api/config")
        ids = {uc["id"] for uc in resp.json()["usecases"]}
        assert ids == {"general", "summarise", "extract-json", "code-generation", "nl2sql", "retrieval"}

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_setup_app")
    async def test_each_usecase_has_ten_examples(self, client: AsyncClient) -> None:
        resp = await client.get("/api/config")
        for uc in resp.json()["usecases"]:
            expected = 10 if uc["dataset_id"] else 0
            assert len(uc["examples"]) == expected, (
                f"{uc['id']} has {len(uc['examples'])} examples, expected {expected}"
            )

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_setup_app")
    async def test_extract_json_uses_deterministic_evaluator(self, client: AsyncClient) -> None:
        resp = await client.get("/api/config")
        extract = next(uc for uc in resp.json()["usecases"] if uc["id"] == "extract-json")
        assert "json_parse" in extract["criteria"]
        assert "schema_valid" in extract["criteria"]

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_setup_app")
    async def test_general_uses_advisory_criteria(self, client: AsyncClient) -> None:
        resp = await client.get("/api/config")
        general = next(uc for uc in resp.json()["usecases"] if uc["id"] == "general")
        assert "helpfulness" in general["criteria"]
        assert "correctness" in general["criteria"]

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_setup_app")
    async def test_summarise_has_specific_criteria(self, client: AsyncClient) -> None:
        resp = await client.get("/api/config")
        summarise = next(uc for uc in resp.json()["usecases"] if uc["id"] == "summarise")
        assert "faithfulness" in summarise["criteria"]
        assert "coverage" in summarise["criteria"]

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_setup_app")
    @pytest.mark.parametrize("usecase_id", ["general", "summarise", "extract-json"])
    async def test_all_dataset_examples_complete_evaluate_and_decide(
        self,
        client: AsyncClient,
        usecase_id: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Run every capped starter example through the full offline journey.

        This deliberately uses the fake inference models so it is deterministic,
        fast, and safe to run in the default test suite. It still exercises the
        real run persistence, evaluator endpoint, and decision endpoint for all
        three customer-facing datasets.
        """
        import app.main as main_mod
        from app.evaluators.base import Evaluation

        if usecase_id != "extract-json":

            class HealthyJudge:
                def __init__(self, config: object, client: object, judge_model: str) -> None:
                    del config, client, judge_model

                async def evaluate(self, comparison: dict[str, Any]) -> list[Evaluation]:
                    return [
                        Evaluation(
                            invocation_id=invocation["id"],
                            model_id=invocation["model_id"],
                            scores={
                                criterion: 8
                                for criterion in main_mod.get_registry()
                                .usecases[usecase_id]
                                .criteria
                            },
                            rationale="offline end-to-end test",
                        )
                        for invocation in comparison["invocations"]
                        if invocation.get("status") == "completed"
                    ]

            monkeypatch.setattr(main_mod, "LLMJudge", HealthyJudge)
            monkeypatch.setattr(main_mod, "AsyncOpenAI", lambda **_: object())

        registry = main_mod.get_registry()
        examples = [
            example
            for example in registry.datasets["starter"].examples
            if example.usecase_id == usecase_id
        ][:10]
        assert len(examples) == 10

        for example in examples:
            response = await client.post(
                "/api/runs",
                json={
                    "model_ids": ["fake-fast", "fake-slow"],
                    "prompt": example.prompt,
                    "usecase_id": usecase_id,
                    "dataset_id": "starter",
                    "example_id": example.id,
                },
            )
            assert response.status_code == 200, example.id
            started = next(
                json.loads(line[6:])
                for line in response.text.splitlines()
                if line.startswith("data: ") and "run_id" in line
            )
            run_response = await client.get(f"/api/runs/{started['run_id']}")
            run = run_response.json()
            assert run["status"] == "completed", example.id
            evaluation = await client.post(f"/api/runs/{run['id']}/evaluate")
            assert evaluation.status_code == 200, example.id
            decision = await client.post(
                f"/api/runs/{run['id']}/decision",
                json={"priority": "cost", "monthly_volume": 1000},
            )
            assert decision.status_code == 200, example.id

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_setup_app")
    async def test_usecase_id_round_trips_on_run(self, client: AsyncClient) -> None:
        resp = await client.post(
            "/api/runs",
            json={
                "model_ids": ["fake-fast", "fake-slow"],
                "prompt": "test prompt",
                "usecase_id": "summarise",
            },
        )
        first_data = next(line[6:] for line in resp.text.splitlines() if line.startswith("data: "))
        run_id = json.loads(first_data)["run_id"]
        run = (await client.get(f"/api/runs/{run_id}")).json()
        assert run["usecase_id"] == "summarise"

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_setup_app")
    async def test_unknown_usecase_rejected(self, client: AsyncClient) -> None:
        resp = await client.post(
            "/api/runs",
            json={
                "model_ids": ["fake-fast", "fake-slow"],
                "prompt": "test",
                "usecase_id": "nonexistent",
            },
        )
        assert resp.status_code == 400
        assert "use case" in resp.json()["error"].lower()

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("_setup_app")
    async def test_evaluate_endpoint_deterministic_for_extract_json(
        self, client: AsyncClient
    ) -> None:
        import app.main as main_mod

        s = main_mod.store
        assert s is not None
        await s.save_run(
            {
                "id": "r-eval-json",
                "status": "completed",
                "created_at": "2026-01-01T00:00:00Z",
                "usecase_id": "extract-json",
                "evaluator_id": "deterministic-json-v1",
                "reference_schema": INVOICE_SCHEMA,
                "reference_answer": INVOICE_REFERENCE,
                "invocations": [
                    {
                        "id": "i1",
                        "model_id": "m1",
                        "status": "completed",
                        "output_text": json.dumps(INVOICE_REFERENCE),
                    },
                ],
            }
        )

        resp = await client.post("/api/runs/r-eval-json/evaluate")
        assert resp.status_code == 200
        data = resp.json()
        assert data["evaluator_id"] == "deterministic-json-v1"
        assert data["evaluations"][0]["scores"]["reference_field_accuracy_percent"] == 100
