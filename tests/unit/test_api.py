from __future__ import annotations

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.guards.ratelimit import RateLimiter
from app.store import JSONLStore


@pytest.fixture()
def _setup_app(tmp_path: Path) -> None:
    """Set up the app globals before tests."""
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


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_healthz(client: AsyncClient) -> None:
    resp = await client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_summary_references_reach_judge_only_and_edits_invalidate(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import app.main as main_mod
    from app.providers.base import Delta, Done

    candidate_requests = []

    class SummaryProvider:
        async def stream(self, req):
            candidate_requests.append(req)
            yield Delta(text="A concise summary.")
            yield Done(finish_reason="stop")

    scores = dict.fromkeys(["faithfulness", "coverage", "readability", "concision"], 8)
    create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(scores)))]
        )
    )
    judge_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setattr(main_mod, "build_provider_for_model", lambda *a, **k: SummaryProvider())
    monkeypatch.setattr(main_mod, "AsyncOpenAI", lambda **kwargs: judge_client)
    examples = [
        e
        for e in main_mod.get_registry().datasets["starter"].examples
        if e.usecase_id == "summarise"
    ][:10]
    for example, edited in [(e, False) for e in examples] + [(examples[0], True)]:
        prompt = example.prompt.strip() + (" edited" if edited else "")
        response = await client.post(
            "/api/runs",
            json={
                "model_ids": ["fake-fast", "fake-slow"],
                "usecase_id": "summarise",
                "dataset_id": "starter",
                "example_id": example.id,
                "prompt": prompt,
            },
        )
        assert response.status_code == 200
        first_data = next(
            line[6:] for line in response.text.splitlines() if line.startswith("data: ")
        )
        run_id = json.loads(first_data)["run_id"]
        run = (await client.get(f"/api/runs/{run_id}")).json()
        assert run["reference_answer"] == (None if edited else example.reference_answer)
        evaluation = (await client.post(f"/api/runs/{run_id}/evaluate")).json()
        assert evaluation["evaluator_version"].endswith("source" if edited else "reference")
        for ev in evaluation["evaluations"]:
            assert ev["details"]["reference_used"] is (not edited)
            assert ev["scores"] == scores
        judge_prompt = create.call_args.kwargs["messages"][1]["content"]
        assert ("## Reference answer (evaluation only)" in judge_prompt) is (not edited)
        if not edited:
            assert json.dumps(example.reference_answer, ensure_ascii=False) in judge_prompt
        for req in candidate_requests[-2:]:
            assert [m.content for m in req.messages] == [prompt]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_general_references_reach_judge(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """General use case passes reference answers to the judge when available."""
    import json
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import app.main as main_mod
    from app.providers.base import Delta, Done

    class FakeProvider:
        async def stream(self, req):
            yield Delta(text="An explanation.")
            yield Done(finish_reason="stop")

    scores = dict.fromkeys(
        ["helpfulness", "correctness", "instruction_following", "concision"], 8
    )
    create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(scores)))]
        )
    )
    judge_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setattr(main_mod, "build_provider_for_model", lambda *a, **k: FakeProvider())
    monkeypatch.setattr(main_mod, "AsyncOpenAI", lambda **kwargs: judge_client)
    example = next(
        e
        for e in main_mod.get_registry().datasets["starter"].examples
        if e.usecase_id == "general"
    )
    response = await client.post(
        "/api/runs",
        json={
            "model_ids": ["fake-fast", "fake-slow"],
            "usecase_id": "general",
            "dataset_id": "starter",
            "example_id": example.id,
            "prompt": example.prompt,
        },
    )
    assert response.status_code == 200
    first_data = next(
        line[6:] for line in response.text.splitlines() if line.startswith("data: ")
    )
    run_id = json.loads(first_data)["run_id"]
    await client.post(f"/api/runs/{run_id}/evaluate")
    judge_prompt = create.call_args.kwargs["messages"][1]["content"]
    assert "## Reference answer (evaluation only)" in judge_prompt
    assert json.dumps(example.reference_answer, ensure_ascii=False) in judge_prompt
    assert "## Evaluation guidance" in judge_prompt


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_get_config(client: AsyncClient) -> None:
    resp = await client.get("/api/config")
    assert resp.status_code == 200
    data = resp.json()
    assert "models" in data
    assert "usecases" in data
    assert "limits" in data
    assert data["judge_model"]["id"] == "glm-5.3-flash"
    for m in data["models"]:
        assert m["provider"] != "fake"
    assert len(data["models"]) == 3
    assert all(model["id"] != "glm-5.3-flash" for model in data["models"])
    assert all(model["id"] != "mistral-3-14b" for model in data["models"])
    extract = next(item for item in data["usecases"] if item["id"] == "extract-json")
    invoice = next(item for item in extract["examples"] if item["id"] == "extract-invoice-102")
    assert invoice["schema"]["required"] == ["invoice_id", "vendor", "amount", "currency"]
    assert invoice["reference_answer"]["invoice_id"] == "INV-102"
    assert invoice["metadata"]["verified"] is True
    assert {item["id"] for item in data["usecases"]} == {
        "general",
        "summarise",
        "extract-json",
        "code-generation",
        "nl2sql",
        "retrieval",
    }
    for item in data["usecases"]:
        expected = 10 if item.get("dataset_id") else 0
        assert len(item["examples"]) == expected, (
            f"{item['id']} examples: {len(item['examples'])} != {expected}"
        )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_models_excludes_fake(client: AsyncClient) -> None:
    resp = await client.get("/api/models")
    assert resp.status_code == 200
    for m in resp.json()["models"]:
        assert m["provider"] != "fake"


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_default_models_in_config(client: AsyncClient) -> None:
    resp = await client.get("/api/config")
    data = resp.json()
    defaults = [m for m in data["models"] if m.get("default")]
    assert len(defaults) == 2
    default_ids = {m["id"] for m in defaults}
    assert default_ids == {"deepseek-v4-flash", "deepseek-v4-pro"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_input_too_long_returns_413(client: AsyncClient) -> None:
    import app.main as main_mod

    old = main_mod.settings.max_input_chars
    try:
        main_mod.settings.max_input_chars = 10
        resp = await client.post(
            "/api/runs",
            json={
                "model_ids": ["fake-fast", "fake-slow"],
                "prompt": "x" * 100,
            },
        )
        assert resp.status_code == 413
        assert "exceeds maximum" in resp.json()["error"]
    finally:
        main_mod.settings.max_input_chars = old


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_unknown_model_returns_400(client: AsyncClient) -> None:
    resp = await client.post(
        "/api/runs",
        json={
            "model_ids": ["fake-fast", "nonexistent-model"],
            "prompt": "hello",
        },
    )
    assert resp.status_code == 400
    assert "Unknown" in resp.json()["error"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_rate_limit_returns_429(client: AsyncClient) -> None:
    import app.main as main_mod

    main_mod.rate_limiter = RateLimiter(rpm=1)
    resp1 = await client.post(
        "/api/runs",
        json={"model_ids": ["fake-fast", "fake-slow"], "prompt": "hi"},
    )
    resp2 = await client.post(
        "/api/runs",
        json={"model_ids": ["fake-fast", "fake-slow"], "prompt": "hi"},
    )
    statuses = {resp1.status_code, resp2.status_code}
    assert 429 in statuses
    main_mod.rate_limiter = RateLimiter(rpm=100)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_vote_on_nonexistent_run_404(client: AsyncClient) -> None:
    resp = await client.post(
        "/api/runs/nonexistent/vote",
        json={"outcome": "tie"},
    )
    assert resp.status_code == 404


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_vote_on_completed_run(client: AsyncClient, tmp_path: Path) -> None:
    import app.main as main_mod

    s = main_mod.store
    assert s is not None
    await s.save_run(
        {
            "id": "r-vote-test",
            "prompt": "test",
            "status": "completed",
            "created_at": "2026-01-01T00:00:00Z",
            "model_ids": ["a", "b"],
            "invocations": [],
        }
    )

    resp = await client.post(
        "/api/runs/r-vote-test/vote",
        json={"outcome": "tie"},
    )
    assert resp.status_code == 200
    assert resp.json()["vote"]["outcome"] == "tie"

    vote = s.get_vote("r-vote-test")
    assert vote is not None
    assert vote["outcome"] == "tie"


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_vote_on_running_run_rejected(client: AsyncClient) -> None:
    import app.main as main_mod

    s = main_mod.store
    assert s is not None
    await s.save_run(
        {
            "id": "r-running",
            "prompt": "test",
            "status": "running",
            "created_at": "2026-01-01T00:00:00Z",
        }
    )

    resp = await client.post(
        "/api/runs/r-running/vote",
        json={"outcome": "tie"},
    )
    assert resp.status_code == 400
    assert "unfinished" in resp.json()["error"].lower()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_list_runs_empty(client: AsyncClient) -> None:
    resp = await client.get("/api/runs")
    assert resp.status_code == 200
    data = resp.json()
    assert data["runs"] == []
    assert data["next_cursor"] is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_list_runs_with_data(client: AsyncClient) -> None:
    import app.main as main_mod

    s = main_mod.store
    assert s is not None
    for i in range(3):
        await s.save_run(
            {
                "id": f"r-list-{i}",
                "prompt": f"prompt {i}",
                "status": "completed",
                "created_at": f"2026-01-0{i + 1}T00:00:00Z",
                "model_ids": ["a", "b"],
            }
        )

    resp = await client.get("/api/runs?limit=2")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["runs"]) == 2
    assert data["next_cursor"] is not None


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_get_run_blind_hides_models(client: AsyncClient) -> None:
    import app.main as main_mod

    s = main_mod.store
    assert s is not None
    await s.save_run(
        {
            "id": "r-blind",
            "prompt": "test",
            "status": "completed",
            "blind": True,
            "created_at": "2026-01-01T00:00:00Z",
            "model_ids": ["model-a", "model-b"],
            "invocations": [
                {"id": "i1", "model_id": "model-a", "status": "completed"},
                {"id": "i2", "model_id": "model-b", "status": "completed"},
            ],
        }
    )

    resp = await client.get("/api/runs/r-blind")
    assert resp.status_code == 200
    data = resp.json()
    assert all(mid is None for mid in data["model_ids"])
    for inv in data["invocations"]:
        assert inv["model_id"] is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_get_run_blind_reveals_after_vote(client: AsyncClient) -> None:
    import app.main as main_mod

    s = main_mod.store
    assert s is not None
    await s.save_run(
        {
            "id": "r-blind-voted",
            "prompt": "test",
            "status": "completed",
            "blind": True,
            "created_at": "2026-01-01T00:00:00Z",
            "model_ids": ["model-a", "model-b"],
            "invocations": [
                {"id": "i1", "model_id": "model-a", "status": "completed"},
                {"id": "i2", "model_id": "model-b", "status": "completed"},
            ],
        }
    )
    await s.save_vote(
        {
            "run_id": "r-blind-voted",
            "outcome": "tie",
            "created_at": "2026-01-01T00:00:01Z",
        }
    )

    resp = await client.get("/api/runs/r-blind-voted")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_ids"] == ["model-a", "model-b"]
    assert data["invocations"][0]["model_id"] == "model-a"


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_get_run_404(client: AsyncClient) -> None:
    resp = await client.get("/api/runs/nonexistent")
    assert resp.status_code == 404


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_vote_invalid_outcome_422(client: AsyncClient) -> None:
    import app.main as main_mod

    s = main_mod.store
    assert s is not None
    await s.save_run(
        {
            "id": "r-bad-vote",
            "prompt": "test",
            "status": "completed",
            "created_at": "2026-01-01T00:00:00Z",
        }
    )
    resp = await client.post(
        "/api/runs/r-bad-vote/vote",
        json={"outcome": "invalid_value"},
    )
    assert resp.status_code == 422


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_cancel_nonexistent_run_404(client: AsyncClient) -> None:
    resp = await client.post("/api/runs/nonexistent/cancel")
    assert resp.status_code == 404
    assert "not found" in resp.json()["error"].lower()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_evaluate_nonexistent_run_404(client: AsyncClient) -> None:
    resp = await client.post("/api/runs/nonexistent/evaluate")
    assert resp.status_code == 404


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_evaluate_unfinished_run_400(client: AsyncClient) -> None:
    import app.main as main_mod

    s = main_mod.store
    assert s is not None
    await s.save_run(
        {
            "id": "r-eval-running",
            "prompt": "test",
            "status": "running",
            "created_at": "2026-01-01T00:00:00Z",
        }
    )
    resp = await client.post("/api/runs/r-eval-running/evaluate")
    assert resp.status_code == 400
    assert "unfinished" in resp.json()["error"].lower()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_decision_applies_schema_constraint_before_cost(client: AsyncClient) -> None:
    import app.main as main_mod

    s = main_mod.store
    assert s is not None
    await s.save_run(
        {
            "id": "r-decision-invoice",
            "status": "completed",
            "created_at": "2026-01-01T00:00:00Z",
            "params": {"temperature": 0},
            "invocations": [
                {
                    "id": "inv-valid",
                    "model_id": "valid",
                    "upstream_model": "valid-upstream",
                    "status": "completed",
                    "cost_usd": 0.03,
                    "total_ms": 2100,
                },
                {
                    "id": "inv-cheap-invalid",
                    "model_id": "cheap-invalid",
                    "upstream_model": "cheap-upstream",
                    "status": "completed",
                    "cost_usd": 0.01,
                    "total_ms": 1800,
                },
            ],
            "evaluations": [
                {
                    "invocation_id": "inv-valid",
                    "scores": {"schema_valid": 1, "reference_field_accuracy_percent": 100},
                },
                {
                    "invocation_id": "inv-cheap-invalid",
                    "scores": {"schema_valid": 0, "reference_field_accuracy_percent": 75},
                },
            ],
        }
    )

    response = await client.post(
        "/api/runs/r-decision-invoice/decision",
        json={"priority": "cost", "require_schema_pass": True, "monthly_volume": 1000},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["recommendation"] == "valid"
    assert data["projected_cost_usd"] == pytest.approx(30.0)
    assert data["integration"]["upstream_model"] == "valid-upstream"
    assert any(item["model_id"] == "cheap-invalid" for item in data["excluded"])


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_decision_abstains_without_cost(client: AsyncClient) -> None:
    import app.main as main_mod

    s = main_mod.store
    assert s is not None
    await s.save_run(
        {
            "id": "r-decision-unknown",
            "status": "completed",
            "created_at": "2026-01-01T00:00:00Z",
            "invocations": [
                {"id": "inv-unknown", "model_id": "unknown-cost", "status": "completed"}
            ],
        }
    )
    response = await client.post(
        "/api/runs/r-decision-unknown/decision", json={"priority": "cost"}
    )
    assert response.status_code == 200
    assert response.json()["recommendation"] is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_get_run_non_blind(client: AsyncClient) -> None:
    import app.main as main_mod

    s = main_mod.store
    assert s is not None
    await s.save_run(
        {
            "id": "r-normal",
            "prompt": "test",
            "status": "completed",
            "blind": False,
            "created_at": "2026-01-01T00:00:00Z",
            "model_ids": ["model-a", "model-b"],
            "invocations": [
                {"id": "i1", "model_id": "model-a", "status": "completed"},
                {"id": "i2", "model_id": "model-b", "status": "completed"},
            ],
        }
    )
    resp = await client.get("/api/runs/r-normal")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_ids"] == ["model-a", "model-b"]
    assert data["invocations"][0]["model_id"] == "model-a"


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_client_ip_forwarded(client: AsyncClient) -> None:
    resp = await client.get(
        "/healthz",
        headers={"X-Forwarded-For": "1.2.3.4, 10.0.0.1"},
    )
    assert resp.status_code == 200


@pytest.mark.asyncio
@pytest.mark.usefixtures("_setup_app")
async def test_create_run_streams_sse(client: AsyncClient) -> None:
    resp = await client.post(
        "/api/runs",
        json={
            "model_ids": ["fake-fast", "fake-slow"],
            "prompt": "hello",
        },
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers.get("content-type", "")
    body = resp.text
    assert "event: comparison.started" in body
    assert "event: comparison.completed" in body


@pytest.mark.asyncio
async def test_invoice_snapshot_reference_and_missing_usage(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import app.main as main_mod
    from app.providers.base import Delta, Done

    example = next(
        e
        for e in main_mod.get_registry().datasets["starter"].examples
        if e.id == "extract-invoice-102"
    )
    requests = []

    class InvoiceProvider:
        async def stream(self, req):
            requests.append(req)
            yield Delta(text=json.dumps(example.reference_answer))
            yield Done(finish_reason="stop")

    monkeypatch.setattr(main_mod, "build_provider_for_model", lambda *a, **k: InvoiceProvider())
    for edited in (False, True):
        response = await client.post(
            "/api/runs",
            json={
                "model_ids": ["fake-fast", "fake-slow"],
                "usecase_id": "extract-json",
                "dataset_id": "starter",
                "example_id": example.id,
                "prompt": example.prompt.strip() + (" edited" if edited else ""),
            },
        )
        assert response.status_code == 200
        first_data = next(
            line[6:] for line in response.text.splitlines() if line.startswith("data: ")
        )
        run_id = json.loads(first_data)["run_id"]
        run = (await client.get(f"/api/runs/{run_id}")).json()
        assert run["dataset_version"] == "2.0"
        if edited:
            assert run["evaluations"] == []
        else:
            assert len(run["evaluations"]) == 2
            for evaluation in run["evaluations"]:
                assert evaluation["scores"]["reference_field_accuracy_percent"] == 100
        assert all(inv["cost_usd"] is None for inv in run["invocations"])
    assert len(requests) == 4
    assert all(len(req.messages) == 1 for req in requests)
