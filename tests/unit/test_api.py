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
@pytest.mark.usefixtures("_setup_app")
async def test_get_config(client: AsyncClient) -> None:
    resp = await client.get("/api/config")
    assert resp.status_code == 200
    data = resp.json()
    assert "models" in data
    assert "usecases" in data
    assert "limits" in data
    for m in data["models"]:
        assert m["provider"] != "fake"
    assert len(data["models"]) == 7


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
    assert default_ids == {"deepseek-v4-flash", "mistral-3-14b"}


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
