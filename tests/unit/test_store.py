from __future__ import annotations

from pathlib import Path

import pytest

from app.store import JSONLStore


@pytest.fixture()
def store(tmp_path: Path) -> JSONLStore:
    s = JSONLStore(tmp_path / "data")
    s.load()
    return s


@pytest.mark.asyncio
async def test_save_and_get_run(store: JSONLStore) -> None:
    run = {
        "id": "r1",
        "prompt": "hello",
        "status": "completed",
        "created_at": "2026-01-01T00:00:00Z",
    }
    await store.save_run(run)
    assert store.get_run("r1") == run
    assert store.get_run("nonexistent") is None


@pytest.mark.asyncio
async def test_save_and_get_vote(store: JSONLStore) -> None:
    vote = {"run_id": "r1", "outcome": "tie", "created_at": "2026-01-01T00:00:00Z"}
    await store.save_vote(vote)
    assert store.get_vote("r1") == vote
    assert store.get_vote("nonexistent") is None


@pytest.mark.asyncio
async def test_newest_record_wins(store: JSONLStore) -> None:
    await store.save_run({"id": "r1", "status": "running", "created_at": "2026-01-01T00:00:00Z"})
    await store.save_run({"id": "r1", "status": "completed", "created_at": "2026-01-01T00:00:01Z"})
    assert store.get_run("r1")["status"] == "completed"  # type: ignore[index]


@pytest.mark.asyncio
async def test_persistence_across_load(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    s1 = JSONLStore(data_dir)
    s1.load()
    await s1.save_run(
        {
            "id": "r1",
            "prompt": "hi",
            "status": "completed",
            "created_at": "2026-01-01T00:00:00Z",
        }
    )
    await s1.save_vote({"run_id": "r1", "outcome": "tie", "created_at": "2026-01-01T00:00:01Z"})

    s2 = JSONLStore(data_dir)
    s2.load()
    assert s2.get_run("r1") is not None
    assert s2.get_run("r1")["prompt"] == "hi"  # type: ignore[index]
    assert s2.get_vote("r1")["outcome"] == "tie"  # type: ignore[index]


@pytest.mark.asyncio
async def test_malformed_lines_skipped(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    runs_file = data_dir / "runs.jsonl"
    runs_file.write_text(
        "not json\n"
        '{"id": "r1", "status": "ok", "created_at": "2026-01-01T00:00:00Z"}\n'
        "{bad json too\n"
    )
    s = JSONLStore(data_dir)
    s.load()
    assert s.get_run("r1") is not None
    runs, _ = s.list_runs()
    assert len(runs) == 1


@pytest.mark.asyncio
async def test_list_runs_sorted_descending(store: JSONLStore) -> None:
    for i in range(5):
        await store.save_run({"id": f"r{i}", "created_at": f"2026-01-0{i + 1}T00:00:00Z"})
    runs, _ = store.list_runs(limit=10)
    ids = [r["id"] for r in runs]
    assert ids == ["r4", "r3", "r2", "r1", "r0"]


@pytest.mark.asyncio
async def test_list_runs_cursor_pagination(store: JSONLStore) -> None:
    for i in range(5):
        await store.save_run({"id": f"r{i}", "created_at": f"2026-01-0{i + 1}T00:00:00Z"})

    page1, cursor = store.list_runs(limit=2)
    assert len(page1) == 2
    assert cursor is not None
    assert page1[0]["id"] == "r4"
    assert page1[1]["id"] == "r3"

    page2, cursor2 = store.list_runs(cursor=cursor, limit=2)
    assert len(page2) == 2
    assert page2[0]["id"] == "r2"
    assert page2[1]["id"] == "r1"

    page3, cursor3 = store.list_runs(cursor=cursor2, limit=2)
    assert len(page3) == 1
    assert cursor3 is None


@pytest.mark.asyncio
async def test_empty_store_returns_empty(store: JSONLStore) -> None:
    runs, cursor = store.list_runs()
    assert runs == []
    assert cursor is None


@pytest.mark.asyncio
async def test_missing_files_on_load(tmp_path: Path) -> None:
    s = JSONLStore(tmp_path / "fresh")
    s.load()
    assert s.get_run("x") is None
    assert s.get_vote("x") is None
