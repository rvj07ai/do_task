from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class JSONLStore:
    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._runs_file = data_dir / "runs.jsonl"
        self._votes_file = data_dir / "votes.jsonl"
        self._runs_lock = asyncio.Lock()
        self._votes_lock = asyncio.Lock()
        self._runs: dict[str, dict[str, Any]] = {}
        self._votes: dict[str, dict[str, Any]] = {}

    def load(self) -> None:
        self._runs = self._load_file(self._runs_file)
        self._votes = self._load_file(self._votes_file)
        logger.info("Loaded %d runs, %d votes", len(self._runs), len(self._votes))

    def _load_file(self, path: Path) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        if not path.exists():
            return result
        with open(path) as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    rid = record.get("id") or record.get("run_id")
                    if rid:
                        result[rid] = record
                except (json.JSONDecodeError, KeyError):
                    logger.warning("Skipping malformed line %d in %s", line_num, path.name)
        return result

    async def save_run(self, run: dict[str, Any]) -> None:
        self._runs[run["id"]] = run
        async with self._runs_lock:
            with open(self._runs_file, "a") as f:
                f.write(json.dumps(run) + "\n")
                f.flush()

    async def save_vote(self, vote: dict[str, Any]) -> None:
        self._votes[vote["run_id"]] = vote
        async with self._votes_lock:
            with open(self._votes_file, "a") as f:
                f.write(json.dumps(vote) + "\n")
                f.flush()

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return self._runs.get(run_id)

    def get_vote(self, run_id: str) -> dict[str, Any] | None:
        return self._votes.get(run_id)

    def list_runs(
        self, cursor: str | None = None, limit: int = 20
    ) -> tuple[list[dict[str, Any]], str | None]:
        all_runs = sorted(
            self._runs.values(),
            key=lambda r: r.get("created_at", ""),
            reverse=True,
        )
        start = 0
        if cursor:
            for i, r in enumerate(all_runs):
                if r["id"] == cursor:
                    start = i + 1
                    break
        page = all_runs[start : start + limit]
        next_cursor = page[-1]["id"] if len(page) == limit else None
        return page, next_cursor
