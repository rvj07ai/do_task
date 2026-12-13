.PHONY: dev test test-live lint install

install:
	poetry install

dev:
	poetry run uvicorn app.main:app --reload --host 0.0.0.0 --port 8080

test:
	poetry run python -m pytest tests/ -x -q --ignore=tests/integration

test-live:
	poetry run python -m pytest tests/ -x -q -m live

lint:
	poetry run ruff check .
	poetry run ruff format --check .
	poetry run mypy app/
