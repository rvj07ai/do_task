# Model FOMO Playground

Compare LLM responses side by side. Send one prompt to multiple models on DigitalOcean Serverless Inference, stream answers in parallel, and judge which is best — with metrics, blind voting, and an AI judge.

## Quick Start

```bash
# Install dependencies
poetry install

# Set your DigitalOcean API key
cp .env.example .env
# Edit .env and set DO_MODEL_ACCESS_KEY=<your key>

# Run (fake models work without a key)
make dev
# Open http://localhost:8080
```

## Features

- **Side-by-side streaming** — Fan out one prompt to 2–4 models, each streaming independently
- **Metrics** — TTFT, total time, token counts, cost per model; summary strip (fastest, cheapest, longest)
- **Blind mode** — Hide model names until you vote, reducing bias
- **Voting** — Pick a winner, tie, or "all bad" with optional reason
- **LLM-as-judge** — Advisory evaluation with rubric scoring (helpfulness, correctness, instruction following, concision)
- **History** — Browse past comparisons, view results, re-run with the same params
- **Use case presets** — Summarise, extract JSON, code, reasoning — each with tuned system prompts and params
- **Guardrails** — Rate limiting per IP, input size limits, sanitised Markdown output (no raw HTML)
- **Partial success** — If one model fails or times out, the others keep going
- **Retry** — Failed models can be retried individually (before first token only)
- **Cancel** — Stop all models mid-stream

## Models

| App ID | Upstream (DO) | Input $/M | Output $/M | Default |
|--------|--------------|-----------|------------|---------|
| deepseek-v4-flash | deepseek-v4-flash-0731 | $0.14 | $0.28 | Yes |
| mistral-3-14b | mistral-3-14B | $0.20 | $0.20 | Yes |
| glm-5.3-flash | glm-5.3-flash | $0.15 | $0.50 | |
| deepseek-v4.1-flash | deepseek-v4.1-flash | $0.30 | $1.20 | |
| kimi-k2.6 | kimi-k2.6 | $0.95 | $4.00 | |
| qwen3-max | qwen3.8-max | $2.00 | $6.00 | |
| deepseek-v4-pro | deepseek-v4-pro-0813 | $1.32 | $3.96 | |

Plus `fake-fast`, `fake-slow`, `fake-flaky` for offline testing.

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/config` | Models, use cases, limits |
| GET | `/api/models` | Model catalog |
| POST | `/api/runs` | Start comparison (SSE stream) |
| GET | `/api/runs/{id}` | Get run details |
| GET | `/api/runs` | List runs (paginated) |
| POST | `/api/runs/{id}/cancel` | Cancel running comparison |
| POST | `/api/invocations/{id}/retry` | Retry failed model (SSE) |
| POST | `/api/runs/{id}/vote` | Submit vote |
| POST | `/api/runs/{id}/evaluate` | Run LLM judge |
| GET | `/healthz` | Health check |
| GET | `/docs` | OpenAPI docs |

## Development

```bash
make dev          # uvicorn --reload on :8080
make test         # offline tests (< 1 min)
make test-live    # live API tests (needs key)
make lint         # ruff + mypy
```

## Stack

- Python 3.12, FastAPI, uvicorn, asyncio
- OpenAI Python SDK (pointing at DO Inference)
- Vanilla HTML/JS/CSS frontend — no build step
- JSONL append-only persistence — no database
- Poetry for packaging

## Project Structure

```
app/
  main.py              FastAPI app + routes
  settings.py          Environment config (pydantic-settings)
  registry/            YAML config loading + validation
  providers/           Provider protocol, OpenAI-compat, FakeProvider
  orchestrator/        Fan-out runner, SSE events
  metrics.py           Cost, TTFT, tokens/s, summary strip
  store.py             JSONL persistence for runs + votes
  evaluators/          LLM-as-judge
  guards/              Rate limiting
static/                Frontend (HTML, JS, CSS)
config/                YAML configs (providers, models, use cases, evaluators)
tests/unit/            103 offline unit tests
tests/contract/        10 provider contract tests
tests/integration/     live API tests (opt-in via make test-live)
```

## License

DigitalOcean take-home PoC — not for redistribution.
