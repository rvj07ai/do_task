# ModelLens

**Stop guessing which LLM is right for your workload.** ModelLens sends one prompt to multiple models on DigitalOcean Serverless Inference, streams every answer side by side, and helps you pick a winner — with real metrics, blind voting, deterministic checks, and an AI judge.

## What ModelLens does

You have a task (summarise a report, extract invoice fields, answer a question). Multiple models can do it, each at a different price, speed, and quality level. ModelLens lets you:

1. **Compare** — Send the same prompt to 2–4 models simultaneously and watch them stream in parallel panels.
2. **Measure** — See time-to-first-token, total latency, token counts, and cost per model instantly.
3. **Evaluate** — Run deterministic checks (JSON validity, schema compliance, reference field accuracy) and/or an LLM-as-judge with use-case-specific rubrics.
4. **Decide** — Set your priority (cost, speed, or quality) and constraints; the Decision Assistant recommends a model from the evidence of this run — no extra inference needed.

There are two modes of operation:

| Mode | What it does | Best for |
|------|-------------|----------|
| **Single example** | Compare model responses side by side on one prompt | Exploratory comparison, quick gut-check |
| **Dataset evaluation** | Run all 20 starter examples through every selected model, then see tabular results with averaged scores | Evidence-based model selection for a workload |

## Quick start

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

## User guide

### Layout

```
+-------------------------------------------+
| ModelLens                                  |
+------------+------------------------------+
|            | Models [chip picker]          |
| Playground | Prompt [textarea]             |
|            | > Advanced settings           |
| USE CASES  | [Blind] [Compare] [Cancel]    |
| * General  |------------------------------|
|   Summarise| Summary strip                 |
|   JSON     | Tabs: Responses | Performance |
|            |       Evaluation | Decision   |
|            |                              |
| (clock)    |                              |
| History    |                              |
+------------+------------------------------+
```

- **Sidebar** — Switch between Playground (compose + compare) and use-case workspaces. History is at the bottom.
- **Input source** — Three mutually exclusive modes:
  - *Starter example* — Pick a pre-built example; prompt is read-only to preserve reference integrity.
  - *Custom input* — Write your own prompt.
  - *Platform dataset* — Evaluate all 20 starter examples for the selected use case at once.

### Use cases

Each use case configures the system prompt, evaluation rubric, and starter examples automatically.

| Use case | What it evaluates | Starter examples | Evaluation type |
|----------|-------------------|------------------|-----------------|
| **General** | Helpfulness, correctness, instruction following, concision | 20 | Advisory LLM judge |
| **Summarise** | Faithfulness, coverage, readability, concision | 20 | Advisory LLM judge |
| **Extract JSON** | JSON validity, schema compliance, reference field accuracy | 20 (invoice extraction) | Deterministic + advisory |

### Single-example comparison

1. Select a use case in the sidebar (or stay on General).
2. Pick a starter example or write your own prompt.
3. Add 2–4 models from the chip picker.
4. Click **Compare models**. Each model streams its response in a separate panel.
5. Browse the result tabs:
   - **Responses** — Side-by-side model outputs with rendered Markdown.
   - **Performance** — TTFT, total time, tokens, cost per model; summary strip highlights fastest, cheapest, and longest/shortest.
   - **Evaluation** — Deterministic checks (Extract JSON) and/or advisory judge scores. Click "Run advisory judge" to trigger rubric-based scoring.
   - **Decision** — Set a priority and constraints; get a recommendation from this run's data.

### Dataset evaluation

1. Select a use case (Summarise or Extract JSON recommended — General works too).
2. Click **Platform dataset** as the input source.
3. Add 2–4 models.
4. Click **Run dataset evaluation**. The coordinator runs up to 10 examples sequentially, with models running concurrently within each example.
5. Browse results in tabular format:
   - **Responses** — Example-by-model grid with truncated previews.
   - **Performance** — Aggregated metrics per model (mean latency, mean TTFT, total/mean cost).
   - **Evaluation** — Combined table: deterministic metrics (for JSON) + advisory scores + a weighted final score per model, plus a per-example breakdown. Click "Run advisory judge" to add rubric scores (extra API calls).
   - **Decision** — Set objective and quality thresholds; get a recommendation backed by the full dataset evidence.

### Walkthrough: Invoice extraction

This scenario demonstrates the full workflow from comparison to model selection.

| Step | Action | What to expect |
|------|--------|----------------|
| 1 | Select **Extract JSON** in the sidebar | JSON-specific workspace with deterministic evaluation |
| 2 | Choose **Platform dataset** as input source | 20 invoice examples queued |
| 3 | Pick 2–3 models | 40–60 planned inference calls shown |
| 4 | Click **Run dataset evaluation** | Models stream through all 20 invoices |
| 5 | Open **Evaluation** tab | Per-model summary: JSON validity, schema pass rate, field accuracy %. Click "Run advisory judge" to add rubric scores |
| 6 | Check the **Final score** column | Weighted 60% field accuracy + 40% advisory, averaged across all examples |
| 7 | Open **Decision** tab | Set priority to "Lowest cost" with schema 100% and field accuracy 90% |
| 8 | Read the recommendation | The cheapest model that meets quality thresholds wins |
| 9 | Click **Copy model configuration** | Ready for integration |

**Example outcome:** Model A has 100% schema compliance and 95% field accuracy at $0.0003/request. Model B is cheaper but only 75% accurate. With a 90% accuracy threshold, the Decision Assistant recommends Model A — data-driven selection, not guesswork.

### Blind mode

Check **Blind comparison** before running. Model names, metrics, and evaluation are hidden until you vote. This reduces bias when judging response quality subjectively. After voting, everything is revealed.

## Models

| App ID | Upstream (DO) | Input $/M | Output $/M | Default |
|--------|--------------|-----------|------------|---------|
| deepseek-v4-flash | deepseek-v4-flash-0731 | $0.14 | $0.28 | Yes |
| deepseek-v4-pro | deepseek-v4-pro-0813 | $1.32 | $3.96 | |
| deepseek-v4.1-flash | deepseek-v4.1-flash | $0.30 | $1.20 | |
| glm-5.3-flash | glm-5.3-flash | $0.15 | $0.50 | |
| kimi-k2.6 | kimi-k2.6 | $0.95 | $4.00 | Yes |

Plus `fake-fast`, `fake-slow`, `fake-flaky` for offline development.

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
| POST | `/api/runs/{id}/decision` | Decision assistant |
| GET | `/healthz` | Health check |
| GET | `/docs` | OpenAPI docs |

## Development

```bash
make dev          # uvicorn --reload on :8080
make test         # offline tests (< 1 min)
make test-live    # live API tests (needs key)
make lint         # ruff + mypy
```


### Verification commands

Run these from the project root. The first command runs the complete offline suite. The second runs all three dataset journeys—General, Summarise, and Extract JSON—through comparison, evaluation, and decision.

```cmd
.venv\Scripts\python.exe -m pytest tests\ -v
.venv\Scripts\python.exe -m pytest tests\unit\test_user_journeys.py::TestTrack6UsecaseConfig::test_all_dataset_examples_complete_evaluate_and_decide -v
```

The dataset journey test uses offline fake providers and does not require an API key. Live inference checks are opt-in:

```cmd
.venv\Scripts\python.exe -m pytest tests\integration\test_live_do.py -m live -v
```

## Stack

- Python 3.12, FastAPI, uvicorn, asyncio
- OpenAI Python SDK (pointing at DO Inference)
- Vanilla HTML/JS/CSS frontend — no build step, light theme
- JSONL append-only persistence — no database
- Poetry for packaging
- Docker single-container deployment on DigitalOcean App Platform

## Project structure

```
app/
  main.py              FastAPI app + routes
  settings.py          Environment config (pydantic-settings)
  registry/            YAML config loading + validation
  providers/           Provider protocol, OpenAI-compat, FakeProvider
  orchestrator/        Fan-out runner, SSE events
  metrics.py           Cost, TTFT, tokens/s, summary strip
  store.py             JSONL persistence for runs + votes
  cache.py             Inference cache (CachedProvider wraps a Provider)
  decision.py          Rule-based decision assistant
  evaluators/          LLM-as-judge + deterministic JSON evaluator
  guards/              Rate limiting, input size + model count validation
static/                Frontend (HTML, JS, CSS)
config/                YAML configs (providers, models, use cases, evaluators)
config/datasets/       Starter dataset v2.0 (up to 10 examples per use case)
tests/unit/            155 offline unit tests
tests/contract/        10 provider contract tests
tests/integration/     Live API tests (opt-in via make test-live)
```

## Important notes

- **Starter dataset is illustrative, not a benchmark.** The 10 examples per use case are hand-authored smoke tests. Evaluate a representative workload before deploying to production.
- **Costs are estimates.** Reported costs use provider-reported token counts and listed prices. Unreported retries, judge calls, and infrastructure costs are excluded.
- **Ephemeral storage.** Run data is stored in local JSONL files. On App Platform the disk is ephemeral; data does not survive restarts.
- **Batch state is in-memory.** Closing or reloading during a dataset evaluation loses the aggregate view. Individual child runs are persisted in History.
- **Advisory scores are not verified correctness.** The LLM judge provides rubric-based opinions, not ground truth. Deterministic checks (Extract JSON) are objective.

## License

DigitalOcean take-home PoC — not for redistribution.
