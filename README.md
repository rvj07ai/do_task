# ModelLens

ModelLens is a FastAPI application for comparing DigitalOcean Serverless Inference models on a real workload. It supports side-by-side responses, task-specific evaluation, and an evidence-based decision assistant.

**Compare → Read responses → Evaluate → Decide**

This repository is a developer-facing proof of concept. Starter datasets are smoke-test fixtures, not production benchmarks or universal model rankings.

## Requirements

- Python 3.12
- Poetry
- A DigitalOcean Model Access Key for live inference
- Docker is optional

## Run locally

```bash
poetry install
cp .env.example .env
```

Set `DO_MODEL_ACCESS_KEY` in `.env`, then run:

```bash
make dev
```

Open http://localhost:8080. Fake providers in the test suite do not require an API key.

Optional runtime settings:

```dotenv
DO_MODEL_ACCESS_KEY=your-key
RATE_LIMIT_RPM=30
MODEL_TIMEOUT_S=200
MAX_INPUT_CHARS=20000
```

## Run with Docker

From the repository root:

```bash
docker build -t modellens .
docker run --rm -p 8080:8080 --env-file .env modellens
```

Open http://localhost:8080. Rebuild after source or frontend changes:

```bash
docker rm -f modellens 2>/dev/null || true
docker build --no-cache -t modellens .
docker run --name modellens --rm -p 8080:8080 --env-file .env modellens
```

DigitalOcean App Platform remains a single-container deployment using the existing `Dockerfile`, `Procfile`, and `.do/app.yaml`. Set `DO_MODEL_ACCESS_KEY` as a runtime secret; the other settings are optional runtime variables.

## Product workflow

The sidebar contains three use cases:

| Use case | Purpose | Evaluation |
|---|---|---|
| General | General knowledge questions | Advisory rubric scores |
| Summarise | Business and document summaries | Advisory rubric scores |
| Extract JSON | Structured invoice-style extraction | Deterministic JSON checks, with optional advisory review |

For each use case, choose a starter example, use Custom input, or choose the Platform dataset. Starter inputs preserve their reference data; custom input is editable. Platform dataset prompts remain visible while the dataset runs.

The result area has the same three tabs in single-example and dataset modes:

- **Responses** — model outputs; cards show total latency and cost.
- **Evaluation** — quality evidence plus latency and cost. Single examples show direct measurements; datasets show aggregate quality, average latency, and total evaluation cost.
- **Decision** — the only tab that recommends a model. It applies hard quality constraints first, then ranks eligible models using the selected objective and fixed internal tie-break rules. If evidence is incomplete or no model qualifies, it abstains.

The separate Performance tab and top-level fastest/cheapest summary are not part of the current interface. Lower-level latency, token, usage, and cost data remain available to evaluation and decision logic where needed.

## Dataset evaluation

Platform datasets contain up to 10 hand-authored examples per use case. They exercise the end-to-end flow locally; they do not establish statistically representative quality claims.

Dataset execution runs up to five examples concurrently, with the selected models
running in parallel within each example (up to 15 inference calls with three models).
Advisory review runs up to five example reviews concurrently after inference; each
review processes its model responses sequentially, limiting judge concurrency to
five calls per browser batch. Limits live in `static/concurrency.js`.
Cancellation stops scheduling and cancels all known active inference runs. Stopping
review lets active reviews finish and prevents queued reviews from starting.
Provider rate limits and existing retry/backoff still apply; concurrency does not
increase the account's request quota.

The worker pool starts the next queued example whenever a slot becomes free.
Results stay in dataset order even when requests finish in a different order.
With two selected models the inference limit is 10 simultaneous calls; with three,
it is 15. These limits apply per browser batch, not globally across users.
Extract JSON checks run locally and do not consume judge calls.

To change the limits, edit `sampleConcurrency` and `reviewConcurrency` in
`static/concurrency.js`, then rebuild the Docker image if using Docker.
No new platform environment variables are required.

Dataset results include completed examples and response coverage, deterministic JSON validity/schema/field accuracy where references exist, advisory rubric scores when enabled, average latency, and total cost. Missing or failed evidence is shown as unknown/incomplete rather than silently converted to zero. A failed model/example can be retried when retry is available.

### Shared evidence and decision rules

Models are compared on the same examples for each metric. Quality, latency, and cost can have different shared sample sets; the Evaluation table shows their coverage.

For example, if both models answer five examples but one judge review fails, quality uses the same four reviewed examples for both models. Latency and cost can still use all five when measurements exist.

```text
Shared evidence → Coverage check → Aggregate quality requirements
                → Quality / Cost / Latency → Fixed tie-break → Verdict
```

Defaults live in `static/decision-policy.js`:

- At least 80% common quality coverage; cost/latency objectives also require 80% coverage for their metric.
- General and Summarise: average advisory quality at least 7/10.
- Extract JSON: schema compliance at least 90% and common-example field accuracy at least 90%.
- Quality ties use cost then latency; cost ties use quality then latency; latency ties use quality then cost.

Coverage is rounded up: three examples require three shared examples, five require four, and ten require eight. Quality uses average criterion scores for advisory tasks and micro-averaged reference field accuracy for JSON. Schema compliance uses all planned examples as its denominator, with missing responses separately shown in coverage.

Dataset latency is the mean over shared measured samples. Total cost is the sum over shared cost samples, used consistently in Evaluation and Decision. This is explicitly labelled as common-sample cost, not the full bill; costs outside that subset remain in invocation records. Missing measurements remain unknown.

Invalid JSON and schema failures are negative quality evidence. Failed invocations and unavailable judge reviews are missing evidence. A missing example reduces coverage without automatically eliminating its model. Insufficient common coverage causes abstention across the selected models; failing an aggregate quality threshold excludes that model.

For a single example there is no smaller shared subset. The UI requests abstention if any selected model lacks a completed response, usable quality evidence, or the selected operational metric. Existing API callers retain their previous behavior unless they enable `require_common_evidence`.

Empty or unparseable judge JSON receives one application-level retry. Transport exceptions are handled by the provider SDK's retry behavior and then reported as evaluation errors; the application does not guarantee one extra retry for every infrastructure failure.

## Models

These models are available for comparison:

| Application ID | Upstream model | Default |
|---|---|---|
| `deepseek-v4-flash` | `deepseek-v4-flash-0731` | Yes |
| `deepseek-v4-pro` | `deepseek-v4-pro-0813` | Yes |
| `deepseek-v4.1-flash` | `deepseek-v4.1-flash` | No |

`glm-5.3-flash` is configured as the advisory judge only and is not offered in the comparison picker. `fake-*` providers are offline test fixtures.

## API surface

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/config` | Models, use cases, datasets, and limits |
| GET | `/api/models` | Public comparison model catalog |
| POST | `/api/runs` | Start a comparison and receive the SSE stream |
| GET | `/api/runs/{id}` | Read a run and its invocations |
| POST | `/api/runs/{id}/cancel` | Cancel a running comparison |
| POST | `/api/invocations/{id}/retry` | Retry an eligible failed invocation |
| POST | `/api/runs/{id}/vote` | Save a blind-comparison vote |
| POST | `/api/runs/{id}/evaluate` | Run evaluation or advisory review |
| POST | `/api/runs/{id}/decision` | Calculate the decision from the current run |
| GET | `/healthz` | Health check |
| GET | `/docs` | FastAPI OpenAPI documentation |

## Development commands

The evaluation validation suite uses Node.js (for the production browser scoring
module) in addition to Python. Put Node on PATH, or set `NODE_BINARY` to its
executable path. Missing Node fails this suite explicitly; it is not silently skipped.

Run focused evaluation/decision validation:

```bash
poetry run python -m pytest tests/unit/test_evaluation_validation.py -v
node --test tests/batch.test.mjs tests/concurrency.test.mjs
```

This loads all three configured datasets, runs the real deterministic evaluator
or advisory evaluator with mocked transport, and sends the resulting evidence to
the production JavaScript aggregation/decision module. Checks cover coverage
boundaries, partial responses, missing and recovered reviews, mismatched evaluator
versions, quality gates, unknown metrics, exact ties, micro-averaging, sample-order
invariance, and agreement with single-example decisions. The JavaScript suite also
enumerates all 1,024 response-availability patterns for two models over five samples.
Concurrency tests verify five overlapping samples, stable result association,
cancellation of every active run (including late-arriving run IDs), bounded review
workers, and stopping the queue after transport uncertainty.
These are offline correctness checks; they do not establish live-provider reliability
or judge agreement with human reviewers.

Latest offline verification after the concurrency change: 232 Python tests and
15 JavaScript tests passed. Ruff checks and application mypy checks passed.
Repository-wide formatting still reports five pre-existing files requiring formatting.
No live-provider or manual browser testing was performed in this verification run.

```bash
make test         # offline tests
make lint         # Ruff and mypy
make test-live    # opt-in live API tests; requires a key
```

Complete offline verification:

```cmd
.venv\Scripts\python.exe -m pytest tests\ -v
```

End-to-end offline dataset journey for General, Summarise, and Extract JSON:

```cmd
.venv\Scripts\python.exe -m pytest tests\unit\test_user_journeys.py::TestTrack6UsecaseConfig::test_all_dataset_examples_complete_evaluate_and_decide -v
```

Live inference tests are opt-in and can incur provider usage:

```cmd
.venv\Scripts\python.exe -m pytest tests\integration\test_live_do.py -m live -v
```

## Project structure

```text
app/                 FastAPI routes, orchestration, providers, evaluation, and decisions
static/              Vanilla HTML, CSS, and JavaScript frontend
config/               Model, use-case, evaluator, and dataset configuration
config/datasets/      Versioned starter fixtures
tests/unit/           Offline unit and journey tests
tests/contract/       Provider contract tests
tests/integration/    Opt-in live API tests
```

The application uses Python asyncio, the OpenAI-compatible DigitalOcean provider, vanilla frontend assets, and append-only JSONL persistence. It does not require React, npm, a database, Redis, or a queue.

## Limitations

- Starter datasets are small, hand-authored smoke fixtures and do not prove model superiority.
- Advisory judge scores are rubric-based opinions, not ground truth.
- JSON deterministic checks apply only when a compatible reference schema and expected values are supplied.
- Costs use provider-reported usage and configured price snapshots; retries, judge calls, and infrastructure are separate.
- Local JSONL storage is intended for this proof of concept. App Platform storage is ephemeral.
- BYOD uploads, large batch jobs, durable experiment management, authentication, and production routing are outside the current scope.

## License

Not for redistribution.
