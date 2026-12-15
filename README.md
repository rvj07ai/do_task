# ModelLens

<p align="center">
  <picture>
    <img src="images/product_image.jpg" alt="ModelLens" width="900" style="border-radius:8px; box-shadow:0 4px 24px rgba(0,0,0,0.15);">
  </picture>
</p>

ModelLens helps users answer a simple but important question:

> **Which model should I use for my workload?**

It is a developer-facing proof of concept built on DigitalOcean Serverless Inference that lets users compare multiple LLMs on the same task, evaluate their responses using task-specific quality signals, and make an evidence-based model selection based on quality, latency, and cost.

**Compare → Read responses → Evaluate → Decide**

ModelLens supports both single-example exploration and lightweight dataset-level evaluation, so model selection is based on more than a one-off response.

The current implementation includes side-by-side model responses, task-specific evaluation, deterministic checks for structured outputs, advisory LLM-based evaluation for open-ended tasks, and a decision assistant that ranks eligible models based on the user's objective.

This repository is intentionally scoped as a proof of concept. The included starter datasets are small evaluation fixtures designed to demonstrate the workflow and architecture; they should not be interpreted as production benchmarks, statistically significant evaluations, or universal model rankings.

## Requirements

- Python 3.12
- Poetry
- Node.js (for evaluation validation tests; not required at runtime)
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

Three use cases are currently available:

| Use case | Purpose | Evaluation |
|---|---|---|
| General | General knowledge questions | Advisory rubric scores, reference-guided when available |
| Summarise | Business and document summaries | Advisory scores using source text and reference summaries |
| Extract JSON | Structured invoice-style extraction | Deterministic JSON parsing, schema compliance, and reference field accuracy |

Code Generation, NL2SQL, and Retrieval / RAG appear as coming-soon entries and are not selectable.

1. Select General, Summarise, or Extract JSON.
2. Choose a starter example for a single comparison, Custom input for your own prompt, or Platform dataset to evaluate up to 10 examples. Starter and platform inputs are read-only; Custom input is editable. For custom Extract JSON, supply the expected answer as a JSON object so the application can derive a schema and check extracted fields.
3. Select the comparison models and choose what matters most: **Best answer**, **Faster replies**, or **Lower cost**.
4. Click **Compare & evaluate**. Responses stream independently. General and Summarise then run the configured advisory judge, which adds provider calls and cost. Extract JSON uses local deterministic checks and does not run the advisory judge.
5. Inspect Responses and Evaluation, then open Decision for the recommendation and its supporting evidence. For a single-example blind comparison, vote or reveal before reviewing model identities and decision evidence.

The result area has the same three tabs in single-example and dataset modes:

- **Responses** — model outputs; cards show total latency and cost.
- **Evaluation** — quality evidence plus latency, cost, and coverage. Single examples show direct measurements; datasets compare quality on shared examples and show average latency and total cost over their respective shared sample sets.
- **Decision** — the only tab that recommends a model. It checks comparable coverage, applies quality requirements, and ranks eligible models using the selected objective and fixed internal tie-break rules. Missing dataset evidence can be tolerated when coverage remains sufficient. Insufficient coverage or no qualifying model results in abstention; unresolved ties are reported explicitly.

## Dataset evaluation

Platform datasets contain 20 hand-authored examples per active use case (60 total), of which up to 10 are used per evaluation run. They exercise the end-to-end flow locally; they do not establish statistically representative quality claims.

Dataset execution runs up to five examples concurrently, with the selected models
running in parallel within each example (up to 15 inference calls with three models).
Advisory review runs up to five example reviews concurrently after inference; each
review processes its model responses sequentially, limiting judge concurrency to
five calls per browser batch. Limits live in `static/concurrency.js`.
Cancellation stops scheduling and cancels all known active inference runs. Stopping
review lets active reviews finish and prevents queued reviews from starting.
Provider rate limits and existing retry/backoff still apply; concurrency does not
increase the account's request quota.

Before the first token, response generation retries retryable provider failures
and empty streams up to two times with backoff. After a dataset stream completes,
run state is read from the existing single-instance store. The current PoC expects
a single App Platform instance for reliable live run state.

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
- Extract JSON: schema compliance at least 80% and common-example field accuracy at least 80%.
- Quality ties use cost then latency; cost ties use quality then latency; latency ties use quality then cost.

Coverage is rounded up: three examples require three shared examples, five require four, and ten require eight. For General and Summarise, the dataset quality shown in Evaluation is calculated as:

```text
Quality = (criterion 1 + criterion 2 + ... + criterion N) / N
```

Each criterion is first averaged over the common reviewed examples. The displayed Quality value is then the average of those criterion means. For example, Summarise uses:

```text
Quality = (Faithfulness + Coverage + Readability + Concision) / 4
```

Extract JSON uses micro-averaged reference field accuracy instead. Schema compliance uses all planned examples as its denominator, with missing responses separately shown in coverage.

Dataset latency is the mean over shared measured samples. Total cost is the sum over shared cost samples, used consistently in Evaluation and Decision. This is explicitly labelled as common-sample cost, not the full bill; costs outside that subset remain in invocation records. Missing measurements remain unknown.

Invalid JSON and schema failures are negative quality evidence. Failed invocations and unavailable judge reviews are missing evidence. A missing example reduces coverage without automatically eliminating its model. Insufficient common coverage causes abstention across the selected models; failing an aggregate quality threshold excludes that model.

For a single example there is no smaller shared subset. The UI requests abstention if any selected model lacks a completed response, usable quality evidence, or the selected operational metric. Existing API callers retain their previous behavior unless they enable `require_common_evidence`.

Empty or unparseable judge JSON receives one application-level retry. Transport exceptions are handled by the provider SDK's retry behavior and then reported as evaluation errors; the application does not guarantee one extra retry for every infrastructure failure.

### Reference-guided evaluation

All active use cases include reference answers in their starter datasets. When a
reference is available, it is passed to the advisory judge as evaluation guidance —
the judge uses it to check key-fact coverage and correctness, but accepts equivalent
wording and valid information beyond the reference. The reference is never sent to
candidate models.

For Summarise, the source text remains authoritative for faithfulness; the reference
guides coverage. For General, the reference provides expected key facts that the
judge checks against. For Extract JSON, references are used deterministically (field
accuracy), not by the advisory judge.

Editing a starter prompt invalidates its reference; custom input can supply its own.
Without a reference, the judge evaluates on rubric criteria alone. Rubric versions
distinguish reference-assisted and source-only evaluation paths; old runs without
stored references remain source-only until rerun.

### Methodology explainer

Both single-run and dataset evaluation views include a collapsible "How scores are
calculated" section that explains each metric inline. The key metrics:

- **Advisory quality** (General, Summarise) — an LLM judge scores each response on use-case-specific criteria (1–10 scale). Scores are advisory: they reflect a single judge model's assessment, not verified correctness.
- **Valid JSON / Schema compliance / Field accuracy** (Extract JSON) — deterministic checks: strict JSON parse, schema match against expected structure, micro-averaged field accuracy across all examples.
- **Quality gate** — the Decision tab requires minimum thresholds before recommending a model (advisory mean ≥ 7/10, or schema ≥ 80% and field accuracy ≥ 80%).
- **Common evidence** — models are compared only on examples where all models have results, ensuring apples-to-apples comparison.
- **Coverage threshold** — at least 80% of planned examples must have comparable evidence before a recommendation is made.
- **Latency** — total wall-clock time from request start to final token (via `time.monotonic()`).
- **Cost** — prompt tokens × input price + completion tokens × output price, using the price snapshot stored on each invocation.

For General and Summarise dataset evaluations, a note indicates when ground truth references are available. Evaluation works with or without ground truth for these use cases.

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
| GET | `/api/runs?cursor=` | History list, newest first |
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

Latest offline verification: 225 Python unit tests and 15 JavaScript tests passed.
Ruff checks and application mypy checks passed.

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
- Advisory judge scores are rubric-based opinions. Reference answers improve evaluation guidance but do not make scores deterministic.
- JSON deterministic checks apply only when a compatible reference schema and expected values are supplied.
- Costs use provider-reported usage and configured price snapshots; retries, judge calls, and infrastructure are separate.
- Local JSONL storage is intended for this proof of concept. App Platform storage is ephemeral.
- BYOD uploads, large batch jobs, durable experiment management, authentication, and production routing are outside the current scope.

## License

Not for redistribution.
