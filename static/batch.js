// In-memory coordinator. Child runs use the existing SSE and persistence contracts.
import { streamSSE } from "./stream.js";

const number = value => typeof value === "number" && Number.isFinite(value) && value >= 0;
const mean = values => values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;

export function advisoryScores(batch) {
  const criteria = batch.criteria || [];
  const signature = new Set();
  const scores = new Map();
  for (const child of batch.children) for (const ev of child.run?.evaluations || []) {
    if (ev.error || !criteria.length || !criteria.every(k => Number.isInteger(ev.scores?.[k]) && ev.scores[k] >= 1 && ev.scores[k] <= 10)) continue;
    if (!child.run.evaluator_id || !child.run.evaluator_version) continue;
    signature.add(JSON.stringify([child.run.evaluator_id, child.run.evaluator_version, Object.keys(ev.scores).sort()]));
    scores.set(ev.invocation_id, mean(criteria.map(k => ev.scores[k])));
  }
  return signature.size === 1 ? scores : new Map();
}

export function aggregate(batch) {
  const advisory = advisoryScores(batch);
  return batch.model_ids.map(model_id => {
    const rows = batch.children.map(child => {
      const invocation = child.run?.invocations?.find(i => i.model_id === model_id);
      const evaluation = child.run?.evaluations?.find(e => e.invocation_id === invocation?.id);
      return { invocation, evaluation, error: child.error, reference: child.example.reference_answer };
    });
    const successful = rows.filter(r => r.invocation?.status === "completed");
    const measured = key => successful.map(r => r.invocation[key]).filter(number);
    let evaluated = 0, valid = 0, schema = 0, matched = 0, expected = 0, referenceCoverage = 0;
    for (const row of rows) {
      const ev = row.evaluation;
      if (!ev || row.invocation?.status !== "completed") continue;
      const parsed = ev.scores?.json_parse === 1;
      const invalid = ev.error === "Invalid JSON";
      if (parsed || invalid) {
        evaluated++;
        valid += Number(parsed);
        schema += Number(ev.scores?.schema_valid === 1);
        if (row.reference && typeof row.reference === "object" && !Array.isArray(row.reference)) {
          const count = Object.keys(row.reference).length;
          if (count && (invalid || number(ev.scores?.reference_fields_correct))) {
            referenceCoverage++;
            expected += count;
            matched += invalid ? 0 : ev.scores.reference_fields_correct;
          }
        }
      }
    }
    const costs = rows.map(r => r.invocation?.cost_usd).filter(number);
    const n = batch.children.length;
    return {
      model_id, planned: n, successful: successful.length, evaluated,
      advisory_evaluated: successful.filter(r => advisory.has(r.invocation.id)).length,
      advisory_mean: mean(successful.filter(r => advisory.has(r.invocation.id)).map(r => advisory.get(r.invocation.id))),
      failed: rows.filter(r => r.invocation?.status === "failed" || (!r.invocation && r.error)).length,
      cancelled: rows.filter((r, i) => r.invocation?.status === "cancelled" ||
        (!r.invocation && batch.children[i].status === "cancelled")).length,
      valid, schema, schema_percent: 100 * schema / n,
      reference_coverage: referenceCoverage, matched, expected,
      field_percent: expected ? 100 * matched / expected : null,
      cost_coverage: costs.length, known_cost: costs.length ? costs.reduce((a,b) => a+b,0) : null,
      mean_cost: mean(measured("cost_usd")),
      latency_samples: measured("total_ms").length, mean_latency: mean(measured("total_ms")),
      ttft_samples: measured("ttft_ms").length, mean_ttft: mean(measured("ttft_ms")),
    };
  });
}

export function decide(batch, objective, schemaThreshold = 100, fieldThreshold = 90, minimumAdvisory = null, tieBreaker = null) {
  const json = batch.usecase_id === "extract-json";
  if (![schemaThreshold, fieldThreshold].every(v => number(v) && v <= 100))
    return { winners: [], excluded: [], reason: "Thresholds must be between 0 and 100." };
  if (minimumAdvisory !== null && (!number(minimumAdvisory) || minimumAdvisory > 10))
    return { winners: [], excluded: [], reason: "Advisory threshold must be 0–10." };
  const metric = { cost: "mean_cost", latency: "mean_latency", quality: json ? "field_percent" : "advisory_mean" }[objective];
  const excluded = [], eligible = [];
  for (const row of aggregate(batch)) {
    let reason = "";
    if (!metric) reason = "Unknown objective";
    else if (batch.status === "running" || batch.status === "cancelled") reason = "Batch incomplete";
    else if (row.successful !== row.planned) reason = "Incomplete successful inference coverage";
    else if (json && (row.evaluated !== row.planned || row.reference_coverage !== row.planned)) reason = "Incomplete quality evidence";
    else if (json && row.schema_percent < schemaThreshold) reason = "Schema threshold failed";
    else if (json && row.field_percent < fieldThreshold) reason = "Reference accuracy threshold failed";
    else if (!json && (objective === "quality" || minimumAdvisory !== null) && row.advisory_evaluated !== row.planned) reason = "Incomplete comparable advisory evidence; run the optional judge";
    else if (!json && minimumAdvisory !== null && row.advisory_mean < minimumAdvisory) reason = "Advisory threshold failed";
    else if (objective === "cost" && row.cost_coverage !== row.planned) reason = "Incomplete cost coverage";
    else if (objective === "latency" && row.latency_samples !== row.planned) reason = "Incomplete latency coverage";
    else if (!number(row[metric])) reason = "Required metric unavailable";
    if (reason) excluded.push({ model_id: row.model_id, reason });
    else eligible.push(row);
  }
  const best = eligible.length ? (objective === "quality" ? Math.max : Math.min)(...eligible.map(r => r[metric])) : null;
  const winners = eligible.filter(r => r[metric] === best);
  let finalWinners = winners;
  let tieBreakerUsed = null;
  if (finalWinners.length > 1 && tieBreaker && tieBreaker !== objective) {
    const tieMetric = { cost: "mean_cost", latency: "mean_latency", quality: json ? "field_percent" : "advisory_mean" }[tieBreaker];
    if (tieMetric && finalWinners.every(row => number(row[tieMetric]))) {
      const tieBest = tieBreaker === "quality" ? Math.max(...finalWinners.map(row => row[tieMetric])) : Math.min(...finalWinners.map(row => row[tieMetric]));
      finalWinners = finalWinners.filter(row => row[tieMetric] === tieBest);
      tieBreakerUsed = tieBreaker;
    }
  }
  return { winners: finalWinners, excluded, tieBreakerUsed, reason: !finalWinners.length ? "No model qualifies. Inspect coverage or revise constraints."
    : finalWinners.length > 1 ? "Tie on the selected metric; no tie-breaker had decisive evidence."
    : tieBreakerUsed ? "Primary metric tied; resolved using " + tieBreakerUsed + "."
    : eligible.length === 1 ? "Only one eligible model; no comparative evidence among eligible models."
    : !json && objective !== "quality" && minimumAdvisory === null ? "Operational-only comparison; quality unverified."
    : json
      ? "Selected from aggregate dataset quality evidence and complete coverage."
      : "Selected from models meeting the configured quality and coverage requirements." };
}

export class BatchCoordinator {
  constructor({ stream = streamSSE, fetcher = (...args) => fetch(...args), update = () => {} } = {}) {
    Object.assign(this, { stream, fetcher, update, active: false, stopping: false, runId: null });
  }
  async cancel() {
    this.stopping = true;
    if (this.runId) {
      const response = await this.fetcher("/api/runs/" + this.runId + "/cancel", { method: "POST" });
      if (!response.ok && response.status !== 404) throw Error("Active-run cancellation failed; no further examples will be scheduled.");
    }
  }
  async start(examples, request) {
    if (this.active) throw Error("A batch is already running.");
    if (!examples.length || examples.length > 10 || request.model_ids.length < 2 ||
        request.model_ids.length > 4 || new Set(request.model_ids).size !== request.model_ids.length ||
        new Set(examples.map(e => e.id)).size !== examples.length)
      throw Error("Choose 1–10 examples and 2–4 distinct models; no truncation is performed.");
    this.active = true; this.stopping = false;
    const batch = {
      batch_id: crypto.randomUUID(), status: "running", started_at: new Date().toISOString(),
      ...structuredClone(request), planned: examples.length * request.model_ids.length,
      dataset_version: examples[0].dataset_version, terminal: 0,
      children: structuredClone(examples).map(example => ({ example, status: "pending", run: null })),
    };
    this.batch = batch;
    try {
      for (const child of batch.children) {
        if (this.stopping) break;
        child.status = "running"; this.runId = null;
        this.update(batch);
        const terminals = new Set();
        try {
          await this.stream("/api/runs", {
            ...request, prompt: child.example.prompt, example_id: child.example.id, blind: false,
          }, (type, event) => {
            if (type === "comparison.started") {
              this.runId = event.run_id; child.run_id = event.run_id;
              if (this.stopping) this.cancel().catch(() => {});
            }
            if (type === "invocation.completed" || type === "invocation.failed") terminals.add(event.invocation_id);
            child.terminal = terminals.size;
            if (type === "comparison.completed") child.status = event.status;
            this.update(batch);
          });
          if (!child.run_id) throw Error("Run ID missing from stream");
          const response = await this.fetcher("/api/runs/" + child.run_id);
          if (!response.ok) throw Error("Could not retrieve persisted child run");
          child.run = await response.json();
          if (!["completed", "partial", "failed", "cancelled"].includes(child.run.status))
            throw Error("Child run did not reach a terminal state");
          child.status = child.run.status;
        } catch (error) {
          child.error = error.message;
          child.status = this.stopping ? "cancelled" : "failed";
          // Stop after transport uncertainty: an unobserved server run may still be active.
          if (this.runId) {
            this.stopping = true;
            await this.cancel().catch(() => {});
          }
        }
        batch.terminal += terminals.size;
        this.runId = null;
        this.update(batch);
      }
      for (const child of batch.children) if (child.status === "pending") child.status = "cancelled";
      batch.status = this.stopping ? "cancelled" : batch.children.every(c => c.status === "completed") ? "completed"
        : batch.children.some(c => c.run?.invocations?.some(i => i.status === "completed")) ? "partial" : "failed";
    } finally {
      batch.finished_at = new Date().toISOString();
      this.active = false; this.runId = null; this.update(batch);
    }
    return batch;
  }
}
