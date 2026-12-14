// In-memory coordinator. Child runs use the existing SSE and persistence contracts.
import { concurrent, sampleConcurrency } from "./concurrency.js";
import { streamSSE } from "./stream.js";
import { policy, tieOrder } from "./decision-policy.js";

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

function commonChildren(batch, usable) {
  return batch.children.filter(child => batch.model_ids.every(model => {
    const inv = child.run?.invocations?.find(i => i.model_id === model);
    const ev = child.run?.evaluations?.find(e => e.invocation_id === inv?.id);
    return inv?.status === "completed" && usable(inv, ev, child);
  }));
}
export function aggregate(batch) {
  const advisory = advisoryScores(batch);
  const json = batch.usecase_id === "extract-json";
  const commonQuality = commonChildren(batch, (inv, ev, child) => json
    ? Boolean(child.example.reference_answer && (ev?.error === "Invalid JSON" ||
        number(ev?.scores?.reference_fields_correct)))
    : advisory.has(inv.id));
  const commonLatency = commonChildren(batch, inv => number(inv.total_ms));
  const commonCost = commonChildren(batch, inv => number(inv.cost_usd));
  const commonResponses = commonChildren(batch, () => true);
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
    const paired = children => children.map(c => c.run.invocations.find(i => i.model_id === model_id));
    const criterionMeans = Object.fromEntries((batch.criteria || []).map(criterion => [
      criterion,
      mean(commonQuality.map(child => {
        const inv = child.run.invocations.find(i => i.model_id === model_id);
        const ev = child.run.evaluations.find(e => e.invocation_id === inv.id);
        return ev?.scores?.[criterion];
      }).filter(number)),
    ]));
    let commonMatched = 0, commonExpected = 0;
    for (const child of commonQuality) {
      const inv = child.run.invocations.find(i => i.model_id === model_id);
      const ev = child.run.evaluations.find(e => e.invocation_id === inv.id);
      if (json) {
        commonExpected += Object.keys(child.example.reference_answer).length;
        commonMatched += ev.error === "Invalid JSON" ? 0 : ev.scores.reference_fields_correct;
      }
    }
    return {
      model_id, planned: n, successful: successful.length, evaluated,
      common_quality: commonQuality.length, common_response: commonResponses.length,
      common_latency: commonLatency.length, common_cost: commonCost.length,
      comparable_field_percent: commonExpected ? 100 * commonMatched / commonExpected : null,
      comparable_advisory_mean: mean(paired(commonQuality).map(i => advisory.get(i.id)).filter(number)),
      criterion_means: criterionMeans,
      comparable_latency: mean(paired(commonLatency).map(i => i.total_ms)),
      comparable_cost: commonCost.length ? paired(commonCost).reduce((sum, i) => sum + i.cost_usd, 0) : null,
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

export function decide(batch, objective, schemaThreshold = policy.schema, fieldThreshold = policy.fields,
  minimumAdvisory = policy.advisory, unusedTieBreaker = null, rows = aggregate(batch)) {
  const json = batch.usecase_id === "extract-json";
  const metrics = { quality: json ? "comparable_field_percent" : "comparable_advisory_mean",
    latency: "comparable_latency", cost: "comparable_cost" };
  const fail = reason => ({ winners: [], excluded: [], reason });
  if (![schemaThreshold, fieldThreshold].every(value => number(value) && value <= 100)
      || (minimumAdvisory !== null && (!number(minimumAdvisory) || minimumAdvisory > 10)))
    return fail("Invalid quality requirements.");
  if (!metrics[objective]) return fail("Unknown objective.");
  if (["running", "cancelled"].includes(batch.status)) return fail("Evaluation is incomplete.");
  const first = rows[0];
  const required = Math.ceil(batch.children.length * policy.coverage);
  if (!first || !required || first.common_quality < required)
    return fail("Not enough comparable quality evidence. At least " + required + " shared examples are required.");
  if (objective !== "quality" && first["common_" + objective] < required)
    return fail(objective + " comparison unavailable: insufficient comparable measurements.");
  const excluded = [], eligible = [];
  for (const row of rows) {
    let reason = "";
    if (json && row.schema_percent < schemaThreshold) reason = "Aggregate schema requirement not met.";
    else if (json && row.comparable_field_percent < fieldThreshold) reason = "Aggregate field accuracy requirement not met.";
    else if (!json && minimumAdvisory !== null && row.comparable_advisory_mean < minimumAdvisory)
      reason = "Advisory quality requirement not met.";
    if (reason) excluded.push({ model_id: row.model_id, reason });
    else eligible.push(row);
  }
  let winners = eligible;
  let tieBreakerUsed = null;
  for (const criterion of [objective, ...tieOrder[objective]]) {
    if (!winners.length) break;
    if (criterion !== objective && winners.length === 1) break;
    if (criterion !== "quality" && first["common_" + criterion] < required) continue;
    const key = metrics[criterion];
    if (!winners.every(row => number(row[key]))) continue;
    const best = (criterion === "quality" ? Math.max : Math.min)(...winners.map(row => row[key]));
    winners = winners.filter(row => row[key] === best);
    if (criterion !== objective) tieBreakerUsed = criterion;
  }
  const coverage = " Quality comparison uses " + first.common_quality + "/" + first.planned +
    " shared examples. Response failures and unavailable reviews remain visible in coverage.";
  return { winners, excluded, tieBreakerUsed, reason: (!winners.length
    ? "No model meets the configured quality requirements."
    : winners.length > 1 ? "Models are effectively tied based on available evidence."
    : "Selected by " + objective + " after applying aggregate quality requirements.") + coverage };
}

export class BatchCoordinator {
  constructor({ stream = streamSSE, fetcher = (...args) => fetch(...args), update = () => {} } = {}) {
    Object.assign(this, { stream, fetcher, update, active: false, stopping: false });
    this.runIds = new Set();
  }
  async cancel() {
    this.stopping = true;
    const results = await Promise.allSettled([...this.runIds].map(async id => {
      const response = await this.fetcher("/api/runs/" + id + "/cancel", {method:"POST"});
      if (!response.ok && response.status !== 404) throw Error("Could not cancel an active run.");
    }));
    if (results.some(result => result.status === "rejected"))
      throw Error("Some active runs could not be cancelled; no further examples will start.");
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
      await concurrent(batch.children, sampleConcurrency, async child => {
        child.status = "running";
        this.update(batch);
        const terminals = new Set();
        try {
          await this.stream("/api/runs", {
            ...request, prompt: child.example.prompt, example_id: child.example.id, blind: false,
          }, (type, event) => {
            if (type === "comparison.started") {
              this.runIds.add(event.run_id); child.run_id = event.run_id;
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
          if (child.run_id) {
            this.stopping = true;
            await this.cancel().catch(() => {});
          }
        }
        batch.terminal += terminals.size;
        this.runIds.delete(child.run_id);
        this.update(batch);
      }, () => this.stopping);
      for (const child of batch.children) if (child.status === "pending") child.status = "cancelled";
      batch.status = this.stopping ? "cancelled" : batch.children.every(c => c.status === "completed") ? "completed"
        : batch.children.some(c => c.run?.invocations?.some(i => i.status === "completed")) ? "partial" : "failed";
    } finally {
      batch.finished_at = new Date().toISOString();
      this.active = false; this.runIds.clear(); this.update(batch);
    }
    return batch;
  }
}
