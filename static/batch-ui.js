import { concurrent, reviewConcurrency } from "./concurrency.js";
import { BatchCoordinator, aggregate, advisoryScores, decide } from "./batch.js";
import { policy } from "./decision-policy.js";
import { renderMarkdown } from "./vendor/sanitize.js";

const escape = value => String(value ?? "—").replace(/[&<>"']/g, c =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const fmt = (v, d = 2) => v == null ? "—" : Number(v).toFixed(d);

export const goals = {quality:"Best answer", latency:"Faster replies", cost:"Lower cost", compare:"Compare only"};
const tabLabels = {responses:"Responses", evaluation:"Evaluation", decision:"Decision Assistant"};
export const minReview = policy.advisory;
export const qualityRule = json => json
  ? "Requires at least " + policy.schema + "% schema compliance and " + policy.fields + "% field accuracy."
  : "Requires an average AI review score of at least " + minReview + "/10. Scores are advisory.";

export function mountBatch({ getDraft, isSingleRunning }) {
  const goal = document.getElementById("goal");
  const reset = document.getElementById("reset-btn");
  let stopped = false;
  const scope = document.getElementById("batch-scope");
  const output = document.getElementById("batch-results");
  const preview = document.getElementById("batch-preview");
  const start = document.getElementById("batch-start");
  const cancel = document.getElementById("batch-cancel");
  const singleRunResults = document.getElementById("single-run-results");
  let batch = null, view = "responses", exampleIndex = 0, judging = false, judgeStatus = "";
  const coordinator = new BatchCoordinator({ update: state => { batch = state; render(); } });

  function refresh() {
    const draft = getDraft();
    const enabled = scope.value === "all";
    const supported = Boolean(draft.dataset_id) && draft.examples.length > 0;
    start.hidden = !enabled; cancel.hidden = !coordinator.active;
    start.disabled = coordinator.active || judging || isSingleRunning() || !supported;
    document.getElementById("send-btn").hidden = enabled;
    const blind = document.getElementById("blind-mode");
    blind.disabled = enabled;
    if (enabled) blind.checked = false;
    const n = draft.examples.length, m = draft.model_ids.length;
    const review = goal.value !== "compare";
    const json = draft.usecase_id === "extract-json";
    const count = enabled ? n*m : m;
    const action = enabled ? start : document.getElementById("send-btn");
    action.textContent = !review ? "Compare models" : "Run evaluation";
    preview.textContent = (enabled ? n + " examples × " + m + " models = " : "") + count + " response calls. " +
      (!review ? "No paid review." : json ? "JSON checks run locally at no extra cost." :
        "Includes up to " + count + " additional AI review calls at extra cost" + (blind.checked ? " after your vote" : "") + ".") +
      (enabled ? " Retries may add calls." : "");
    reset.disabled = goal.disabled = coordinator.active || judging || isSingleRunning();
    if (singleRunResults) singleRunResults.hidden = enabled;
    output.hidden = !enabled;
    if (enabled && !batch) renderEmpty();
  }

  function phaseStrip(phases) {
    return '<div class="phase-strip">' + phases.map(p => {
      const cls = p.status === "done" ? "phase-done" : p.status === "running" ? "phase-running" : p.status === "failed" ? "phase-failed" : "phase-pending";
      const icon = p.status === "done" ? "✓" : p.status === "running" ? "⟳" : p.status === "failed" ? "✗" : "○";
      let detail = p.detail || "";
      if (p.status === "failed") detail += (detail ? " · " : "") + "Retry.";
      return '<div class="phase-item ' + cls + '"><span class="phase-icon">' + icon + '</span><span class="phase-name">' + escape(p.name) + '</span>' +
        (detail ? '<span class="phase-detail">' + escape(detail) : '') + '</span></div>';
    }).join("") + '</div>';
  }

  function renderEmpty() {
    output.innerHTML =
      '<h3 class="results-title" style="padding:0 18px"><span class="section-step">02</span> Results</h3>' +
      phaseStrip([
        {name: "Response generation", status: "pending"},
        {name: "Evaluation", status: "pending"},
        {name: "Decision Assistant", status: "pending"},
      ]) +
      '<div class="tabs" style="padding:0 16px">' + ["responses","evaluation","decision"].map(tab =>
        '<button type="button" data-batch-tab="' + tab + '" class="tab-button ' + (view === tab ? "active" : "") + '">' +
        tabLabels[tab] + "</button>").join("") + '</div>' +
      '<div id="batch-body" class="single-tab-panel empty-state">Run dataset evaluation to see results.</div>';
    output.querySelectorAll("[data-batch-tab]").forEach(btn => btn.onclick = () => { view = btn.dataset.batchTab; renderEmpty(); });
  }

  function render() {
    if (!batch) return;
    cancel.hidden = !coordinator.active && !judging;
    reset.disabled = goal.disabled = coordinator.active || judging || isSingleRunning();
    const rows = aggregate(batch);
    const json = batch.usecase_id === "extract-json";
    const advisory = advisoryScores(batch);
    const models = batch.model_ids;
    const done = batch.children.filter(c => !["pending","running"].includes(c.status)).length;

    const total = batch.children.length;
    const terminal = batch.children.reduce((s,c) => s + (c.terminal || 0), 0);
    const isRunning = ["running","pending"].includes(batch.status);
    const isComplete = batch.status === "completed";
    const allDone = done === total && terminal === batch.planned;
    const hasFailed = batch.children.some(c => c.status === "failed" || c.status === "cancelled");

    // Phase 1: Response generation
    const respPhase = {name: "Response generation"};
    if (isRunning) { respPhase.status = "running"; respPhase.detail = done + "/" + total + " examples · " + terminal + "/" + batch.planned + " responses"; }
    else if (hasFailed && !allDone) { respPhase.status = "failed"; respPhase.detail = done + "/" + total + " examples completed"; }
    else { respPhase.status = "done"; respPhase.detail = done + "/" + total + " examples · " + terminal + "/" + batch.planned + " responses"; }

    // Phase 2: Evaluation
    const evalPhase = {name: "Evaluation"};
    const review = batch.priority !== "compare";
    if (!review) { evalPhase.status = json ? "done" : "pending"; evalPhase.detail = json ? "Deterministic JSON checks" : "Skipped (compare only)"; }
    else if (judging) { evalPhase.status = "running"; evalPhase.detail = judgeStatus || "Reviewing responses…"; }
    else if (isRunning) { evalPhase.status = "pending"; evalPhase.detail = "Waiting for responses"; }
    else {
      const pending = batch.children.filter(c => c.run?.invocations?.some(i => i.status === "completed") && !c.run?.evaluations?.length);
      if (pending.length && !json) { evalPhase.status = "failed"; evalPhase.detail = pending.length + " examples not reviewed"; }
      else { evalPhase.status = "done"; evalPhase.detail = judgeStatus || (json ? "Deterministic JSON checks" : "All responses reviewed"); }
    }

    // Phase 3: Decision
    const decPhase = {name: "Decision Assistant"};
    if (coordinator.active || judging || isRunning) { decPhase.status = "pending"; decPhase.detail = "Waiting for evaluation"; }
    else if (evalPhase.status === "failed") { decPhase.status = "failed"; decPhase.detail = "Evaluation incomplete"; }
    else if (batch.priority === "compare") { decPhase.status = "pending"; decPhase.detail = "Choose a goal to get a recommendation"; }
    else { decPhase.status = "done"; decPhase.detail = "Recommendation computed"; }

    output.innerHTML =
      '<h3 class="results-title" style="padding:0 18px"><span class="section-step">02</span> Results</h3>' +
      phaseStrip([respPhase, evalPhase, decPhase]) +
      '<div class="tabs" style="padding:0 16px">' + ["responses","evaluation","decision"].map(tab =>
        '<button type="button" data-batch-tab="' + tab + '" class="tab-button ' + (view === tab ? "active" : "") + '">' +
        tabLabels[tab] + "</button>").join("") + '</div><div id="batch-body" class="single-tab-panel"></div>';
    output.querySelectorAll("[data-batch-tab]").forEach(btn => btn.onclick = () => { view = btn.dataset.batchTab; render(); });
    const body = output.querySelector("#batch-body");
    if (view === "responses") {
      renderResponsesTable(body, models);
    } else if (view === "evaluation") {
      renderEvaluationTable(body, rows, models, json, advisory);
    } else {
      renderDecision(body, rows, json);
    }
  }

  function renderResponsesTable(body, models) {
    let html = '<div class="table-wrap"><table class="metrics-table"><thead><tr><th>#</th><th>Example</th>';
    for (const m of models) html += "<th>" + escape(m) + "</th>";
    html += "</tr></thead><tbody>";
    for (let i = 0; i < batch.children.length; i++) {
      const child = batch.children[i];
      html += "<tr><td>" + (i + 1) + "</td><td>" + escape(child.example.title) + '<br><span class="batch-status-' + child.status + '">' + escape(child.status) + "</span></td>";
      for (const m of models) {
        const inv = child.run?.invocations?.find(inv => inv.model_id === m);
        if (!inv) {
          html += "<td>—</td>";
        } else if (inv.status === "completed") {
          const text = inv.output_text || "";
          const latency = inv.total_ms == null ? "n/a" : (Number(inv.total_ms) / 1000).toFixed(2) + "s";
          const cost = inv.cost_usd == null ? "cost n/a" : "$" + fmt(inv.cost_usd, 6);
          html += '<td class="response-cell"><div class="response-preview response-scroll">' + renderMarkdown(text) + '</div><div class="response-meta">' + latency + " · " + cost + "</div></td>";
        } else {
          html += '<td class="batch-status-' + inv.status + '">' + escape(inv.status) + (inv.error_category ? " (" + escape(inv.error_category) + ")" : "") + "</td>";
        }
      }
      html += "</tr>";
    }
    html += "</tbody></table></div>";
    body.innerHTML = html;
  }

  function renderEvaluationTable(body, rows, models, isJson, advisory) {
    const judgeName = document.getElementById("judge-model-label")?.textContent || "AI judge";
    let html = '<h3>Evaluation Summary</h3>';
    if (batch.usecase_id === "general" || batch.usecase_id === "summarise") {
      html += '<p class="ground-truth-note">Ground truth available for this dataset. Evaluation still works without ground truth for this use case.</p>';
    }
    if (!isJson) html += '<p class="decision-evidence-note">Evaluated by ' + escape(judgeName) + '. Scores are advisory.</p>';
    html += '<div class="table-wrap"><table class="metrics-table"><thead><tr><th>Model</th><th>Response coverage</th><th>Common quality examples</th>';
    if (isJson) {
      html += "<th>Valid JSON / planned</th><th>Schema compliance</th><th>Field accuracy (common samples)</th>";
    }
    html += "<th>Average latency (common samples)</th><th>Total cost (common samples)</th><th>Latency / cost coverage</th>" + (isJson ? "" : "<th>Advisory evaluated</th><th>Advisory mean</th>") + "</tr></thead><tbody>";

    for (const row of rows) {
      html += "<tr><td>" + escape(row.model_id) + "</td><td>" + row.successful + "/" + row.planned + "</td><td>" + row.common_quality + "/" + row.planned + "</td>";
      if (isJson) {
        html += "<td>" + row.valid + "/" + row.planned + "</td><td>" + fmt(row.schema_percent, 1) + "%</td>";
        html += "<td>" + fmt(row.comparable_field_percent, 1) + "%</td>";
      }
      html += "<td>" + (row.comparable_latency == null ? "—" : fmt(row.comparable_latency / 1000, 2) + "s") + "</td>";
      html += "<td>" + (row.comparable_cost == null ? "—" : "$" + fmt(row.comparable_cost, 6)) + "</td>";
      html += "<td>" + row.common_latency + "/" + row.planned + " · " + row.common_cost + "/" + row.planned + "</td>";
      if (!isJson) html += "<td>" + row.advisory_evaluated + "/" + row.planned + "</td><td>" + fmt(row.comparable_advisory_mean, 2) + "/10</td>";
      html += "</tr>";
    }
    html += "</tbody></table></div>";

    if (!isJson && batch.criteria?.length) {
      const criteria = batch.criteria;
      html += '<h3 style="margin-top:20px">Quality criteria</h3>';
      html += '<p class="decision-evidence-note">Each criterion is averaged across the common reviewed examples. ' +
        'Quality = (' + criteria.join(" + ") + ') / ' + criteria.length + '.</p>';
      html += '<div class="table-wrap"><table class="metrics-table"><thead><tr><th>Metric</th>';
      for (const model of models) html += "<th>" + escape(model) + "</th>";
      html += "</tr></thead><tbody>";
      for (const criterion of criteria) {
        html += '<tr><th>' + escape(criterion.replace(/_/g, " ")) + '</th>' +
          rows.map(row => '<td>' + (row.criterion_means?.[criterion] == null ? "—" :
            fmt(row.criterion_means[criterion], 1) + "/10") + "</td>").join("") + "</tr>";
      }
      const qualityCells = rows.map(row => "<td><strong>" +
        (row.comparable_advisory_mean == null ? "—" : fmt(row.comparable_advisory_mean, 2) + "/10") +
        "</strong></td>").join("");
      html += "<tr><th>Quality</th>" + qualityCells +
        "</tr></tbody></table></div>";
    }

    // Per-example breakdown
    html += '<h3 style="margin-top:20px">Per-example breakdown</h3>';
    html += '<div class="table-wrap"><table class="metrics-table"><thead><tr><th>#</th><th>Example</th>';
    for (const m of models) html += "<th>" + escape(m) + "</th>";
    html += "</tr></thead><tbody>";

    for (let i = 0; i < batch.children.length; i++) {
      const child = batch.children[i];
      html += "<tr><td>" + (i + 1) + "</td><td>" + escape(child.example.title) + "</td>";
      for (const m of models) {
        const inv = child.run?.invocations?.find(inv => inv.model_id === m);
        const ev = child.run?.evaluations?.find(e => e.invocation_id === inv?.id);
        if (!inv || inv.status !== "completed") {
          html += "<td>—</td>";
          continue;
        }
        let cell = "";
        if (isJson && ev) {
          const parsed = ev.scores?.json_parse === 1;
          const schemaOk = ev.scores?.schema_valid === 1;
          cell += parsed ? '<span class="eval-pass">JSON ✓</span>' : '<span class="eval-fail">JSON ✗</span>';
          cell += schemaOk ? ' <span class="eval-pass">Schema ✓</span>' : ' <span class="eval-fail">Schema ✗</span>';
          if (ev.scores?.reference_fields_correct != null) {
            cell += " Fields:" + ev.scores.reference_fields_correct;
          }
        }
        if (advisory.has(inv.id)) {
          cell += (cell ? "<br>" : "") + "Advisory: " + fmt(advisory.get(inv.id), 1) + "/10";
        } else if (!isJson && (ev?.error || child.review_error)) {
          cell += (cell ? "<br>" : "") + '<button type="button" class="btn-secondary btn-sm" data-review-child="' + i + '">Retry review</button>';
        }
        html += "<td>" + (cell || "—") + "</td>";
      }
      html += "</tr>";
    }
    html += "</tbody></table></div>";

    html += '<p class="batch-note">Average latency and total cost are supporting workload signals. ' +
      (isJson ? "JSON quality metrics are deterministic; unknown usage remains unknown." : "Advisory rubric: " + escape((batch.criteria || []).join(", ")) + ". Scores are advisory, not verified correctness. " + escape(judgeStatus)) + "</p>";

    html += '<details class="methodology-section"><summary>How scores are calculated</summary><div class="methodology-body">';
    if (isJson) {
      html += "<p><strong>Valid JSON</strong> — each response is strictly parsed as JSON. Markdown fences or extra prose cause a fail.</p>";
      html += "<p><strong>Schema compliance</strong> — valid JSON outputs are checked against the expected JSON schema (required fields, correct types). Rate = schema-valid outputs ÷ planned examples.</p>";
      html += "<p><strong>Field accuracy</strong> — micro-averaged across all examples: total correctly matched reference fields ÷ total expected reference fields. Invalid JSON counts all expected fields as unmatched.</p>";
      html += "<p><strong>Quality gate</strong> — the Decision tab requires at least " + policy.schema + "% schema compliance and " + policy.fields + "% field accuracy. Models below are excluded from recommendation.</p>";
    } else {
      html += "<p><strong>Advisory quality</strong> — an LLM judge (" + escape(judgeName) + ") scores each response on " + (batch.criteria || []).length + " criteria (1–10 each): " + escape((batch.criteria || []).join(", ")) + ". The quality score is the average of all criteria.</p>";
      html += "<p><strong>Quality gate</strong> — the Decision tab requires an average score of at least " + minReview + "/10. Models below are excluded.</p>";
    }
    html += "<p><strong>Common evidence</strong> — models are compared only on examples where all models have results (responses, evaluations, cost, or latency). This ensures fair comparison across the same workload.</p>";
    html += "<p><strong>Coverage threshold</strong> — at least " + Math.round(policy.coverage * 100) + "% of planned examples must have comparable evidence. Below this, the system abstains rather than recommending from too few data points.</p>";
    html += "<p><strong>Latency</strong> — mean total response time across common completed examples.</p>";
    html += "<p><strong>Cost</strong> — total inference cost (prompt + completion tokens × model price) across common examples. Judge costs are not included.</p>";
    html += "</div></details>";

    body.innerHTML = html;

    body.querySelectorAll("[data-review-child]").forEach((button) => {
      button.addEventListener("click", () => reviewOne(batch.children[Number(button.dataset.reviewChild)]));
    });

    if (isJson || judging || coordinator.active || batch.status === "cancelled") return;
    const pending = pendingReviews();
    if (!pending.length) return;
    const button = document.createElement("button");
    button.textContent = "Review remaining examples (" + pending.length + " runs, extra cost)";
    button.onclick = reviewBatch;
    body.append(button);
  }

  function pendingReviews() {
    const scores = advisoryScores(batch);
    return batch.children.filter(c => c.run?.invocations?.some(i => i.status === "completed" && !scores.has(i.id)));
  }

  async function reviewBatch() {
    if (judging) return;
    if (batch.priority === "compare") batch.priority = "quality";
    const pending = pendingReviews();
    judging = true;
    stopped = false;
    scope.disabled = true;
    refresh();
    try {
      let completed = 0;
      await concurrent(pending, reviewConcurrency, async child => {
        try {
          const response = await fetch("/api/runs/" + child.run_id + "/evaluate", {method:"POST"});
          if (!response.ok) throw Error("Review request failed");
          Object.assign(child.run, await response.json());
          delete child.review_error;
        } catch {
          child.review_error = "Review unavailable. Retry this example.";
        } finally {
          completed++;
          judgeStatus = "Reviewed " + completed + " of " + pending.length + " examples";
          render();
        }
      }, () => stopped);
      judgeStatus = stopped ? "Review stopped." : pendingReviews().length ? "Review incomplete. Retry in Evaluation." : "";
      if (!stopped) view = "decision";
    } finally { judging = false; scope.disabled = false; refresh(); render(); }
  }

  async function reviewOne(child) {
    if (judging || !child?.run_id) return;
    judging = true;
    scope.disabled = true;
    judgeStatus = "Retrying review for this example…";
    refresh();
    render();
    try {
      const response = await fetch("/api/runs/" + child.run_id + "/evaluate", {method:"POST"});
      if (!response.ok) throw Error("Review failed");
      Object.assign(child.run, await response.json());
      delete child.review_error;
      judgeStatus = "";
    } catch {
      judgeStatus = "Review failed. Retry this example.";
    } finally {
      judging = false;
      scope.disabled = false;
      refresh();
      render();
    }
  }

  function renderDecision(body, rows, json) {
    if (coordinator.active || judging || stopped) {
      body.textContent = stopped ? "Review stopped. Resume in Evaluation." : "Waiting for results…";
      return;
    }
    if (batch.priority === "compare") {
      body.textContent = "Choose a goal before comparing to get a recommendation.";
      return;
    }
    const priority = batch.priority;
    body.innerHTML = '<p><strong>' + goals[priority] + '</strong></p><div id="batch-decision"></div>';
    const result = decide(batch, priority, policy.schema, policy.fields, json ? null : minReview, null, rows);
    const finalWinners = result.winners;
    const winnerIds = new Set(finalWinners.map(w => w.model_id));
    {
      const winnerName = finalWinners.map(w => w.model_id).join(" / ") || "No recommendation";
      const primaryLabel = {quality: "quality score", latency: "average latency", cost: "total cost"}[priority] || priority;
      const evidence = rows[0] ? rows[0].common_quality + "/" + rows[0].planned + " shared examples" : "no examples";

      // --- Winner banner ---
      let html = '<div class="decision-banner">' +
        '<div class="decision-badge">' + (finalWinners.length ? "Recommended" : "No winner") + '</div>' +
        '<h3>' + escape(winnerName) + '</h3>';
      if (finalWinners.length === 1) {
        const w = finalWinners[0];
        html += '<div class="decision-stats">';
        if (json) {
          html += '<span class="decision-stat"><strong>' + fmt(w.comparable_field_percent, 1) + '%</strong> field accuracy</span>';
        } else {
          html += '<span class="decision-stat"><strong>' + fmt(w.comparable_advisory_mean, 1) + '/10</strong> quality</span>';
        }
        html += '<span class="decision-stat"><strong>' + (w.comparable_latency != null ? fmt(w.comparable_latency / 1000, 2) + 's' : '—') + '</strong> avg latency</span>';
        html += '<span class="decision-stat"><strong>' + (w.comparable_cost != null ? '$' + fmt(w.comparable_cost, 6) : '—') + '</strong> total cost</span>';
        html += '<span class="decision-stat"><strong>' + w.successful + '/' + w.planned + '</strong> responses</span>';
        html += '<span class="decision-stat"><strong>' + evidence + '</strong> evaluated</span>';
        html += '</div>';
      }
      if (finalWinners.length === 1) html += '<button class="banner-copy" data-copy-banner title="Copy model configuration">📋</button>';
      html += '</div>';

      // --- Comparison table ---
      html += '<h4 class="decision-section-title">Model comparison</h4>';
      html += '<p class="decision-evidence-note">Scores computed across ' + evidence + ' where all models have evaluation results.</p>';
      html += '<div class="table-wrap"><table class="metrics-table"><thead><tr><th>Model</th><th>Responses</th>';
      if (json) html += "<th>Schema %</th><th>Field accuracy</th>";
      else html += "<th>Quality</th>";
      html += "<th>Avg latency</th><th>Total cost</th><th></th></tr></thead><tbody>";
      for (const row of rows) {
        const isWinner = winnerIds.has(row.model_id);
        const isExcluded = result.excluded.some(e => e.model_id === row.model_id);
        const cls = isWinner ? ' class="decision-winner"' : isExcluded ? ' class="decision-excluded"' : '';
        html += "<tr" + cls + "><td>" + escape(row.model_id) + "</td>";
        html += "<td>" + row.successful + "/" + row.planned + "</td>";
        if (json) {
          html += "<td>" + fmt(row.schema_percent, 1) + "%</td>";
          html += "<td>" + fmt(row.comparable_field_percent, 1) + "%</td>";
        } else {
          html += "<td>" + (row.comparable_advisory_mean != null ? fmt(row.comparable_advisory_mean, 1) + "/10" : "—") + "</td>";
        }
        html += "<td>" + (row.comparable_latency != null ? fmt(row.comparable_latency / 1000, 2) + "s" : "—") + "</td>";
        html += "<td>" + (row.comparable_cost != null ? "$" + fmt(row.comparable_cost, 6) : "—") + "</td>";
        html += "<td>" + (isWinner ? '<span class="eval-pass">✓ Selected</span>' : isExcluded ? '<span class="eval-fail">✗ Excluded</span>' : "") + "</td></tr>";
      }
      html += "</tbody></table></div>";
      html += '<p class="decision-evidence-note">' + escape(qualityRule(json)) + '</p>';

      // --- Reasoning ---
      html += '<h4 class="decision-section-title">Reasoning</h4>';
      html += '<div class="decision-reasoning">';
      html += "<p>Ranked by <em>" + escape(primaryLabel) + "</em> across " + evidence + ".";
      if (result.tieBreakerUsed) html += " Tie-breaker: <em>" + escape(result.tieBreakerUsed) + "</em>.";
      html += "</p>";
      if (result.excluded.length) {
        html += "<p><strong>Excluded models:</strong></p><ul>";
        for (const e of result.excluded) html += "<li>" + escape(e.model_id) + " — " + escape(e.reason) + "</li>";
        html += "</ul>";
      }
      html += '<p class="decision-caveat">Based on this dataset evaluation only. Excludes judge calls, retries, and infrastructure costs.</p>';
      html += '</div>';

      body.querySelector("#batch-decision").innerHTML = html;
      if (finalWinners.length === 1) {
        const model = finalWinners[0].model_id;
        const invocation = batch.children[0].run?.invocations?.find(i => i.model_id === model);
        if (invocation?.upstream_model && invocation?.effective_params) {
          const copyBtn = body.querySelector("[data-copy-banner]");
          if (copyBtn) {
            copyBtn.onclick = async () => {
              try {
                await navigator.clipboard.writeText(JSON.stringify({ model: invocation.upstream_model, ...invocation.effective_params }, null, 2));
              } catch {}
            };
          }
        } else {
          const copyBtn = body.querySelector("[data-copy-banner]");
          if (copyBtn) copyBtn.remove();
        }
      }
    }
  }

  scope.onchange = refresh;
  document.addEventListener("change", refresh);
  document.getElementById("usecase-nav").addEventListener("click", refresh);
  start.onclick = async () => {
    if (coordinator.active || judging || isSingleRunning()) return;
    const draft = getDraft();
    if (!draft.dataset_id || !draft.examples.length) return;
    const { examples, ...request } = draft;
    scope.disabled = true; start.disabled = true;
    view = "responses"; judgeStatus = ""; stopped = false;
    const priority = goal.value;
    try {
      const completed = await coordinator.start(examples, request);
      completed.priority = priority;
      if (priority !== "compare" && ["completed","partial"].includes(completed.status)) {
        if (completed.usecase_id === "extract-json") { view = "decision"; render(); }
        else await reviewBatch();
      }
    }
    catch (error) { preview.textContent = error.message; }
    finally { scope.disabled = false; refresh(); }
  };
  cancel.onclick = () => {
    if (judging) { stopped = true; judgeStatus = "Stopping after active reviews finish…"; render(); return; }
    coordinator.cancel().catch(error => { preview.textContent = error.message; });
  };
  document.addEventListener("click", event => {
    if ((coordinator.active || judging || isSingleRunning()) && event.target.closest("#history-btn,#mobile-history-btn,#usecase-nav,#reset-btn,.source-button,.chip-remove,#judge-btn,.btn-retry")) {
      event.stopImmediatePropagation(); event.preventDefault();
    }
  }, true);
  window.addEventListener("beforeunload", event => { if (coordinator.active) { event.preventDefault(); event.returnValue = ""; } });
  refresh();
  return { refresh, reset() { batch = null; output.replaceChildren(); }, active: () => coordinator.active || judging, selected: () => scope.value === "all" };
}
