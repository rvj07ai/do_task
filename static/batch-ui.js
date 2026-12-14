import { BatchCoordinator, aggregate, advisoryScores, decide } from "./batch.js";
import { renderMarkdown } from "./vendor/sanitize.js";

const escape = value => String(value ?? "—").replace(/[&<>"']/g, c =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const fmt = (v, d = 2) => v == null ? "—" : Number(v).toFixed(d);

export const goals = {quality:"Best answer", latency:"Faster replies", cost:"Lower cost", compare:"Compare only"};
export const minReview = 7;
export const qualityRule = json => json
  ? "Ranks models using aggregate field accuracy; schema compliance is shown as supporting evidence."
  : "Requires an average AI review score of at least " + minReview + "/10. Scores are advisory.";

export function mountBatch({ getDraft, isSingleRunning }) {
  const goal = document.getElementById("goal");
  const tieBreaker = document.getElementById("tie-breaker");
  const reset = document.getElementById("reset-btn");
  let stopped = false;
  const scope = document.getElementById("batch-scope");
  const output = document.getElementById("batch-results");
  const preview = document.getElementById("batch-preview");
  const start = document.getElementById("batch-start");
  const cancel = document.getElementById("batch-cancel");
  const singleSections = ["responses-section","evaluation-section","decision-section"].map(id => document.getElementById(id));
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
    singleSections.forEach(s => { if (s) s.hidden = enabled; });
    output.hidden = !enabled;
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

    output.innerHTML = '<p role="status">' + (batch.status === "completed" ? "Dataset evaluation completed" : escape(batch.status)) + " · " + done + "/" + batch.children.length +
      " examples completed · " + batch.children.reduce((s,c) => s + (c.terminal || 0), 0) + "/" + batch.planned + ' model responses completed</p>' +
      '<p class="batch-dataset-note">Results from this dataset evaluation.</p>' +
      '<div class="tabs">' + ["responses","evaluation","decision"].map(tab =>
        '<button type="button" data-batch-tab="' + tab + '" class="tab-button ' + (view === tab ? "active" : "") + '">' +
        tab[0].toUpperCase() + tab.slice(1) + "</button>").join("") + '</div><div id="batch-body"></div>';
    output.querySelectorAll("[data-batch-tab]").forEach(btn => btn.onclick = () => { view = btn.dataset.batchTab; render(); });
    const body = output.querySelector("#batch-body");

    if (judgeStatus) output.querySelector('[role="status"]').textContent += " · " + judgeStatus;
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
          const text = (inv.output_text || "").slice(0, 300);
          const latency = inv.total_ms == null ? "n/a" : (Number(inv.total_ms) / 1000).toFixed(2) + "s";
          const cost = inv.cost_usd == null ? "cost n/a" : "$" + fmt(inv.cost_usd, 6);
          html += '<td class="response-cell"><div class="response-preview">' + renderMarkdown(text + (inv.output_text?.length > 300 ? "…" : "")) + '</div><div class="response-meta">' + latency + " · " + cost + "</div></td>";
        } else {
          html += '<td class="batch-status-' + inv.status + '">' + escape(inv.status) + (inv.error_category ? " (" + escape(inv.error_category) + ")" : "") + "</td>";
        }
      }
      html += "</tr>";
    }
    html += "</tbody></table></div>";
    html += '<p class="batch-note">Response previews truncated to 300 characters. Open individual runs from History for full output.</p>';
    body.innerHTML = html;
  }

  function renderEvaluationTable(body, rows, models, isJson, advisory) {
    let html = '<h3>Evaluation Summary (per model, averaged across all examples)</h3>';
    html += '<div class="table-wrap"><table class="metrics-table"><thead><tr><th>Model</th><th>Examples evaluated</th>';
    if (isJson) {
      html += "<th>Valid JSON</th><th>Schema valid</th><th>Schema %</th><th>Ref coverage</th><th>Fields matched</th><th>Fields expected</th><th>Field accuracy %</th>";
    }
    html += "<th>Average latency</th><th>Total cost</th>" + (isJson ? "" : "<th>Advisory evaluated</th><th>Advisory mean</th>") + "</tr></thead><tbody>";

    for (const row of rows) {
      html += "<tr><td>" + escape(row.model_id) + "</td><td>" + row.successful + "/" + row.planned + "</td>";
      if (isJson) {
        html += "<td>" + row.valid + "</td><td>" + row.schema + "</td><td>" + fmt(row.schema_percent, 1) + "%</td>";
        html += "<td>" + row.reference_coverage + "</td><td>" + row.matched + "</td><td>" + row.expected + "</td><td>" + fmt(row.field_percent, 1) + "%</td>";
      }
      html += "<td>" + (row.mean_latency == null ? "—" : fmt(row.mean_latency / 1000, 2) + "s") + "</td>";
      html += "<td>" + (row.known_cost == null ? "—" : "$" + fmt(row.known_cost, 6)) + "</td>";
      if (!isJson) html += "<td>" + row.advisory_evaluated + "/" + row.planned + "</td><td>" + fmt(row.advisory_mean, 2) + "/10</td>";
      html += "</tr>";
    }
    html += "</tbody></table></div>";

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
        } else if (!isJson && ev?.error) {
          cell += (cell ? "<br>" : "") + '<button type="button" class="btn-secondary btn-sm" data-review-child="' + i + '">Retry review</button>';
        }
        html += "<td>" + (cell || "—") + "</td>";
      }
      html += "</tr>";
    }
    html += "</tbody></table></div>";

    html += '<p class="batch-note">Average latency and total cost are supporting workload signals. ' +
      (isJson ? "JSON quality metrics are deterministic; unknown usage remains unknown." : "Advisory rubric: " + escape((batch.criteria || []).join(", ")) + ". Scores are advisory, not verified correctness. " + escape(judgeStatus)) + "</p>";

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
      for (const [index,child] of pending.entries()) {
        if (stopped) break;
        judgeStatus = "Reviewing example " + (index+1) + " of " + pending.length;
        render();
        try {
          const response = await fetch("/api/runs/" + child.run_id + "/evaluate", {method:"POST"});
          if (!response.ok) break;
          Object.assign(child.run, await response.json());
        } catch { break; }
      }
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
    body.innerHTML = '<p><strong>' + goals[priority] + '</strong> · ' + qualityRule(json) + '</p><div id="batch-decision"></div>';
    const result = decide(batch, priority, 0, 0, json ? null : minReview,
      tieBreaker.value === "none" ? null : tieBreaker.value);
    const finalWinners = result.winners;
    {
      body.querySelector("#batch-decision").innerHTML = "<h3>" + escape(finalWinners.map(w => w.model_id).join(" / ") || "No recommendation") +
        "</h3><p>" + escape(result.reason) + "</p><ul>" + result.excluded.map(e => "<li>" + escape(e.model_id + ": " + e.reason) + "</li>").join("") +
        "</ul>" + finalWinners.map(w => "<p>" + escape(w.model_id) + ": " + w.successful + "/" + w.planned + " successful; " +
        (json ? w.evaluated + "/" + w.planned + " evaluated" : "advisory " + fmt(w.advisory_mean) + "/10") + "; average latency " + (w.mean_latency == null ? "unknown" : fmt(w.mean_latency / 1000, 2) + "s") + "; total evaluation cost " + (w.known_cost == null ? "unknown" : "$" + fmt(w.known_cost, 6)) + "</p>").join("") +
        "<p>Preliminary evidence from this dataset evaluation only. Same token mix assumed; judge, unreported retries and infrastructure excluded.</p>";
      const metricName = priority === "quality" ? (json ? "field accuracy" : "advisory mean") : priority === "latency" ? "average latency" : "total cost";
      const formula = priority === "quality" ? (json ? "field accuracy = correct reference fields / expected fields × 100" : "quality = average comparable advisory criterion scores") : priority === "latency" ? "latency = average total latency across evaluated examples; lower is better" : "cost = sum of known request costs across the evaluated dataset; lower is better";
      const rows = aggregate(batch).map(row => "<tr><td>" + escape(row.model_id) + "</td><td>" + (row.field_percent == null ? "—" : fmt(row.field_percent) + "%") + "</td><td>" + (row.advisory_mean == null ? "—" : fmt(row.advisory_mean) + "/10") + "</td><td>" + (row.mean_latency == null ? "—" : fmt(row.mean_latency / 1000, 2) + "s") + "</td><td>" + (row.known_cost == null ? "—" : "$" + fmt(row.known_cost, 6)) + "</td></tr>").join("");
      body.querySelector("#batch-decision").insertAdjacentHTML("beforeend", "<details class='decision-evidence'><summary>How this verdict was calculated</summary><p><strong>Formula:</strong> " + escape(formula) + "</p><p><strong>Order:</strong> " + escape(priority) + (result.tieBreakerUsed ? " → " + escape(result.tieBreakerUsed) + " (tie-breaker used)" : "") + "</p><p><strong>Primary value:</strong> " + escape(metricName) + ". Aggregate quality metrics are used for ranking; only incomplete or failed coverage is excluded.</p><table><thead><tr><th>Model</th><th>Field accuracy</th><th>Advisory</th><th>Avg latency</th><th>Total cost</th></tr></thead><tbody>" + rows + "</tbody></table></details>");
      if (finalWinners.length === 1) {
        const model = finalWinners[0].model_id;
        const invocation = batch.children[0].run?.invocations?.find(i => i.model_id === model);
        if (invocation?.upstream_model && invocation?.effective_params) {
          const btn = document.createElement("button");
          btn.textContent = "Copy model configuration";
          btn.onclick = async () => {
            try {
              await navigator.clipboard.writeText(JSON.stringify({ model: invocation.upstream_model, ...invocation.effective_params }, null, 2));
              btn.textContent = "Copied";
            } catch { btn.textContent = "Clipboard unavailable"; }
          };
          body.querySelector("#batch-decision").append(btn);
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
    if (judging) { stopped = true; judgeStatus = "Stopping after this review…"; render(); return; }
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
