import { streamSSE } from "./stream.js";
import { mountBatch, goals, minReview, qualityRule } from "./batch-ui.js";
const goal = document.getElementById("goal");
const tieBreaker = document.getElementById("tie-breaker");
function syncTieBreaker() {
  const current = goal.value === "latency" ? "latency" : goal.value;
  const selected = tieBreaker.value;
  for (const option of tieBreaker.options) option.disabled = option.value === current;
  if (selected === current || !selected) {
    tieBreaker.value = ["quality", "latency", "cost"].find(value => value !== current) || "none";
  }
}
goal.addEventListener("change", syncTieBreaker);
syncTieBreaker();
let runGoal = "compare", runJson = false, pendingVoteReview = false;
let cancelled = false;
import { renderMarkdown } from "./vendor/sanitize.js";

const modelPicker = document.getElementById("model-picker");
const modelBox = document.getElementById("model-box");
const usecaseSelect = document.getElementById("preset-select");
const usecaseNav = document.getElementById("usecase-nav");
const workspaceLabel = document.getElementById("workspace-label");
const workspaceTitle = document.getElementById("workspace-title");
const workspaceDescription = document.getElementById("workspace-description");
const inputGuidance = document.getElementById("input-guidance");
const draftStatus = document.getElementById("draft-status");
const decisionContent = document.getElementById("decision-content");
const evaluationEmpty = document.getElementById("evaluation-empty");
const starterSourceBtn = document.getElementById("starter-source-btn");
const customSourceBtn = document.getElementById("custom-source-btn");
const datasetSourceBtn = document.getElementById("dataset-source-btn");
const exampleSelect = document.getElementById("example-select");
const exampleHint = document.getElementById("example-hint");
const promptInput = document.getElementById("prompt-input");
const systemInput = document.getElementById("system-input");
const paramTemperature = document.getElementById("param-temperature");
const paramTopP = document.getElementById("param-top-p");
const paramMaxTokens = document.getElementById("param-max-tokens");
const blindCheckbox = document.getElementById("blind-mode");
const sendBtn = document.getElementById("send-btn");
const cancelBtn = document.getElementById("cancel-btn");
const panelsGrid = document.getElementById("panels-grid");
const statusEl = document.getElementById("status");
const voteBar = document.getElementById("vote-bar");
const voteButtons = document.getElementById("vote-buttons");
const voteReason = document.getElementById("vote-reason");
const voteTie = document.getElementById("vote-tie");
const voteBad = document.getElementById("vote-bad");
const judgePanel = document.getElementById("judge-panel");
const judgeBtn = document.getElementById("judge-btn");
const judgeResults = document.getElementById("judge-results");
const judgeModelLabel = document.getElementById("judge-model-label");
const mainView = document.getElementById("main-view");
const resetBtn = document.getElementById("reset-btn");
const advancedControls = document.getElementById("advanced-controls");
const defaultTemperature = document.getElementById("default-temperature");
const defaultTopP = document.getElementById("default-top-p");
const defaultMaxTokens = document.getElementById("default-max-tokens");
const responsesSection = document.getElementById("responses-section");
const evaluationSection = document.getElementById("evaluation-section");
const decisionSection = document.getElementById("decision-section");

let models = [];
let usecases = [];
let selectedModelIds = [];
let currentRunId = null;
let panelMap = {};
let isBlind = false;
let selectedExampleId = null;
let activeTab = "responses";
let blindRevealed = false;
let selectedExample = null;
let inputSource = "starter";

async function loadConfig() {
  try {
    const res = await fetch("/api/config");
    const data = await res.json();
    models = data.models;
    usecases = data.usecases || [];
    judgeModelLabel.textContent = data.judge_model?.display_name || "configured judge";
    renderModels();
    renderUsecases();
  } catch (e) {
    statusEl.textContent = "Failed to load config: " + e.message;
  }
}

function renderModels() {
  selectedModelIds = [];
  const defaults = models.filter((m) => m.default).slice(0, 2);
  if (defaults.length < 2 && models.length >= 2) {
    while (defaults.length < 2) {
      const next = models.find((m) => !defaults.includes(m));
      if (next) defaults.push(next);
      else break;
    }
  }
  for (const dm of defaults) {
    selectedModelIds.push(dm.id);
  }
  refreshModelUI();
}

function refreshModelUI() {
  // Clear everything except the picker select (we'll re-append it)
  const chips = modelBox.querySelectorAll(".model-chip, .model-box-hint");
  chips.forEach((el) => el.remove());

  // Insert chips before the picker
  for (const mid of selectedModelIds) {
    const m = models.find((x) => x.id === mid);
    if (!m) continue;
    const chip = document.createElement("span");
    chip.className = "model-chip";
    const price = m.input_price_per_m != null ? ` $${m.input_price_per_m}/$${m.output_price_per_m}` : "";
    chip.innerHTML = `<span class="chip-name">${escapeHtml(m.display_name)}</span><span class="chip-price">${escapeHtml(price)}</span>`;
    const removeBtn = document.createElement("button");
    removeBtn.className = "chip-remove";
    removeBtn.textContent = "×";
    removeBtn.addEventListener("click", () => {
      selectedModelIds = selectedModelIds.filter((id) => id !== mid);
      refreshModelUI();
    });
    chip.appendChild(removeBtn);
    modelBox.insertBefore(chip, modelPicker);
  }

  // Rebuild picker options — only unselected models
  modelPicker.innerHTML = "";
  const placeholder = document.createElement("option");
  placeholder.value = "";
  if (selectedModelIds.length >= 4) {
    placeholder.textContent = "Max 4 reached";
    modelPicker.classList.add("hidden");
  } else {
    placeholder.textContent = "+ Add…";
    modelPicker.classList.remove("hidden");
  }
  modelPicker.appendChild(placeholder);

  for (const m of models) {
    if (selectedModelIds.includes(m.id)) continue;
    const opt = document.createElement("option");
    opt.value = m.id;
    const price = m.input_price_per_m != null ? ` — $${m.input_price_per_m}/$${m.output_price_per_m}` : "";
    opt.textContent = m.display_name + price;
    modelPicker.appendChild(opt);
  }
  modelPicker.disabled = selectedModelIds.length >= 4;
  batchControls.refresh();
}

function renderUsecases() {
  usecaseSelect.innerHTML = "";
  usecaseSelect.innerHTML = '<option value="">— None —</option>';
  usecaseNav.innerHTML = "";
  const navUsecases = usecases;
  for (const uc of navUsecases) {
    const opt = document.createElement("option");
    opt.value = uc.id;
    opt.textContent = uc.label;
    usecaseSelect.appendChild(opt);
    const button = document.createElement("button");
    button.type = "button";
    button.className = "usecase-link";
    button.dataset.usecase = uc.id;
    button.textContent = uc.label;
    usecaseNav.appendChild(button);
  }
  usecaseSelect.querySelectorAll('option[value=""]').forEach((option) => option.remove());
  const defaultUseCase = navUsecases.find((item) => item.id === "general") || navUsecases[0];
  if (defaultUseCase) {
    usecaseSelect.value = defaultUseCase.id;
    usecaseSelect.dispatchEvent(new Event("change"));
  }
}

function updateWorkspace(uc) {
  const label = uc ? uc.label : "General";
  workspaceLabel.textContent = label;
  workspaceTitle.textContent = uc?.description || "Evaluate models on your workload";
  workspaceDescription.textContent = "Compare outputs, evaluate quality, then decide.";
  inputGuidance.textContent = "Choose a starter example or switch to Custom input to write your own workload or choose from Platform dataset.";
  usecaseNav.querySelectorAll(".usecase-link").forEach((button) => button.classList.toggle("active", button.dataset.usecase === (uc ? uc.id : "")));
}

function resetActiveWorkspace() {
  batchControls.reset();
  panelsGrid.innerHTML = "";
  panelMap = {};
  currentRunId = null;
  runGoal = "compare";
  runJson = false;
  pendingVoteReview = false;
  cancelled = false;
  isBlind = false;
  blindRevealed = false;
  selectedExampleId = null;
  selectedExample = null;
  goal.value = "quality";
  tieBreaker.value = "cost";
  syncTieBreaker();
  blindCheckbox.checked = false;
  sendBtn.disabled = false;
  cancelBtn.classList.add("hidden");
  judgeBtn.disabled = false;
  judgeBtn.hidden = true;
  judgePanel.classList.add("hidden");
  judgeResults.innerHTML = "";
  evaluationEmpty.classList.remove("hidden");
  decisionContent.textContent = "Compare models to see a recommendation.";
  voteBar.classList.add("hidden");
  voteButtons.innerHTML = "";
  voteReason.value = "";
  statusEl.textContent = "";
  setBlindLock(false);
  responsesSection.open = false;
  evaluationSection.open = false;
  decisionSection.open = false;
  renderModels();
}

function renderExamples(uc) {
  exampleSelect.innerHTML = "";
  exampleSelect.innerHTML = '<option value="">— None —</option>';
  // Keep the single-example picker lightweight; dataset mode still uses the full fixture set.
  for (const example of ((uc && uc.examples) || []).slice(0, 3)) {
    const option = document.createElement("option");
    option.value = example.id;
    option.textContent = example.title;
    exampleSelect.appendChild(option);
  }
  exampleSelect.querySelectorAll('option[value=""]').forEach((option) => option.remove());
  selectedExampleId = null;
  exampleHint.textContent = "";
}

function renderExampleEvidence(example) {
  if (!example) {
    exampleHint.textContent = "";
    return;
  }
  exampleHint.textContent = "";
}

function updateParamDefaults(uc) {
  if (uc && uc.default_params) {
    const dp = uc.default_params;
    defaultTemperature.textContent = dp.temperature != null ? `(default: ${dp.temperature})` : "";
    defaultTopP.textContent = dp.top_p != null ? `(default: ${dp.top_p})` : "";
    defaultMaxTokens.textContent = dp.max_tokens != null ? `(default: ${dp.max_tokens})` : "";
  } else {
    defaultTemperature.textContent = "";
    defaultTopP.textContent = "";
    defaultMaxTokens.textContent = "";
  }
}

usecaseSelect.addEventListener("change", () => {
  resetActiveWorkspace();
  const id = usecaseSelect.value;
  if (!id) {
    systemInput.value = "";
    paramTemperature.value = "";
    paramTopP.value = "";
    paramMaxTokens.value = "";
    updateParamDefaults(null);
    updateWorkspace(null);
    renderExamples(null);
    datasetSourceBtn.classList.add("hidden");
    starterSourceBtn.classList.add("hidden");
    switchInputSource("custom");
    promptInput.placeholder = "Describe the workload or paste the source you want to compare.";
    return;
  }
  const uc = usecases.find((u) => u.id === id);
  if (!uc) {
    updateWorkspace(null);
    renderExamples(null);
    return;
  }
  updateWorkspace(uc);
  renderExamples(uc);
  const hasExamples = uc.examples && uc.examples.length > 0;
  datasetSourceBtn.classList.toggle("hidden", !hasExamples);
  starterSourceBtn.classList.toggle("hidden", !hasExamples);
  if (hasExamples) {
    switchInputSource("starter");
  } else {
    switchInputSource("custom");
    if (uc.sample_prompt) promptInput.value = uc.sample_prompt;
  }
  promptInput.placeholder = "Describe the workload or paste the source you want to compare.";
  systemInput.value = uc.system_prompt || "";
  paramTemperature.value = uc.default_params?.temperature ?? "";
  paramTopP.value = uc.default_params?.top_p ?? "";
  paramMaxTokens.value = uc.default_params?.max_tokens ?? "";
  updateParamDefaults(uc);
});

usecaseNav.addEventListener("click", (event) => {
  const button = event.target.closest("[data-usecase]");
  if (!button) return;
  showMainView();
  usecaseSelect.value = button.dataset.usecase;
  usecaseSelect.dispatchEvent(new Event("change"));
});

function switchInputSource(source) {
  inputSource = source;
  starterSourceBtn.classList.toggle("active", source === "starter");
  customSourceBtn.classList.toggle("active", source === "custom");
  datasetSourceBtn.classList.toggle("active", source === "dataset");

  const exampleField = document.getElementById("example-field");
  const batchScope = document.getElementById("batch-scope");

  if (source === "starter") {
    exampleField.classList.remove("hidden");
    promptInput.readOnly = true;
    promptInput.classList.add("readonly");
    if (!exampleSelect.value) exampleSelect.selectedIndex = 0;
    exampleSelect.dispatchEvent(new Event("change"));
    batchScope.value = "single";
    batchScope.dispatchEvent(new Event("change"));
  } else if (source === "custom") {
    exampleField.classList.add("hidden");
    selectedExampleId = null;
    selectedExample = null;
    exampleSelect.value = "";
    exampleHint.textContent = "";
    promptInput.readOnly = false;
    promptInput.classList.remove("readonly");
    promptInput.value = "";
    batchScope.value = "single";
    batchScope.dispatchEvent(new Event("change"));
  } else if (source === "dataset") {
    exampleField.classList.add("hidden");
    selectedExampleId = null;
    selectedExample = null;
    exampleSelect.value = "";
    const usecase = usecases.find((item) => item.id === usecaseSelect.value);
    promptInput.readOnly = true;
    promptInput.classList.add("readonly");
    promptInput.value = `Evaluate all platform examples for ${usecase?.label || "this use case"}.`;
    promptInput.placeholder = "Dataset mode — all platform examples will be evaluated.";
    batchScope.value = "all";
    batchScope.dispatchEvent(new Event("change"));
  }
}

starterSourceBtn.addEventListener("click", () => switchInputSource("starter"));
customSourceBtn.addEventListener("click", () => switchInputSource("custom"));
datasetSourceBtn.addEventListener("click", () => switchInputSource("dataset"));

function selectTab(tab) {
  if (isBlind && !blindRevealed && tab !== "responses") {
    statusEl.textContent = "Vote or reveal before viewing evaluation or decision evidence.";
    tab = "responses";
  }
  activeTab = tab;
  const sectionMap = { responses: responsesSection, evaluation: evaluationSection, decision: decisionSection };
  const target = sectionMap[tab];
  if (target) target.open = true;
  if (tab === "evaluation" && currentRunId && !sendBtn.disabled && !judgeBtn.disabled) loadStoredEvaluation();
}

async function loadStoredEvaluation() {
  const id = currentRunId;
  try {
    const response = await fetch(`/api/runs/${currentRunId}`);
    const run = await response.json();
    if (id !== currentRunId || !response.ok || !run.evaluations || judgeBtn.disabled) return;
    evaluationEmpty.classList.add("hidden");
    judgePanel.classList.remove("hidden");
    judgeResults.innerHTML = evaluationMetricsTable(run.evaluations);
  } catch (error) {
    judgeResults.innerHTML = `<div class="error">Evaluation could not be loaded: ${escapeHtml(error.message)}</div>`;
  }
}

// Open evaluation section triggers loadStoredEvaluation (same logic as old tab click)
evaluationSection.addEventListener("toggle", () => {
  if (evaluationSection.open && currentRunId && !sendBtn.disabled && !judgeBtn.disabled) loadStoredEvaluation();
});

exampleSelect.addEventListener("change", () => {
  const uc = usecases.find((item) => item.id === usecaseSelect.value);
  const example = uc && uc.examples ? uc.examples.find((item) => item.id === exampleSelect.value) : null;
  if (!example) {
    selectedExampleId = null;
    promptInput.readOnly = false;
    promptInput.classList.remove("readonly");
    return;
  }
  promptInput.value = example.prompt;
  selectedExampleId = example.id;
  promptInput.readOnly = true;
  promptInput.classList.add("readonly");
  renderExampleEvidence(example);
});

modelPicker.addEventListener("change", () => {
  const id = modelPicker.value;
  if (!id) return;
  if (selectedModelIds.length >= 4) return;
  if (!selectedModelIds.includes(id)) {
    selectedModelIds.push(id);
    refreshModelUI();
  }
  modelPicker.value = "";
});

function getSelectedModelIds() {
  return [...selectedModelIds];
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function createPanel(modelId, invocationId, ignoredParams) {
  const model = models.find((m) => m.id === modelId);
  let displayName;
  if (isBlind || !modelId) {
    const idx = Object.keys(panelMap).length + 1;
    displayName = `Model ${idx}`;
  } else {
    displayName = model ? model.display_name : modelId;
  }

  const panel = document.createElement("div");
  panel.className = "panel";
  panel.id = `panel-${invocationId}`;
  panel.dataset.modelId = modelId || "";

  const header = document.createElement("div");
  header.className = "panel-header";
  const nameSpan = document.createElement("span");
  nameSpan.className = "panel-name";
  nameSpan.textContent = displayName;
  const statusBadge = document.createElement("span");
  statusBadge.className = "panel-status waiting";
  statusBadge.textContent = "waiting";
  header.appendChild(nameSpan);
  header.appendChild(statusBadge);

  if (ignoredParams && ignoredParams.length > 0) {
    const ignored = document.createElement("span");
    ignored.className = "ignored-params";
    ignored.textContent = "ignored: " + ignoredParams.join(", ");
    header.appendChild(ignored);
  }

  const body = document.createElement("div");
  body.className = "panel-body";

  const metrics = document.createElement("div");
  metrics.className = "panel-metrics";
  metrics.classList.toggle("hidden", isBlind && !blindRevealed);

  panel.appendChild(header);
  panel.appendChild(body);
  panel.appendChild(metrics);
  panelsGrid.appendChild(panel);

  panelMap[invocationId] = { panel, body, metrics, statusBadge, modelId, invocationId, rawText: "" };
}

function setStatus(invocationId, status) {
  const p = panelMap[invocationId];
  if (!p) return;
  p.statusBadge.className = `panel-status ${status}`;
  p.statusBadge.textContent = status;
}

function friendlyFailure(category, message = "") {
  if (category === "auth" || /subscription tier|not authorized|forbidden/i.test(message)) {
    return "This model is unavailable for the current account or access tier.";
  }
  if (category === "invalid_param" || /model not found|does not exist/i.test(message)) {
    return "This model is unavailable on the configured inference endpoint.";
  }
  if (category === "rate_limited") return "This model is temporarily rate limited. Please retry later.";
  if (category === "context_too_long") return "This prompt is too long for this model.";
  if (category === "timeout") return "The model timed out before completing a response.";
  if (category === "cancelled") return "The model response was cancelled.";
  return "The model did not return a complete response. You can retry this model.";
}

function formatCost(cost) {
  if (cost == null) return "n/a";
  if (cost === 0) return "$0.00";
  if (cost < 0.0001) return `$${cost.toExponential(2)}`;
  if (cost < 1) return `$${cost.toFixed(6).replace(/0+$/, "").replace(/\.$/, ".00")}`;
  return `$${cost.toFixed(4)}`;
}

function formatMetrics(data) {
  const parts = [];
  parts.push(`<div class="metric"><span class="metric-label">Latency</span><span class="metric-value">${data.total_ms == null ? "n/a" : `${(Number(data.total_ms) / 1000).toFixed(2)}s`}</span></div>`);
  if (data.cost_usd != null) {
    parts.push(`<div class="metric"><span class="metric-label">Cost</span><span class="metric-value">${formatCost(data.cost_usd)}</span></div>`);
  } else {
    parts.push(`<div class="metric"><span class="metric-label">Cost</span><span class="metric-value">price n/a</span></div>`);
  }
  return parts.join("");
}

function evaluationMetricsTable(evaluations) {
  const rows = Object.values(panelMap).filter((panel) => panel.lastMetrics);
  const errors = evaluations.filter((ev) => ev.error).map((ev) =>
    `<li>${escapeHtml(ev.model_id || "Model")}: ${escapeHtml(ev.error)}</li>`).join("");
  const errorSummary = errors ? `<div class="error evaluation-errors"><strong>Evaluation issues</strong><ul>${errors}</ul></div>` : "";
  if (!rows.length) return errorSummary;
  const headings = rows.map((panel) => escapeHtml(panel.panel.querySelector(".panel-name")?.textContent || "Model"));
  const cells = (getValue, format) => rows.map((panel) => {
    const value = getValue(panel);
    return `<td>${value == null ? "Unknown" : format(value)}</td>`;
  }).join("");
  const scoreKeys = [...new Set(evaluations.flatMap((ev) => Object.keys(ev.scores || {})))];
  const formatScore = (key, value) => {
    if (runJson) {
      if (key === "json_parse") return value === 1 ? "Pass" : "Fail";
      if (key === "schema_valid") return value === 1 ? "Pass" : "Fail";
      if (key === "reference_field_accuracy_percent") return `${escapeHtml(String(value))}%`;
      if (key === "reference_fields_correct") return escapeHtml(String(value));
    }
    return `${escapeHtml(String(value))}/10`;
  };
  let html = `<div class="table-wrap"><table class="metrics-table"><thead><tr><th>Metric</th>${headings.map((heading) => `<th>${heading}</th>`).join("")}</tr></thead><tbody>`;
  for (const key of scoreKeys) {
    const labels = { json_parse: "Valid JSON", schema_valid: "Schema compliance", reference_fields_correct: "Correct fields", reference_field_accuracy_percent: "Field accuracy" };
    html += `<tr><th>${escapeHtml(labels[key] || key.replace(/_/g, " "))}</th>${cells((panel) => evaluations.find((ev) => ev.invocation_id === panel.invocationId)?.scores?.[key], (value) => formatScore(key, value))}</tr>`;
  }
  html += `<tr><th>Total latency</th>${cells((panel) => panel.lastMetrics.total_ms, (value) => `${(Number(value) / 1000).toFixed(2)}s`)}</tr>`;
  html += `<tr><th>Cost</th>${cells((panel) => panel.lastMetrics.cost_usd, (value) => formatCost(Number(value)))}</tr>`;
  if (runJson && !scoreKeys.length) {
    html += `<tr><td colspan="${headings.length + 1}" class="field-help">Deterministic JSON quality checks are unavailable for custom input without a reference schema. Latency and cost are still shown.</td></tr>`;
  }
  return html + `</tbody></table></div>` + errorSummary + `<p class="field-help">Single-example values are direct measurements from this run. The Decision tab may average the quality criteria only to rank the models.</p>`;
}

async function runDecision(open = true) {
  const id = currentRunId;
  const priority = runGoal === "compare" ? "quality" : runGoal;
  decisionContent.textContent = "Checking the results…";
  try {
    const response = await fetch(`/api/runs/${id}/decision`, {
      method: "POST", headers: {"Content-Type":"application/json"},
      body: JSON.stringify({priority: priority === "latency" ? "speed" : priority,
        tie_breakers: tieBreaker.value === "none" ? [] : [tieBreaker.value === "latency" ? "speed" : tieBreaker.value],
        require_schema_pass: runJson, minimum_score: runJson ? 9 : minReview, monthly_volume: 100000})
    });
    const data = await response.json();
    if (id !== currentRunId) return;
    if (!response.ok) throw Error(data.error || "Decision unavailable");
    const winner = data.recommendation;
    const name = models.find(m => m.id === winner)?.display_name || winner;
    const excluded = (data.excluded || []).map(item =>
      `<li>${escapeHtml(item.model_id)} — ${escapeHtml(item.reason)}</li>`).join("");
    decisionContent.innerHTML = `<div class="decision-card"><p><strong>${goals[priority]}</strong> · ${qualityRule(runJson)}</p>
      <h3>${escapeHtml(name || "No recommendation")}</h3><p>${escapeHtml(data.reason)}</p>
      <ul>${excluded}</ul></div>`;
    const basis = data.decision_basis;
    if (basis) {
      const inputRows = (basis.inputs || []).map(input => `<tr><td>${escapeHtml(input.model_id || "")}</td><td>${input.quality_score == null ? "—" : Number(input.quality_score).toFixed(2) + "/10"}</td><td>${input.latency_ms == null ? "—" : (Number(input.latency_ms) / 1000).toFixed(2) + "s"}</td><td>${input.cost_usd == null ? "—" : formatCost(Number(input.cost_usd))}</td><td>${input.schema_valid == null ? "—" : (input.schema_valid ? "Pass" : "Fail")}</td><td>${input.field_accuracy_percent == null ? "—" : Number(input.field_accuracy_percent).toFixed(0) + "%"}</td></tr>`).join("");
      decisionContent.insertAdjacentHTML("beforeend", `<details class="decision-evidence"><summary>How this verdict was calculated</summary><p><strong>Formula:</strong> ${escapeHtml(basis.formula)}</p><p><strong>Order:</strong> ${escapeHtml(basis.primary)}${basis.tie_breakers?.length ? " → " + escapeHtml(basis.tie_breakers.join(" → ")) : ""}${basis.tie_breaker_used ? " (tie-breaker used: " + escapeHtml(basis.tie_breaker_used) + ")" : ""}</p><p><strong>Constraints:</strong> schema pass required: ${basis.constraints.schema_pass_required ? "yes" : "no"}; minimum quality: ${basis.constraints.minimum_quality_score == null ? "none" : basis.constraints.minimum_quality_score + "/10"}</p><table><thead><tr><th>Model</th><th>Quality</th><th>Latency</th><th>Cost</th><th>Schema</th><th>Field accuracy</th></tr></thead><tbody>${inputRows}</tbody></table></details>`);
    }
    if (winner && data.projected_cost_usd != null) {
      decisionContent.insertAdjacentHTML("beforeend", `<p>Estimated monthly cost for 100,000 similar requests: ${formatCost(data.projected_cost_usd)}. Excludes reviews and retries.</p>`);
    }
    if (winner && data.integration) {
      const copy = document.createElement("button");
      copy.textContent = "Copy model configuration";
      copy.onclick = async () => {
        try { await navigator.clipboard.writeText(JSON.stringify(data.integration, null, 2)); copy.textContent = "Copied"; }
        catch { copy.textContent = "Clipboard unavailable"; }
      };
      decisionContent.append(copy);
    }
    if (open) selectTab("decision");
  } catch (error) {
    if (id === currentRunId) statusEl.textContent = decisionContent.textContent = error.message;
  }
}

async function finishComparison() {
  pendingVoteReview = false;
  judgeBtn.hidden = runJson;
  if (runGoal === "compare") {
    showJudgePanel();
    decisionContent.textContent = "Choose a goal before comparing to get a recommendation.";
    return;
  }
  if (runJson) {
    await loadStoredEvaluation();
    await runDecision();
  } else await askJudge();
}

function showJudgePanel() {
  evaluationEmpty.classList.add("hidden");
  judgePanel.classList.remove("hidden");
  judgeResults.innerHTML = "";
  if (currentRunId) loadStoredEvaluation();
}

function showVoteBar() {
  voteButtons.innerHTML = "";
  for (const [invId, p] of Object.entries(panelMap)) {
    const btn = document.createElement("button");
    btn.className = "btn-vote";
    const nameEl = p.panel.querySelector(".panel-name");
    btn.textContent = nameEl ? nameEl.textContent : invId;
    btn.addEventListener("click", () => submitVote("winner", invId));
    voteButtons.appendChild(btn);
  }
  voteBar.classList.remove("hidden");
  setBlindLock(isBlind && !blindRevealed);
}

function setBlindLock(locked) {
  evaluationSection.classList.toggle("section-locked", locked);
  decisionSection.classList.toggle("section-locked", locked);
  document.querySelectorAll(".panel-metrics").forEach((el) => {
    el.classList.toggle("hidden", locked);
  });
  if (locked) {
    judgePanel.classList.add("hidden");
    evaluationSection.open = false;
    decisionSection.open = false;
  }
}

function revealModelNames() {
  for (const [invId, p] of Object.entries(panelMap)) {
    if (p.modelId) {
      const model = models.find((m) => m.id === p.modelId);
      const nameEl = p.panel.querySelector(".panel-name");
      if (nameEl && model) nameEl.textContent = model.display_name;
    }
  }
}

async function submitVote(outcome, winnerInvId) {
  if (!currentRunId) return;
  const reason = voteReason.value.trim() || null;
  try {
    const res = await fetch(`/api/runs/${currentRunId}/vote`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        outcome,
        winner_invocation_id: winnerInvId || null,
        reason,
      }),
    });
    const data = await res.json();
    if (res.ok) {
      let voteLabel = outcome;
      if (outcome === "winner" && winnerInvId) {
        const p = panelMap[winnerInvId];
        const model = p?.modelId ? models.find((m) => m.id === p.modelId) : null;
        voteLabel = model ? model.display_name : (p?.panel.querySelector(".panel-name")?.textContent || winnerInvId);
      }
      voteButtons.innerHTML = `<span class="vote-confirmation">Voted: <strong>${escapeHtml(voteLabel)}</strong>${reason ? " — " + escapeHtml(reason) : ""}</span>`;
      voteReason.classList.add("hidden");
      voteTie.classList.add("hidden");
      voteBad.classList.add("hidden");
      if (isBlind) {
        revealModelNames();
        blindRevealed = true;
        setBlindLock(false);
        const winnerP = winnerInvId ? panelMap[winnerInvId] : null;
        if (winnerP?.modelId) {
          const m = models.find((x) => x.id === winnerP.modelId);
          if (m) voteButtons.innerHTML = `<span class="vote-confirmation">Voted: <strong>${escapeHtml(m.display_name)}</strong>${reason ? " — " + escapeHtml(reason) : ""}</span>`;
        }
      }
      statusEl.textContent = "Vote recorded!";
      if (pendingVoteReview) await finishComparison();
    } else {
      statusEl.textContent = "Vote failed: " + (data.error || "unknown");
    }
  } catch (e) {
    statusEl.textContent = "Vote error: " + e.message;
  }
}

async function askJudge() {
  if (!currentRunId || judgeBtn.disabled || (isBlind && !blindRevealed)) return;
  const id = currentRunId;
  judgeBtn.disabled = true;
  batchControls.refresh();
  judgePanel.classList.remove("hidden");
  evaluationEmpty.classList.add("hidden");
  statusEl.textContent = judgeResults.textContent = "Reviewing responses…";
  try {
    const response = await fetch(`/api/runs/${id}/evaluate`, {method:"POST"});
    const data = await response.json();
    if (id !== currentRunId) return;
    if (!response.ok) throw Error(data.error || "Review unavailable");
    const evaluations = data.evaluations || [];
    judgeResults.innerHTML = evaluationMetricsTable(evaluations);
    const incomplete = !evaluations.length || evaluations.some(ev => ev.error);
    judgeBtn.hidden = !incomplete;
    statusEl.textContent = incomplete ? "Some reviews failed. Retry in Evaluation." : "";
    await runDecision();
  } catch (error) {
    if (id !== currentRunId) return;
    judgeBtn.hidden = false;
    statusEl.textContent = "Review failed. Retry in Evaluation.";
    judgeResults.textContent = error.message;
    decisionContent.textContent = "No recommendation. Retry the review in Evaluation.";
  } finally { judgeBtn.disabled = false; batchControls.refresh(); }
}

function getParams() {
  const params = {};
  const t = parseFloat(paramTemperature.value);
  if (!isNaN(t)) params.temperature = t;
  const p = parseFloat(paramTopP.value);
  if (!isNaN(p)) params.top_p = p;
  const m = parseInt(paramMaxTokens.value, 10);
  if (!isNaN(m)) params.max_tokens = m;
  return params;
}

async function sendComparison() {
  if (batchControls.active() || batchControls.selected() || sendBtn.disabled || judgeBtn.disabled) return;
  const modelIds = getSelectedModelIds();
  if (modelIds.length < 2) {
    statusEl.textContent = "Select at least 2 models to compare.";
    return;
  }
  const prompt = promptInput.value.trim();
  if (!prompt) {
    statusEl.textContent = "Enter a prompt.";
    return;
  }

  const systemPrompt = systemInput.value.trim() || null;
  const params = getParams();
  isBlind = blindCheckbox.checked;
  blindRevealed = false;
  setBlindLock(isBlind);

  runGoal = goal.value;
  cancelled = false;
  judgeBtn.hidden = true;
  runJson = usecaseSelect.value === "extract-json";
  pendingVoteReview = false;
  let finished = false;
  selectTab("responses");
  sendBtn.disabled = true;
  batchControls.refresh();
  cancelBtn.classList.remove("hidden");
  panelsGrid.innerHTML = "";
  voteBar.classList.add("hidden");
  voteReason.classList.remove("hidden");
  voteTie.classList.remove("hidden");
  voteBad.classList.remove("hidden");
  judgePanel.classList.add("hidden");
  judgeResults.innerHTML = "";
  evaluationEmpty.classList.remove("hidden");
  decisionContent.textContent = "Waiting for results…";
  panelMap = {};
  currentRunId = null;
  responsesSection.open = true;

  const reqBody = {
    model_ids: modelIds,
    prompt,
    system_prompt: systemPrompt,
    blind: isBlind,
    usecase_id: usecaseSelect.value || null,
    dataset_id: (usecases.find((item) => item.id === usecaseSelect.value) || {}).dataset_id || null,
    example_id: selectedExampleId,
    ...params,
  };

  try {
    await streamSSE(
      "/api/runs",
      reqBody,
      (eventType, data) => {
        if (eventType === "comparison.started") {
          currentRunId = data.run_id;
        } else if (eventType === "invocation.started") {
          createPanel(data.model_id, data.invocation_id, data.ignored_params);
          setStatus(data.invocation_id, "streaming");
        } else if (eventType === "invocation.delta") {
          const p = panelMap[data.invocation_id];
          if (p) {
            p.rawText += data.text;
            p.body.innerHTML = renderMarkdown(p.rawText);
          }
        } else if (eventType === "invocation.completed") {
          setStatus(data.invocation_id, "done");
          const p = panelMap[data.invocation_id];
          if (p) {
            p.lastMetrics = data;
            p.body.innerHTML = renderMarkdown(p.rawText);
            p.metrics.innerHTML = formatMetrics(data);
          }
        } else if (eventType === "invocation.failed") {
          setStatus(data.invocation_id, "failed");
          const p = panelMap[data.invocation_id];
          if (p) {
            p.body.innerHTML += `<div class="error">[${escapeHtml(data.category)}] ${escapeHtml(data.message)}</div>`;
            if (data.retryable) {
              const btn = document.createElement("button");
              btn.className = "btn-retry";
              btn.textContent = "Retry";
              btn.addEventListener("click", () => retryInvocation(data.invocation_id));
              p.body.appendChild(btn);
            }
          }
        } else if (eventType === "comparison.completed") {
          statusEl.textContent = `Finished (${data.status})`;
          if (data.status === "completed" || data.status === "partial") {
            finished = true;
            showVoteBar();
          }
        }
      }
    );
    cancelBtn.classList.add("hidden");
    if (cancelled) {
      decisionContent.textContent = "Comparison cancelled.";
    } else if (finished && isBlind && !blindRevealed) {
      pendingVoteReview = true;
      statusEl.textContent = "Vote to reveal the results.";
    } else if (finished) await finishComparison();
  } catch (e) {
    statusEl.textContent = "Error: " + e.message;
  } finally {
    sendBtn.disabled = false;
    cancelBtn.classList.add("hidden");
    batchControls.refresh();
  }
}

async function cancelRun() {
  cancelled = true;
  if (!currentRunId) return;
  try {
    await fetch(`/api/runs/${currentRunId}/cancel`, { method: "POST" });
  } catch (e) {
    statusEl.textContent = "Cancel failed: " + e.message;
  }
}

async function retryInvocation(invocationId) {
  const p = panelMap[invocationId];
  if (!p) return;

  p.body.innerHTML = "";
  p.rawText = "";
  p.metrics.innerHTML = "";
  setStatus(invocationId, "streaming");

  try {
    await streamSSE(
      `/api/invocations/${invocationId}/retry`,
      {},
      (eventType, data) => {
        if (eventType === "invocation.started") {
          setStatus(data.invocation_id, "streaming");
        } else if (eventType === "invocation.delta") {
          p.rawText += data.text;
          p.body.innerHTML = renderMarkdown(p.rawText);
        } else if (eventType === "invocation.completed") {
          setStatus(data.invocation_id, "done");
          p.lastMetrics = data;
          p.body.innerHTML = renderMarkdown(p.rawText);
          p.metrics.innerHTML = formatMetrics(data);
        } else if (eventType === "invocation.failed") {
          setStatus(data.invocation_id, "failed");
          p.body.innerHTML += `<div class="error">${escapeHtml(friendlyFailure(data.category, data.message))}</div>`;
        }
      }
    );
  } catch (e) {
    setStatus(invocationId, "failed");
    p.body.innerHTML += `<div class="error">${escapeHtml(friendlyFailure("unknown", e.message))}</div>`;
  }
}

function resetForm() {
  if (sendBtn.disabled || batchControls.active()) return;
  const currentUseCaseId = usecaseSelect.value;
  batchControls.reset();
  resetActiveWorkspace();
  pendingVoteReview = false;
  voteReason.value = "";
  evaluationEmpty.classList.remove("hidden");
  setBlindLock(false);
  systemInput.value = "";
  paramTemperature.value = "";
  paramTopP.value = "";
  paramMaxTokens.value = "";
  blindCheckbox.checked = false;
  const currentUseCase = usecases.find((item) => item.id === currentUseCaseId) || usecases[0];
  if (currentUseCase) {
    usecaseSelect.value = currentUseCase.id;
    usecaseSelect.dispatchEvent(new Event("change"));
  }

  panelsGrid.innerHTML = "";
  decisionContent.textContent = "Compare models to see a recommendation.";
  responsesSection.open = false;
  evaluationSection.open = false;
  decisionSection.open = false;
  panelMap = {};
  currentRunId = null;
  isBlind = false;
  blindRevealed = false;
  voteBar.classList.add("hidden");
  judgePanel.classList.add("hidden");
  judgeResults.innerHTML = "";
  statusEl.textContent = "";

  if (currentUseCase) promptInput.focus();
}

// --- History ---

async function loadHistory() {
  try {
    const res = await fetch("/api/runs?limit=10");
    const data = await res.json();
    renderHistoryNav(data.runs || []);
  } catch (e) {
    historyNav.innerHTML = `<span class="history-empty">History unavailable</span>`;
  }
}

function renderHistoryNav(runs) {
  historyNav.innerHTML = "";
  const recent = runs.slice(0, 10);
  if (!recent.length) {
    historyNav.innerHTML = '<span class="history-empty">No runs yet</span>';
    return;
  }
  for (const run of recent) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "history-run-link";
    button.dataset.runId = run.id;
    button.innerHTML = `<span>${escapeHtml(run.dataset_id ? "Dataset evaluation" : (run.prompt || "Untitled run").slice(0, 34))}</span><small>${escapeHtml(run.id.slice(0, 8))} · ${escapeHtml(run.status)}</small>`;
    historyNav.appendChild(button);
  }
}

async function viewRun(runId) {
  try {
    const res = await fetch(`/api/runs/${runId}`);
    const run = await res.json();
    if (res.status === 404) {
      statusEl.textContent = "Run not found";
      return;
    }
    showMainView();
    if (run.usecase_id && usecases.some((item) => item.id === run.usecase_id)) {
      usecaseSelect.value = run.usecase_id;
      usecaseSelect.dispatchEvent(new Event("change"));
      if (run.dataset_id && run.example_id) {
        switchInputSource("starter");
        exampleSelect.value = run.example_id;
        exampleSelect.dispatchEvent(new Event("change"));
      } else if (run.dataset_id) {
        switchInputSource("dataset");
      } else {
        switchInputSource("custom");
      }
      promptInput.value = run.prompt || promptInput.value;
    }
    panelsGrid.innerHTML = "";
    panelMap = {};
    isBlind = run.blind || false;
    blindRevealed = Boolean(run.vote);
    setBlindLock(isBlind && !blindRevealed);
    currentRunId = run.id;
    runJson = run.usecase_id === "extract-json";
    runGoal = "compare";
    pendingVoteReview = false;
    judgeBtn.hidden = runJson;
    decisionContent.textContent = "Review the comparison in Evaluation.";
    voteBar.classList.add("hidden");
    judgePanel.classList.add("hidden");
    judgeResults.innerHTML = "";

    for (const inv of run.invocations || []) {
      createPanel(inv.model_id, inv.id, []);
      const p = panelMap[inv.id];
      if (p && inv.output_text) {
        p.rawText = inv.output_text;
        p.body.innerHTML = renderMarkdown(inv.output_text);
      }
      setStatus(inv.id, inv.status || "done");
      if (p && inv.status === "failed") {
        p.body.innerHTML = `<div class="error">${escapeHtml(friendlyFailure(inv.error_category, inv.error_message))}</div>`;
      }
      if (p && (inv.total_ms != null || inv.cost_usd != null)) {
        p.lastMetrics = inv;
        p.metrics.innerHTML = formatMetrics(inv);
      }
    }
    statusEl.textContent = `Viewing run (${run.status})`;
    resetBtn.classList.remove("hidden");

    if (run.status === "completed" || run.status === "partial") {
      if (!run.vote) showVoteBar();
      if (run.evaluations?.length && (!isBlind || blindRevealed)) await runDecision(false);
    }

    if (run.evaluations) {
      judgePanel.classList.remove("hidden");
      evaluationEmpty.classList.add("hidden");
      judgeResults.innerHTML = evaluationMetricsTable(run.evaluations);
    }
  } catch (e) {
    statusEl.textContent = "Error loading run: " + e.message;
  }
}

async function rerunFromHistory(runId) {
  try {
    const res = await fetch(`/api/runs/${runId}`);
    const run = await res.json();
    if (res.status === 404) return;
    showMainView();

    if (run.usecase_id && usecases.some((item) => item.id === run.usecase_id)) {
      usecaseSelect.value = run.usecase_id;
      usecaseSelect.dispatchEvent(new Event("change"));
      if (run.dataset_id && run.example_id) {
        switchInputSource("starter");
        exampleSelect.value = run.example_id;
        exampleSelect.dispatchEvent(new Event("change"));
      } else if (run.dataset_id) {
        switchInputSource("dataset");
      } else {
        switchInputSource("custom");
      }
    } else {
      switchInputSource("custom");
    }

    // Set selected models
    selectedModelIds = (run.model_ids || []).filter((id) => models.some((m) => m.id === id));
    refreshModelUI();

    if (run.prompt) promptInput.value = run.prompt;
    if (run.system_prompt) systemInput.value = run.system_prompt;
    const params = run.params || {};
    paramTemperature.value = params.temperature ?? "";
    paramTopP.value = params.top_p ?? "";
    paramMaxTokens.value = params.max_tokens ?? "";
    blindCheckbox.checked = run.blind || false;

    statusEl.textContent = "Re-run ready — click Compare.";
  } catch (e) {
    statusEl.textContent = "Error: " + e.message;
  }
}

function showMainView() {
  mainView.classList.remove("hidden");
}

// --- Event listeners ---

sendBtn.addEventListener("click", sendComparison);
cancelBtn.addEventListener("click", cancelRun);
resetBtn.addEventListener("click", resetForm);
voteTie.addEventListener("click", () => submitVote("tie"));
voteBad.addEventListener("click", () => submitVote("all_bad"));
judgeBtn.addEventListener("click", askJudge);
promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && goal.value === "compare") {
    e.preventDefault();
    sendComparison();
  }
});

const batchControls = mountBatch({
  isSingleRunning: () => sendBtn.disabled || judgeBtn.disabled,
  getDraft: () => {
    const uc = usecases.find(item => item.id === usecaseSelect.value);
    return {
      examples: (uc?.examples || []).slice(0, 10),
      usecase_id: uc?.id, dataset_id: uc?.dataset_id,
      criteria: uc?.criteria || [],
      model_ids: getSelectedModelIds(), system_prompt: uc?.system_prompt || null,
      ...getParams(),
    };
  },
});
loadConfig();
