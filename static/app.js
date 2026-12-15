import { streamSSE } from "./stream.js";
import { mountBatch, goals, minReview, qualityRule } from "./batch-ui.js";
import { policy, tieOrder } from "./decision-policy.js";
const goal = document.getElementById("goal");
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
const referenceField = document.getElementById("reference-field");
const referenceInput = document.getElementById("reference-input");
const referenceHint = document.getElementById("reference-hint");
const responsesEmpty = document.getElementById("responses-empty");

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
    if (!uc.coming_soon) {
      const opt = document.createElement("option");
      opt.value = uc.id;
      opt.textContent = uc.label;
      usecaseSelect.appendChild(opt);
    }
    const button = document.createElement("button");
    button.type = "button";
    button.className = "usecase-link" + (uc.coming_soon ? " usecase-coming-soon" : "");
    button.dataset.usecase = uc.id;
    if (uc.coming_soon) {
      button.disabled = true;
      button.innerHTML = escapeHtml(uc.label) + ' <span class="coming-soon-badge">coming soon</span>';
    } else {
      button.textContent = uc.label;
    }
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
  responsesEmpty.hidden = false;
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
  referenceInput.value = "";
  statusEl.textContent = "";
  setBlindLock(false);
  selectTab("responses");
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
    referenceField.hidden = true;
    referenceInput.value = "";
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
  const promptPlaceholders = {
    "general": "Ask a free-form question or describe your workload.",
    "summarise": "Paste the article, report, or document you want summarised.",
    "extract-json": "Paste the text to extract structured data from, e.g. an invoice or form.",
    "code-generation": "Describe the function or program you want the model to write.",
    "nl2sql": "Describe the tables and ask your question in natural language.\ne.g. Given tables: users(id, name), orders(id, user_id, total)\nFind total revenue per user.",
    "retrieval": "Paste your retrieved context followed by the question.\ne.g. Context: [documents]\nQuestion: What are the key findings?",
  };
  promptInput.placeholder = promptPlaceholders[uc.id] || "Describe the workload or paste the source you want to compare.";
  systemInput.value = uc.system_prompt || "";
  paramTemperature.value = uc.default_params?.temperature ?? "";
  paramTopP.value = uc.default_params?.top_p ?? "";
  paramMaxTokens.value = uc.default_params?.max_tokens ?? "";
  updateParamDefaults(uc);
  updateReferenceField();
});

usecaseNav.addEventListener("click", (event) => {
  const button = event.target.closest("[data-usecase]");
  if (!button) return;
  showMainView();
  usecaseSelect.value = button.dataset.usecase;
  usecaseSelect.dispatchEvent(new Event("change"));
});

const referencePlaceholders = {
  "extract-json": '{"invoice_id": "INV-001", "vendor": "Acme Corp", "amount": 500, "currency": "USD"}',
  "summarise": "A concise 2-3 sentence summary covering the key points.",
  "code-generation": "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
  "nl2sql": "SELECT u.name, SUM(o.total) as revenue\nFROM users u JOIN orders o ON u.id = o.user_id\nGROUP BY u.name ORDER BY revenue DESC LIMIT 5;",
  "retrieval": "The report found three main factors: cost reduction (18%), improved latency (25ms → 12ms), and higher availability (99.95%).",
};

function updateReferenceField() {
  const ucId = usecaseSelect.value;
  const isCustom = inputSource === "custom";
  const isJson = ucId === "extract-json";
  const show = isCustom && !!ucId;
  referenceField.hidden = !show;
  if (show) {
    const required = isJson;
    referenceHint.textContent = required ? "(required)" : "(optional)";
    referenceField.classList.toggle("reference-required", required);
    referenceInput.placeholder = referencePlaceholders[ucId] || "Expected output for quality comparison (e.g. the ideal answer).";
    referenceInput.required = required;
  }
}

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
    responsesEmpty.hidden = false;
    panelsGrid.innerHTML = "";
    panelMap = {};
    currentRunId = null;
    voteBar.classList.add("hidden");
    judgePanel.classList.add("hidden");
    judgeResults.innerHTML = "";
    evaluationEmpty.classList.remove("hidden");
    decisionContent.textContent = "Compare models to see a recommendation.";
    statusEl.textContent = "";
    selectTab("responses");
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
  if (source !== "custom") referenceInput.value = "";
  updateReferenceField();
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
  const panels = { responses: responsesSection, evaluation: evaluationSection, decision: decisionSection };
  for (const [key, panel] of Object.entries(panels)) {
    panel.hidden = key !== tab;
  }
  document.querySelectorAll("#single-run-tabs .tab-button").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.singleTab === tab);
  });
  if (tab === "evaluation" && currentRunId && !sendBtn.disabled && !judgeBtn.disabled) loadStoredEvaluation();
}

document.getElementById("single-run-tabs").addEventListener("click", e => {
  const btn = e.target.closest("[data-single-tab]");
  if (btn) selectTab(btn.dataset.singleTab);
});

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
  let methodology = `<details class="methodology-section"><summary>How scores are calculated</summary><div class="methodology-body">`;
  if (runJson) {
    methodology += `<p><strong>Valid JSON</strong> — the response is strictly parsed as JSON. Markdown fences or extra prose cause a fail.</p>`;
    methodology += `<p><strong>Schema compliance</strong> — valid JSON is checked against the expected schema (required fields, correct types).</p>`;
    methodology += `<p><strong>Field accuracy</strong> — correctly matched reference fields ÷ total expected reference fields.</p>`;
  } else {
    const judgeName = document.getElementById("judge-model-label")?.textContent || "AI judge";
    methodology += `<p><strong>Quality scores</strong> — an LLM judge (${escapeHtml(judgeName)}) scores the response on each criterion (1–10). The overall quality is the average of all criteria.</p>`;
    methodology += `<p><strong>Scores are advisory</strong> — they reflect a single judge model's assessment, not verified correctness.</p>`;
  }
  methodology += `<p><strong>Latency</strong> — total time from request start to final token, measured with a monotonic clock.</p>`;
  methodology += `<p><strong>Cost</strong> — prompt tokens × input price + completion tokens × output price, using provider-reported usage. Not a billing quote.</p>`;
  methodology += `</div></details>`;
  return html + `</tbody></table></div>` + errorSummary + methodology;
}

async function runDecision(open = true) {
  const id = currentRunId;
  const priority = runGoal === "compare" ? "quality" : runGoal;
  decisionContent.textContent = "Checking the results…";
  try {
    const response = await fetch(`/api/runs/${id}/decision`, {
      method: "POST", headers: {"Content-Type":"application/json"},
      body: JSON.stringify({require_common_evidence: true, priority: priority === "latency" ? "speed" : priority,
        tie_breakers: tieOrder[priority].map(value => value === "latency" ? "speed" : value),
        require_schema_pass: runJson, minimum_score: runJson ? policy.fields / 10 : minReview, monthly_volume: 100000})
    });
    const data = await response.json();
    if (id !== currentRunId) return;
    if (!response.ok) throw Error(data.error || "Decision unavailable");
    const winner = data.recommendation;
    const name = models.find(m => m.id === winner)?.display_name || winner;
    const basis = data.decision_basis || {};
    const inputs = basis.inputs || [];
    const primaryLabel = {quality: "Quality score", speed: "Latency", cost: "Cost"}[priority] || priority;
    const fmtPrimary = (v) => priority === "cost" ? formatCost(v) : priority === "speed" ? `${(v / 1000).toFixed(2)}s` : `${Number(v).toFixed(1)}/10`;

    // --- Winner banner with key stats ---
    const winnerInput = inputs.find(r => r.model_id === winner);
    let banner = `<div class="decision-banner">
      <div class="decision-badge">${winner ? "Recommended" : "No winner"}</div>
      <h3>${escapeHtml(name || "No recommendation")}</h3>`;
    if (winnerInput) {
      banner += `<div class="decision-stats">`;
      if (winnerInput.quality_score != null) banner += `<span class="decision-stat"><strong>${Number(winnerInput.quality_score).toFixed(1)}/10</strong> quality</span>`;
      if (winnerInput.latency_ms != null) banner += `<span class="decision-stat"><strong>${(winnerInput.latency_ms / 1000).toFixed(2)}s</strong> latency</span>`;
      if (winnerInput.cost_usd != null) banner += `<span class="decision-stat"><strong>${formatCost(winnerInput.cost_usd)}</strong> cost</span>`;
      banner += `</div>`;
    }
    if (winner && data.integration) {
      banner += `<button class="banner-copy" data-copy-config title="Copy model configuration">📋</button>`;
    }
    banner += `</div>`;

    // --- Comparison table ---
    let compTable = "";
    if (inputs.length) {
      compTable = `<h4 class="decision-section-title">Model comparison</h4>
        <div class="table-wrap"><table class="metrics-table"><thead><tr><th>Model</th><th>Quality</th><th>Latency</th><th>Cost</th><th>${escapeHtml(primaryLabel)} ★</th><th></th></tr></thead><tbody>`;
      for (const row of inputs) {
        const isW = row.model_id === winner;
        const isExcl = (data.excluded || []).some(e => e.model_id === row.model_id);
        const cls = isW ? ' class="decision-winner"' : isExcl ? ' class="decision-excluded"' : '';
        const displayName = models.find(m => m.id === row.model_id)?.display_name || row.model_id;
        compTable += `<tr${cls}><td>${escapeHtml(displayName)}</td>`;
        compTable += `<td>${row.quality_score != null ? Number(row.quality_score).toFixed(1) + "/10" : "—"}</td>`;
        compTable += `<td>${row.latency_ms != null ? (row.latency_ms / 1000).toFixed(2) + "s" : "—"}</td>`;
        compTable += `<td>${row.cost_usd != null ? formatCost(row.cost_usd) : "—"}</td>`;
        compTable += `<td><strong>${row.primary_value != null ? fmtPrimary(row.primary_value) : "—"}</strong></td>`;
        compTable += `<td>${isW ? '<span class="eval-pass">✓ Selected</span>' : isExcl ? '<span class="eval-fail">✗ Excluded</span>' : ""}</td></tr>`;
      }
      compTable += `</tbody></table></div>`;
    }

    // --- Reasoning ---
    let reasoning = `<h4 class="decision-section-title">Reasoning</h4><div class="decision-reasoning">`;
    reasoning += `<p>Ranked by <em>${escapeHtml(primaryLabel.toLowerCase())}</em>`;
    if (basis.tie_breaker_used) reasoning += `, tie-breaker: <em>${escapeHtml(basis.tie_breaker_used)}</em>`;
    reasoning += `. ${escapeHtml(basis.formula || "")}</p>`;
    if ((data.excluded || []).length) {
      reasoning += `<p><strong>Excluded models:</strong></p><ul>`;
      for (const item of data.excluded) reasoning += `<li>${escapeHtml(item.model_id)} — ${escapeHtml(item.reason)}</li>`;
      reasoning += `</ul>`;
    }
    if (winner && data.projected_cost_usd != null) {
      reasoning += `<p>Projected monthly cost at 100k requests: <strong>${formatCost(data.projected_cost_usd)}</strong>. Excludes reviews and retries.</p>`;
    }
    reasoning += `<p class="decision-caveat">Single-run evidence. Use a representative workload before deployment.</p></div>`;

    decisionContent.innerHTML = `<div class="decision-card">${banner}${compTable}${reasoning}</div>`;
    const copyBtn = decisionContent.querySelector("[data-copy-config]");
    if (copyBtn && data.integration) {
      copyBtn.onclick = async () => {
        try {
          await navigator.clipboard.writeText(JSON.stringify(data.integration, null, 2));
        } catch {}
      };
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
  document.querySelectorAll("#single-run-tabs .tab-button").forEach(btn => {
    if (btn.dataset.singleTab !== "responses") {
      btn.disabled = locked;
      btn.style.opacity = locked ? ".45" : "";
    }
  });
  document.querySelectorAll(".panel-metrics").forEach((el) => {
    el.classList.toggle("hidden", locked);
  });
  if (locked) {
    judgePanel.classList.add("hidden");
    selectTab("responses");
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
        sample_id: selectedExampleId || "custom",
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
  const isJson = usecaseSelect.value === "extract-json";
  const refText = referenceInput.value.trim();
  if (isJson && inputSource === "custom" && !refText) {
    statusEl.textContent = "Reference answer is required for Extract JSON with custom input.";
    referenceInput.focus();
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
  responsesEmpty.hidden = true;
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

  let customReference = null;
  if (inputSource === "custom" && refText) {
    try {
      customReference = JSON.parse(refText);
    } catch {
      customReference = refText;
    }
  }

  const reqBody = {
    model_ids: modelIds,
    prompt,
    system_prompt: systemPrompt,
    blind: isBlind,
    usecase_id: usecaseSelect.value || null,
    dataset_id: (usecases.find((item) => item.id === usecaseSelect.value) || {}).dataset_id || null,
    example_id: selectedExampleId,
    ...(customReference != null ? { reference_answer: customReference } : {}),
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
          statusEl.textContent = "";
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
    if (p.statusBadge.textContent === "done" && runGoal !== "compare") {
      await askJudge();
    }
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

  responsesEmpty.hidden = false;
  panelsGrid.innerHTML = "";
  decisionContent.textContent = "Compare models to see a recommendation.";
  selectTab("responses");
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
    responsesEmpty.hidden = true;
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
