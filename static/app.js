import { streamSSE } from "./stream.js";
import { renderMarkdown } from "./vendor/sanitize.js";

const modelPicker = document.getElementById("model-picker");
const modelBox = document.getElementById("model-box");
const usecaseSelect = document.getElementById("preset-select");
const promptInput = document.getElementById("prompt-input");
const systemInput = document.getElementById("system-input");
const paramTemperature = document.getElementById("param-temperature");
const paramTopP = document.getElementById("param-top-p");
const paramMaxTokens = document.getElementById("param-max-tokens");
const blindCheckbox = document.getElementById("blind-mode");
const sendBtn = document.getElementById("send-btn");
const cancelBtn = document.getElementById("cancel-btn");
const panelsGrid = document.getElementById("panels-grid");
const summaryStrip = document.getElementById("summary-strip");
const statusEl = document.getElementById("status");
const voteBar = document.getElementById("vote-bar");
const voteButtons = document.getElementById("vote-buttons");
const voteReason = document.getElementById("vote-reason");
const voteTie = document.getElementById("vote-tie");
const voteBad = document.getElementById("vote-bad");
const judgePanel = document.getElementById("judge-panel");
const judgeBtn = document.getElementById("judge-btn");
const judgeResults = document.getElementById("judge-results");
const historyBtn = document.getElementById("history-btn");
const backBtn = document.getElementById("back-btn");
const mainView = document.getElementById("main-view");
const historyView = document.getElementById("history-view");
const historyList = document.getElementById("history-list");
const historyMore = document.getElementById("history-more");
const resetBtn = document.getElementById("reset-btn");
const advancedControls = document.getElementById("advanced-controls");
const defaultTemperature = document.getElementById("default-temperature");
const defaultTopP = document.getElementById("default-top-p");
const defaultMaxTokens = document.getElementById("default-max-tokens");

let models = [];
let usecases = [];
let selectedModelIds = [];
let currentRunId = null;
let panelMap = {};
let isBlind = false;
let historyCursor = null;

async function loadConfig() {
  try {
    const res = await fetch("/api/config");
    const data = await res.json();
    models = data.models;
    usecases = data.usecases || [];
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
}

function renderUsecases() {
  usecaseSelect.innerHTML = '<option value="">— None —</option>';
  for (const uc of usecases) {
    const opt = document.createElement("option");
    opt.value = uc.id;
    opt.textContent = uc.label;
    usecaseSelect.appendChild(opt);
  }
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
  const id = usecaseSelect.value;
  if (!id) {
    systemInput.value = "";
    paramTemperature.value = "";
    paramTopP.value = "";
    paramMaxTokens.value = "";
    updateParamDefaults(null);
    return;
  }
  const uc = usecases.find((u) => u.id === id);
  if (!uc) return;
  if (uc.system_prompt) systemInput.value = uc.system_prompt;
  if (uc.sample_prompt) promptInput.value = uc.sample_prompt;
  if (uc.default_params) {
    if (uc.default_params.temperature != null)
      paramTemperature.value = uc.default_params.temperature;
    if (uc.default_params.top_p != null)
      paramTopP.value = uc.default_params.top_p;
    if (uc.default_params.max_tokens != null)
      paramMaxTokens.value = uc.default_params.max_tokens;
  }
  updateParamDefaults(uc);
  advancedControls.open = true;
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

  panel.appendChild(header);
  panel.appendChild(body);
  panel.appendChild(metrics);
  panelsGrid.appendChild(panel);

  panelMap[invocationId] = { panel, body, metrics, statusBadge, modelId, rawText: "" };
}

function setStatus(invocationId, status) {
  const p = panelMap[invocationId];
  if (!p) return;
  p.statusBadge.className = `panel-status ${status}`;
  p.statusBadge.textContent = status;
}

function formatMetrics(data) {
  const parts = [];
  parts.push(`<div class="metric"><span class="metric-label">TTFT</span><span class="metric-value">${Math.round(data.ttft_ms)} ms</span></div>`);
  parts.push(`<div class="metric"><span class="metric-label">Total</span><span class="metric-value">${Math.round(data.total_ms)} ms</span></div>`);
  parts.push(`<div class="metric"><span class="metric-label">Tokens</span><span class="metric-value">${data.input_tokens} → ${data.output_tokens}</span></div>`);
  if (data.output_tokens && data.total_ms && data.ttft_ms) {
    const decodeMs = data.total_ms - data.ttft_ms;
    if (decodeMs > 0) {
      const tps = (data.output_tokens / (decodeMs / 1000)).toFixed(1);
      parts.push(`<div class="metric"><span class="metric-label">Speed</span><span class="metric-value">${tps} tok/s</span></div>`);
    }
  }
  if (data.cost_usd != null) {
    parts.push(`<div class="metric"><span class="metric-label">Cost</span><span class="metric-value">$${data.cost_usd.toFixed(6)}</span></div>`);
  } else {
    parts.push(`<div class="metric"><span class="metric-label">Cost</span><span class="metric-value">price n/a</span></div>`);
  }
  return parts.join("");
}

function renderSummary(summary) {
  if (!summary) {
    summaryStrip.classList.add("hidden");
    return;
  }
  const items = [];
  const getName = (id) => {
    if (isBlind) return id;
    const m = models.find((x) => x.id === id);
    return m ? m.display_name : id;
  };
  if (summary.fastest_total) items.push(`<span class="summary-item">Fastest: <strong>${escapeHtml(getName(summary.fastest_total))}</strong></span>`);
  if (summary.quickest_ttft) items.push(`<span class="summary-item">First token: <strong>${escapeHtml(getName(summary.quickest_ttft))}</strong></span>`);
  if (summary.cheapest) items.push(`<span class="summary-item">Cheapest: <strong>${escapeHtml(getName(summary.cheapest))}</strong></span>`);
  if (summary.longest_output) items.push(`<span class="summary-item">Longest: <strong>${escapeHtml(getName(summary.longest_output))}</strong></span>`);
  if (items.length > 0) {
    summaryStrip.innerHTML = items.join(" · ");
    summaryStrip.classList.remove("hidden");
  }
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
  judgePanel.classList.remove("hidden");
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
      statusEl.textContent = "Vote recorded!";
      voteBar.classList.add("hidden");
      if (isBlind) revealModelNames();
    } else {
      statusEl.textContent = "Vote failed: " + (data.error || "unknown");
    }
  } catch (e) {
    statusEl.textContent = "Vote error: " + e.message;
  }
}

async function askJudge() {
  if (!currentRunId) return;
  judgeBtn.disabled = true;
  judgeResults.innerHTML = "Evaluating...";
  try {
    const res = await fetch(`/api/runs/${currentRunId}/evaluate`, { method: "POST" });
    const data = await res.json();
    if (!res.ok) {
      judgeResults.innerHTML = `<div class="error">${escapeHtml(data.error || "Failed")}</div>`;
      return;
    }
    let html = "";
    for (const ev of data.evaluations || []) {
      const p = ev.invocation_id ? panelMap[ev.invocation_id] : null;
      let name;
      if (isBlind) {
        const nameEl = p ? p.panel.querySelector(".panel-name") : null;
        name = nameEl ? nameEl.textContent : ev.invocation_id?.slice(0, 8) || "?";
      } else {
        const model = models.find((m) => m.id === ev.model_id);
        name = model ? model.display_name : ev.model_id || "?";
      }
      html += `<div class="judge-card">`;
      html += `<div class="judge-card-header"><strong>${escapeHtml(name)}</strong>`;
      if (ev.error) {
        html += `</div><div class="error">${escapeHtml(ev.error)}</div>`;
      } else {
        const scoreEntries = Object.entries(ev.scores || {});
        const values = scoreEntries.map(([, v]) => v);
        const avg = values.length > 0 ? (values.reduce((a, b) => a + b, 0) / values.length) : 0;
        html += `<span class="judge-overall">${avg.toFixed(1)}/10</span></div>`;
        const scoreItems = scoreEntries.map(([k, v]) => {
          const label = k.replace(/_/g, " ");
          return `<span class="judge-score-item"><span class="judge-score-label">${escapeHtml(label)}</span> <span class="judge-score-value">${v}/10</span></span>`;
        }).join("");
        html += `<div class="judge-scores">${scoreItems}</div>`;
        html += `<div class="judge-rationale">${escapeHtml(ev.rationale || "")}</div>`;
      }
      html += `</div>`;
    }
    judgeResults.innerHTML = html;
  } catch (e) {
    judgeResults.innerHTML = `<div class="error">${escapeHtml(e.message)}</div>`;
  } finally {
    judgeBtn.disabled = false;
  }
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

  sendBtn.disabled = true;
  cancelBtn.classList.remove("hidden");
  panelsGrid.innerHTML = "";
  summaryStrip.classList.add("hidden");
  summaryStrip.innerHTML = "";
  voteBar.classList.add("hidden");
  judgePanel.classList.add("hidden");
  judgeResults.innerHTML = "";
  panelMap = {};
  currentRunId = null;
  statusEl.textContent = "Starting comparison...";

  const reqBody = { model_ids: modelIds, prompt, system_prompt: systemPrompt, blind: isBlind, ...params };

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
          statusEl.textContent = "Streaming...";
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
          renderSummary(data.summary);
          if (data.status === "completed" || data.status === "partial") {
            showVoteBar();
          }
        }
      }
    );
  } catch (e) {
    statusEl.textContent = "Error: " + e.message;
  } finally {
    sendBtn.disabled = false;
    cancelBtn.classList.add("hidden");
    resetBtn.classList.remove("hidden");
  }
}

async function cancelRun() {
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
          p.body.innerHTML = renderMarkdown(p.rawText);
          p.metrics.innerHTML = formatMetrics(data);
        } else if (eventType === "invocation.failed") {
          setStatus(data.invocation_id, "failed");
          p.body.innerHTML += `<div class="error">[${escapeHtml(data.category)}] ${escapeHtml(data.message)}</div>`;
        }
      }
    );
  } catch (e) {
    setStatus(invocationId, "failed");
    p.body.innerHTML += `<div class="error">Retry failed: ${escapeHtml(e.message)}</div>`;
  }
}

function resetForm() {
  promptInput.value = "";
  systemInput.value = "";
  paramTemperature.value = "";
  paramTopP.value = "";
  paramMaxTokens.value = "";
  blindCheckbox.checked = false;
  usecaseSelect.value = "";
  updateParamDefaults(null);
  advancedControls.open = false;

  panelsGrid.innerHTML = "";
  panelMap = {};
  currentRunId = null;
  isBlind = false;
  summaryStrip.classList.add("hidden");
  summaryStrip.innerHTML = "";
  voteBar.classList.add("hidden");
  judgePanel.classList.add("hidden");
  judgeResults.innerHTML = "";
  statusEl.textContent = "";
  resetBtn.classList.add("hidden");

  renderModels();
  promptInput.focus();
}

// --- History ---

async function loadHistory(append) {
  try {
    let url = "/api/runs?limit=20";
    if (append && historyCursor) url += `&cursor=${historyCursor}`;
    const res = await fetch(url);
    const data = await res.json();
    if (!append) historyList.innerHTML = "";
    for (const run of data.runs || []) {
      const item = document.createElement("div");
      item.className = "history-item";
      const promptPreview = escapeHtml((run.prompt || "").slice(0, 80));
      const modelNames = (run.model_ids || []).map((id) => {
        const m = models.find((x) => x.id === id);
        return m ? m.display_name : id;
      }).join(", ");
      item.innerHTML = `
        <div class="history-prompt">${promptPreview}</div>
        <div class="history-meta">${escapeHtml(modelNames)} · ${run.status}${run.vote ? " · voted: " + escapeHtml(run.vote) : ""}</div>
        <div class="history-actions">
          <button class="btn-secondary btn-sm" data-view="${run.id}">View</button>
          <button class="btn-secondary btn-sm" data-rerun="${run.id}">Re-run</button>
        </div>
      `;
      historyList.appendChild(item);
    }
    historyCursor = data.next_cursor;
    historyMore.classList.toggle("hidden", !historyCursor);
  } catch (e) {
    historyList.innerHTML = `<div class="error">Failed to load history: ${escapeHtml(e.message)}</div>`;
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
    panelsGrid.innerHTML = "";
    panelMap = {};
    isBlind = run.blind || false;
    currentRunId = run.id;
    summaryStrip.classList.add("hidden");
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
      if (p && inv.ttft_ms != null) {
        p.metrics.innerHTML = formatMetrics(inv);
      }
    }
    statusEl.textContent = `Viewing run (${run.status})`;
    resetBtn.classList.remove("hidden");

    if (run.evaluations) {
      judgePanel.classList.remove("hidden");
      let html = "";
      for (const ev of run.evaluations) {
        const p = ev.invocation_id ? panelMap[ev.invocation_id] : null;
        let name;
        if (isBlind && !run.vote) {
          const nameEl = p ? p.panel.querySelector(".panel-name") : null;
          name = nameEl ? nameEl.textContent : ev.invocation_id?.slice(0, 8) || "?";
        } else {
          const model = models.find((m) => m.id === ev.model_id);
          name = model ? model.display_name : ev.model_id || "?";
        }
        html += `<div class="judge-card">`;
        html += `<div class="judge-card-header"><strong>${escapeHtml(name)}</strong>`;
        if (ev.error) {
          html += `</div><div class="error">${escapeHtml(ev.error)}</div>`;
        } else {
          const scoreEntries = Object.entries(ev.scores || {});
          const values = scoreEntries.map(([, v]) => v);
          const avg = values.length > 0 ? (values.reduce((a, b) => a + b, 0) / values.length) : 0;
          html += `<span class="judge-overall">${avg.toFixed(1)}/10</span></div>`;
          const scoreItems = scoreEntries.map(([k, v]) => {
            const label = k.replace(/_/g, " ");
            return `<span class="judge-score-item"><span class="judge-score-label">${escapeHtml(label)}</span> <span class="judge-score-value">${v}/10</span></span>`;
          }).join("");
          html += `<div class="judge-scores">${scoreItems}</div>`;
          html += `<div class="judge-rationale">${escapeHtml(ev.rationale || "")}</div>`;
        }
        html += `</div>`;
      }
      judgeResults.innerHTML = html;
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
  historyView.classList.add("hidden");
}

function showHistoryView() {
  mainView.classList.add("hidden");
  historyView.classList.remove("hidden");
  loadHistory(false);
}

// --- Event listeners ---

sendBtn.addEventListener("click", sendComparison);
cancelBtn.addEventListener("click", cancelRun);
resetBtn.addEventListener("click", resetForm);
voteTie.addEventListener("click", () => submitVote("tie"));
voteBad.addEventListener("click", () => submitVote("all_bad"));
judgeBtn.addEventListener("click", askJudge);
historyBtn.addEventListener("click", showHistoryView);
backBtn.addEventListener("click", showMainView);
historyMore.addEventListener("click", () => loadHistory(true));

historyList.addEventListener("click", (e) => {
  const viewBtn = e.target.closest("[data-view]");
  if (viewBtn) return viewRun(viewBtn.dataset.view);
  const rerunBtn = e.target.closest("[data-rerun]");
  if (rerunBtn) return rerunFromHistory(rerunBtn.dataset.rerun);
});

promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendComparison();
  }
});

loadConfig();
