import { streamSSE } from "./stream.js";

const modelSelect = document.getElementById("model-select");
const promptInput = document.getElementById("prompt-input");
const systemInput = document.getElementById("system-input");
const sendBtn = document.getElementById("send-btn");
const outputPanel = document.getElementById("output-panel");
const outputModel = document.getElementById("output-model");
const outputText = document.getElementById("output-text");
const outputMetrics = document.getElementById("output-metrics");
const statusEl = document.getElementById("status");

async function loadModels() {
  try {
    const res = await fetch("/api/models");
    const data = await res.json();
    modelSelect.innerHTML = "";
    for (const m of data.models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.display_name;
      modelSelect.appendChild(opt);
    }
  } catch (e) {
    statusEl.textContent = "Failed to load models: " + e.message;
  }
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

async function sendPrompt() {
  const modelId = modelSelect.value;
  const prompt = promptInput.value.trim();
  if (!prompt) return;

  const systemPrompt = systemInput.value.trim() || null;

  sendBtn.disabled = true;
  outputPanel.classList.remove("hidden");
  outputModel.textContent = modelSelect.options[modelSelect.selectedIndex].text;
  outputText.innerHTML = "";
  outputMetrics.textContent = "";
  statusEl.textContent = "Streaming...";

  try {
    await streamSSE(
      "/api/runs",
      { model_id: modelId, prompt, system_prompt: systemPrompt },
      (eventType, data) => {
        if (eventType === "invocation.delta") {
          outputText.innerHTML += escapeHtml(data.text);
        } else if (eventType === "invocation.completed") {
          outputMetrics.textContent =
            `TTFT: ${Math.round(data.ttft_ms)} ms · ` +
            `Total: ${Math.round(data.total_ms)} ms · ` +
            `Tokens: ${data.input_tokens} in / ${data.output_tokens} out` +
            (data.cost_usd != null ? ` · Cost: $${data.cost_usd.toFixed(6)}` : "");
          statusEl.textContent = "Done";
        } else if (eventType === "invocation.failed") {
          outputText.innerHTML +=
            `<span class="error">[${data.category}] ${escapeHtml(data.message)}</span>`;
          statusEl.textContent = "Failed";
        } else if (eventType === "comparison.completed") {
          statusEl.textContent = `Finished (${data.status})`;
        }
      }
    );
  } catch (e) {
    statusEl.textContent = "Error: " + e.message;
  } finally {
    sendBtn.disabled = false;
  }
}

sendBtn.addEventListener("click", sendPrompt);
promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendPrompt();
  }
});

loadModels();
