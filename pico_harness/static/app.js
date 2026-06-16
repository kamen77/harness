const state = {
  lastRun: null,
  lastBench: null,
};

async function fetchJson(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || "Request failed");
  }
  return data;
}

function setText(id, value) {
  document.getElementById(id).textContent = value;
}

function renderTrace(trace) {
  const list = document.getElementById("traceList");
  list.innerHTML = "";
  const events = trace?.events || [];
  if (!events.length) {
    list.innerHTML = "<li>暂无 trace。</li>";
    return;
  }
  for (const event of events) {
    const item = document.createElement("li");
    const detail = event.detail || {};
    const detailParts = Object.entries(detail)
      .filter(([, value]) => value !== null && value !== undefined && value !== "")
      .slice(0, 4)
      .map(([key, value]) => `${key}=${String(value)}`);
    item.textContent = `${event.kind}: ${event.message}${detailParts.length ? " | " + detailParts.join(", ") : ""}`;
    list.appendChild(item);
  }
}

function renderBench(report) {
  state.lastBench = report;
  setText("benchPassRate", `Pass rate ${Math.round((report.pass_rate || 0) * 100)}%`);
  setText("benchAttempts", `Attempts ${Number(report.attempts || 0).toFixed(2)}`);
  setText("benchToolSteps", `Tool steps ${Number(report.tool_steps || 0).toFixed(2)}`);
  const body = document.getElementById("benchTableBody");
  body.innerHTML = "";
  for (const item of report.cases || []) {
    const row = document.createElement("tr");
    row.innerHTML = `
      <td>${item.name}</td>
      <td class="${item.passed ? "ok" : "danger"}">${item.passed ? "PASS" : "FAIL"}</td>
      <td>${item.attempts}</td>
      <td>${item.tool_steps}</td>
      <td>${item.failure_category || "-"}</td>
    `;
    body.appendChild(row);
  }
}

function renderMemory(items) {
  const body = document.getElementById("memoryTableBody");
  body.innerHTML = "";
  if (!items.length) {
    body.innerHTML = `<tr><td colspan="4" class="empty-cell">没有匹配结果。</td></tr>`;
    return;
  }
  for (const item of items) {
    const row = document.createElement("tr");
    row.innerHTML = `
      <td>${item.scope}</td>
      <td>${(item.tags || []).join(", ") || "-"}</td>
      <td>${item.freshness || "-"}</td>
      <td>${item.text}</td>
    `;
    body.appendChild(row);
  }
}

async function loadState() {
  const data = await fetchJson("/api/state");
  setText("workspaceText", data.workspace_root);
  setText("memoryCount", `${data.memory_count} memories`);
  setText("toolCount", `${data.tool_count} tools`);
}

async function loadRecentMemory() {
  const limit = Number(document.getElementById("memoryLimitInput").value || 8);
  const data = await fetchJson(`/api/memory?query=&limit=${encodeURIComponent(limit)}`);
  renderMemory(data.items || []);
}

async function runPrompt(event) {
  event.preventDefault();
  setText("runStatus", "Running...");
  const payload = {
    prompt: document.getElementById("promptInput").value,
    backend: document.getElementById("backendInput").value,
    model: document.getElementById("modelInput").value,
    runtime: document.getElementById("runtimeInput").value,
  };
  try {
    const result = await fetchJson("/api/run", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    state.lastRun = result;
    document.getElementById("runOutput").textContent = result.output || "";
    setText("runStatus", result.success ? "Success" : "Failed");
    setText("runAttempts", `Attempts ${result.attempts}`);
    setText("runToolSteps", `Tool steps ${result.tool_steps}`);
    setText("runFailure", `Failure ${result.failure_category || "-"}`);
    renderTrace(result.trace);
    await loadState();
  } catch (error) {
    document.getElementById("runOutput").textContent = String(error.message || error);
    setText("runStatus", "Error");
    setText("runFailure", `Failure ${String(error.message || error)}`);
    renderTrace(null);
  }
}

async function runBenchmark() {
  setText("benchPassRate", "Pass rate Running...");
  const report = await fetchJson("/api/bench", { method: "POST", body: "{}" });
  renderBench(report);
}

async function addMemory(event) {
  event.preventDefault();
  const rawTags = document.getElementById("memoryTagsInput").value;
  const tags = rawTags
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
  await fetchJson("/api/memory", {
    method: "POST",
    body: JSON.stringify({
      text: document.getElementById("memoryTextInput").value,
      scope: document.getElementById("memoryScopeInput").value,
      tags,
    }),
  });
  document.getElementById("memoryTextInput").value = "";
  await loadState();
  await loadRecentMemory();
  setText("memoryStatus", "Added");
}

async function searchMemory(event) {
  event.preventDefault();
  const query = document.getElementById("memoryQueryInput").value;
  const limit = Number(document.getElementById("memoryLimitInput").value || 8);
  const data = await fetchJson(`/api/memory?query=${encodeURIComponent(query)}&limit=${encodeURIComponent(limit)}`);
  renderMemory(data.items || []);
  setText("memoryStatus", query ? `Query ${query}` : "Recent notes");
}

function fillPrompt() {
  document.getElementById("promptInput").value =
    "Summarize this repository, list the built-in tools, and describe the safety controls.";
}

window.addEventListener("DOMContentLoaded", async () => {
  document.getElementById("runForm").addEventListener("submit", runPrompt);
  document.getElementById("benchButton").addEventListener("click", runBenchmark);
  document.getElementById("memoryAddForm").addEventListener("submit", addMemory);
  document.getElementById("memorySearchForm").addEventListener("submit", searchMemory);
  document.getElementById("fillPromptButton").addEventListener("click", fillPrompt);
  document.getElementById("refreshButton").addEventListener("click", async () => {
    await loadState();
    await loadRecentMemory();
  });
  fillPrompt();
  await loadState();
  await loadRecentMemory();
});
