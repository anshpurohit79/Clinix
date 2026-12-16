const healthEls = {
  postgres: document.getElementById("health-postgres"),
  redis: document.getElementById("health-redis"),
  ollama: document.getElementById("health-ollama"),
};

const tenantInput = document.getElementById("tenant-input");
const docTypeSelect = document.getElementById("doc-type-select");
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const uploadStatus = document.getElementById("upload-status");
const docsList = document.getElementById("documents-list");
const modeSelect = document.getElementById("mode-select");
const topkSelect = document.getElementById("topk-select");
const messagesEl = document.getElementById("messages");
const queryForm = document.getElementById("query-form");
const queryInput = document.getElementById("query-input");
const sendBtn = document.getElementById("send-btn");

function currentTenant() {
  return tenantInput.value.trim() || "default";
}

function setPill(el, label, ok, warnIfFalse = false) {
  el.textContent = `${label}: ${ok ? "ready" : "offline"}`;
  el.className = "health-pill " + (ok ? "health-ok" : warnIfFalse ? "health-warn" : "health-down");
}

async function refreshHealth() {
  try {
    const resp = await fetch("/health");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    setPill(healthEls.postgres, "Postgres", data.postgres);
    setPill(healthEls.redis, "Redis", data.redis);
    setPill(healthEls.ollama, "Ollama", data.ollama, true);
  } catch {
    setPill(healthEls.postgres, "Postgres", false);
    setPill(healthEls.redis, "Redis", false);
    setPill(healthEls.ollama, "Ollama", false, true);
  }
}

async function refreshDocuments() {
  const tenant = encodeURIComponent(currentTenant());
  try {
    const resp = await fetch(`/documents?tenant_id=${tenant}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const docs = await resp.json();
    docsList.innerHTML = "";
    if (!docs.length) {
      const li = document.createElement("li");
      li.className = "doc-empty";
      li.textContent = "No documents indexed for this tenant yet.";
      docsList.appendChild(li);
      return;
    }

    for (const doc of docs) {
      const li = document.createElement("li");
      li.className = "doc-item";

      const meta = document.createElement("div");
      meta.className = "doc-meta";

      const name = document.createElement("div");
      name.className = "doc-name";
      name.textContent = doc.filename;

      const counts = document.createElement("div");
      counts.className = "doc-counts";
      counts.textContent = `${doc.doc_type} · ${doc.parent_count} parents · ${doc.child_count} children`;

      meta.appendChild(name);
      meta.appendChild(counts);

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn-danger";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", () => deleteDocument(doc.id));

      li.appendChild(meta);
      li.appendChild(delBtn);
      docsList.appendChild(li);
    }
  } catch (err) {
    docsList.replaceChildren();
    const li = document.createElement("li");
    li.className = "doc-empty";
    li.textContent = `Failed to load documents: ${err.message}`;
    docsList.appendChild(li);
  }
}

async function deleteDocument(docId) {
  const tenant = encodeURIComponent(currentTenant());
  const resp = await fetch(`/documents/${docId}?tenant_id=${tenant}`, { method: "DELETE" });
  if (resp.ok) {
    await refreshDocuments();
  }
}

async function uploadFile(file) {
  if (!file) return;
  uploadStatus.textContent = `Uploading and indexing ${file.name}…`;

  const form = new FormData();
  form.append("file", file);
  form.append("tenant_id", currentTenant());
  form.append("doc_type", docTypeSelect.value);

  try {
    const resp = await fetch("/ingest", { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) {
      uploadStatus.textContent = `Upload failed: ${data.detail || resp.statusText}`;
      return;
    }
    const label = data.status === "skipped_duplicate" ? "Skipped duplicate" : "Indexed";
    uploadStatus.textContent = `${label}: ${data.filename} (${data.parent_count} parents, ${data.child_count} children)`;
    await refreshDocuments();
  } catch (err) {
    uploadStatus.textContent = `Upload error: ${err.message}`;
  }
}

function appendUserMessage(text) {
  const empty = messagesEl.querySelector(".empty-state");
  if (empty) empty.remove();

  const div = document.createElement("div");
  div.className = "msg msg-user";
  div.textContent = text;
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function createAssistantMessage() {
  const container = document.createElement("div");
  container.className = "msg msg-assistant";

  const header = document.createElement("div");
  header.className = "msg-header";

  const body = document.createElement("div");
  body.className = "msg-body";
  body.textContent = "Retrieving relevant guideline passages…";

  const latencyRow = document.createElement("div");
  latencyRow.className = "latency-pills";

  const citationsGrid = document.createElement("div");
  citationsGrid.className = "citations-grid";

  container.appendChild(header);
  container.appendChild(body);
  container.appendChild(latencyRow);
  container.appendChild(citationsGrid);
  messagesEl.appendChild(container);
  messagesEl.scrollTop = messagesEl.scrollHeight;

  return { container, header, body, latencyRow, citationsGrid };
}

function renderLatencyPills(latencyRow, retrievalMeta, donePayload) {
  latencyRow.innerHTML = "";
  const items = [];
  if (retrievalMeta) {
    items.push(["embed", retrievalMeta.embed_ms]);
    items.push(["dense", retrievalMeta.dense_ms]);
    items.push(["lexical", retrievalMeta.lexical_ms]);
    items.push(["rerank", retrievalMeta.rerank_ms]);
  }
  if (donePayload) {
    items.push(["ttft", donePayload.ttft_ms]);
    items.push(["gen", donePayload.generation_ms]);
  }
  for (const [label, ms] of items) {
    if (typeof ms !== "number") continue;
    const pill = document.createElement("span");
    pill.className = "latency-pill";
    pill.textContent = `${label}: ${ms.toFixed(1)} ms`;
    latencyRow.appendChild(pill);
  }
}

function renderCitations(citationsGrid, citations, retrievedChunks) {
  citationsGrid.innerHTML = "";
  const chunkByParent = new Map((retrievedChunks || []).map((c) => [c.parent_id, c]));

  const items = citations && citations.length ? citations : [];
  for (const cit of items) {
    const chunk = chunkByParent.get(cit.parent_id);
    const details = document.createElement("details");
    details.className = "citation-card";

    const summary = document.createElement("summary");
    summary.textContent = `[${cit.filename}, p. ${cit.page_number}]`;
    if (chunk && typeof chunk.final_score === "number") {
      const scoreSpan = document.createElement("span");
      scoreSpan.className = "citation-score";
      scoreSpan.textContent = `score ${chunk.final_score.toFixed(3)}`;
      summary.appendChild(scoreSpan);
    }

    const excerpt = document.createElement("div");
    excerpt.className = "citation-excerpt";
    excerpt.textContent = chunk ? chunk.content : cit.excerpt;

    details.appendChild(summary);
    details.appendChild(excerpt);
    citationsGrid.appendChild(details);
  }
}

async function streamQuery(queryText) {
  appendUserMessage(queryText);
  const ui = createAssistantMessage();
  sendBtn.disabled = true;

  let retrievalMeta = null;
  let retrievedChunks = [];
  let streamedAnswer = "";

  try {
    const resp = await fetch("/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: queryText,
        tenant_id: currentTenant(),
        top_k: Number(topkSelect.value),
        mode: modeSelect.value,
      }),
    });

    if (!resp.ok || !resp.body) {
      ui.body.textContent = `Request failed (${resp.status}).`;
      return;
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const processEventBlock = (block) => {
      let eventName = "";
      let dataStr = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataStr += line.slice(5).trim();
        }
      }
      if (!eventName || !dataStr) return;
      const payload = JSON.parse(dataStr);

      if (eventName === "metadata") {
        retrievedChunks = payload.chunks || [];
        retrievalMeta = payload.retrieval || null;
        if (payload.abstained) {
          const badge = document.createElement("span");
          badge.className = "abstain-badge";
          badge.textContent = "Abstained / Insufficient Evidence";
          ui.header.appendChild(badge);
        }
        renderLatencyPills(ui.latencyRow, retrievalMeta, null);
        ui.body.textContent = "";
      } else if (eventName === "token") {
        streamedAnswer += payload.delta || "";
        ui.body.textContent = streamedAnswer;
      } else if (eventName === "done") {
        ui.body.textContent = payload.answer || streamedAnswer;
        if (payload.unverified_citations && payload.unverified_citations.length) {
          const warn = document.createElement("span");
          warn.className = "unverified-badge";
          warn.textContent = `Unverified citations: ${payload.unverified_citations.join(", ")}`;
          ui.header.appendChild(warn);
        }
        renderLatencyPills(ui.latencyRow, retrievalMeta, payload);
        renderCitations(ui.citationsGrid, payload.citations || [], retrievedChunks);
      }
      messagesEl.scrollTop = messagesEl.scrollHeight;
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() || "";
      for (const block of blocks) {
        if (block.trim()) processEventBlock(block);
      }
    }
    if (buffer.trim()) processEventBlock(buffer);
  } catch (err) {
    ui.body.textContent = `Streaming error: ${err.message}`;
  } finally {
    sendBtn.disabled = false;
  }
}

document.getElementById("refresh-health-btn").addEventListener("click", refreshHealth);
document.getElementById("refresh-docs-btn").addEventListener("click", refreshDocuments);
tenantInput.addEventListener("change", refreshDocuments);

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer?.files?.length) {
    uploadFile(e.dataTransfer.files[0]);
  }
});
fileInput.addEventListener("change", () => {
  if (fileInput.files?.length) {
    uploadFile(fileInput.files[0]);
    fileInput.value = "";
  }
});

queryForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const queryText = queryInput.value.trim();
  if (!queryText) return;
  queryInput.value = "";
  streamQuery(queryText);
});

refreshHealth();
refreshDocuments();
