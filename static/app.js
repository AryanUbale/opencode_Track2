/* ============================================================
   P&ID Visual Task Factory — Web Studio controller
   Vanilla JS, no build step, no external dependencies.
   ============================================================ */

(() => {
  "use strict";

  /* ------------------------------ Constants ------------------------------ */

  const TYPE_LABELS = {
    flow_reachability: "Flow reachability",
    fault_isolation: "Fault isolation",
    conditional_counting: "Conditional counting",
    compliance_check: "Compliance check",
  };
  const TIER_LABELS = {
    clean: "Clean",
    cluttered: "Cluttered",
    degraded_scan: "Degraded scan",
  };
  const TYPE_ORDER = [
    "flow_reachability",
    "fault_isolation",
    "conditional_counting",
    "compliance_check",
  ];
  const TIER_ORDER = ["clean", "cluttered", "degraded_scan"];
  const MODE_LABELS = { vision: "Vision", blind: "Blind" };
  const FAILURE_LABELS = {
    path_tracing_error: "Multi-hop path tracing",
    fault_isolation_error: "Fault isolation / valve ID",
    off_by_one_count: "Incident-edge count (off by one)",
    counting_error: "Incident-edge counting",
    compliance_mismatch: "Compliance / instrument mapping",
    answer_format_failure: "Answer format / refusal",
    provider_or_timeout: "Provider failure or timeout",
    invalid_task_definition: "Invalid task definition",
    unknown_error: "Unclassified failure",
  };

  const state = {
    tasks: [],
    taskTotal: 0,
    offset: 0,
    limit: 12,
    filters: { difficulty: "", task_type: "" },
    providers: [],
    allTasks: [],
    latestBatchId: null,
    factoryMeta: null,
    currentTask: null,
    validationReport: null,
    validationHistory: [],
    arenaRuns: [],
    findings: [],
    findingsSummary: null,
    manualSelection: new Set(),
    busyArena: false,
  };

  /* ------------------------------- Helpers ------------------------------- */

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  const ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = (value) => String(value === null || value === undefined ? "" : value).replace(/[&<>"']/g, (ch) => ESCAPES[ch]);

  const pct = (value) => `${(Number(value || 0) * 100).toFixed(1)}%`;
  const ms = (value) => (Number(value) >= 1000 ? `${(Number(value) / 1000).toFixed(2)}s` : `${Math.round(Number(value) || 0)}ms`);
  const shortSha = (sha) => (sha ? `${sha.slice(0, 12)}…${sha.slice(-6)}` : "—");
  const typeLabel = (key) => TYPE_LABELS[key] || String(key).replace(/_/g, " ");
  const tierLabel = (key) => TIER_LABELS[key] || key;
  const modeLabel = (key) => MODE_LABELS[key] || key;

  function formatTime(value) {
    if (!value) return "—";
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return String(value);
    return date.toLocaleString([], { month: "short", day: "2-digit", hour: "2-digit", minute: "2-digit" });
  }

  function providerLabel(name) {
    const found = state.providers.find((item) => item.provider === name);
    return found ? found.label : name;
  }

  /* ----------------------------- Theme ---------------------------------- */

  function initTheme() {
    const saved = localStorage.getItem("theme");
    if (saved) {
      document.documentElement.setAttribute("data-theme", saved);
    } else if (window.matchMedia("(prefers-color-scheme: light)").matches) {
      document.documentElement.setAttribute("data-theme", "light");
    } else {
      document.documentElement.setAttribute("data-theme", "dark");
    }
  }

  function toggleTheme() {
    const current = document.documentElement.getAttribute("data-theme");
    const next = current === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("theme", next);
  }

  function typeChip(taskType) {
    return `<span class="chip type-${esc(taskType)}">${esc(typeLabel(taskType))}</span>`;
  }
  function tierChip(tier) {
    return `<span class="chip tier-${esc(tier)}">${esc(tierLabel(tier))}</span>`;
  }
  function verdictBadge(status) {
    if (status === "error") return '<span class="badge warn">ERROR</span>';
    if (status === true) return '<span class="badge good">CORRECT</span>';
    if (status === false) return '<span class="badge bad">WRONG</span>';
    return '<span class="badge muted">—</span>';
  }

  function setBusy(button, busy, label) {
    if (!button) return;
    if (busy) {
      if (!button.dataset.idleLabel) button.dataset.idleLabel = button.textContent;
      button.disabled = true;
      button.textContent = label || "Working…";
    } else {
      button.disabled = false;
      button.textContent = button.dataset.idleLabel || label || "Run";
      delete button.dataset.idleLabel;
    }
  }

  function toast(message, kind = "info") {
    const stack = $("#toasts");
    if (!stack) return;
    const node = document.createElement("div");
    node.className = `toast ${kind}`;
    const icons = {
      info: '<svg class="toast-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>',
      success: '<svg class="toast-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
      warn: '<svg class="toast-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
      error: '<svg class="toast-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>',
    };
    node.className = `toast ${kind}`;
    node.innerHTML = `${icons[kind] || icons.info}<span>${esc(message)}</span>`;
    const stackEl = $("#toasts");
    if (stackEl) stackEl.appendChild(node);
    window.setTimeout(() => {
      node.classList.add("out");
      window.setTimeout(() => node.remove(), 260);
    }, 4400);
  }

  async function api(path, { method = "GET", body, headers = {} } = {}) {
    const options = { method, headers: { Accept: "application/json", ...headers } };
    if (body !== undefined) {
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(body);
    }
    let response;
    try {
      response = await fetch(path, options);
    } catch (error) {
      throw new Error("Network error — the studio server is unreachable.");
    }
    let payload = null;
    try {
      payload = await response.json();
    } catch (error) {
      payload = null;
    }
    if (!response.ok) {
      const message =
        (payload && payload.error && (payload.error.detail || payload.error.message)) ||
        `Request failed with HTTP ${response.status}`;
      const error = new Error(message);
      error.status = response.status;
      throw error;
    }
    return payload;
  }

  /* -------------------------------- Tabs --------------------------------- */

  function initTabs() {
    $$(".tab-btn").forEach((button) => {
      button.addEventListener("click", () => activateTab(button.dataset.tab));
    });
    const hash = window.location.hash.replace("#", "");
    activateTab(hash || "factory", false);
  }

  function activateTab(name, updateHash = true) {
    if (!$(`#tab-${name}`)) name = "factory";
    $$(".tab-btn").forEach((button) => {
      const active = button.dataset.tab === name;
      button.classList.toggle("active", active);
      button.setAttribute("aria-selected", String(active));
    });
    $$(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${name}`);
    });
    if (updateHash) {
      window.history.replaceState(null, "", `#${name}`);
    }
    if (name === "validation") {
      refreshValidationSelects().catch(() => {});
      loadValidationHistory().catch(() => {});
    } else if (name === "arena") {
      renderProviderCards();
      updateArenaScope().catch(() => {});
    } else if (name === "findings") {
      loadFindings().catch((error) => toast(error.message, "error"));
    }
  }

  /* ------------------------------ Bootstrap ------------------------------ */

  async function loadHealth() {
    const pill = $("#system-pill");
    try {
      const data = await api("/healthz");
      pill.classList.remove("bad");
      pill.classList.add("ok");
      pill.innerHTML = `<i></i> online · v${esc(data.version)}`;
    } catch (error) {
      pill.classList.remove("ok");
      pill.classList.add("bad");
      pill.innerHTML = "<i></i> offline";
    }
  }

  async function loadProviders() {
    const data = await api("/api/providers");
    state.providers = data.providers || [];

    const arenaSelect = $("#arena-provider");
    const previous = arenaSelect.value;
    arenaSelect.innerHTML = state.providers
      .map(
        (provider) =>
          `<option value="${esc(provider.provider)}">${esc(provider.label)}${provider.available ? "" : " — key missing"}</option>`
      )
      .join("");
    const preferred =
      (previous && state.providers.some((item) => item.provider === previous) && previous) ||
      (state.providers.find((item) => item.provider === "gemini" && item.key_configured) || {}).provider ||
      "offline";
    arenaSelect.value = preferred;

    const findingsSelect = $("#findings-provider");
    const priorFilter = findingsSelect.value;
    findingsSelect.innerHTML =
      '<option value="">All providers</option>' +
      state.providers.map((provider) => `<option value="${esc(provider.provider)}">${esc(provider.label)}</option>`).join("");
    if (priorFilter) findingsSelect.value = priorFilter;

    renderProviderCards();
    updateArenaProviderUI();
  }

  function renderProviderCards() {
    const container = $("#provider-cards");
    if (!container || !state.providers.length) return;
    container.innerHTML = state.providers
      .map(
        (provider) => `
        <div class="provider-card ${provider.available ? "" : "unavailable"}">
          <div class="provider-top">
            <span class="provider-name">${esc(provider.label)}</span>
            <span class="provider-dot ${provider.available ? "live" : ""}" title="${provider.available ? "Configured" : "Key missing"}"></span>
          </div>
          <div class="provider-meta">${esc(provider.default_model)}</div>
          <div class="provider-desc">${esc(provider.description)}</div>
        </div>`
      )
      .join("");
  }

  function currentProvider() {
    return state.providers.find((item) => item.provider === $("#arena-provider").value);
  }

  function updateArenaProviderUI() {
    const provider = currentProvider();
    if (!provider) return;
    const model = $("#arena-model");
    const keyWrap = $("#arena-key-wrap");
    const hint = $("#arena-key-hint");
    model.placeholder = provider.default_model || "provider default";
    if (provider.requires_key) {
      keyWrap.classList.remove("hidden");
      hint.textContent = provider.key_configured
        ? "A server key is configured. An override here is optional and session-only."
        : "No server key configured. Paste a key — it is sent as a request header, never stored.";
    } else {
      keyWrap.classList.add("hidden");
      $("#arena-key").value = "";
    }
  }

  /* ------------------------------- Gallery ------------------------------- */

  async function loadTasks() {
    const params = new URLSearchParams({ limit: String(state.limit), offset: String(state.offset) });
    if (state.filters.difficulty) params.set("difficulty", state.filters.difficulty);
    if (state.filters.task_type) params.set("task_type", state.filters.task_type);
    const data = await api(`/api/tasks?${params.toString()}`);
    if (!data.items.length && state.offset > 0) {
      state.offset = Math.max(0, state.offset - state.limit);
      return loadTasks();
    }
    state.tasks = data.items;
    state.taskTotal = data.total;
    renderGallery();
  }

  function renderGallery() {
    const gallery = $("#task-gallery");
    const count = $("#gallery-count");
    const range = $("#gallery-range");
    const prev = $("#gallery-prev");
    const next = $("#gallery-next");

    count.textContent = `${state.taskTotal} task${state.taskTotal === 1 ? "" : "s"} · page ${Math.floor(state.offset / state.limit) + 1}`;
    const first = state.taskTotal === 0 ? 0 : state.offset + 1;
    const last = Math.min(state.offset + state.limit, state.taskTotal);
    range.textContent = `${first}–${last} of ${state.taskTotal}`;
    prev.disabled = state.offset <= 0;
    next.disabled = state.offset + state.limit >= state.taskTotal;

    if (!state.tasks.length) {
      gallery.innerHTML = `
        <div class="empty-state wide-empty">
          <div class="empty-glyph">&#9673;</div>
          <h3>Factory floor is empty</h3>
          <p>Generate a batch on the left. Each world compiles four task families and renders one deterministic P&amp;ID used by every task in that world.</p>
        </div>`;
      return;
    }

    gallery.innerHTML = state.tasks
      .map((task) => {
        const verdict = task.validation_verdict
          ? `<span class="thumb-verdict ${esc(task.validation_verdict)}">${esc(task.validation_verdict)}</span>`
          : "";
        return `
        <article class="task-card" data-task-id="${esc(task.task_id)}" tabindex="0" role="button" aria-label="Inspect task ${esc(task.task_id)}">
          <div class="task-thumb">
            <img src="${esc(task.image_url)}" alt="P&amp;ID schematic for ${esc(task.task_id)}" loading="lazy">
            ${verdict}
          </div>
          <div class="task-body">
            <div class="chip-row">${typeChip(task.task_type)}${tierChip(task.difficulty)}</div>
            <p class="task-question">${esc(task.question)}</p>
            <div class="task-footer">
              <span class="answer-mini">GT <strong>${esc(task.answer_display)}</strong></span>
              <span class="mini-btn">Inspect</span>
            </div>
          </div>
        </article>`;
      })
      .join("");
  }

  /* ------------------------------ Task modal ----------------------------- */

  async function openTaskDetail(taskId) {
    try {
      const task = await api(`/api/tasks/${encodeURIComponent(taskId)}`);
      state.currentTask = task;
      renderTaskModal(task);
      $("#task-modal").classList.remove("hidden");
      syncScrollLock();
    } catch (error) {
      toast(error.message, "error");
    }
  }

  function renderTaskModal(task) {
    $("#task-modal-title").textContent = task.task_id;
    const notes = task.generation_notes
      ? `<h3>Generation notes</h3><p class="question-text">${esc(task.generation_notes)}</p>`
      : "";
    $("#task-modal-body").innerHTML = `
      <div class="detail-grid">
        <figure class="detail-figure">
          <img class="zoomable" src="${esc(task.image_url)}" alt="Rendered P&amp;ID schematic for ${esc(task.task_id)}">
          <figcaption>
            ${esc(task.image_path)} &middot; sha256 ${esc(task.image_sha256)}
          </figcaption>
        </figure>
        <div class="detail-copy">
          <div class="chip-row">${typeChip(task.task_type)}${tierChip(task.difficulty)}</div>
          <h3>Question</h3>
          <p class="question-text">${esc(task.question)}</p>
          <div class="answer-panel">
            <span>Deterministic<br>ground truth</span>
            <strong>${esc(task.ground_truth.display)}</strong>
          </div>
          <div class="kv-grid">
            <div><span>Task ID</span><code>${esc(task.task_id)}</code></div>
            <div><span>Batch</span><code>${esc(task.batch_id)}</code></div>
            <div><span>World</span><code>${esc(task.world.world_id)}</code></div>
            <div><span>Seed</span><code>${esc(task.seed)}</code></div>
            <div><span>Answer kind</span><code>${esc(task.ground_truth.kind)}</code></div>
            <div><span>Created</span><code>${esc(formatTime(task.created_at))}</code></div>
          </div>
          <h3>Query context</h3>
          <pre class="code-block">${esc(JSON.stringify(task.query, null, 2))}</pre>
          ${notes}
          <div class="detail-actions">
            <button class="primary-btn" type="button" data-validate-task="${esc(task.task_id)}">Run mutation test</button>
            <a class="ghost-btn" href="/api/tasks/${encodeURIComponent(task.task_id)}" target="_blank" rel="noreferrer">Raw JSON</a>
            <a class="ghost-btn" href="/api/worlds/${encodeURIComponent(task.world.world_id)}" target="_blank" rel="noreferrer">World state</a>
          </div>
          <details>
            <summary>Metadata</summary>
            <pre class="raw-output">${esc(JSON.stringify(task.metadata || {}, null, 2))}</pre>
          </details>
        </div>
      </div>`;
  }

  function closeTaskModal() {
    $("#task-modal").classList.add("hidden");
    syncScrollLock();
  }

  function syncScrollLock() {
    const modalOpen = !$("#task-modal").classList.contains("hidden");
    const lightboxOpen = !$("#lightbox").classList.contains("hidden");
    document.body.classList.toggle("no-scroll", modalOpen || lightboxOpen);
  }

  /* ------------------------------- Lightbox ------------------------------ */

  function openLightbox(src) {
    if (!src) return;
    $("#lightbox-img").src = src;
    $("#lightbox").classList.remove("hidden");
    syncScrollLock();
  }

  function closeLightbox() {
    $("#lightbox").classList.add("hidden");
    $("#lightbox-img").src = "";
    syncScrollLock();
  }

  /* ----------------------------- Validation ------------------------------ */

  async function ensureAllTasks(force = false) {
    if (force || !state.allTasks.length) {
      const data = await api("/api/tasks?limit=200");
      state.allTasks = data.items || [];
      if (!state.latestBatchId && state.allTasks.length) {
        state.latestBatchId = state.allTasks[0].batch_id;
      }
    }
    return state.allTasks;
  }

  async function refreshValidationSelects() {
    const select = $("#validation-task");
    if (!select) return;
    const previous = select.value;
    let tasks;
    try {
      tasks = await ensureAllTasks(!state.allTasks.length);
    } catch (error) {
      return;
    }
    select.innerHTML =
      '<option value="">Select a task…</option>' +
      tasks
        .map(
          (task) =>
            `<option value="${esc(task.task_id)}">${esc(task.task_id)} · ${esc(typeLabel(task.task_type))} · ${esc(task.answer_display)}</option>`
        )
        .join("");
    if (previous && tasks.some((task) => task.task_id === previous)) {
      select.value = previous;
    }
  }

  async function loadValidationHistory() {
    const data = await api("/api/validations?limit=8");
    state.validationHistory = data.items || [];
    renderValidationHistory();
  }

  function renderValidationHistory() {
    const container = $("#validation-history");
    if (!state.validationHistory.length) {
      container.innerHTML = '<p class="muted small-note">No audits recorded yet.</p>';
      return;
    }
    container.innerHTML = state.validationHistory
      .map(
        (report) => `
        <button class="history-item" type="button" data-history-task="${esc(report.task_id)}">
          <span style="min-width:0">
            <span class="history-id">${esc(report.task_id)}</span>
            <span class="history-sub">${esc(shortSha(report.mutation ? report.mutation.sha256_after : ""))} · ${ms(report.duration_ms)}</span>
          </span>
          <span class="verdict-pill ${esc(report.verdict)}">${esc(report.verdict)}</span>
        </button>`
      )
      .join("");
  }

  async function runValidation(taskId) {
    if (!taskId) {
      toast("Select a task to audit first.", "warn");
      return;
    }
    const button = $("#validation-run");
    setBusy(button, true, "Auditing…");
    try {
      const report = await api("/api/validate", { method: "POST", body: { task_id: taskId } });
      state.validationReport = report;
      await displayValidationReport(report);
      toast(
        `Audit ${String(report.verdict).toUpperCase()} — ${report.checks.filter((check) => check.passed).length}/${report.checks.length} checks passed.`,
        report.verdict === "pass" ? "success" : "error"
      );
      await Promise.allSettled([loadTasks(), loadValidationHistory()]);
      state.allTasks = [];
      await refreshValidationSelects();
      const select = $("#validation-task");
      if (select) select.value = taskId;
    } catch (error) {
      toast(error.message, "error");
    } finally {
      setBusy(button, false, "Run mutation test");
    }
  }

  async function getTaskFor(report) {
    if (state.currentTask && state.currentTask.task_id === report.task_id) return state.currentTask;
    const cached = state.allTasks.find((task) => task.task_id === report.task_id);
    if (cached) return cached;
    try {
      return await api(`/api/tasks/${encodeURIComponent(report.task_id)}`);
    } catch (error) {
      return null;
    }
  }

  async function displayValidationReport(report) {
    const container = $("#validation-output");
    const task = await getTaskFor(report);
    const originalUrl = task ? task.image_url : "";
    const passed = report.checks.filter((check) => check.passed).length;

    const checkRows = report.checks
      .map(
        (check) => `
        <tr>
          <td><span class="check-status ${check.passed ? "ok" : "bad"}">${check.passed ? "PASS" : "FAIL"}</span></td>
          <td>${esc(String(check.name).replace(/_/g, " "))}</td>
          <td>${esc(check.detail)}</td>
        </tr>`
      )
      .join("");

    let mutationHtml = `
      <div class="mutation-panel">
        <h3>Mutation evidence</h3>
        <p class="mutation-sub">No single-valve mutation candidate was found for this task. The generator rejects such tasks, so this should not occur in persisted batches.</p>
      </div>`;

    if (report.mutation) {
      const mutation = report.mutation;
      const afterAnswer = mutation.answer_after ? mutation.answer_after.display : "no well-posed answer";
      mutationHtml = `
        <div class="mutation-panel">
          <h3>Mutation evidence — ${esc(mutation.valve_id)}</h3>
          <p class="mutation-sub">${esc(mutation.description)}. The stale answer must no longer be equivalent after re-solving the mutated world.</p>
          <div class="mutation-figures">
            <figure class="mutation-figure">
              <img class="zoomable" src="${esc(originalUrl)}" alt="Original schematic">
              <figcaption><strong>Before</strong>sha256 ${esc(mutation.sha256_before)}</figcaption>
            </figure>
            <figure class="mutation-figure">
              <img class="zoomable" src="${esc(mutation.mutated_image_url || "")}" alt="Mutated schematic">
              <figcaption><strong>After · ${esc(mutation.to_state)}</strong>sha256 ${esc(mutation.sha256_after)}</figcaption>
            </figure>
          </div>
          <div class="metric-grid">
            <div class="metric"><span>Valve transition</span><strong>${esc(mutation.valve_id)} · ${esc(mutation.from_state)} → ${esc(mutation.to_state)}</strong></div>
            <div class="metric"><span>Pixels changed</span><strong>${(Number(mutation.pixels_changed_ratio) * 100).toFixed(3)}%</strong></div>
            <div class="metric"><span>Answer before</span><strong>${esc(mutation.answer_before.display)}</strong></div>
            <div class="metric"><span>Answer after</span><strong>${esc(afterAnswer)}</strong></div>
            <div class="metric"><span>Stale answer still valid?</span><strong class="${mutation.stale_answer_still_valid ? "bad" : "good"}">${mutation.stale_answer_still_valid ? "YES — FAIL" : "NO — REJECTED"}</strong></div>
            <div class="metric"><span>Image hash changed?</span><strong class="${mutation.sha256_before !== mutation.sha256_after ? "good" : "bad"}">${mutation.sha256_before !== mutation.sha256_after ? "YES" : "NO"}</strong></div>
          </div>
          <details>
            <summary>Validation report JSON</summary>
            <pre class="raw-output">${esc(JSON.stringify(report, null, 2))}</pre>
          </details>
        </div>`;
    }

    container.innerHTML = `
      <div class="verdict-banner ${esc(report.verdict)}">
        <div>
          <span class="micro-label">MUTATION AUDIT</span>
          <h2>${esc(String(report.verdict).toUpperCase())}</h2>
          <span class="micro-label">${passed}/${report.checks.length} checks passed</span>
        </div>
        <div class="verdict-meta">
          ${esc(report.task_id)}<br>
          answer ${esc(report.recomputed_answer ? report.recomputed_answer.display : "unresolved")}<br>
          ${ms(report.duration_ms)} · ${esc(formatTime(report.created_at))}<br>
          ${esc(report.validation_id)}
        </div>
      </div>
      <table class="check-table">
        <thead><tr><th>Status</th><th>Check</th><th>Evidence</th></tr></thead>
        <tbody>${checkRows}</tbody>
      </table>
      ${mutationHtml}`;
  }

  async function showHistoryReport(taskId) {
    const report =
      state.validationHistory.find((item) => item.task_id === taskId && item.verdict) ||
      null;
    if (!report) return;
    state.validationReport = report;
    await displayValidationReport(report);
    const select = $("#validation-task");
    if (select) select.value = taskId;
  }

  /* -------------------------------- Arena -------------------------------- */

  async function updateArenaScope() {
    const scope = $("#arena-scope").value;
    const manual = $("#arena-manual");
    const count = $("#arena-scope-count");
    if (scope !== "manual") {
      manual.classList.add("hidden");
      return;
    }
    manual.classList.remove("hidden");
    const tasks = await ensureAllTasks();
    if (!state.manualSelection.size) {
      const batchId = state.latestBatchId || (tasks[0] && tasks[0].batch_id);
      tasks.filter((task) => task.batch_id === batchId).forEach((task) => state.manualSelection.add(task.task_id));
    }
    $("#arena-manual-list").innerHTML = tasks.length
      ? tasks
          .map(
            (task) => `
          <label class="manual-item" title="${esc(task.task_id)}">
            <input type="checkbox" value="${esc(task.task_id)}" ${state.manualSelection.has(task.task_id) ? "checked" : ""}>
            <span>${esc(task.task_id)} · ${esc(typeLabel(task.task_type))} · ${esc(tierLabel(task.difficulty))}</span>
          </label>`
          )
          .join("")
      : '<p class="muted small-note">No tasks available.</p>';
    count.textContent = `${state.manualSelection.size} selected`;
  }

  async function resolveArenaTaskIds() {
    const scope = $("#arena-scope").value;
    const tasks = await ensureAllTasks();
    if (scope === "manual") {
      return tasks.filter((task) => state.manualSelection.has(task.task_id)).map((task) => task.task_id);
    }
    if (scope === "all") return tasks.map((task) => task.task_id);
    const batchId = state.latestBatchId || (tasks[0] && tasks[0].batch_id);
    return tasks.filter((task) => task.batch_id === batchId).map((task) => task.task_id);
  }

  async function runArena() {
    if (state.busyArena) return;
    const provider = currentProvider();
    if (!provider) {
      toast("Provider list is not loaded yet.", "error");
      return;
    }
    const modes = [];
    if ($("#mode-vision").checked) modes.push("vision");
    if ($("#mode-blind").checked) modes.push("blind");
    if (!modes.length) {
      toast("Select at least one mode.", "warn");
      return;
    }
    const key = $("#arena-key").value.trim();
    if (provider.requires_key && !key && !provider.key_configured) {
      toast(`${provider.label} needs an API key. Paste one for this run or configure it in the environment.`, "error");
      $("#arena-key").focus();
      return;
    }
    let taskIds;
    try {
      taskIds = await resolveArenaTaskIds();
    } catch (error) {
      toast(error.message, "error");
      return;
    }
    if (!taskIds.length) {
      toast("The selected scope contains no tasks.", "warn");
      return;
    }
    if (taskIds.length > 100) {
      toast(`Scope selects ${taskIds.length} tasks; the server limit is 100. Narrow the scope.`, "error");
      return;
    }

    const button = $("#arena-run");
    const progress = $("#arena-progress");
    state.busyArena = true;
    setBusy(button, true, "Benchmarking…");
    progress.classList.remove("hidden");
    const model = $("#arena-model").value.trim();

    try {
      for (const mode of modes) {
        progress.textContent = `Running ${mode} evaluation · ${provider.label} · ${taskIds.length} tasks…`;
        const payload = { task_ids: taskIds, provider: provider.provider, mode };
        if (model) payload.model = model;
        try {
          const response = await api("/api/evaluate", {
            method: "POST",
            body: payload,
            headers: key ? { "X-Provider-Api-Key": key } : {},
          });
          state.arenaRuns.unshift(response);
          renderArenaRuns();
          toast(
            `${provider.label} · ${modeLabel(mode)} → ${pct(response.summary.accuracy)} (${response.summary.correct}/${response.summary.evaluated})`,
            "success"
          );
        } catch (error) {
          toast(`${modeLabel(mode)} run failed: ${error.message}`, "error");
        }
      }
    } finally {
      state.busyArena = false;
      setBusy(button, false, "Run benchmark");
      progress.classList.add("hidden");
    }
  }

  function orderedStats(items, order) {
    const map = new Map((items || []).map((item) => [item.key, item]));
    const result = [];
    order.forEach((key) => {
      if (map.has(key)) {
        result.push(map.get(key));
        map.delete(key);
      }
    });
    map.forEach((value) => result.push(value));
    return result;
  }

  function barsHtml(stats, { order = [], labelFn = (key) => key, empty = "No data." } = {}) {
    if (!stats || !stats.length) return `<p class="bar-empty">${esc(empty)}</p>`;
    return orderedStats(stats, order)
      .map((item) => {
        const accuracy = Number(item.accuracy || 0);
        return `
        <div class="bar-row">
          <div class="bar-head">
            <span class="bar-label">${esc(labelFn(item.key))} <span style="color:var(--dim)">(${item.correct}/${item.evaluated})</span></span>
            <span class="bar-value">${pct(accuracy)}</span>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.max(0, Math.min(100, accuracy * 100)).toFixed(1)}%"></div></div>
        </div>`;
      })
      .join("");
  }

  function renderArenaRuns() {
    const container = $("#arena-results");
    if (!state.arenaRuns.length) return;
    container.innerHTML = state.arenaRuns.map(arenaRunHtml).join("");
  }

  function arenaRunHtml(run) {
    const summary = run.summary;
    const accuracy = Number(summary.accuracy || 0);
    const simulated = (run.results || []).some((result) => result.simulated);
    const warnings = (run.warnings || [])
      .map((warning) => `<div>${esc(warning)}</div>`)
      .join("");
    const results = (run.results || [])
      .map((result) => {
        const statusBadge = verdictBadge(result.status === "error" ? "error" : result.correct);
        const errorText = result.error_message ? `[${result.error_type || "error"}] ${result.error_message}\n\n` : "";
        return `
        <details class="result-item">
          <summary>
            ${statusBadge}
            <span class="result-id">${esc(result.task_id)}</span>
            <span class="result-pred">pred <strong>${esc(result.extracted_answer || "—")}</strong></span>
            <span class="result-truth">truth ${esc(result.ground_truth_display)}</span>
            <span class="result-latency">${ms(result.latency_ms)}</span>
          </summary>
          <pre class="raw-output">${esc(errorText + (result.predicted_raw || "(empty response)"))}</pre>
        </details>`;
      })
      .join("");

    return `
      <article class="arena-run panel">
        <div class="arena-run-head">
          <div>
            <h3>${esc(providerLabel(run.provider))} · ${esc(run.model)}${simulated ? '<span class="simulated-flag">SIMULATED</span>' : ""}</h3>
            <p class="arena-run-sub">
              <span class="mode-tag ${esc(run.mode)}">${esc(modeLabel(run.mode))} mode</span>
              &nbsp;·&nbsp; ${esc(formatTime(run.results && run.results[0] ? run.results[0].created_at : new Date().toISOString()))}
              &nbsp;·&nbsp; ${esc(run.evaluation_batch_id)}
            </p>
          </div>
          <div class="score-block">
            <div class="donut" style="--pct:${(accuracy * 100).toFixed(1)}">
              <span class="donut-value">${pct(accuracy)}</span>
              <span class="donut-label">ACCURACY</span>
            </div>
            <div class="arena-metrics">
              <div class="arena-metric"><span>Correct</span><strong class="good">${summary.correct}/${summary.evaluated}</strong></div>
              <div class="arena-metric"><span>Errors</span><strong class="${summary.errored ? "bad" : ""}">${summary.errored}</strong></div>
              <div class="arena-metric"><span>Avg latency</span><strong>${ms(summary.avg_latency_ms)}</strong></div>
            </div>
          </div>
        </div>
        ${warnings ? `<div class="warning-list">${warnings}</div>` : ""}
        <div class="breakdown-grid">
          <div>
            <h4>By task type</h4>
            ${barsHtml(summary.by_task_type, { order: TYPE_ORDER, labelFn: typeLabel })}
          </div>
          <div>
            <h4>By difficulty tier</h4>
            ${barsHtml(summary.by_difficulty, { order: TIER_ORDER, labelFn: tierLabel })}
          </div>
        </div>
        <div class="result-list">${results || '<p class="bar-empty">No results.</p>'}</div>
      </article>`;
  }

  /* ------------------------------- Findings ------------------------------ */

  function failureCategory(result) {
    if (result.status === "error") return "provider_or_timeout";
    if (result.correct === true) return "correct";
    if (!result.extracted_answer) return "answer_format_failure";
    if (result.error_type && FAILURE_LABELS[result.error_type]) return result.error_type;
    const fallback = {
      flow_reachability: "path_tracing_error",
      fault_isolation: "fault_isolation_error",
      conditional_counting: "counting_error",
      compliance_check: "compliance_mismatch",
    };
    return fallback[result.task_type] || "unknown_error";
  }

  async function loadFindings() {
    const params = new URLSearchParams({ limit: "500" });
    const provider = $("#findings-provider").value;
    const mode = $("#findings-mode").value;
    const difficulty = $("#findings-difficulty").value;
    const taskType = $("#findings-task-type").value;
    if (provider) params.set("provider", provider);
    if (mode) params.set("mode", mode);
    if (difficulty) params.set("difficulty", difficulty);
    if (taskType) params.set("task_type", taskType);
    const data = await api(`/api/results?${params.toString()}`);
    state.findings = data.results || [];
    state.findingsSummary = data.summary;
    renderFindings(data.total);
  }

  function renderFindings(total) {
    const summary = state.findingsSummary;
    const results = state.findings;
    const kpis = $("#findings-kpis");
    const insights = $("#findings-insights");
    const typeContainer = $("#findings-by-type");
    const failureContainer = $("#findings-failures");
    const tableWrap = $("#findings-table-wrap");
    $("#findings-sample").textContent = `${summary.evaluated} evaluated`;
    $("#findings-total").textContent = `${total} persisted result${total === 1 ? "" : "s"}`;

    if (!summary || !results.length) {
      kpis.innerHTML = `
        <div class="kpi-card"><span>Evaluated</span><strong>0</strong><small>No stored responses</small></div>
        <div class="kpi-card"><span>Accuracy</span><strong>—</strong><small>Run the arena first</small></div>
        <div class="kpi-card"><span>Errors</span><strong>0</strong><small>Provider failures</small></div>
        <div class="kpi-card"><span>Avg latency</span><strong>—</strong><small>Measured round trip</small></div>`;
      insights.innerHTML = "";
      typeContainer.innerHTML = '<p class="bar-empty">No results yet.</p>';
      failureContainer.innerHTML = '<p class="bar-empty">No failures recorded.</p>';
      tableWrap.innerHTML = '<p class="muted">No evaluations recorded yet. Run the arena or the headless pipeline.</p>';
      $("#findings-export").disabled = true;
      return;
    }
    $("#findings-export").disabled = false;

    kpis.innerHTML = `
      <div class="kpi-card"><span>Responses</span><strong>${summary.total}</strong><small>${summary.evaluated} evaluated · ${summary.errored} errored</small></div>
      <div class="kpi-card accent"><span>Accuracy</span><strong>${pct(summary.accuracy)}</strong><small>${summary.correct} correct of ${summary.evaluated}</small></div>
      <div class="kpi-card ${summary.errored ? "bad" : "good"}"><span>Errors</span><strong>${summary.errored}</strong><small>provider failures / timeouts</small></div>
      <div class="kpi-card"><span>Avg latency</span><strong>${ms(summary.avg_latency_ms)}</strong><small>per evaluated response</small></div>
      <div class="kpi-card"><span>Modes</span><strong>${summary.by_mode.length}</strong><small>${summary.by_mode.map((group) => `${modeLabel(group.key)} ${pct(group.accuracy)}`).join(" · ")}</small></div>`;

    insights.innerHTML = buildInsights(summary, results)
      .map((insight) => `<div class="insight-card"><h4>${esc(insight.title)}</h4><p>${esc(insight.text)}</p></div>`)
      .join("");

    typeContainer.innerHTML = barsHtml(summary.by_task_type, {
      order: TYPE_ORDER,
      labelFn: typeLabel,
      empty: "No task-type data.",
    });

    const counts = {};
    results.forEach((result) => {
      const category = failureCategory(result);
      if (category === "correct") return;
      counts[category] = (counts[category] || 0) + 1;
    });
    const failures = Object.entries(counts).sort((a, b) => b[1] - a[1]);
    const maxFailure = failures.length ? failures[0][1] : 1;
    failureContainer.innerHTML = failures.length
      ? failures
          .map(
            ([category, count]) => `
        <div class="bar-row">
          <div class="bar-head">
            <span class="bar-label">${esc(FAILURE_LABELS[category] || category)}</span>
            <span class="bar-value">${count}</span>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.max(4, (count / maxFailure) * 100).toFixed(1)}%"></div></div>
        </div>`
          )
          .join("")
      : '<p class="bar-empty">No failures in this slice. Every evaluated response was correct.</p>';

    tableWrap.innerHTML = `
      <table class="ledger-table">
        <thead>
          <tr>
            <th>Time</th><th>Task</th><th>Provider / model</th><th>Mode</th>
            <th>Tier</th><th>Type</th><th>Predicted</th><th>Truth</th>
            <th>Verdict</th><th>Latency</th><th>Raw</th>
          </tr>
        </thead>
        <tbody>
          ${results
            .map(
              (result) => `
            <tr>
              <td class="cell-mono">${esc(formatTime(result.created_at))}</td>
              <td class="cell-mono" title="${esc(result.task_id)}">${esc(result.task_id.slice(-18))}</td>
              <td class="cell-mono">${esc(result.provider)} / ${esc(result.model)}</td>
              <td class="cell-mono">${esc(modeLabel(result.mode))}</td>
              <td>${tierChip(result.difficulty)}</td>
              <td>${typeChip(result.task_type)}</td>
              <td class="cell-pred">${esc(result.extracted_answer || "—")}</td>
              <td class="cell-pred">${esc(result.ground_truth_display)}</td>
              <td>${verdictBadge(result.status === "error" ? "error" : result.correct)}</td>
              <td class="cell-mono">${ms(result.latency_ms)}</td>
              <td class="cell-raw">
                <details>
                  <summary>raw</summary>
                  <pre class="raw-output">${esc(
                    (result.error_message ? `[${result.error_type}] ${result.error_message}\n\n` : "") +
                      (result.predicted_raw || "—")
                  )}</pre>
                </details>
              </td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>
      <div class="table-scroll-hint">Showing ${results.length} of ${total} persisted results (server cap 500).</div>`;
  }

  function buildInsights(summary, results) {
    const insights = [];
    const byMode = Object.fromEntries((summary.by_mode || []).map((group) => [group.key, group]));
    if (byMode.vision || byMode.blind) {
      if (byMode.vision && byMode.blind) {
        const gap = (byMode.vision.accuracy - byMode.blind.accuracy) * 100;
        insights.push({
          title: "Vision vs blind",
          text:
            `Vision ${pct(byMode.vision.accuracy)} (${byMode.vision.correct}/${byMode.vision.evaluated}) vs ` +
            `blind ${pct(byMode.blind.accuracy)} (${byMode.blind.correct}/${byMode.blind.evaluated}). ` +
            `The drawing access ${gap >= 0 ? "adds" : "subtracts"} ${Math.abs(gap).toFixed(1)} accuracy points in this slice.`,
        });
      } else if (byMode.vision) {
        insights.push({
          title: "Vision only",
          text: `Vision accuracy ${pct(byMode.vision.accuracy)} across ${byMode.vision.evaluated} evaluated responses. Run blind mode on the same tasks to isolate visual access.`,
        });
      } else {
        insights.push({
          title: "Blind only",
          text: `Blind accuracy ${pct(byMode.blind.accuracy)} across ${byMode.blind.evaluated} evaluated responses. Blind mode suppresses the image and measures textual priors alone.`,
        });
      }
    }

    const tiers = (summary.by_difficulty || []).filter((group) => group.evaluated > 0);
    if (tiers.length) {
      const ranked = [...tiers].sort((a, b) => a.accuracy - b.accuracy);
      const worst = ranked[0];
      const best = ranked[ranked.length - 1];
      insights.push({
        title: "Difficulty frontier",
        text:
          `Weakest slice: ${tierLabel(worst.key)} at ${pct(worst.accuracy)} (${worst.correct}/${worst.evaluated}). ` +
          `Strongest: ${tierLabel(best.key)} at ${pct(best.accuracy)}. ` +
          (worst.key === "degraded_scan"
            ? "Scan noise and rotation measurably degrade the visual channel."
            : "Clutter and geometry remain the main confounders."),
      });
    }

    const counts = {};
    results.forEach((result) => {
      const category = failureCategory(result);
      if (category === "correct") return;
      counts[category] = (counts[category] || 0) + 1;
    });
    const top = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
    if (top) {
      insights.push({
        title: "Dominant failure mode",
        text: `${FAILURE_LABELS[top[0]] || top[0]} accounts for ${top[1]} of ${results.filter((result) => failureCategory(result) !== "correct").length} non-correct responses. Open the ledger row to read the model's reasoning.`,
      });
    } else {
      insights.push({
        title: "No observed failures",
        text: "Every evaluated response in this slice was graded correct. Expand the task scope or add degraded tiers to surface failure modes.",
      });
    }

    if (results.some((result) => result.simulated)) {
      insights.push({
        title: "Simulated data",
        text: "At least one response came from the offline simulator and is labeled SIMULATED. Its accuracy is deterministic and illustrative, not a frontier-model measurement.",
      });
    }
    return insights;
  }

  function exportFindingsCsv() {
    if (!state.findings.length) {
      toast("Nothing to export.", "warn");
      return;
    }
    const header = [
      "provider", "model", "mode", "task_id", "task_type", "difficulty",
      "status", "correct", "extracted_answer", "ground_truth", "error_type", "latency_ms", "created_at",
    ];
    const cell = (value) => `"${String(value === null || value === undefined ? "" : value).replace(/"/g, '""')}"`;
    const rows = state.findings.map((result) =>
      [
        result.provider, result.model, result.mode, result.task_id, result.task_type,
        result.difficulty, result.status, result.correct, result.extracted_answer,
        result.ground_truth_display, result.error_type, result.latency_ms, result.created_at,
      ].map(cell).join(",")
    );
    const csv = [header.join(","), ...rows].join("\r\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `pid_findings_${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 2000);
    toast(`Exported ${state.findings.length} results.`, "success");
  }

  /* ------------------------------- Binds --------------------------------- */

  function bindGlobalEvents() {
    $("#generate-form").addEventListener("submit", async (event) => {
      event.preventDefault();
      const taskTypes = $$('input[name="task-type"]:checked').map((input) => input.value);
      if (!taskTypes.length) {
        toast("Select at least one task type.", "warn");
        return;
      }
      const payload = {
        worlds: Number($("#gen-worlds").value),
        difficulty: $("#gen-difficulty").value,
        task_types: taskTypes,
      };
      const seedRaw = $("#gen-seed").value.trim();
      if (seedRaw !== "") payload.seed = Number(seedRaw);

      const button = $("#generate-btn");
      setBusy(button, true, "Generating…");
      try {
        const data = await api("/api/generate", { method: "POST", body: payload });
        state.latestBatchId = data.batch_id;
        state.factoryMeta = data;
        state.filters = { difficulty: "", task_type: "" };
        $("#gallery-difficulty").value = "";
        $("#gallery-type").value = "";
        state.offset = 0;
        state.allTasks = [];
        renderFactoryMeta(data);
        toast(`Generated ${data.task_count} verified tasks across ${data.world_count} world${data.world_count === 1 ? "" : "s"}.`, "success");
        await loadTasks();
        await refreshValidationSelects();
        await loadValidationHistory().catch(() => {});
      } catch (error) {
        toast(error.message, "error");
      } finally {
        setBusy(button, false, "Generate batch");
      }
    });

    $("#gallery-refresh").addEventListener("click", () => {
      loadTasks().catch((error) => toast(error.message, "error"));
    });
    $("#gallery-difficulty").addEventListener("change", (event) => {
      state.filters.difficulty = event.target.value;
      state.offset = 0;
      loadTasks().catch((error) => toast(error.message, "error"));
    });
    $("#gallery-type").addEventListener("change", (event) => {
      state.filters.task_type = event.target.value;
      state.offset = 0;
      loadTasks().catch((error) => toast(error.message, "error"));
    });
    $("#gallery-prev").addEventListener("click", () => {
      state.offset = Math.max(0, state.offset - state.limit);
      loadTasks().catch((error) => toast(error.message, "error"));
    });
    $("#gallery-next").addEventListener("click", () => {
      state.offset += state.limit;
      loadTasks().catch((error) => toast(error.message, "error"));
    });

    const gallery = $("#task-gallery");
    gallery.addEventListener("click", (event) => {
      const card = event.target.closest(".task-card");
      if (card) openTaskDetail(card.dataset.taskId);
    });
    gallery.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      const card = event.target.closest(".task-card");
      if (card) {
        event.preventDefault();
        openTaskDetail(card.dataset.taskId);
      }
    });

    $("#task-modal-close").addEventListener("click", closeTaskModal);
    $("#task-modal").addEventListener("click", (event) => {
      if (event.target.id === "task-modal") closeTaskModal();
    });

    $("#validation-run").addEventListener("click", () => runValidation($("#validation-task").value));
    $("#validation-history-refresh").addEventListener("click", () => {
      loadValidationHistory().catch((error) => toast(error.message, "error"));
    });
    $("#validation-history").addEventListener("click", (event) => {
      const item = event.target.closest("[data-history-task]");
      if (item) showHistoryReport(item.dataset.historyTask).catch((error) => toast(error.message, "error"));
    });

    $("#arena-provider").addEventListener("change", updateArenaProviderUI);
    $("#arena-scope").addEventListener("change", () => {
      updateArenaScope().catch((error) => toast(error.message, "error"));
    });
    $("#arena-manual-list").addEventListener("change", (event) => {
      const input = event.target.closest('input[type="checkbox"]');
      if (!input) return;
      if (input.checked) state.manualSelection.add(input.value);
      else state.manualSelection.delete(input.value);
      $("#arena-scope-count").textContent = `${state.manualSelection.size} selected`;
    });
    $("#arena-run").addEventListener("click", runArena);

    ["#findings-provider", "#findings-mode", "#findings-difficulty", "#findings-task-type"].forEach((selector) => {
      $(selector).addEventListener("change", () => {
        loadFindings().catch((error) => toast(error.message, "error"));
      });
    });
    $("#findings-refresh").addEventListener("click", () => {
      loadFindings().catch((error) => toast(error.message, "error"));
    });
    $("#findings-export").addEventListener("click", exportFindingsCsv);

    $("#refresh-all").addEventListener("click", async () => {
      const button = $("#refresh-all");
      setBusy(button, true, "Refreshing…");
      state.allTasks = [];
      try {
        await Promise.allSettled([loadHealth(), loadProviders(), loadTasks(), loadValidationHistory()]);
        await refreshValidationSelects();
        if ($("#tab-findings").classList.contains("active")) await loadFindings();
        toast("Studio data refreshed.", "success");
      } catch (error) {
        toast(error.message, "error");
      } finally {
        setBusy(button, false, "Refresh");
      }
    });

    $("#lightbox-close").addEventListener("click", (event) => {
      event.stopPropagation();
      closeLightbox();
    });
    $("#lightbox").addEventListener("click", closeLightbox);

    document.addEventListener("click", (event) => {
      const validateButton = event.target.closest("[data-validate-task]");
      if (validateButton) {
        event.preventDefault();
        const taskId = validateButton.dataset.validateTask;
        closeTaskModal();
        activateTab("validation");
        const select = $("#validation-task");
        if (select) select.value = taskId;
        runValidation(taskId);
        return;
      }
      const zoomable = event.target.closest("img.zoomable");
      if (zoomable) {
        openLightbox(zoomable.src);
      }
    });

    document.addEventListener("keydown", (event) => {
      if (event.key !== "Escape") return;
      if (!$("#lightbox").classList.contains("hidden")) {
        closeLightbox();
        return;
      }
      if (!$("#task-modal").classList.contains("hidden")) closeTaskModal();
    });
  }

  function renderFactoryMeta(data) {
    const container = $("#factory-meta");
    const tiers = data.difficulty === "mixed" ? "rotating tiers" : data.difficulty;
    container.innerHTML = `
      <p class="meta-title">Batch ${esc(data.batch_id)}</p>
      <div class="meta-grid">
        <div><span>Seed</span><strong>${esc(data.seed)}</strong></div>
        <div><span>Tier</span><strong>${esc(tiers)}</strong></div>
        <div><span>Worlds</span><strong>${esc(data.world_count)}</strong></div>
        <div><span>Tasks</span><strong>${esc(data.task_count)}</strong></div>
        <div><span>Duration</span><strong>${ms(data.duration_ms)}</strong></div>
        <div><span>Verified</span><strong>100%</strong></div>
      </div>
      <p>Every task in this batch passed symbolic re-solving and mutation existence checks before persistence.</p>`;
  }

  /* --------------------------------- Boot -------------------------------- */

  document.addEventListener("DOMContentLoaded", async () => {
    initTheme();
    initTabs();
    bindGlobalEvents();
    loadHealth();
    try {
      await loadProviders();
    } catch (error) {
      toast(error.message, "error");
    }
    try {
      await loadTasks();
    } catch (error) {
      toast(error.message, "error");
    }
    loadValidationHistory().catch(() => {});
    refreshValidationSelects().catch(() => {});

    const themeToggle = $("#theme-toggle");
    if (themeToggle) themeToggle.addEventListener("click", toggleTheme);
  });
})();
