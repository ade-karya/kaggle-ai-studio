/* Kaggle AI Studio — frontend */
(() => {
  "use strict";

  // ---------------------------------------------------------------------
  // Constants & state
  // ---------------------------------------------------------------------

  const TITLES = {
    dashboard: "Dashboard",
    chat: "Chat",
    benchmarks: "Benchmark",
    models: "Models",
    provider: "Provider API",
    about: "Tentang",
  };

  const PROVIDER_LABEL = {
    Google: "Google",
    Anthropic: "Anthropic",
    OpenAI: "OpenAI",
    Meta: "Meta",
    Mistral: "Mistral",
  };

  const PREFERRED_MODELS = [
    "google/gemini-3.5-flash-lite",
    "google/gemini-3.6-flash",
    "anthropic/claude-sonnet-5@default",
  ];

  const state = {
    view: "dashboard",
    status: null,
    quota: null,
    usage: null,
    models: [],
    tasks: [],
    engine: null,
    probeRunning: false,
    modelFilter: "",
    modelsAvailableOnly: localStorage.getItem("kas.models.availableOnly") !== "0",
    chat: {
      mode: localStorage.getItem("kas.chat.mode") || "local",
      messages: [],
      model: localStorage.getItem("kas.chat.model") || "google/gemini-3.5-flash-lite",
      system: localStorage.getItem("kas.chat.system") || "",
      maxTokens: Number(localStorage.getItem("kas.chat.maxTokens") || 2048),
      reasoning: localStorage.getItem("kas.chat.reasoning") || "none",
      streaming: false,
      controller: null,
      lastUpdate: 0,
    },
    bench: {
      mode: localStorage.getItem("kas.bench.mode") || "local",
      selectedTasks: new Set(),
      selectedModels: new Set(),
      running: false,
      controller: null,
      results: [],
      total: 0,
      done: 0,
      startedAt: null,
      current: null,
      detail: null,
      summary: null,
    },
    provider: {
      info: null,
      keys: [],
      loading: false,
      loaded: false,
      error: null,
      keysError: null,
      adminToken: localStorage.getItem("kas.provider.admin") || "",
      newKey: null,
    },
  };

  // ---------------------------------------------------------------------
  // DOM helpers
  // ---------------------------------------------------------------------

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    })[ch]);
  }

  function fmtInt(value) {
    return Number(value || 0).toLocaleString("id-ID");
  }

  function fmtUSD(value, opts = {}) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
    const n = Number(value);
    const digits = opts.digits;
    if (digits !== undefined) return "$" + n.toFixed(digits);
    if (n === 0) return "$0.00";
    if (n < 0.0001) return "$" + n.toFixed(8).replace(/0+$/, "").replace(/\.$/, "");
    if (n < 0.01) return "$" + n.toFixed(6).replace(/0+$/, "").replace(/\.$/, "");
    if (n < 1) return "$" + n.toFixed(4);
    return "$" + n.toFixed(2);
  }

  function fmtDate(value) {
    if (!value) return "—";
    try {
      return new Date(value).toLocaleString("id-ID", {
        day: "2-digit",
        month: "short",
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch {
      return "—";
    }
  }

  function timeAgo(value) {
    if (!value) return "—";
    const then = new Date(value).getTime();
    if (Number.isNaN(then)) return "—";
    const diff = Math.max(0, Date.now() - then);
    const mins = Math.floor(diff / 60000);
    if (mins < 1) return "baru saja";
    if (mins < 60) return `${mins} mnt lalu`;
    const hours = Math.floor(mins / 60);
    if (hours < 24) return `${hours} jam lalu`;
    const days = Math.floor(hours / 24);
    return `${days} hari lalu`;
  }

  function initials(text) {
    const clean = String(text || "").replace(/[^a-zA-Z0-9 ]/g, " ").trim();
    const parts = clean.split(/\s+/).filter(Boolean);
    if (!parts.length) return "AI";
    if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
    return (parts[0][0] + parts[1][0]).toUpperCase();
  }

  function providerClass(provider) {
    return String(provider || "").toLowerCase().replace(/[^a-z0-9]/g, "") || "other";
  }

  function statusOf(model) {
    if (model.available === true) return { cls: "ok", label: "Tersedia" };
    if (model.available === false) return { cls: "bad", label: "Tidak tersedia" };
    return { cls: "unknown", label: "Belum dicek" };
  }

  const CAPABILITY_LABELS = {
    tools: "Tools",
    thinking: "Thinking",
    vision: "Vision",
    embedding: "Embedding",
    decision: "Decision",
  };

  function capabilityState(model, key) {
    if (!model) return null;
    const value = model.capabilities?.[key];
    if (value === true || value === false) return value;
    if (key === "thinking") return Boolean(model.reasoning);
    if (key === "tools") return true;
    return null;
  }

  function capabilityBadges(model) {
    if (!model) return "";
    return Object.entries(CAPABILITY_LABELS)
      .filter(([key]) => capabilityState(model, key))
      .map(([key, label]) => `<span class="badge info" title="Capability: ${key}">${label}</span>`)
      .join("");
  }

  function capabilityRow(model) {
    return `<div class="model-card-capabilities">${Object.entries(CAPABILITY_LABELS)
      .map(([key, label]) => {
        const value = capabilityState(model, key);
        const cls = value === true ? "on" : value === false ? "off" : "unknown";
        const mark = value === true ? "✓" : value === false ? "—" : "?";
        return `<span class="cap-chip ${cls}" title="${key}: ${
          value === true ? "didukung" : value === false ? "tidak tersedia" : "belum diketahui"
        }">${mark} ${label}</span>`;
      })
      .join("")}</div>`;
  }

  function modelBySlug(slug) {
    return state.models.find((m) => m.slug === slug) || null;
  }

  function availableModels() {
    return state.models.filter((m) => m.available === true);
  }

  // Preferred + available models first, then unchecked ones, then unavailable.
  function sortedModels() {
    const rank = (model) => {
      if (model.available === true) {
        const index = PREFERRED_MODELS.indexOf(model.slug);
        return index === -1 ? 10 : index;
      }
      return model.available === false ? 30 : 20;
    };
    return [...state.models].sort((a, b) => rank(a) - rank(b));
  }

  function preferredAvailableModels() {
    const available = availableModels();
    const preferred = PREFERRED_MODELS.map((slug) =>
      available.find((model) => model.slug === slug)
    ).filter(Boolean);
    const seen = new Set(preferred.map((model) => model.slug));
    return [...preferred, ...available.filter((model) => !seen.has(model.slug))];
  }

  function toast(message, type = "info") {
    const root = $("#toast-root");
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.innerHTML = `<span class="toast-dot"></span><span>${escapeHtml(message)}</span>`;
    root.appendChild(el);
    setTimeout(() => {
      el.classList.add("leaving");
      setTimeout(() => el.remove(), 220);
    }, 4200);
  }

  // ---------------------------------------------------------------------
  // Markdown (small, dependency-free renderer)
  // ---------------------------------------------------------------------

  function renderMarkdown(text) {
    if (!text) return "";
    const codeBlocks = [];
    let html = escapeHtml(text);

    html = html.replace(/```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      const encoded = encodeURIComponent(code.replace(/\n$/, ""));
      codeBlocks.push(
        `<div class="code-block"><div class="code-head"><span>${escapeHtml(lang || "code")}</span>` +
          `<button class="copy-btn" data-code="${encoded}">Copy</button></div>` +
          `<code>${code.replace(/\n$/, "")}</code></div>`
      );
      return `\u0000CODE${idx}\u0000`;
    });

    html = html.replace(/`([^`\n]+)`/g, '<code class="inline-code">$1</code>');
    html = html.replace(/^### (.*)$/gm, "<h4>$1</h4>");
    html = html.replace(/^## (.*)$/gm, "<h3>$1</h3>");
    html = html.replace(/^# (.*)$/gm, "<h2>$1</h2>");
    html = html.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
    html = html.replace(
      /\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
    );
    html = html.replace(/^&gt; (.*)$/gm, "<blockquote>$1</blockquote>");

    html = html.replace(/^(\s*)[-*] (.*)$/gm, "$1<li>$2</li>");
    html = html.replace(/(?:<li>[\s\S]*?<\/li>\s*)+/g, (match) => `<ul>${match}</ul>`);

    html = html
      .split(/\n{2,}/)
      .map((block) => {
        const trimmed = block.trim();
        if (!trimmed) return "";
        if (/^<(h[2-4]|ul|pre|blockquote)/.test(trimmed)) return trimmed;
        if (trimmed.includes("\u0000CODE")) return trimmed;
        return `<p>${trimmed.replace(/\n/g, "<br>")}</p>`;
      })
      .join("");

    html = html.replace(/\u0000CODE(\d+)\u0000/g, (_, i) => codeBlocks[Number(i)] || "");
    return html;
  }

  // ---------------------------------------------------------------------
  // API / SSE
  // ---------------------------------------------------------------------

  function adminHeaders() {
    const token = (state.provider.adminToken || "").trim();
    return token ? { "X-Admin-Token": token } : {};
  }

  async function api(path, options = {}) {
    const { headers, ...rest } = options;
    const response = await fetch(path, {
      ...rest,
      headers: {
        "Content-Type": "application/json",
        ...adminHeaders(),
        ...(headers || {}),
      },
    });
    if (!response.ok) {
      let detail = `${response.status} ${response.statusText}`;
      try {
        const data = await response.json();
        if (data.detail) detail = data.detail;
        else if (data.error?.message) detail = data.error.message;
      } catch {
        /* ignore */
      }
      const error = new Error(detail);
      error.status = response.status;
      throw error;
    }
    return response.json();
  }

  async function streamSSE(path, body, onEvent, signal) {
    const response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...adminHeaders() },
      body: JSON.stringify(body),
      signal,
    });
    if (!response.ok) {
      let detail = `${response.status} ${response.statusText}`;
      try {
        const data = await response.json();
        if (data.detail) detail = data.detail;
      } catch {
        /* ignore */
      }
      throw new Error(detail);
    }
    if (!response.body) throw new Error("Browser tidak mendukung streaming response.");

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) >= 0) {
        const chunk = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        if (!chunk.trim() || chunk.trimStart().startsWith(":")) continue;
        let event = "message";
        const dataLines = [];
        for (const line of chunk.split("\n")) {
          if (line.startsWith("event:")) event = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLines.push(line.slice(5).replace(/^ /, ""));
        }
        if (!dataLines.length) continue;
        let data;
        try {
          data = JSON.parse(dataLines.join("\n"));
        } catch {
          continue;
        }
        onEvent(event, data);
      }
    }
  }

  // ---------------------------------------------------------------------
  // Data loading
  // ---------------------------------------------------------------------

  async function loadCore() {
    const [statusRes, usageRes, modelsRes, tasksRes] = await Promise.allSettled([
      api("/api/status"),
      api("/api/usage"),
      api("/api/models"),
      api("/api/benchmark/tasks"),
    ]);

    if (statusRes.status === "fulfilled") {
      state.status = statusRes.value;
      state.quota = statusRes.value.quota;
    } else {
      toast(`Gagal memuat status: ${statusRes.reason.message}`, "bad");
    }
    if (usageRes.status === "fulfilled") state.usage = usageRes.value;
    if (modelsRes.status === "fulfilled") {
      state.probeRunning = Boolean(modelsRes.value.probe_running);
      applyModels(modelsRes.value.models || []);
    }
    if (tasksRes.status === "fulfilled") {
      state.engine = tasksRes.value;
      state.tasks = tasksRes.value.tasks || [];
      initBenchSelection();
    }

    updateChrome();
    render();
    maybePollModels();
  }

  function applyModels(models) {
    state.models = Array.isArray(models) ? models : [];
    const known = new Set(state.models.map((m) => m.slug));

    if (!known.has(state.chat.model)) {
      const first = preferredAvailableModels()[0] || state.models[0];
      if (first) state.chat.model = first.slug;
    }

    for (const slug of Array.from(state.bench.selectedModels)) {
      const model = modelBySlug(slug);
      if (!model || model.available === false) state.bench.selectedModels.delete(slug);
    }
    if (state.bench.selectedModels.size === 0) {
      for (const model of preferredAvailableModels().slice(0, 2)) {
        state.bench.selectedModels.add(model.slug);
      }
    }
  }

  function initBenchSelection() {
    if (state.bench.selectedTasks.size === 0) {
      for (const task of state.tasks.slice(0, 3)) state.bench.selectedTasks.add(task.id);
    }
    if (state.bench.selectedModels.size === 0) {
      for (const model of preferredAvailableModels().slice(0, 2)) {
        state.bench.selectedModels.add(model.slug);
      }
    }
  }

  // ---------------------------------------------------------------------
  // Chrome / routing
  // ---------------------------------------------------------------------

  function updateChrome() {
    const monthly = state.quota?.monthly;
    const localMonth = state.usage?.month || {};
    const used = monthly ? monthly.used_usd : localMonth.cost_usd || 0;
    const allowed = monthly ? monthly.allowed_usd : 100;
    const remaining = monthly ? monthly.remaining_usd : Math.max(0, allowed - used);
    const percent = monthly ? monthly.percent : allowed ? (used / allowed) * 100 : 0;

    const quotaPill = $("#quota-pill strong");
    if (quotaPill) quotaPill.textContent = fmtUSD(remaining, { digits: 2 });

    const sideValue = $("#sidebar-quota .sidebar-quota-value");
    if (sideValue) {
      sideValue.innerHTML = `${fmtUSD(remaining, { digits: 2 })}<small> / ${fmtUSD(allowed, { digits: 0 })}</small>`;
    }
    const sideBar = $("#sidebar-quota .mini-bar span");
    if (sideBar) sideBar.style.width = `${Math.min(100, Math.max(0, percent))}%`;
    const sideFoot = $("#sidebar-quota .sidebar-card-foot");
    if (sideFoot) {
      sideFoot.textContent = monthly
        ? `${fmtUSD(used, { digits: 4 })} terpakai · reset ${fmtDate(monthly.refill_time)}`
        : "Kuota belum tersedia";
    }

    const conn = $("#conn-status");
    if (conn) {
      const cred = state.status?.credential;
      const quotaError = state.quota?.error;
      const ok = Boolean(cred?.valid) && !quotaError;
      conn.classList.toggle("ok", ok);
      conn.classList.toggle("bad", !ok && Boolean(cred && !cred.valid));
      conn.querySelector("span").textContent = ok
        ? "Model Proxy terhubung"
        : cred?.valid
          ? "Kuota perlu dicek"
          : "Token perlu refresh";
    }

    const engineLabel = $("#engine-label");
    const engineVersion = $("#engine-version");
    if (engineLabel && engineVersion) {
      const engine = state.status?.engine;
      engineLabel.textContent = "kaggle-benchmarks";
      engineVersion.textContent = engine?.kaggle_benchmarks
        ? `v${engine.version} · aktif`
        : "tidak aktif";
    }

    $$(".nav-item").forEach((item) => {
      item.classList.toggle("active", item.dataset.nav === state.view);
    });
    const title = $("#page-title");
    if (title) title.textContent = TITLES[state.view] || "Dashboard";
  }

  function navigate(name, updateHash = true) {
    if (!TITLES[name]) name = "dashboard";
    state.view = name;
    if (name === "provider") state.provider.loaded = false;
    if (updateHash && location.hash !== `#${name}`) {
      history.replaceState(null, "", `#${name}`);
    }
    updateChrome();
    render();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function render() {
    const view = $("#view");
    if (!view) return;
    view.classList.remove("view-enter");
    void view.offsetWidth;
    view.classList.add("view-enter");
    switch (state.view) {
      case "chat":
        renderChat();
        break;
      case "benchmarks":
        renderBenchmarks();
        break;
      case "models":
        renderModels();
        break;
      case "provider":
        renderProvider();
        break;
      case "about":
        renderAbout();
        break;
      default:
        renderDashboard();
    }
  }

  // ---------------------------------------------------------------------
  // Dashboard
  // ---------------------------------------------------------------------

  function renderDashboard() {
    const monthly = state.quota?.monthly;
    const daily = state.quota?.daily;
    const localMonth = state.usage?.month || {};
    const localToday = state.usage?.today || {};
    const used = monthly ? monthly.used_usd : localMonth.cost_usd || 0;
    const allowed = monthly ? monthly.allowed_usd : 100;
    const remaining = monthly ? monthly.remaining_usd : Math.max(0, allowed - used);
    const percent = monthly ? monthly.percent : allowed ? (used / allowed) * 100 : 0;
    const dailyUsed = daily ? daily.used_usd : localToday.cost_usd || 0;
    const dailyAllowed = daily ? daily.allowed_usd : 10;
    const dailyPercent = daily ? daily.percent : dailyAllowed ? (dailyUsed / dailyAllowed) * 100 : 0;

    const available = state.models.filter((m) => m.available === true);
    const unknown = state.models.filter((m) => m.available === null || m.available === undefined);
    const recent = (state.usage?.recent || []).slice(0, 6);
    // The ring visualizes the remaining budget, matching the label in its center.
    const circumference = 2 * Math.PI * 52;
    const offset = circumference * (Math.min(100, Math.max(0, percent)) / 100);
    const avgCost = localMonth.requests ? localMonth.cost_usd / localMonth.requests : 0;
    const engine = state.status?.engine;

    $("#view").innerHTML = `
      <section class="hero">
        <div>
          <p class="eyebrow">Kaggle Model Proxy · $100 / bulan</p>
          <h2>Kuota AI Anda,<br /><span class="grad">langsung produktif.</span></h2>
          <p class="lede">
            Chat multi-model, jalankan benchmark dengan library resmi
            <strong>kaggle-benchmarks</strong>, dan pantau setiap sen biaya inferensi
            dari satu dashboard.
          </p>
          <div class="hero-actions">
            <a class="btn btn-primary" href="#chat">
              <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M21 12a8 8 0 0 1-8 8H6l-3 2 1-4.5A8 8 0 1 1 21 12Z"/><path d="M8 11h8M8 15h5"/></svg>
              Mulai chat
            </a>
            <a class="btn btn-ghost" href="#benchmarks">
              <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 19V5M4 19h16"/><path d="M8 15l3-4 3 2 4-6"/></svg>
              Jalankan benchmark
            </a>
          </div>
          <div class="hero-stats">
            <div class="hero-stat"><strong>${fmtInt(state.models.length)}</strong><span>Model di katalog</span></div>
            <div class="hero-stat"><strong>${fmtInt(available.length)}</strong><span>Siap dipakai</span></div>
            <div class="hero-stat"><strong>${fmtInt(state.usage?.month?.requests || 0)}</strong><span>Request bulan ini</span></div>
            <div class="hero-stat"><strong>${fmtInt(state.usage?.month?.tokens || 0)}</strong><span>Token bulan ini</span></div>
          </div>
        </div>
        <div class="hero-orbit">
          <div class="ring">
            <svg viewBox="0 0 120 120" aria-hidden="true">
              <defs>
                <linearGradient id="ring-gradient" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0%" stop-color="#22d3ee"/>
                  <stop offset="55%" stop-color="#60a5fa"/>
                  <stop offset="100%" stop-color="#8b5cf6"/>
                </linearGradient>
              </defs>
              <circle class="ring-bg" cx="60" cy="60" r="52"></circle>
              <circle class="ring-fg" cx="60" cy="60" r="52"
                stroke-dasharray="${circumference.toFixed(2)}"
                stroke-dashoffset="${offset.toFixed(2)}"></circle>
            </svg>
            <div class="ring-center">
              <strong>${fmtUSD(remaining, { digits: 2 })}</strong>
              <span>sisa bulan ini</span>
              <small>${percent.toFixed(1)}% terpakai</small>
            </div>
          </div>
        </div>
      </section>

      <section class="grid stats-grid">
        ${statCard("Terpakai bulan ini", fmtUSD(used, { digits: 2 }), `dari ${fmtUSD(allowed, { digits: 0 })}`, percent, "wallet")}
        ${statCard("Terpakai hari ini", fmtUSD(dailyUsed, { digits: 2 }), `dari ${fmtUSD(dailyAllowed, { digits: 0 })}`, dailyPercent, "bolt")}
        ${statCard("Request bulan ini", fmtInt(state.usage?.month?.requests || 0), `${fmtInt(state.usage?.month?.tokens || 0)} token`, null, "pulse")}
        ${statCard("Rata-rata / request", fmtUSD(avgCost, { digits: 4 }), `${fmtInt(state.usage?.benchmarks_month?.runs || 0)} benchmark run`, null, "chart")}
      </section>

      <section class="grid two-col">
        <article class="card card-pad">
          <div class="card-head">
            <div>
              <h3>Model yang tersedia</h3>
              <p>${fmtInt(available.length)} dari ${fmtInt(state.models.length)} model lolos probe kuota.</p>
            </div>
            <a class="btn btn-ghost btn-sm" href="#models">Lihat semua</a>
          </div>
          <div class="model-list">
            ${
              available.length
                ? available.slice(0, 6).map(modelRow).join("")
                : `<div class="empty-state"><strong>Belum ada model tersedia</strong><span>Probe sedang berjalan atau token perlu di-refresh.</span></div>`
            }
          </div>
          ${
            unknown.length
              ? `<p class="tiny muted" style="margin:12px 0 0">${fmtInt(unknown.length)} model masih menunggu hasil probe.</p>`
              : ""
          }
        </article>

        <article class="card card-pad">
          <div class="card-head">
            <div>
              <h3>Aktivitas terakhir</h3>
              <p>Request chat dan benchmark terbaru.</p>
            </div>
            <span class="badge ${engine?.kaggle_benchmarks ? "ok" : "warn"}">${engine?.kaggle_benchmarks ? "engine aktif" : "engine off"}</span>
          </div>
          ${
            recent.length
              ? `<table class="activity-table">
                  <thead><tr><th>Waktu</th><th>Tipe</th><th>Model</th><th>Token</th><th>Biaya</th></tr></thead>
                  <tbody>
                    ${recent
                      .map(
                        (row) => `<tr>
                          <td class="mono">${timeAgo(row.ts)}</td>
                          <td><span class="badge ${row.kind === "benchmark" ? "info" : "muted"}">${escapeHtml(row.kind)}</span></td>
                          <td class="mono" title="${escapeHtml(row.model)}">${escapeHtml(shortModel(row.model))}</td>
                          <td class="mono">${fmtInt((row.prompt_tokens || 0) + (row.completion_tokens || 0))}</td>
                          <td class="mono">${fmtUSD(row.cost_usd)}</td>
                        </tr>`
                      )
                      .join("")}
                  </tbody>
                </table>`
              : `<div class="empty-state"><strong>Belum ada aktivitas</strong><span>Mulai chat atau benchmark untuk mengisi riwayat.</span></div>`
          }
        </article>
      </section>
    `;
  }

  function statCard(label, value, foot, percent, icon) {
    const icons = {
      wallet: '<path d="M4 7h16v12H4z"/><path d="M4 7V5h12v2"/><circle cx="16" cy="13" r="1.2"/>',
      bolt: '<path d="m13 2-8 12h6l-1 8 8-12h-6l1-8Z"/>',
      pulse: '<path d="M3 12h4l2-6 4 12 2-6h6"/>',
      chart: '<path d="M4 19V5M4 19h16"/><path d="M8 15l3-4 3 2 4-6"/>',
    };
    return `<article class="card stat-card">
      <div class="stat-top"><span>${escapeHtml(label)}</span><span class="stat-icon"><svg viewBox="0 0 24 24">${icons[icon] || icons.chart}</svg></span></div>
      <div class="stat-value">${value}</div>
      <div class="stat-foot">${escapeHtml(foot)}</div>
      ${
        percent !== null && percent !== undefined
          ? `<div class="progress-track"><span style="width:${Math.min(100, Math.max(0, percent))}%"></span></div>`
          : ""
      }
    </article>`;
  }

  function modelRow(model) {
    const status = statusOf(model);
    return `<a class="model-row" href="#models">
      <span class="model-avatar">${initials(model.name)}</span>
      <span class="model-row-main">
        <strong>${escapeHtml(model.name)}</strong>
        <span>${escapeHtml(model.slug)}</span>
      </span>
      <span class="status-dot ${status.cls}" title="${status.label}"></span>
    </a>`;
  }

  function shortModel(slug) {
    if (!slug) return "—";
    const model = modelBySlug(slug);
    if (model) return model.name;
    const parts = String(slug).split("/");
    return parts[parts.length - 1].replace(/@.*$/, "");
  }

  // ---------------------------------------------------------------------
  // Chat
  // ---------------------------------------------------------------------

  function modelOptions(selected, mode = "local") {
    const groups = new Map();
    for (const model of state.models) {
      if (!groups.has(model.provider)) groups.set(model.provider, []);
      groups.get(model.provider).push(model);
    }
    return Array.from(groups.entries())
      .map(
        ([provider, models]) =>
          `<optgroup label="${escapeHtml(PROVIDER_LABEL[provider] || provider)}">${models
            .map(
              (model) =>
                `<option value="${escapeHtml(model.slug)}" ${model.slug === selected ? "selected" : ""} ${
                  mode === "local" && model.available === false ? "disabled" : ""
                }>${escapeHtml(model.name)}${mode === "local" && model.available === false ? " — tidak tersedia" : ""}</option>`
            )
            .join("")}</optgroup>`
      )
      .join("");
  }

  function renderChat() {
    const model = modelBySlug(state.chat.model) || availableModels()[0] || state.models[0] || null;
    const isKaggle = state.chat.mode === "kaggle";
    const status = isKaggle
      ? { cls: "info", label: "Kaggle" }
      : model
        ? statusOf(model)
        : { cls: "unknown", label: "—" };
    const messages = state.chat.messages;

    $("#view").innerHTML = `
      <section class="chat-layout">
        <aside class="chat-side card">
          <div class="field">
            <span class="field-label">Mode</span>
            <div class="segmented" role="group" aria-label="Mode chat">
              <button type="button" class="seg ${isKaggle ? "" : "active"}" data-chat-mode="local">Lokal</button>
              <button type="button" class="seg ${isKaggle ? "active" : ""}" data-chat-mode="kaggle">Kaggle (${state.models.length})</button>
            </div>
            <div class="tiny muted">${
              isKaggle
                ? "Semua model bisa dipakai. Tiap pesan dijalankan sebagai task di Kaggle (±1 menit, tanpa streaming)."
                : "Streaming langsung lewat token Model Proxy lokal (subset model)."
            }</div>
          </div>

          <div class="field">
            <label for="chat-model">Model</label>
            <select id="chat-model" class="select">${modelOptions(state.chat.model, state.chat.mode)}</select>
            <div class="model-meta" id="chat-model-meta">
              <span class="badge ${status.cls}">${status.label}</span>
              ${capabilityBadges(model)}
              ${model ? `<span class="badge muted">${escapeHtml(model.provider)}</span>` : ""}
            </div>
          </div>

          <div class="field">
            <label for="chat-system">System prompt</label>
            <textarea id="chat-system" class="textarea" placeholder="Opsional: atur persona, bahasa, atau format jawaban.">${escapeHtml(
              state.chat.system
            )}</textarea>
          </div>

          <div class="field">
            <label for="chat-max-tokens">Max tokens <span id="max-tokens-val">${fmtInt(
              state.chat.maxTokens
            )}</span></label>
            <input id="chat-max-tokens" type="range" min="256" max="8192" step="256" value="${state.chat.maxTokens}" />
          </div>

          <div class="field">
            <label for="chat-reasoning">Reasoning effort</label>
            <select id="chat-reasoning" class="select">
              ${["none", "low", "medium", "high"]
                .map(
                  (value) =>
                    `<option value="${value}" ${state.chat.reasoning === value ? "selected" : ""}>${value}</option>`
                )
                .join("")}
            </select>
          </div>

          <button id="new-chat" class="btn btn-ghost">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5v14M5 12h14"/></svg>
            Chat baru
          </button>

          <div class="tiny muted" style="margin-top:auto;line-height:1.6">
            Biaya dihitung dari <span class="mono">usage.cost</span> yang dikembalikan
            Kaggle Model Proxy. Token di-refresh otomatis sebelum kedaluwarsa.
          </div>
        </aside>

        <div class="chat-main card">
          <div class="chat-head">
            <div class="chat-head-left">
              <span class="chat-head-avatar">${model ? initials(model.name) : "AI"}</span>
              <div class="chat-head-main">
                <strong id="chat-head-name">${model ? escapeHtml(model.name) : "Pilih model"}</strong>
                <span id="chat-head-slug">${model ? escapeHtml(model.slug) : "—"}</span>
              </div>
            </div>
            <span class="badge ${status.cls}" id="chat-head-status">${status.label}</span>
          </div>

          <div class="chat-messages" id="chat-messages">
            ${messages.length ? messages.map(messageHtml).join("") : chatEmptyHtml()}
          </div>

          <div class="chat-hint">
            <span>${isKaggle ? "Mode Kaggle · setiap pesan ±1 menit" : "Enter untuk kirim · Shift+Enter baris baru"}</span>
            <span id="chat-stream-state">${state.chat.streaming ? "generating…" : "siap"}</span>
          </div>

          <div class="chat-composer">
            <textarea id="chat-input" rows="1" placeholder="Tanya apa saja ke ${model ? escapeHtml(model.name) : "model"}…" ${
              state.chat.streaming ? "disabled" : ""
            }></textarea>
            <button id="chat-send" class="btn btn-primary" ${state.chat.streaming ? "disabled" : ""}>
              ${
                state.chat.streaming
                  ? `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="7" y="7" width="10" height="10" rx="2"/></svg> Stop`
                  : `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 12h15M13 6l6 6-6 6"/></svg> Kirim`
              }
            </button>
          </div>
        </div>
      </section>
    `;

    bindChat();
    scrollChatToBottom(false);
  }

  function chatEmptyHtml() {
    return `<div class="chat-empty">
      <div class="chat-empty-mark">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M18.4 5.6l-2.1 2.1M7.7 16.3l-2.1 2.1"/><circle cx="12" cy="12" r="3.4"/></svg>
      </div>
      <h3>Mulai percakapan</h3>
      <p>Model akan memakai kuota Kaggle AI Anda. Setiap jawaban menampilkan token, latensi, dan biaya aktual.</p>
      <div class="suggestions">
        <button class="suggestion" data-prompt="Jelaskan perbedaan utama antara RAG dan fine-tuning, lalu beri contoh kapan masing-masing dipakai."><strong>RAG vs fine-tuning</strong><span>Penjelasan + contoh use case</span></button>
        <button class="suggestion" data-prompt="Buatkan fungsi Python untuk menghitung cosine similarity antara dua vektor tanpa library eksternal, lengkap dengan penjelasan."><strong>Cosine similarity</strong><span>Kode Python + penjelasan</span></button>
        <button class="suggestion" data-prompt="Saya punya dataset 10.000 baris dengan 15% missing values. Buatkan rencana analisis dan pembersihan data yang praktis."><strong>Rencana data cleaning</strong><span>Langkah-langkah praktis</span></button>
        <button class="suggestion" data-prompt="Tulis tiga ide benchmark untuk mengukur kemampuan model AI dalam tugas analisis data, masing-masing dengan metrik yang jelas."><strong>Ide benchmark</strong><span>Task + metrik evaluasi</span></button>
      </div>
    </div>`;
  }

  function messageHtml(message, index) {
    const isUser = message.role === "user";
    const meta = message.meta || {};
    const metaParts = [];
    if (meta.total_tokens) metaParts.push(`${fmtInt(meta.total_tokens)} token`);
    if (meta.cost_usd !== undefined) metaParts.push(fmtUSD(meta.cost_usd));
    if (meta.latency_ms) metaParts.push(`${fmtInt(meta.latency_ms)} ms`);
    if (meta.status) metaParts.push(meta.status);

    return `<div class="message ${isUser ? "user" : "assistant"}" data-index="${index}">
      <span class="msg-avatar">${isUser ? "YOU" : "AI"}</span>
      <div class="msg-body">
        <div class="msg-name"><strong>${isUser ? "Anda" : escapeHtml(message.modelName || "Assistant")}</strong>${
          message.streaming ? '<span class="typing-cursor"></span>' : ""
        }</div>
        ${
          message.reasoning
            ? `<details class="reasoning-box" ${message.reasoningOpen ? "open" : ""}><summary>Proses berpikir</summary><pre>${escapeHtml(
                message.reasoning
              )}</pre></details>`
            : ""
        }
        <div class="msg-content">${
          isUser ? escapeHtml(message.content).replace(/\n/g, "<br>") : renderMarkdown(message.content)
        }${message.streaming && !message.content ? '<span class="typing-cursor"></span>' : ""}</div>
        ${message.error ? `<div class="msg-error">${escapeHtml(message.error)}</div>` : ""}
        ${metaParts.length ? `<div class="msg-meta">${metaParts.map((part) => `<span>${escapeHtml(part)}</span>`).join("")}</div>` : ""}
      </div>
    </div>`;
  }

  function bindChat() {
    $$("[data-chat-mode]").forEach((button) => {
      button.addEventListener("click", () => {
        if (state.chat.streaming) return;
        const next = button.dataset.chatMode;
        if (next === state.chat.mode) return;
        state.chat.mode = next;
        localStorage.setItem("kas.chat.mode", next);
        if (next === "local") {
          const current = modelBySlug(state.chat.model);
          if (!current || current.available === false) {
            state.chat.model = preferredAvailableModels()[0]?.slug || state.chat.model;
            localStorage.setItem("kas.chat.model", state.chat.model);
          }
        }
        renderChat();
      });
    });

    const modelSelect = $("#chat-model");
    if (modelSelect) {
      modelSelect.addEventListener("change", () => {
        state.chat.model = modelSelect.value;
        localStorage.setItem("kas.chat.model", state.chat.model);
        const model = modelBySlug(state.chat.model);
        const status = state.chat.mode === "kaggle"
          ? { cls: "info", label: "Kaggle" }
          : model
            ? statusOf(model)
            : { cls: "unknown", label: "—" };
        $("#chat-head-name").textContent = model?.name || "Pilih model";
        $("#chat-head-slug").textContent = model?.slug || "—";
        const headStatus = $("#chat-head-status");
        if (headStatus) {
          headStatus.className = `badge ${status.cls}`;
          headStatus.textContent = status.label;
        }
        const meta = $("#chat-model-meta");
        if (meta) {
          meta.innerHTML = `<span class="badge ${status.cls}">${status.label}</span>${capabilityBadges(model)}${
            model ? `<span class="badge muted">${escapeHtml(model.provider)}</span>` : ""
          }`;
        }
      });
    }

    const system = $("#chat-system");
    if (system) {
      system.addEventListener("input", () => {
        state.chat.system = system.value;
        localStorage.setItem("kas.chat.system", state.chat.system);
      });
    }

    const maxTokens = $("#chat-max-tokens");
    if (maxTokens) {
      maxTokens.addEventListener("input", () => {
        state.chat.maxTokens = Number(maxTokens.value);
        localStorage.setItem("kas.chat.maxTokens", String(state.chat.maxTokens));
        const label = $("#max-tokens-val");
        if (label) label.textContent = fmtInt(state.chat.maxTokens);
      });
    }

    const reasoning = $("#chat-reasoning");
    if (reasoning) {
      reasoning.addEventListener("change", () => {
        state.chat.reasoning = reasoning.value;
        localStorage.setItem("kas.chat.reasoning", state.chat.reasoning);
      });
    }

    const newChat = $("#new-chat");
    if (newChat) newChat.addEventListener("click", newChatConversation);

    const send = $("#chat-send");
    if (send) {
      send.addEventListener("click", () => {
        if (state.chat.streaming) stopChat();
        else sendChat();
      });
    }

    const input = $("#chat-input");
    if (input) {
      input.addEventListener("input", () => autoResize(input));
      input.addEventListener("keydown", (event) => {
        if (event.key === "Enter" && !event.shiftKey) {
          event.preventDefault();
          sendChat();
        }
      });
    }

    $$(".suggestion").forEach((button) => {
      button.addEventListener("click", () => {
        const inputEl = $("#chat-input");
        if (!inputEl) return;
        inputEl.value = button.dataset.prompt || "";
        autoResize(inputEl);
        inputEl.focus();
      });
    });
  }

  function autoResize(textarea) {
    textarea.style.height = "auto";
    textarea.style.height = `${Math.min(150, textarea.scrollHeight)}px`;
  }

  function scrollChatToBottom(smooth = true) {
    const box = $("#chat-messages");
    if (!box) return;
    box.scrollTo({ top: box.scrollHeight, behavior: smooth ? "smooth" : "auto" });
  }

  function newChatConversation() {
    if (state.chat.streaming) stopChat();
    state.chat.messages = [];
    renderChat();
    toast("Chat baru dimulai.", "ok");
  }

  async function sendChat() {
    if (state.chat.streaming) return;
    const input = $("#chat-input");
    const text = (input?.value || "").trim();
    if (!text) return;
    if (!state.chat.model) {
      toast("Pilih model terlebih dahulu.", "bad");
      return;
    }

    const model = modelBySlug(state.chat.model);
    if (state.chat.mode === "local" && model && model.available === false) {
      toast("Model ini tidak tersedia untuk kuota lokal. Ganti ke mode Kaggle.", "bad");
      return;
    }

    state.chat.messages.push({ role: "user", content: text });
    state.chat.messages.push({
      role: "assistant",
      content: "",
      reasoning: "",
      modelName: model?.name || state.chat.model,
      streaming: true,
      meta: {},
    });
    if (input) {
      input.value = "";
      autoResize(input);
    }
    state.chat.streaming = true;
    renderChat();
    scrollChatToBottom();

    const assistant = state.chat.messages[state.chat.messages.length - 1];
    const controller = new AbortController();
    state.chat.controller = controller;

    const payload = {
      model: state.chat.model,
      system: state.chat.system || null,
      max_tokens: state.chat.maxTokens,
      reasoning_effort: state.chat.reasoning,
      messages: state.chat.messages
        .slice(0, -1)
        .map((message) => ({ role: message.role, content: message.content }))
        .filter((message) => message.content),
    };

    const updateAssistant = (force = false) => {
      const now = performance.now();
      if (!force && now - state.chat.lastUpdate < 45) return;
      state.chat.lastUpdate = now;
      const node = document.querySelector(`.message[data-index="${state.chat.messages.length - 1}"]`);
      if (!node) return;
      const content = node.querySelector(".msg-content");
      if (content) {
        content.innerHTML = `${renderMarkdown(assistant.content)}${assistant.streaming ? '<span class="typing-cursor"></span>' : ""}`;
      }
      const meta = node.querySelector(".msg-meta");
      if (meta) {
        const parts = [];
        if (assistant.meta.total_tokens) parts.push(`${fmtInt(assistant.meta.total_tokens)} token`);
        if (assistant.meta.cost_usd !== undefined) parts.push(fmtUSD(assistant.meta.cost_usd));
        if (assistant.meta.latency_ms) parts.push(`${fmtInt(assistant.meta.latency_ms)} ms`);
        if (assistant.meta.status) parts.push(assistant.meta.status);
        meta.innerHTML = parts.map((part) => `<span>${escapeHtml(part)}</span>`).join("");
      }
    };

    try {
      await streamSSE(
        state.chat.mode === "kaggle" ? "/api/chat-kaggle" : "/api/chat",
        payload,
        (event, data) => {
          if (event === "meta") {
            assistant.modelName = data.model_name || assistant.modelName;
          } else if (event === "status") {
            assistant.meta = { ...assistant.meta, status: data.message };
            const hint = $("#chat-stream-state");
            if (hint) hint.textContent = data.message || "memproses…";
            updateAssistant(true);
          } else if (event === "delta") {
            assistant.content += data.text || "";
            updateAssistant();
          } else if (event === "reasoning") {
            assistant.reasoning = (assistant.reasoning || "") + (data.text || "");
          } else if (event === "usage") {
            assistant.meta = {
              ...assistant.meta,
              total_tokens: data.total_tokens,
              cost_usd: data.cost_usd,
              latency_ms: data.latency_ms,
            };
            updateAssistant(true);
          } else if (event === "done") {
            assistant.streaming = false;
            assistant.meta = {
              ...assistant.meta,
              total_tokens: assistant.meta.total_tokens,
              cost_usd: data.cost_usd ?? assistant.meta.cost_usd,
              latency_ms: data.latency_ms ?? assistant.meta.latency_ms,
              status: null,
            };
            updateAssistant(true);
          } else if (event === "error") {
            assistant.error = data.message || "Terjadi kesalahan.";
            assistant.streaming = false;
            updateAssistant(true);
          }
        },
        controller.signal
      );
    } catch (error) {
      if (error.name === "AbortError") {
        assistant.error = assistant.error || "Dihentikan oleh pengguna.";
      } else {
        assistant.error = error.message || String(error);
        toast(assistant.error, "bad");
      }
      assistant.streaming = false;
    } finally {
      state.chat.streaming = false;
      state.chat.controller = null;
      assistant.streaming = false;
      renderChat();
      scrollChatToBottom();
      refreshQuotaAndUsage();
    }
  }

  function stopChat() {
    if (state.chat.controller) {
      state.chat.controller.abort();
    }
    state.chat.streaming = false;
    const last = state.chat.messages[state.chat.messages.length - 1];
    if (last && last.streaming) {
      last.streaming = false;
      if (!last.content) last.error = "Dihentikan oleh pengguna.";
    }
    renderChat();
  }

  async function refreshQuotaAndUsage() {
    try {
      const [status, usage] = await Promise.all([api("/api/status"), api("/api/usage")]);
      state.status = status;
      state.quota = status.quota;
      state.usage = usage;
      updateChrome();
      if (state.view === "dashboard") renderDashboard();
    } catch {
      /* silent */
    }
  }

  // ---------------------------------------------------------------------
  // Benchmarks
  // ---------------------------------------------------------------------

  function renderBenchmarks() {
    const tasks = state.tasks;
    const models = sortedModels();
    const selectedTasks = state.bench.selectedTasks;
    const selectedModels = state.bench.selectedModels;
    const available = models.filter((m) => m.available === true);
    const engine = state.status?.engine;
    const bench = state.bench;
    const isKaggle = bench.mode === "kaggle";
    const modelLimit = isKaggle ? 20 : 5;

    $("#view").innerHTML = `
      <div class="page-head">
        <div>
          <h2>Benchmark</h2>
          <p>Jalankan task dari library <strong>kaggle-benchmarks</strong> ke beberapa model sekaligus.</p>
        </div>
        <span class="badge ${engine?.kaggle_benchmarks ? "ok" : "warn"}">
          ${engine?.kaggle_benchmarks ? `engine v${escapeHtml(engine.version)}` : "engine tidak aktif"}
        </span>
      </div>

      <section class="bench-layout">
        <aside class="card bench-config">
          <h3>1. Mode eksekusi</h3>
          <div class="segmented bench-mode" role="group" aria-label="Mode benchmark">
            <button type="button" class="seg ${isKaggle ? "" : "active"}" data-bench-mode="local">Lokal (${available.length})</button>
            <button type="button" class="seg ${isKaggle ? "active" : ""}" data-bench-mode="kaggle">Kaggle (${models.length})</button>
          </div>
          <p class="tiny muted" style="margin:8px 0 0">
            ${isKaggle
              ? "Task dijalankan di infrastruktur Kaggle — semua model dalam katalog bisa dipilih. Bisa memakan beberapa menit."
              : "Task dijalankan di browser ini lewat token Model Proxy lokal (subset model terbatas)."}
          </p>

          <h3>2. Pilih task</h3>
          <div class="task-grid">
            ${
              tasks.length
                ? tasks
                    .map(
                      (task) => `<div class="task-option ${selectedTasks.has(task.id) ? "selected" : ""}" data-task="${escapeHtml(
                        task.id
                      )}">
                        <span class="task-check">✓</span>
                        <div class="task-option-main">
                          <strong>${escapeHtml(task.icon)} ${escapeHtml(task.name)}</strong>
                          <p>${escapeHtml(task.description)}</p>
                        </div>
                      </div>`
                    )
                    .join("")
                : `<div class="empty-state"><strong>Task belum tersedia</strong><span>Engine kaggle-benchmarks belum siap.</span></div>`
            }
          </div>

          <h3>3. Pilih model <span class="tiny muted">(maks ${modelLimit})</span></h3>
          <div class="model-check-grid">
            ${
              models.length
                ? models
                    .map((model) => {
                      const isAvailable = isKaggle || model.available === true;
                      return `<div class="model-check ${selectedModels.has(model.slug) ? "selected" : ""} ${
                        isAvailable ? "" : "disabled"
                      }" data-model="${escapeHtml(model.slug)}">
                        <span class="model-check-box">✓</span>
                        <span class="model-check-name" title="${escapeHtml(model.slug)}">${escapeHtml(model.name)}</span>
                        <span class="model-check-provider">${escapeHtml(model.provider)}</span>
                      </div>`;
                    })
                    .join("")
                : `<div class="empty-state"><strong>Belum ada model</strong><span>Tunggu katalog dimuat.</span></div>`
            }
          </div>

          <div style="display:flex;gap:8px;margin-top:18px">
            <button id="run-bench" class="btn btn-primary" style="flex:1" ${
              bench.running || !selectedTasks.size || !selectedModels.size ? "disabled" : ""
            }>
              <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5v14l11-7-11-7Z"/></svg>
              ${bench.running ? "Berjalan…" : isKaggle ? "Jalankan di Kaggle" : "Jalankan benchmark"}
            </button>
            ${
              bench.running
                ? `<button id="stop-bench" class="btn btn-danger">Stop</button>`
                : ""
            }
          </div>
          <p class="tiny muted" style="margin:10px 0 0">
            ${selectedTasks.size} task × ${selectedModels.size} model =
            <strong>${selectedTasks.size * selectedModels.size} run</strong>.
            ${isKaggle ? "Eksekusi di server Kaggle." : `${available.length} model tersedia lokal.`}
          </p>
        </aside>

        <div class="card bench-results">
          <div class="bench-head">
            <div>
              <h3>Hasil</h3>
              <p>${bench.running ? (isKaggle ? "Menunggu task berjalan di Kaggle…" : "Benchmark sedang berjalan.") : bench.results.length ? "Klik sel untuk melihat detail output." : "Belum ada hasil."}</p>
            </div>
            ${
              bench.summary
                ? `<span class="badge ${bench.summary.failed === 0 ? "ok" : "warn"}">${bench.summary.passed}/${bench.summary.total} lulus</span>`
                : ""
            }
          </div>

          ${
            bench.running || bench.summary
              ? `<div class="bench-progress">
                  <div class="bench-progress-top">
                    <span>${bench.running ? escapeHtml(bench.current || "Menyiapkan…") : "Selesai"}</span>
                    <strong>${bench.done}/${bench.total || selectedTasks.size * selectedModels.size}</strong>
                  </div>
                  <div class="progress-track"><span style="width:${bench.total ? (bench.done / bench.total) * 100 : 0}%"></span></div>
                </div>`
              : ""
          }

          ${
            bench.summary
              ? `<div class="summary-grid">
                  <div class="summary-tile"><span>Pass rate</span><strong>${bench.summary.total ? Math.round((bench.summary.passed / bench.summary.total) * 100) : 0}%</strong></div>
                  <div class="summary-tile"><span>Lulus</span><strong>${bench.summary.passed}/${bench.summary.total}</strong></div>
                  <div class="summary-tile"><span>Biaya</span><strong>${fmtUSD(bench.summary.cost_usd)}</strong></div>
                  <div class="summary-tile"><span>Durasi</span><strong>${(bench.summary.duration_ms / 1000).toFixed(1)}s</strong></div>
                </div>`
              : ""
          }

          ${
            bench.results.length || bench.running
              ? renderBenchMatrix()
              : `<div class="empty-state" style="min-height:360px">
                  <div class="chat-empty-mark"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 19V5M4 19h16"/><path d="M8 15l3-4 3 2 4-6"/></svg></div>
                  <strong>Pilih task dan model, lalu jalankan.</strong>
                  <span>Hasil akan muncul sebagai matriks pass/fail dengan biaya dan latensi.</span>
                </div>`
          }

          ${bench.detail ? renderBenchDetail(bench.detail) : ""}
        </div>
      </section>
    `;

    bindBenchmarks();
  }

  function renderBenchMatrix() {
    const tasks = state.tasks.filter((task) => state.bench.selectedTasks.has(task.id));
    const models = state.models.filter((model) => state.bench.selectedModels.has(model.slug));
    const results = new Map(state.bench.results.map((result) => [`${result.task_id}|${result.model}`, result]));

    return `<div class="matrix-wrap">
      <table class="bench-matrix">
        <thead>
          <tr>
            <th>Task</th>
            ${models.map((model) => `<th title="${escapeHtml(model.slug)}">${escapeHtml(shortModel(model.slug))}</th>`).join("")}
          </tr>
        </thead>
        <tbody>
          ${tasks
            .map(
              (task) => `<tr>
                <td>${escapeHtml(task.icon)} ${escapeHtml(task.name)}</td>
                ${models
                  .map((model) => {
                    const result = results.get(`${task.id}|${model.slug}`);
                    if (!result) return `<td><span class="matrix-cell pending"><span class="dot"></span>—</span></td>`;
                    if (result.error && !result.passed) {
                      return `<td><span class="matrix-cell error clickable" data-result="${escapeHtml(
                        `${task.id}|${model.slug}`
                      )}" title="${escapeHtml(result.error)}"><span class="dot"></span>error</span></td>`;
                    }
                    return `<td><span class="matrix-cell ${result.passed ? "pass" : "fail"} clickable" data-result="${escapeHtml(
                      `${task.id}|${model.slug}`
                    )}" title="${escapeHtml(
                      result.passed ? "Lulus" : "Gagal"
                    )} · ${fmtUSD(result.cost_usd)} · ${fmtInt(result.latency_ms || result.duration_ms)} ms"><span class="dot"></span>${
                      result.passed ? "pass" : "fail"
                    }</span></td>`;
                  })
                  .join("")}
              </tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>`;
  }

  function renderBenchDetail(result) {
    return `<div class="result-detail">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:12px">
        <h4>${escapeHtml(result.task_name)} · ${escapeHtml(result.model_name)}</h4>
        <button class="btn btn-ghost btn-sm" id="close-detail">Tutup</button>
      </div>
      <div class="assertion-list">
        ${
          (result.assertions || [])
            .map(
              (assertion) => `<div class="assertion-row ${assertion.passed ? "pass" : "fail"}">
                <span class="mark">${assertion.passed ? "✓" : "✕"}</span>
                <span>${escapeHtml(assertion.expectation)}</span>
              </div>`
            )
            .join("") || '<div class="tiny muted">Tidak ada assertion.</div>'
        }
      </div>
      ${result.error ? `<div class="msg-error">${escapeHtml(result.error)}</div>` : ""}
      ${
        result.output
          ? `<pre>${escapeHtml(result.output)}</pre>`
          : '<div class="tiny muted" style="margin-top:8px">Tidak ada output teks.</div>'
      }
      <div class="msg-meta" style="margin-top:10px">
        <span>${fmtInt(result.prompt_tokens + result.completion_tokens)} token</span>
        <span>${fmtUSD(result.cost_usd)}</span>
        <span>${fmtInt(result.latency_ms || result.duration_ms)} ms</span>
      </div>
    </div>`;
  }

  function bindBenchmarks() {
    $$(".task-option").forEach((option) => {
      option.addEventListener("click", () => {
        if (state.bench.running) return;
        const id = option.dataset.task;
        if (state.bench.selectedTasks.has(id)) state.bench.selectedTasks.delete(id);
        else state.bench.selectedTasks.add(id);
        renderBenchmarks();
      });
    });

    $$("[data-bench-mode]").forEach((button) => {
      button.addEventListener("click", () => {
        if (state.bench.running) return;
        const next = button.dataset.benchMode;
        if (next === state.bench.mode) return;
        state.bench.mode = next;
        localStorage.setItem("kas.bench.mode", next);
        if (next === "local") {
          for (const slug of Array.from(state.bench.selectedModels)) {
            const model = modelBySlug(slug);
            if (!model || model.available !== true) state.bench.selectedModels.delete(slug);
          }
        }
        renderBenchmarks();
      });
    });

    $$(".model-check").forEach((option) => {
      option.addEventListener("click", () => {
        if (state.bench.running) return;
        if (option.classList.contains("disabled")) {
          toast("Model ini tidak tersedia untuk kuota Anda.", "bad");
          return;
        }
        const slug = option.dataset.model;
        if (state.bench.selectedModels.has(slug)) {
          state.bench.selectedModels.delete(slug);
        } else {
          const limit = state.bench.mode === "kaggle" ? 20 : 5;
          if (state.bench.selectedModels.size >= limit) {
            toast(`Maksimal ${limit} model per benchmark.`, "bad");
            return;
          }
          state.bench.selectedModels.add(slug);
        }
        renderBenchmarks();
      });
    });

    const run = $("#run-bench");
    if (run) run.addEventListener("click", runBenchmark);
    const stop = $("#stop-bench");
    if (stop) stop.addEventListener("click", stopBenchmark);

    $$(".matrix-cell.clickable").forEach((cell) => {
      cell.addEventListener("click", () => {
        const key = cell.dataset.result;
        const result = state.bench.results.find((item) => `${item.task_id}|${item.model}` === key);
        if (!result) return;
        state.bench.detail = result;
        renderBenchmarks();
      });
    });

    const close = $("#close-detail");
    if (close) {
      close.addEventListener("click", () => {
        state.bench.detail = null;
        renderBenchmarks();
      });
    }
  }

  async function runBenchmark() {
    if (state.bench.running) return;
    const taskIds = Array.from(state.bench.selectedTasks);
    const modelSlugs = Array.from(state.bench.selectedModels);
    if (!taskIds.length || !modelSlugs.length) {
      toast("Pilih minimal satu task dan satu model.", "bad");
      return;
    }

    state.bench.running = true;
    state.bench.results = [];
    state.bench.detail = null;
    state.bench.summary = null;
    state.bench.done = 0;
    state.bench.total = taskIds.length * modelSlugs.length;
    state.bench.startedAt = Date.now();
    state.bench.current = "Menyiapkan…";
    state.bench.controller = new AbortController();
    renderBenchmarks();

    try {
      await streamSSE(
        state.bench.mode === "kaggle" ? "/api/kaggle-benchmark" : "/api/benchmark",
        { task_ids: taskIds, models: modelSlugs },
        (event, data) => {
          if (event === "start") {
            state.bench.total = data.total || state.bench.total;
            state.bench.current = "Memulai benchmark…";
            renderBenchmarks();
          } else if (event === "progress") {
            state.bench.current = `${data.task_name} · ${data.model_name}`;
            renderBenchmarks();
          } else if (event === "result") {
            state.bench.results.push(data);
            state.bench.done = state.bench.results.length;
            state.bench.current = `${data.task_name} · ${data.model_name}`;
            renderBenchmarks();
          } else if (event === "done") {
            state.bench.summary = data;
            state.bench.done = data.total;
            state.bench.running = false;
            state.bench.current = "Selesai";
            renderBenchmarks();
            toast(
              `Benchmark selesai: ${data.passed}/${data.total} lulus · ${fmtUSD(data.cost_usd)}.`,
              data.failed === 0 ? "ok" : "info"
            );
            refreshQuotaAndUsage();
          } else if (event === "error") {
            state.bench.running = false;
            state.bench.current = "Error";
            toast(data.message || "Benchmark gagal.", "bad");
            renderBenchmarks();
          }
        },
        state.bench.controller.signal
      );
    } catch (error) {
      if (error.name !== "AbortError") toast(error.message || String(error), "bad");
      state.bench.running = false;
      state.bench.current = "Dihentikan";
      renderBenchmarks();
    } finally {
      state.bench.running = false;
      state.bench.controller = null;
    }
  }

  function stopBenchmark() {
    if (state.bench.controller) state.bench.controller.abort();
    state.bench.running = false;
    state.bench.current = "Dihentikan";
    renderBenchmarks();
    toast("Benchmark dihentikan. Hasil yang sudah ada tetap disimpan.", "info");
  }

  // ---------------------------------------------------------------------
  // Models
  // ---------------------------------------------------------------------

  function renderModels() {
    const query = state.modelFilter.trim().toLowerCase();
    const models = sortedModels().filter((model) => {
      if (state.modelsAvailableOnly && model.available !== true) return false;
      if (!query) return true;
      return `${model.name} ${model.slug} ${model.provider}`.toLowerCase().includes(query);
    });
    const available = state.models.filter((m) => m.available === true).length;
    const unavailable = state.models.filter((m) => m.available === false).length;

    $("#view").innerHTML = `
      <div class="page-head">
        <div>
          <h2>Model catalog</h2>
          <p>${fmtInt(state.models.length)} model dari Kaggle · ${fmtInt(available)} tersedia untuk token ini.</p>
        </div>
        <div class="toolbar">
          <div class="segmented" role="group" aria-label="Filter model">
            <button type="button" class="seg ${state.modelsAvailableOnly ? "" : "active"}" data-model-filter="all">Semua (${fmtInt(state.models.length)})</button>
            <button type="button" class="seg ${state.modelsAvailableOnly ? "active" : ""}" data-model-filter="available">Tersedia (${fmtInt(available)})</button>
          </div>
          <input id="model-search" class="input" type="search" placeholder="Cari model…" value="${escapeHtml(
            state.modelFilter
          )}" />
          <button id="refresh-models" class="btn btn-ghost">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 12a8 8 0 1 1-2.34-5.66"/><path d="M20 4v6h-6"/></svg>
            Refresh status
          </button>
        </div>
      </div>

      ${
        unavailable && !state.modelsAvailableOnly
          ? `<div class="notice">
              <strong>${fmtInt(unavailable)} model belum bisa dipakai dengan token Model Proxy lokal.</strong>
              <span>Kaggle sengaja membatasi token lokal ke subset kecil. Untuk menjalankan task di semua model, pakai infrastruktur Kaggle:
              <code>kaggle benchmarks tasks models</code> lalu <code>kaggle benchmarks tasks run NAMA_TASK -m SLUG</code>.</span>
            </div>`
          : ""
      }

      <div class="model-grid">
        ${
          models.length
            ? models.map(modelCard).join("")
            : state.modelsAvailableOnly
              ? `<div class="empty-state" style="grid-column:1/-1"><strong>Tidak ada model yang tersedia</strong><span>Token Model Proxy lokal sedang tidak bisa memakai model apa pun. Coba Refresh status atau lihat semua model.</span></div>`
              : `<div class="empty-state" style="grid-column:1/-1"><strong>Tidak ada model yang cocok</strong><span>Coba kata kunci lain.</span></div>`
        }
      </div>
    `;

    const search = $("#model-search");
    if (search) {
      search.addEventListener("input", () => {
        state.modelFilter = search.value;
        renderModels();
        const next = $("#model-search");
        if (next) {
          next.focus();
          next.setSelectionRange(next.value.length, next.value.length);
        }
      });
    }
    $$('[data-model-filter]').forEach((button) => {
      button.addEventListener("click", () => {
        state.modelsAvailableOnly = button.dataset.modelFilter === "available";
        localStorage.setItem(
          "kas.models.availableOnly",
          state.modelsAvailableOnly ? "1" : "0"
        );
        renderModels();
      });
    });

    const refresh = $("#refresh-models");
    if (refresh) {
      refresh.addEventListener("click", async () => {
        refresh.classList.add("spinning");
        try {
          const data = await api("/api/models/refresh", { method: "POST" });
          toast(data.message || "Probe model dimulai.", "ok");
          state.probeRunning = true;
        } catch (error) {
          toast(error.message, "bad");
        } finally {
          setTimeout(() => refresh.classList.remove("spinning"), 800);
        }
      });
    }
  }

  function modelCard(model) {
    const status = statusOf(model);
    return `<article class="model-card">
      <div class="model-card-top">
        <span class="model-card-icon">${initials(model.name)}</span>
        <div class="model-card-title">
          <strong>${escapeHtml(model.name)}</strong>
          <span title="${escapeHtml(model.slug)}">${escapeHtml(model.slug)}</span>
        </div>
        <span class="status-dot ${status.cls}" title="${status.label}"></span>
      </div>
      <div class="model-card-badges">
        <span class="badge ${status.cls}">${status.label}</span>
        <span class="badge muted">${escapeHtml(model.provider)}</span>
      </div>
      ${capabilityRow(model)}
      <div class="model-card-stats">
        <div class="model-stat"><span>Input / 1M</span><strong>${
          model.input_rate_per_mtok != null ? fmtUSD(model.input_rate_per_mtok, { digits: 2 }) : "—"
        }</strong></div>
        <div class="model-stat"><span>Output / 1M</span><strong>${
          model.output_rate_per_mtok != null ? fmtUSD(model.output_rate_per_mtok, { digits: 2 }) : "—"
        }</strong></div>
        <div class="model-stat"><span>Latensi probe</span><strong>${
          model.latency_ms ? `${fmtInt(model.latency_ms)} ms` : "—"
        }</strong></div>
        <div class="model-stat"><span>Terakhir dicek</span><strong>${timeAgo(model.checked_at)}</strong></div>
      </div>
      ${
        model.error
          ? `<div class="tiny" style="color:var(--red)">${escapeHtml(model.error)}</div>`
          : ""
      }
      <div class="model-card-foot">
        <span>${model.available === true ? "Siap menerima request" : "Tidak masuk kuota token"}</span>
        <span class="mono">${model.slug.split("/")[0]}</span>
      </div>
    </article>`;
  }

  // ---------------------------------------------------------------------
  // Provider API
  // ---------------------------------------------------------------------

  function providerCodeBlock(label, code) {
    return `<div class="code-block">
      <div class="code-head">
        <span>${escapeHtml(label)}</span>
        <button class="copy-btn" data-code="${encodeURIComponent(code)}">Copy</button>
      </div>
      <code>${escapeHtml(code)}</code>
    </div>`;
  }

  function providerKeyRow(key) {
    const status = key.revoked_at ? "Dicabut" : key.expired ? "Expired" : "Aktif";
    const cls = key.active ? "ok" : "muted";
    const actions = key.active
      ? `<button class="btn btn-sm btn-ghost" data-rotate-key="${key.id}">Rotate</button>
         <button class="btn btn-sm btn-danger" data-revoke-key="${key.id}">Cabut</button>`
      : "—";
    return `<tr>
      <td>
        <strong>${escapeHtml(key.name)}</strong>
        <span class="mono">${escapeHtml(key.prefix)}</span>
      </td>
      <td><span class="badge ${cls}">${status}</span></td>
      <td>${fmtInt(key.request_count)}</td>
      <td>${fmtInt(key.tokens)}</td>
      <td>${fmtUSD(key.cost_usd, { digits: 4 })}</td>
      <td>${key.last_used_at ? timeAgo(key.last_used_at) : "—"}</td>
      <td class="key-actions">${actions}</td>
    </tr>`;
  }

  async function adminApi(path, options = {}) {
    return api(path, {
      ...options,
      headers: { ...adminHeaders(), ...(options.headers || {}) },
    });
  }

  async function loadProvider() {
    const p = state.provider;
    if (p.loading) return;
    p.loading = true;
    p.error = null;
    p.keysError = null;
    if (state.view === "provider") renderProvider();
    try {
      const [infoRes, keysRes] = await Promise.allSettled([
        api("/api/provider/info"),
        adminApi("/api/provider/keys"),
      ]);
      if (infoRes.status === "fulfilled") {
        p.info = infoRes.value;
      } else {
        p.error = infoRes.reason?.message || "Gagal memuat info provider.";
      }
      if (keysRes.status === "fulfilled") {
        p.keys = keysRes.value.keys || [];
      } else {
        p.keysError = keysRes.reason?.message || "Kunci admin diperlukan.";
      }
    } finally {
      p.loading = false;
      p.loaded = true;
      if (state.view === "provider") renderProvider();
    }
  }

  function renderProvider() {
    const p = state.provider;
    if (!p.loaded && !p.loading) loadProvider();
    const info = p.info || {};
    const base = info.base_url || "https://llm.riau.ai";
    const modelCount = info.model_count || state.models.length || 0;
    const active = (p.keys || []).filter((key) => key.active).length;
    const example = info.example_model || state.models[0]?.slug || "google/gemini-3.5-flash-lite";
    const claudeModel =
      state.models.find((model) => model.slug.startsWith("anthropic/"))?.slug ||
      "anthropic/claude-sonnet-5@default";
    const geminiModel =
      state.models.find((model) => model.slug.startsWith("google/"))?.slug ||
      "google/gemini-3.8-flash";
    const token = p.newKey?.key || "sk-rio-...";
    const fallback = info.remote_fallback
      ? `<span class="badge ok">Kaggle fallback aktif</span>`
      : `<span class="badge warn">Fallback nonaktif</span>`;
    const capabilities = info.capabilities || Object.entries(CAPABILITY_LABELS).map(
      ([key, name]) => ({ key, name, description: "", supported: key === "tools" })
    );
    const capabilityCards = capabilities
      .map(
        (item) => `<article class="card card-pad">
          <div class="card-head">
            <div><h3>${escapeHtml(item.name)}</h3></div>
            <span class="badge ${item.supported ? "ok" : "warn"}">${
              item.supported ? "Tersedia" : "Terbatas"
            }</span>
          </div>
          <p class="tiny">${escapeHtml(
            item.description || `Capability ${item.key} dari katalog gateway.`
          )}</p>
          <div class="tiny muted">${
            item.total ? fmtInt(item.models || 0) + " / " + fmtInt(item.total) + " model" : "—"
          }</div>
        </article>`
      )
      .join("");

    const openaiCode = `from openai import OpenAI

client = OpenAI(
    base_url="${base}/v1",
    api_key="${token}",
)

response = client.chat.completions.create(
    model="${example}",
    messages=[{"role": "user", "content": "Halo!"}],
)

print(response.choices[0].message.content)`;

    const claudeCode = `from anthropic import Anthropic

client = Anthropic(
    base_url="${base}",
    api_key="${token}",
)

message = client.messages.create(
    model="${claudeModel}",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Halo!"}],
)

print(message.content[0].text)`;

    const geminiCode = `from google import genai

client = genai.Client(
    api_key="${token}",
    http_options={"base_url": "${base}"},
)

response = client.models.generate_content(
    model="${geminiModel}",
    contents="Halo!",
)

print(response.text)`;

    $("#view").innerHTML = `
      <div class="page-head">
        <div>
          <h2>Provider API</h2>
          <p>Satu gateway untuk protokol OpenAI, Claude, dan Gemini — semua model katalog Kaggle.</p>
        </div>
        <div class="toolbar">
          ${fallback}
          <a class="btn btn-ghost" href="/guide" target="_blank" rel="noopener">Dokumentasi API</a>
          <button id="provider-refresh" class="btn btn-ghost">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 12a8 8 0 1 1-2.34-5.66"/><path d="M20 4v6h-6"/></svg>
            Refresh
          </button>
        </div>
      </div>

      <section class="provider-hero">
        <div class="provider-hero-main">
          <p class="eyebrow">Base URL</p>
          <div class="provider-base">
            <code>${escapeHtml(base)}</code>
            <button class="copy-btn" data-code="${encodeURIComponent(base)}">Copy</button>
          </div>
          <p class="lede">
            Ganti <code>base_url</code> SDK Anda ke alamat ini. Autentikasi memakai token
            <code>${escapeHtml(info.key_prefix || "sk-rio-")}…</code> yang dibuat di bawah.
            Model yang tidak tersedia lewat token Model Proxy lokal otomatis dijalankan
            di infrastruktur Kaggle.
          </p>
        </div>
        <div class="provider-metrics">
          <div><span>Model</span><strong>${fmtInt(modelCount)}</strong></div>
          <div><span>Token aktif</span><strong>${fmtInt(active)}</strong></div>
          <div><span>Max output</span><strong>${fmtInt(info.max_tokens || 16384)}</strong></div>
        </div>
      </section>

      <section class="card card-pad">
        <div class="card-head">
          <div>
            <h3>Capabilities</h3>
            <p>Lima kemampuan gateway. Tools/Thinking/Vision berasal dari katalog; Embedding dan Decision belum punya endpoint khusus.</p>
          </div>
        </div>
        <div class="grid three-col">${capabilityCards}</div>
      </section>

      ${p.error ? `<div class="notice error"><strong>Info provider gagal dimuat</strong><span>${escapeHtml(p.error)}</span></div>` : ""}
      ${
        p.keysError
          ? `<div class="notice">
              <strong>Akses admin terkunci</strong>
              <span>${escapeHtml(p.keysError)}</span>
            </div>`
          : ""
      }

      <section class="grid two-col">
        <article class="card card-pad">
          <div class="card-head">
            <div>
              <h3>Generate token</h3>
              <p>Token hanya ditampilkan sekali. Simpan di tempat aman.</p>
            </div>
            <span class="badge info">${escapeHtml(info.key_prefix || "sk-rio-")}…</span>
          </div>
          <form id="provider-key-form" class="provider-form">
            <div class="field">
              <label for="provider-key-name">Nama token</label>
              <input id="provider-key-name" class="input" maxlength="80" placeholder="Laptop, Claude Code, server…" />
            </div>
            <div class="field">
              <label for="provider-key-days">Masa berlaku</label>
              <select id="provider-key-days" class="select">
                <option value="0">Selamanya</option>
                <option value="7">7 hari</option>
                <option value="30">30 hari</option>
                <option value="90">90 hari</option>
                <option value="365">1 tahun</option>
              </select>
            </div>
            <button class="btn btn-primary" type="submit">
              <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5v14M5 12h14"/></svg>
              Generate token
            </button>
          </form>
          ${
            p.newKey
              ? `<div class="secret-box">
                  <div class="secret-head">
                    <div><strong>Token baru — salin sekarang</strong><span>${escapeHtml(p.newKey.item?.name || "API key")}</span></div>
                    <button class="copy-btn" data-code="${encodeURIComponent(p.newKey.key)}">Copy token</button>
                  </div>
                  <code class="secret-value">${escapeHtml(p.newKey.key)}</code>
                  <button id="provider-dismiss-key" class="secret-dismiss">Sembunyikan dari layar</button>
                </div>`
              : ""
          }
        </article>

        <article class="card card-pad">
          <div class="card-head">
            <div>
              <h3>Kunci admin</h3>
              <p>Untuk mengelola token serta membuka Chat/Benchmark dari domain publik.</p>
            </div>
            <span class="badge ${info.admin?.configured ? "ok" : "warn"}">${info.admin?.configured ? "ADMIN_TOKEN" : "mode lokal"}</span>
          </div>
          <form id="provider-admin-form" class="provider-inline">
            <input id="provider-admin-token" class="input" type="password" autocomplete="off"
              placeholder="ADMIN_TOKEN" value="${escapeHtml(p.adminToken)}" />
            <button class="btn btn-ghost" type="submit">Simpan</button>
          </form>
          <p class="tiny">
            ${
              info.admin?.configured
                ? "Server memakai ADMIN_TOKEN. Masukkan nilainya untuk mengelola token dari browser."
                : "ADMIN_TOKEN belum diset. Admin hanya terbuka dari localhost; dari domain publik gunakan CLI di bawah."
            }
          </p>
          ${providerCodeBlock("CLI", `python3 manage.py create-key "laptop" --days 30\npython3 manage.py list-keys\npython3 manage.py revoke-key 1`)}
        </article>
      </section>

      <section class="card card-pad provider-tokens">
        <div class="card-head">
          <div>
            <h3>Token API</h3>
            <p>${fmtInt(active)} aktif · setiap request tercatat per token.</p>
          </div>
        </div>
        ${
          p.loading
            ? `<div class="empty-state"><strong>Memuat token…</strong><span>Mengambil daftar dari server.</span></div>`
            : (p.keys || []).length
              ? `<div class="table-wrap">
                  <table class="key-table">
                    <thead>
                      <tr><th>Token</th><th>Status</th><th>Request</th><th>Token</th><th>Biaya</th><th>Terakhir</th><th>Aksi</th></tr>
                    </thead>
                    <tbody>${p.keys.map(providerKeyRow).join("")}</tbody>
                  </table>
                </div>`
              : `<div class="empty-state">
                  <strong>Belum ada token</strong>
                  <span>Buat token di atas, atau jalankan <code>python3 manage.py create-key "laptop"</code> di server.</span>
                </div>`
        }
      </section>

      <section class="protocol-grid">
        <article class="card card-pad protocol-card">
          <div class="protocol-head">
            <span class="protocol-icon">O</span>
            <div><h3>OpenAI</h3><p>Chat Completions + Models</p></div>
          </div>
          <div class="endpoint"><span class="badge ok">POST</span><code>/v1/chat/completions</code></div>
          <div class="endpoint"><span class="badge muted">GET</span><code>/v1/models</code></div>
          ${providerCodeBlock("Python · openai", openaiCode)}
        </article>

        <article class="card card-pad protocol-card">
          <div class="protocol-head">
            <span class="protocol-icon claude">C</span>
            <div><h3>Claude</h3><p>Anthropic Messages API</p></div>
          </div>
          <div class="endpoint"><span class="badge ok">POST</span><code>/v1/messages</code></div>
          <div class="endpoint"><span class="badge muted">POST</span><code>/v1/messages/count_tokens</code></div>
          ${providerCodeBlock("Python · anthropic", claudeCode)}
        </article>

        <article class="card card-pad protocol-card">
          <div class="protocol-head">
            <span class="protocol-icon gemini">G</span>
            <div><h3>Gemini</h3><p>generateContent + streaming</p></div>
          </div>
          <div class="endpoint"><span class="badge ok">POST</span><code>/v1beta/models/{model}:generateContent</code></div>
          <div class="endpoint"><span class="badge muted">GET</span><code>/v1beta/models</code></div>
          ${providerCodeBlock("Python · google-genai", geminiCode)}
        </article>
      </section>
    `;

    const refresh = $("#provider-refresh");
    if (refresh) {
      refresh.addEventListener("click", () => {
        state.provider.loaded = false;
        loadProvider();
      });
    }

    const adminForm = $("#provider-admin-form");
    if (adminForm) {
      adminForm.addEventListener("submit", (event) => {
        event.preventDefault();
        const value = $("#provider-admin-token").value.trim();
        state.provider.adminToken = value;
        if (value) localStorage.setItem("kas.provider.admin", value);
        else localStorage.removeItem("kas.provider.admin");
        state.provider.loaded = false;
        loadProvider();
      });
    }

    const form = $("#provider-key-form");
    if (form) {
      form.addEventListener("submit", async (event) => {
        event.preventDefault();
        const name = $("#provider-key-name").value.trim() || "API key";
        const days = Number($("#provider-key-days").value || 0);
        const button = form.querySelector('button[type="submit"]');
        if (button) button.disabled = true;
        try {
          const data = await adminApi("/api/provider/keys", {
            method: "POST",
            body: JSON.stringify({ name, expires_in_days: days }),
          });
          state.provider.newKey = data;
          state.provider.keys.unshift(data.item);
          toast("Token API dibuat. Salin sekarang.", "ok");
          if (state.view === "provider") renderProvider();
        } catch (error) {
          toast(error.message || "Gagal membuat token.", "bad");
          if (button) button.disabled = false;
        }
      });
    }

    const dismiss = $("#provider-dismiss-key");
    if (dismiss) {
      dismiss.addEventListener("click", () => {
        state.provider.newKey = null;
        renderProvider();
      });
    }

    $$("[data-revoke-key]").forEach((button) => {
      button.addEventListener("click", async () => {
        const id = Number(button.dataset.revokeKey);
        if (!window.confirm(`Cabut token #${id}? Semua klien yang memakainya akan ditolak.`)) return;
        button.disabled = true;
        try {
          await adminApi(`/api/provider/keys/${id}`, { method: "DELETE" });
          const key = state.provider.keys.find((item) => item.id === id);
          if (key) {
            key.active = false;
            key.revoked_at = new Date().toISOString();
          }
          toast(`Token #${id} dicabut.`, "ok");
          if (state.view === "provider") renderProvider();
        } catch (error) {
          toast(error.message || "Gagal mencabut token.", "bad");
          button.disabled = false;
        }
      });
    });

    $$("[data-rotate-key]").forEach((button) => {
      button.addEventListener("click", async () => {
        const id = Number(button.dataset.rotateKey);
        if (!window.confirm(`Rotate token #${id}? Token lama langsung dicabut.`)) return;
        button.disabled = true;
        try {
          const data = await adminApi(`/api/provider/keys/${id}/rotate`, {
            method: "POST",
          });
          state.provider.newKey = data;
          const old = state.provider.keys.find((item) => item.id === id);
          if (old) {
            old.active = false;
            old.revoked_at = new Date().toISOString();
          }
          state.provider.keys.unshift(data.item);
          toast("Token baru dibuat; token lama dicabut.", "ok");
          if (state.view === "provider") renderProvider();
        } catch (error) {
          toast(error.message || "Gagal rotate token.", "bad");
          button.disabled = false;
        }
      });
    });
  }

  // ---------------------------------------------------------------------
  // About
  // ---------------------------------------------------------------------

  function renderAbout() {
    const cred = state.status?.credential || {};
    const monthly = state.quota?.monthly;
    const engine = state.status?.engine || {};

    $("#view").innerHTML = `
      <div class="page-head">
        <div>
          <h2>Tentang studio ini</h2>
          <p>Dibangun di atas Kaggle Model Proxy dan library kaggle-benchmarks.</p>
        </div>
        <a class="btn btn-ghost" href="https://github.com/Kaggle/kaggle-benchmarks" target="_blank" rel="noopener noreferrer">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3a9 9 0 0 0-2.85 17.54c.45.08.62-.2.62-.44v-1.54c-2.5.54-3.03-1.06-3.03-1.06-.41-1.04-1-1.32-1-1.32-.82-.56.06-.55.06-.55.9.06 1.38.93 1.38.93.8 1.37 2.1.97 2.61.74.08-.58.31-.97.57-1.2-2-.23-4.1-1-4.1-4.45 0-.98.35-1.79.93-2.42-.09-.23-.4-1.15.09-2.4 0 0 .76-.24 2.48.92A8.6 8.6 0 0 1 12 6.8c.77 0 1.54.1 2.26.3 1.72-1.16 2.48-.92 2.48-.92.49 1.25.18 2.17.09 2.4.58.63.93 1.44.93 2.42 0 3.46-2.1 4.22-4.1 4.44.32.28.61.82.61 1.66v2.46c0 .24.17.53.62.44A9 9 0 0 0 12 3Z"/></svg>
          Repo kaggle-benchmarks
        </a>
      </div>

      <section class="about-grid">
        <article class="card prose">
          <h2>Cara kerja</h2>
          <p>
            Aplikasi ini memakai <strong>Kaggle Model Proxy</strong> — backend yang sama
            dengan library <code>kaggle-benchmarks</code>. Token proxy berumur pendek
            (sekitar 2 jam) dan dibuat otomatis lewat Kaggle API, lalu diperbarui
            sebelum kedaluwarsa. Token tidak pernah dikirim ke browser.
          </p>

          <h3>1. Kuota $100 / bulan</h3>
          <p>
            Setiap request mengembalikan <code>usage.cost</code> dalam nanodolar.
            Studio mencatat biaya aktual per request, menampilkan sisa kuota
            bulanan/harian, dan memperingatkan sebelum kuota habis. Kuota default
            Kaggle adalah <strong>$10/hari</strong> dan <strong>$100/bulan</strong>.
          </p>

          <h3>2. Chat streaming</h3>
          <p>
            Chat memakai endpoint OpenAI-compatible dari Model Proxy dengan
            streaming SSE. Pilihan model diambil dari katalog benchmark Kaggle;
            hanya model yang lolos probe yang bisa dipilih.
          </p>

          <h3>3. Benchmark</h3>
          <p>
            Tab Benchmark menjalankan task asli dari library
            <code>kaggle-benchmarks</code>: task didekorasi dengan
            <code>@kbench.task</code>, memanggil <code>llm.prompt()</code>, lalu
            mencatat assertion pass/fail. Task <em>Code Fix</em> menjalankan kode
            model di subprocess terisolasi dengan allow-list AST dan timeout.
          </p>
          <p>
            Untuk memakai <strong>semua 40 model</strong>, pilih mode
            <strong>Kaggle</strong> di tab Benchmark. Aplikasi akan mengirim task
            ke akun Kaggle Anda, menjalankannya di infrastruktur Kaggle (yang
            memiliki akses katalog penuh), lalu mengunduh hasil
            <code>.run.json</code>-nya ke matriks yang sama.
          </p>

          <h3>4. Keamanan & penyimpanan</h3>
          <ul>
            <li>Token disimpan di <code>data/credentials.json</code> dengan permission 0600.</li>
            <li>Riwayat request dan benchmark disimpan lokal di SQLite <code>data/studio.db</code>.</li>
            <li>Tidak ada API key yang diekspos ke frontend.</li>
            <li>Kode dari model tidak pernah dijalankan di proses utama.</li>
          </ul>

          <h3>Menjalankan ulang</h3>
          <p>
            <code>cd /kaggle/working/kaggle-ai-studio && python app.py</code><br />
            Server mendengarkan di <code>0.0.0.0:8000</code>.
          </p>
        </article>

        <div style="display:flex;flex-direction:column;gap:16px">
          <article class="card card-pad">
            <div class="card-head">
              <div><h3>Status runtime</h3><p>Informasi langsung dari server.</p></div>
            </div>
            <div class="info-list">
              <div class="info-row"><span>Model Proxy</span><strong>${cred.valid ? "valid" : "perlu refresh"}</strong></div>
              <div class="info-row"><span>Token kedaluwarsa</span><strong>${fmtDate(cred.expires_at)}</strong></div>
              <div class="info-row"><span>Base URL</span><strong>${escapeHtml(cred.base_url || "—")}</strong></div>
              <div class="info-row"><span>kaggle-benchmarks</span><strong>${engine.kaggle_benchmarks ? `v${escapeHtml(engine.version)}` : "tidak aktif"}</strong></div>
              <div class="info-row"><span>Reset kuota bulanan</span><strong>${fmtDate(monthly?.refill_time)}</strong></div>
              <div class="info-row"><span>Reset kuota harian</span><strong>${fmtDate(state.quota?.daily?.refill_time)}</strong></div>
              <div class="info-row"><span>Database</span><strong>data/studio.db</strong></div>
            </div>
          </article>

          <article class="card card-pad">
            <div class="card-head">
              <div><h3>Link</h3><p>Dokumentasi dan sumber.</p></div>
            </div>
            <div class="info-list">
              <div class="info-row"><span>Repo benchmark</span><a href="https://github.com/Kaggle/kaggle-benchmarks" target="_blank" rel="noopener noreferrer">github.com/Kaggle/kaggle-benchmarks</a></div>
              <div class="info-row"><span>Kaggle</span><a href="https://www.kaggle.com" target="_blank" rel="noopener noreferrer">kaggle.com</a></div>
              <div class="info-row"><span>Model Proxy docs</span><a href="https://www.kaggle.com/docs/models" target="_blank" rel="noopener noreferrer">kaggle.com/docs/models</a></div>
            </div>
          </article>
        </div>
      </section>
    `;
  }

  // ---------------------------------------------------------------------
  // Polling
  // ---------------------------------------------------------------------

  let pollTimer = null;
  let modelPollTimer = null;

  function maybePollModels() {
    if (modelPollTimer) return;
    modelPollTimer = setInterval(async () => {
      if (document.hidden) return;
      const needsProbe =
        state.probeRunning ||
        state.models.some((model) => model.available === null || model.available === undefined);
      if (!needsProbe) return;
      if (state.view === "chat" && state.chat.streaming) return;
      try {
        const data = await api("/api/models");
        state.probeRunning = Boolean(data.probe_running);
        applyModels(data.models || []);
        if (state.view === "models") renderModels();
        else if (state.view === "dashboard") renderDashboard();
        else if (state.view === "benchmarks" && !state.bench.running) renderBenchmarks();
        updateChrome();
      } catch {
        /* silent */
      }
    }, 3500);
  }

  function startPolling() {
    if (pollTimer) return;
    pollTimer = setInterval(async () => {
      if (document.hidden) return;
      try {
        const [status, usage] = await Promise.all([api("/api/status"), api("/api/usage")]);
        state.status = status;
        state.quota = status.quota;
        state.usage = usage;
        updateChrome();
        if (state.view === "dashboard" && !state.chat.streaming) renderDashboard();
        else if (state.view === "about") renderAbout();
      } catch {
        /* silent */
      }
    }, 20000);
  }

  // ---------------------------------------------------------------------
  // Global events
  // ---------------------------------------------------------------------

  function bindGlobal() {
    window.addEventListener("hashchange", () => {
      const name = location.hash.replace("#", "") || "dashboard";
      navigate(name, false);
    });

    const refresh = $("#refresh-btn");
    if (refresh) {
      refresh.addEventListener("click", async () => {
        refresh.classList.add("spinning");
        try {
          await api("/api/refresh", { method: "POST" });
          toast("Token dan kuota diperbarui.", "ok");
          await refreshQuotaAndUsage();
          const models = await api("/api/models");
          applyModels(models.models || []);
          updateChrome();
          if (state.view !== "chat") render();
        } catch (error) {
          toast(error.message || "Refresh gagal.", "bad");
        } finally {
          setTimeout(() => refresh.classList.remove("spinning"), 700);
        }
      });
    }

    // Delegated copy buttons
    document.addEventListener("click", async (event) => {
      const button = event.target.closest(".copy-btn");
      if (!button) return;
      const code = decodeURIComponent(button.dataset.code || "");
      try {
        await navigator.clipboard.writeText(code);
        const original = button.textContent;
        button.textContent = "Copied";
        setTimeout(() => {
          button.textContent = original;
        }, 1200);
      } catch {
        toast("Clipboard tidak tersedia di browser ini.", "bad");
      }
    });

    // Close modal on backdrop click
    document.addEventListener("click", (event) => {
      if (event.target.classList.contains("modal-backdrop")) {
        event.target.remove();
      }
    });
  }

  // ---------------------------------------------------------------------
  // Boot
  // ---------------------------------------------------------------------

  async function boot() {
    bindGlobal();
    const initial = location.hash.replace("#", "") || "dashboard";
    state.view = TITLES[initial] ? initial : "dashboard";
    updateChrome();
    render();
    startPolling();
    await loadCore();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
