(() => {
  "use strict";

  const typeLabels = {
    faq: "常见问题",
    policy: "店铺政策",
    manual: "售后手册",
    qa_mined: "历史挖掘",
  };
  const stateLabels = {
    indexed: "已入库",
    pending: "待向量化",
    unindexed: "未入库",
    partial: "部分待补",
    error: "解析失败",
  };
  const statusLabels = {
    new: "新增",
    pending: "待向量化",
    done: "可检索",
  };

  const elements = {
    materials: document.querySelector("#material-list"),
    materialMessage: document.querySelector("#material-rail-message"),
    filter: document.querySelector("#material-filter"),
    newMaterial: document.querySelector("#new-material"),
    detailEmpty: document.querySelector("#detail-empty"),
    detail: document.querySelector("#material-detail"),
    back: document.querySelector("#back-to-list"),
    tabs: [...document.querySelectorAll(".tabs [data-tab]")],
    panels: {
      material: document.querySelector("#panel-material"),
      add: document.querySelector("#panel-add"),
      search: document.querySelector("#panel-search"),
    },
    uploadForm: document.querySelector("#upload-form"),
    manualForm: document.querySelector("#manual-form"),
    sourceButtons: [...document.querySelectorAll("[data-source]")],
    uploadFile: document.querySelector("#upload-file"),
    fileName: document.querySelector("#file-name"),
    dropZone: document.querySelector("#drop-zone"),
    manualTitle: document.querySelector("#manual-title"),
    manualType: document.querySelector("#manual-type"),
    manualContent: document.querySelector("#manual-content"),
    previewButton: document.querySelector("#preview-material"),
    saveButton: document.querySelector("#save-material"),
    formStatus: document.querySelector("#form-status"),
    previewResult: document.querySelector("#preview-result"),
    previewSummary: document.querySelector("#preview-summary"),
    previewChunks: document.querySelector("#preview-chunks"),
    searchForm: document.querySelector("#search-form"),
    searchQuery: document.querySelector("#search-query"),
    searchStatus: document.querySelector("#search-status"),
    searchResults: document.querySelector("#search-results"),
    searchDiagnostics: document.querySelector("#search-diagnostics"),
    searchQueryPlan: document.querySelector("#search-query-plan"),
    searchFilterRule: document.querySelector("#search-filter-rule"),
    threshold: document.querySelector("#threshold-chip"),
    vectorButton: document.querySelector("#vectorize"),
    vectorMessage: document.querySelector("#vector-message"),
    progressTrack: document.querySelector("#progress-track"),
    progressFill: document.querySelector("#progress-fill"),
    progressMeta: document.querySelector("#progress-meta"),
    statMaterials: document.querySelector("#stat-materials"),
    statTotal: document.querySelector("#stat-total"),
    statPending: document.querySelector("#stat-pending"),
    statDone: document.querySelector("#stat-done"),
    toast: document.querySelector("#toast"),
    announcer: document.querySelector("#announcer"),
  };

  let materials = [];
  let selectedName = "";
  let materialRequestSequence = 0;
  let activeTab = "material";
  let sourceMode = "upload";
  let uploadFile = null;
  let preview = null;
  // 输入变化和预览请求各自递增版本；旧响应不能覆盖当前表单。
  let inputVersion = 0;
  let previewRequest = 0;
  let vectorTimer = null;
  let vectorWasRunning = false;
  let vectorRunning = false;
  let toastTimer = null;

  class ApiError extends Error {
    constructor(message, status) {
      super(message);
      this.status = status;
    }
  }

  elements.filter.addEventListener("input", renderMaterialList);
  elements.newMaterial.addEventListener("click", () => {
    switchTab("add");
    elements.previewButton.focus();
  });
  elements.back.addEventListener("click", () => {
    document.querySelector("#material-rail").scrollIntoView({ behavior: "smooth", block: "start" });
  });
  elements.tabs.forEach((button, index) => {
    button.addEventListener("click", () => switchTab(button.dataset.tab));
    button.addEventListener("keydown", (event) => {
      let target = null;
      if (event.key === "ArrowRight" || event.key === "ArrowDown") {
        target = (index + 1) % elements.tabs.length;
      } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
        target = (index - 1 + elements.tabs.length) % elements.tabs.length;
      } else if (event.key === "Home") {
        target = 0;
      } else if (event.key === "End") {
        target = elements.tabs.length - 1;
      }
      if (target === null) return;
      event.preventDefault();
      switchTab(elements.tabs[target].dataset.tab);
      elements.tabs[target].focus();
    });
  });

  elements.sourceButtons.forEach((button) => {
    button.addEventListener("click", () => setSourceMode(button.dataset.source));
  });

  elements.uploadFile.addEventListener("change", () => {
    setUploadFile(elements.uploadFile.files?.[0] || null);
  });
  elements.dropZone.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    event.preventDefault();
    elements.uploadFile.click();
  });
  ["dragenter", "dragover"].forEach((name) => {
    elements.dropZone.addEventListener(name, (event) => {
      event.preventDefault();
      elements.dropZone.classList.add("is-dragging");
    });
  });
  ["dragleave", "drop"].forEach((name) => {
    elements.dropZone.addEventListener(name, (event) => {
      event.preventDefault();
      elements.dropZone.classList.remove("is-dragging");
    });
  });
  elements.dropZone.addEventListener("drop", (event) => {
    const file = event.dataTransfer?.files?.[0];
    if (file) setUploadFile(file);
  });

  [elements.manualTitle, elements.manualContent].forEach((field) => {
    field.addEventListener("input", invalidatePreview);
  });
  elements.manualType.addEventListener("change", invalidatePreview);
  elements.previewButton.addEventListener("click", previewMaterial);
  elements.saveButton.addEventListener("click", saveMaterial);
  elements.vectorButton.addEventListener("click", startVectorization);
  elements.searchForm.addEventListener("submit", searchKnowledge);

  init();

  async function init() {
    switchTab(activeTab);
    renderSearchIdle();
    try {
      await Promise.all([loadStatus(), loadMaterials()]);
    } catch (error) {
      showToast(messageOf(error), true);
      elements.materials.setAttribute("aria-busy", "false");
      elements.materialMessage.textContent = "无法读取知识库状态。";
    }
  }

  async function api(path, options = {}) {
    let response;
    try {
      response = await fetch(path, options);
    } catch {
      throw new ApiError("连接不上本地服务，请确认 8000 端口服务正在运行。", 0);
    }
    let payload = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    if (!response.ok) {
      let detail = payload?.detail;
      if (Array.isArray(detail)) {
        detail = detail.map((item) => item.msg || "输入不正确").join("；");
      }
      throw new ApiError(detail || `请求失败（HTTP ${response.status}）`, response.status);
    }
    return payload;
  }

  function messageOf(error) {
    return error instanceof Error ? error.message : "操作失败，请稍后重试。";
  }

  async function loadMaterials(options = {}) {
    elements.materials.setAttribute("aria-busy", "true");
    const payload = await api("/api/kb/materials");
    materials = Array.isArray(payload.materials) ? payload.materials : [];
    elements.materials.setAttribute("aria-busy", "false");
    updateStats(payload.stats);
    renderMaterialList();

    const target = options.select || selectedName;
    if (target && materials.some((item) => item.name === target)) {
      selectedName = target;
      renderMaterialList();
      await loadMaterial(target);
    } else if (materials.length) {
      selectedName = materials[0].name;
      renderMaterialList();
      await loadMaterial(selectedName);
    } else if (!materials.length) {
      selectedName = "";
      showMaterialEmpty();
    }
  }

  function updateStats(stats = {}) {
    elements.statMaterials.textContent = numberText(stats.materials);
    elements.statTotal.textContent = numberText(stats.total);
    elements.statPending.textContent = numberText(stats.pending);
    markPending(stats.pending);
    elements.statDone.textContent = numberText(stats.done);
    elements.materialMessage.textContent = materials.length
      ? `共 ${materials.length} 份材料${stats.errors ? `，${stats.errors} 份需要修复` : ""}`
      : "knowledge/ 里还没有知识文档。";
  }

  // 还有待向量化的知识块时，统计数字用警示色提醒。
  function markPending(value) {
    elements.statPending.closest(".stat--pending")?.classList.toggle("has-pending", Number(value) > 0);
  }

  function numberText(value) {
    return Number.isFinite(Number(value)) ? String(value) : "—";
  }

  function renderMaterialList() {
    const keyword = elements.filter.value.trim().toLowerCase();
    const filtered = materials.filter((item) => {
      if (!keyword) return true;
      return `${item.title} ${item.name}`.toLowerCase().includes(keyword);
    });
    elements.materials.replaceChildren();
    if (!filtered.length) {
      const empty = document.createElement("p");
      empty.className = "rail-empty";
      empty.textContent = keyword ? "没有匹配的材料。" : "还没有材料。点上方“新增材料”新建。";
      elements.materials.append(empty);
      return;
    }

    filtered.forEach((item) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "material-item";
      button.classList.toggle("is-active", item.name === selectedName);
      button.classList.toggle("is-error", item.state === "error");
      button.setAttribute("aria-pressed", String(item.name === selectedName));

      const head = document.createElement("div");
      head.className = "material-item-head";
      const title = document.createElement("span");
      title.className = "material-title";
      title.textContent = item.title || item.name;
      const count = document.createElement("span");
      count.className = "material-count";
      count.textContent = item.state === "error" ? "出错" : `${item.chunk_count} 块`;
      head.append(title, count);

      const meta = document.createElement("div");
      meta.className = "material-meta";
      const dot = document.createElement("span");
      dot.className = `state-dot ${item.state}`;
      dot.setAttribute("aria-hidden", "true");
      const type = document.createElement("span");
      const pending = item.new_count + item.pending_count;
      type.textContent = `${typeLabels[item.content_type] || "材料"}${pending ? ` · ${pending} 待补` : ""}`;
      meta.append(dot, type);
      button.append(head, meta);
      button.addEventListener("click", () => selectMaterial(item.name));
      elements.materials.append(button);
    });
  }

  async function selectMaterial(name) {
    selectedName = name;
    renderMaterialList();
    await loadMaterial(name);
    if (selectedName !== name) return;
    switchTab("material");
    if (window.innerWidth <= 880) {
      document.querySelector(".workspace").scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  async function loadMaterial(name) {
    const requestSequence = ++materialRequestSequence;
    elements.detail.hidden = false;
    elements.detailEmpty.hidden = true;
    elements.detail.replaceChildren();
    const loading = document.createElement("p");
    loading.className = "rail-empty";
    loading.textContent = "正在切开这份材料…";
    elements.detail.append(loading);
    try {
      const material = await api(`/api/kb/materials/${encodeURIComponent(name)}`);
      if (requestSequence !== materialRequestSequence) return;
      renderMaterialDetail(material);
    } catch (error) {
      if (requestSequence !== materialRequestSequence) return;
      elements.detail.replaceChildren();
      const note = document.createElement("p");
      note.className = "error-note";
      note.textContent = messageOf(error);
      elements.detail.append(note);
    }
  }

  function renderMaterialDetail(material) {
    elements.detail.replaceChildren();
    const head = document.createElement("header");
    head.className = "material-detail-head";
    const copy = document.createElement("div");
    const title = document.createElement("h2");
    title.textContent = material.title || material.name;
    const subline = document.createElement("div");
    subline.className = "detail-subline";
    const type = document.createElement("span");
    type.className = "type-tag";
    type.textContent = typeLabels[material.content_type] || "未知类型";
    const fileName = document.createElement("span");
    fileName.textContent = material.name;
    const modified = document.createElement("span");
    modified.textContent = formatDate(material.modified_at);
    subline.append(type, fileName, modified);
    copy.append(title, subline);

    const actions = document.createElement("div");
    actions.className = "detail-actions";
    const status = document.createElement("span");
    status.className = `status-tag${["pending", "unindexed", "partial", "error"].includes(material.state) ? " is-warn" : ""}`;
    status.textContent = stateLabels[material.state] || material.state;
    actions.append(status);
    if (material.new_count > 0) {
      const retry = document.createElement("button");
      retry.type = "button";
      retry.className = "btn-secondary secondary-button";
      retry.textContent = "重试入库";
      retry.addEventListener("click", () => retryMaterial(material.name, retry));
      actions.append(retry);
    }
    const counts = document.createElement("p");
    counts.className = "detail-counts";
    counts.textContent = `${material.chunk_count} 块 · ${material.done_count} 可检索 · ${material.pending_count + material.new_count} 待补`;
    actions.append(counts);
    head.append(copy, actions);
    elements.detail.append(head);

    if (material.error) {
      const error = document.createElement("p");
      error.className = "error-note";
      error.textContent = `材料读取或解析失败：${material.error}`;
      elements.detail.append(error);
    } else {
      const list = document.createElement("div");
      list.className = "chunk-list";
      renderChunks(material.chunks || [], list);
      elements.detail.append(list);
    }

    const rawWrap = document.createElement("details");
    rawWrap.className = "raw-material";
    const rawSummary = document.createElement("summary");
    rawSummary.textContent = "查看 Markdown 原文";
    const raw = document.createElement("pre");
    raw.textContent = material.raw || "";
    rawWrap.append(rawSummary, raw);
    elements.detail.append(rawWrap);
  }

  function renderChunks(chunks, container) {
    container.replaceChildren();
    if (!chunks.length) {
      const empty = document.createElement("p");
      empty.className = "results-empty";
      empty.textContent = "没有可展示的知识块。";
      container.append(empty);
      return;
    }
    chunks.forEach((chunk, index) => {
      const details = document.createElement("details");
      details.className = "chunk-card";
      details.open = index < 2;
      const summary = document.createElement("summary");
      const no = document.createElement("span");
      no.className = "chunk-no";
      no.textContent = String(chunk.index || index + 1).padStart(2, "0");
      const main = document.createElement("span");
      main.className = "chunk-summary-main";
      const question = document.createElement("span");
      question.className = "chunk-question";
      question.textContent = chunk.questions;
      const path = document.createElement("span");
      path.className = "chunk-path";
      path.textContent = chunk.section_path || chunk.category;
      main.append(question, path);
      const badges = document.createElement("span");
      badges.className = "chunk-badges";
      const status = document.createElement("span");
      status.className = `mini-tag is-${chunk.status}`;
      status.textContent = statusLabels[chunk.status] || chunk.status;
      badges.append(status);
      if (chunk.is_key_clause) {
        const key = document.createElement("span");
        key.className = "mini-tag is-key";
        key.textContent = "关键条款";
        badges.append(key);
      }
      const chars = document.createElement("span");
      chars.className = "mini-tag";
      chars.textContent = `${chunk.chars} 字`;
      badges.append(chars);
      summary.append(no, main, badges);
      const body = document.createElement("div");
      body.className = "chunk-body";
      const answer = document.createElement("p");
      answer.className = "chunk-answer";
      answer.textContent = chunk.answer;
      body.append(answer);
      details.append(summary, body);
      container.append(details);
    });
  }

  async function retryMaterial(name, button) {
    setButtonBusy(button, true, "正在入库…");
    try {
      const result = await api(`/api/kb/materials/${encodeURIComponent(name)}/retry`, { method: "POST" });
      showToast(`已补入 ${result.created} 块，复用 ${result.reused} 块。`);
      await loadMaterials({ select: name });
      await loadStatus();
    } catch (error) {
      showToast(messageOf(error), true);
    } finally {
      setButtonBusy(button, false);
    }
  }

  function showMaterialEmpty() {
    materialRequestSequence += 1;
    elements.detail.hidden = true;
    elements.detailEmpty.hidden = false;
  }

  function switchTab(tab) {
    if (!elements.panels[tab]) return;
    activeTab = tab;
    elements.tabs.forEach((button) => {
      const active = button.dataset.tab === tab;
      button.setAttribute("aria-selected", String(active));
      button.tabIndex = active ? 0 : -1;
    });
    Object.entries(elements.panels).forEach(([name, panel]) => {
      panel.hidden = name !== tab;
    });
  }

  function setSourceMode(mode) {
    sourceMode = mode === "manual" ? "manual" : "upload";
    elements.sourceButtons.forEach((button) => {
      button.classList.toggle("is-active", button.dataset.source === sourceMode);
    });
    elements.uploadForm.hidden = sourceMode !== "upload";
    elements.manualForm.hidden = sourceMode !== "manual";
    invalidatePreview();
  }

  function setUploadFile(file) {
    uploadFile = file;
    elements.fileName.textContent = file ? `${file.name} · ${formatBytes(file.size)}` : "还没有选择文件";
    invalidatePreview();
    if (!file) return;
    const suffix = file.name.toLowerCase().split(".").pop();
    if (!["md", "txt"].includes(suffix)) {
      showFormStatus("只支持 .md 和 .txt 文件。", true);
    } else if (file.size > 1024 * 1024) {
      showFormStatus("文件不能超过 1 MiB。", true);
    } else {
      showFormStatus("文件已选好，可以先预览切块。");
    }
  }

  function invalidatePreview() {
    inputVersion += 1;
    preview = null;
    elements.previewResult.hidden = true;
    elements.saveButton.disabled = true;
  }

  async function previewMaterial() {
    invalidatePreview();
    const request = ++previewRequest;
    const version = inputVersion;
    const kind = sourceMode;
    elements.previewButton.disabled = true;
    elements.previewButton.textContent = "正在切分…";
    showFormStatus("只做切分预览，不写文件、不写数据库、不调用嵌入服务。");
    try {
      let payload;
      if (kind === "upload") {
        if (!uploadFile) throw new Error("请先选择一个 .md 或 .txt 文件。");
        const form = new FormData();
        form.append("file", uploadFile, uploadFile.name);
        payload = await api("/api/kb/materials/preview/upload", {
          method: "POST",
          body: form,
        });
      } else {
        const title = elements.manualTitle.value.trim();
        const content = elements.manualContent.value;
        if (!title) throw new Error("请填写标题。");
        if (!content.trim()) throw new Error("请填写正文。");
        payload = await api("/api/kb/materials/preview", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            title,
            content_type: elements.manualType.value,
            content,
          }),
        });
      }
      if (request !== previewRequest) return;
      if (version !== inputVersion || kind !== sourceMode) {
        showFormStatus("输入已变化，请重新预览切块。", true);
        return;
      }
      renderPreview(payload);
      preview = { kind, data: payload, version };
      elements.saveButton.disabled = vectorRunning;
      showFormStatus("切块没有问题，可以保存。保存后仍需补齐向量化才会对客服生效。");
    } catch (error) {
      if (request !== previewRequest) return;
      if (version !== inputVersion || kind !== sourceMode) {
        showFormStatus("输入已变化，请重新预览切块。", true);
        return;
      }
      showFormStatus(messageOf(error), true);
    } finally {
      if (request === previewRequest) {
        elements.previewButton.disabled = false;
        elements.previewButton.textContent = "预览切块";
      }
    }
  }

  function renderPreview(payload) {
    elements.previewResult.hidden = false;
    const reuse = Math.max((payload.chunk_count || 0) - (payload.new_count || 0), 0);
    elements.previewSummary.textContent = `${payload.chunk_count} 块 · 新增 ${payload.new_count} · 复用 ${reuse}`;
    renderChunks(payload.chunks || [], elements.previewChunks);
  }

  async function saveMaterial() {
    if (!preview || preview.version !== inputVersion || preview.kind !== sourceMode) {
      invalidatePreview();
      showFormStatus("请先预览切块。", true);
      return;
    }
    elements.saveButton.disabled = true;
    elements.previewButton.disabled = true;
    setButtonBusy(elements.saveButton, true, "正在保存…");
    showFormStatus("正在写文件和 MySQL；这一步不会调用嵌入服务。");
    try {
      let result;
      if (preview.kind === "upload") {
        if (!uploadFile) throw new Error("文件选择已失效，请重新选择。");
        const form = new FormData();
        form.append("file", uploadFile, uploadFile.name);
        result = await api("/api/kb/materials/upload", {
          method: "POST",
          body: form,
        });
      } else {
        result = await api("/api/kb/materials/manual", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            title: elements.manualTitle.value.trim(),
            content_type: elements.manualType.value,
            content: elements.manualContent.value,
          }),
        });
      }
      showToast(`材料已保存，新增 ${result.created} 块，复用 ${result.reused} 块。`);
      resetAddForm();
      await loadMaterials({ select: result.name });
      await loadStatus();
      switchTab("material");
    } catch (error) {
      showFormStatus(messageOf(error), true);
      showToast(messageOf(error), true);
      if (error.status === 500) {
        await loadMaterials().catch(() => {});
      }
    } finally {
      setButtonBusy(elements.saveButton, false);
      elements.previewButton.disabled = false;
      elements.saveButton.disabled = !preview || vectorRunning;
    }
  }

  function resetAddForm() {
    uploadFile = null;
    elements.uploadFile.value = "";
    elements.fileName.textContent = "还没有选择文件";
    elements.manualTitle.value = "";
    elements.manualContent.value = "";
    elements.manualType.value = "manual";
    invalidatePreview();
    showFormStatus("");
  }

  function showFormStatus(message, isError = false) {
    elements.formStatus.textContent = message;
    elements.formStatus.classList.toggle("is-error", isError);
  }

  async function loadStatus() {
    const payload = await api("/api/kb/status");
    const chunks = payload.chunks || {};
    elements.statTotal.textContent = numberText(chunks.total);
    elements.statPending.textContent = numberText(chunks.pending);
    markPending(chunks.pending);
    elements.statDone.textContent = numberText(chunks.done);
    const search = payload.search || {};
    elements.threshold.textContent = searchThreshold(search);
    applyVectorStatus(payload.vectorization || {}, chunks.pending);
  }

  function applyVectorStatus(snapshot, pendingNow) {
    const running = Boolean(snapshot.running);
    vectorRunning = running;
    elements.vectorButton.disabled = running;
    elements.vectorButton.querySelector("span").textContent = running ? "正在补齐…" : "补齐待向量化";
    elements.vectorMessage.textContent = snapshot.error || snapshot.message || "等待任务";
    elements.vectorMessage.classList.toggle("is-error", Boolean(snapshot.error));
    const total = Number(snapshot.total) || 0;
    const processed = Number(snapshot.processed) || 0;
    const ratio = total > 0 ? Math.min(Math.max(processed / total, 0), 1) : 0;
    const percent = Math.round(ratio * 100);
    elements.progressFill.style.width = `${percent}%`;
    elements.progressTrack.setAttribute("aria-valuenow", String(percent));
    elements.progressMeta.textContent = running
      ? `${processed} / ${total} 块 · 剩余 ${Math.max(total - processed, 0)}`
      : pendingNow
        ? `当前还有 ${pendingNow} 块待向量化`
        : "当前没有待向量化的知识块";
    if (preview) elements.saveButton.disabled = running;
    if (running) {
      vectorWasRunning = true;
      scheduleVectorPoll();
    }
  }

  async function startVectorization() {
    clearTimeout(vectorTimer);
    elements.vectorButton.disabled = true;
    elements.vectorMessage.textContent = "正在启动补齐任务…";
    try {
      const snapshot = await api("/api/kb/vectorize", { method: "POST" });
      applyVectorStatus(snapshot);
      if (!snapshot.running && snapshot.message === "没有待向量化的知识块") {
        showToast("没有待向量化的知识块。");
      } else {
        showToast("补齐任务已启动，可以留在本页看进度。");
      }
    } catch (error) {
      elements.vectorButton.disabled = false;
      elements.vectorMessage.textContent = messageOf(error);
      showToast(messageOf(error), true);
    }
  }

  function scheduleVectorPoll() {
    clearTimeout(vectorTimer);
    vectorTimer = window.setTimeout(pollVectorization, 900);
  }

  async function pollVectorization() {
    try {
      const snapshot = await api("/api/kb/vectorize");
      applyVectorStatus(snapshot, snapshot.pending_now);
      if (!snapshot.running) {
        const justFinished = vectorWasRunning;
        vectorWasRunning = false;
        if (justFinished) {
          showToast(snapshot.error || "向量化补齐完成。", Boolean(snapshot.error));
          await Promise.all([loadMaterials({ select: selectedName }), loadStatus()]);
        }
      }
    } catch (error) {
      elements.vectorButton.disabled = false;
      elements.vectorMessage.textContent = messageOf(error);
    }
  }

  async function searchKnowledge(event) {
    event.preventDefault();
    const query = elements.searchQuery.value.trim();
    if (!query) {
      elements.searchQuery.focus();
      return;
    }
    const button = elements.searchForm.querySelector("button");
    setButtonBusy(button, true, "检索中…");
    elements.searchStatus.textContent = "正在理解问题并检索知识库…";
    elements.searchStatus.classList.remove("is-error");
    elements.searchDiagnostics.hidden = true;
    elements.searchResults.replaceChildren();
    try {
      const payload = await api("/api/kb/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
      });
      const results = payload.results || [];
      elements.searchStatus.textContent = `${results.length} 条结果 · ${results.filter((item) => item.eligible).length} 条候选证据`;
      renderSearchDiagnostics(payload);
      renderSearchResults(payload.results || [], payload.score_type || "COSINE", payload.diagnostics);
    } catch (error) {
      elements.searchStatus.textContent = messageOf(error);
      elements.searchStatus.classList.add("is-error");
      elements.searchResults.replaceChildren();
    } finally {
      setButtonBusy(button, false);
    }
  }

  function renderSearchIdle() {
    const empty = document.createElement("p");
    empty.className = "results-empty";
    empty.textContent = "输入一个顾客说法，看看会排出哪些知识块。";
    elements.searchResults.replaceChildren(empty);
  }

  function searchThreshold(search) {
    const kind = search.score_type || "COSINE";
    const threshold = kind === "Rerank"
      ? `首名 ≥ ${formatScore(search.min_score)} · 候选另筛`
      : search.min_score == null ? "只按排名排序" : `阈值 ≥ ${formatScore(search.min_score)}`;
    return `${kind} · ${threshold} · 取前 ${search.top_k ?? "—"} 条`;
  }

  function renderSearchDiagnostics(payload) {
    const info = payload.diagnostics;
    elements.searchDiagnostics.hidden = !info;
    if (!info) return;
    elements.searchQueryPlan.replaceChildren();
    const fields = [
      ["顾客原话", info.original_query],
      ["改写问题（用于召回）", info.normalized_query],
      ["重排问题", Array.isArray(info.rerank_queries) ? info.rerank_queries.join(" · ") : (info.rerank_query ?? "当前策略不重排")],
      ["关键词检索文本", info.expanded_query.split("\n").join(" · ")],
    ];
    fields.forEach(([label, value]) => {
      const term = document.createElement("dt");
      term.textContent = label;
      const detail = document.createElement("dd");
      detail.textContent = value;
      elements.searchQueryPlan.append(term, detail);
    });
    const rule = elements.searchFilterRule;
    rule.classList.toggle("is-error", info.batch_eligible === false);
    if (payload.score_type !== "Rerank") {
      rule.textContent = searchThreshold(payload);
    } else if (info.best_score == null) {
      rule.textContent = "没有可重排的知识块。";
    } else {
      const score = (value) => Number(value).toFixed(6);
      rule.textContent = `最高分 ${score(info.best_score)}；整批要求首名 ≥ ${score(info.batch_min_score)}。`
        + `本次候选门槛 ≥ ${score(info.candidate_min_score)}（最高分的 10%，最低 0.020）。`
        + (info.batch_eligible ? "整批已达标，各候选再按本次门槛筛选。" : "首名未达标，整批不供客服使用。");
    }
  }

  function renderSearchResults(results, scoreType = "COSINE", diagnostics) {
    elements.searchResults.replaceChildren();
    if (!results.length) {
      const empty = document.createElement("p");
      empty.className = "results-empty";
      empty.textContent = "没有命中。知识块可能还没向量化，或向量库里没有相关内容。";
      elements.searchResults.append(empty);
      return;
    }
    results.forEach((item) => {
      const card = document.createElement("article");
      card.className = `result-card${item.eligible ? "" : " is-ineligible"}`;
      const head = document.createElement("div");
      head.className = "result-head";
      const rank = document.createElement("span");
      rank.className = "result-rank";
      rank.textContent = String(item.rank).padStart(2, "0");
      const copy = document.createElement("div");
      const title = document.createElement("h3");
      title.className = "result-title";
      title.textContent = item.question;
      const path = document.createElement("p");
      path.className = "result-path";
      path.textContent = item.section_path || item.category;
      copy.append(title, path);
      const score = document.createElement("div");
      score.className = "score-block";
      const value = document.createElement("div");
      value.className = "score-value";
      value.textContent = formatScore(item.score);
      const track = document.createElement("div");
      track.className = "score-track";
      const fill = document.createElement("span");
      fill.style.width = `${Math.max(0, Math.min(1, Number(item.score))) * 100}%`;
      track.append(fill);
      track.hidden = ["BM25", "RRF"].includes(scoreType);
      const eligibility = document.createElement("span");
      eligibility.className = "eligibility";
      eligibility.textContent = item.eligible ? "候选证据 · 回答前仍需判断"
        : diagnostics?.batch_eligible === false ? "首名未达标 · 整批不采用"
        : scoreType === "Rerank" ? "低于本次候选门槛 · 不供客服使用"
        : "低于阈值 · 不供客服使用";
      score.append(value, track, eligibility);
      head.append(rank, copy, score);
      const answer = document.createElement("p");
      answer.className = "result-answer";
      answer.textContent = item.answer;
      card.append(head, answer);
      elements.searchResults.append(card);
    });
  }

  function setButtonBusy(button, busy, busyText = "处理中…") {
    if (!button) return;
    if (busy) {
      if (!button.dataset.label) button.dataset.label = button.textContent.trim();
      button.disabled = true;
      button.textContent = busyText;
    } else {
      button.disabled = false;
      if (button.dataset.label) button.textContent = button.dataset.label;
    }
  }

  function showToast(message, isError = false) {
    clearTimeout(toastTimer);
    elements.toast.textContent = message;
    elements.toast.classList.toggle("is-error", isError);
    elements.toast.hidden = false;
    elements.announcer.textContent = message;
    toastTimer = window.setTimeout(() => {
      elements.toast.hidden = true;
    }, 5200);
  }

  function formatDate(value) {
    if (!value) return "";
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return "";
    return new Intl.DateTimeFormat("zh-CN", {
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      hour12: false,
    }).format(date);
  }

  function formatScore(value) {
    const number = Number(value);
    return Number.isFinite(number) ? number.toFixed(3) : "—";
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes)) return "";
    if (bytes < 1024) return `${bytes} B`;
    return `${(bytes / 1024).toFixed(bytes < 10240 ? 1 : 0)} KiB`;
  }
})();
