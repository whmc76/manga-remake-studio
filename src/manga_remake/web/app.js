const UI_PREFS_KEY = "mrs_ui_prefs_v1";
const VALID_VIEW_MODES = new Set(["side", "split", "original", "restyled"]);
const VALID_OUTPUT_LAYERS = new Set(["final", "clean"]);

const state = {
  styles: [],
  languages: [],
  config: null,
  project: null,
  loadedProjectId: null,
  activeIndex: 0,
  selected: new Set(),
  viewMode: "side",
  outputLayer: "final",
  splitPos: 50,
  candidateDialogPageIndex: null,
  candidateZoomIndex: null,
  candidateShowRef: true,
  eventSource: null,
  harnessLines: [],
  healthTimer: null,
  healthDebounce: null,
  configSyncTimer: null,
  configSyncPatch: {},
  projectSaveTimer: null,
};

const $ = (id) => document.getElementById(id);

const STATUS_LABELS = {
  pending: "待处理",
  analyzing: "规划中",
  analyzed: "已规划",
  translating: "翻译中",
  rendering: "渲染中",
  done: "已完成",
  error: "失败",
};

function setupDialogLightDismissFallback() {
  if ("closedBy" in HTMLDialogElement.prototype) return;
  const outside = (e, dialog) => {
    const r = dialog.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
    let pressedOutside = false;
    dialog.addEventListener("pointerdown", (e) => {
      pressedOutside = outside(e, dialog);
    });
    dialog.addEventListener("pointerup", (e) => {
      if (pressedOutside && outside(e, dialog)) dialog.close();
    });
  }
}

async function api(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      if (err.detail) detail = err.detail;
    } catch {
      detail = await res.text();
    }
    throw new Error(detail);
  }
  return res.json();
}

function formatFriendlyError(raw) {
  const s = String(raw || "").trim();
  if (!s) return "";
  if (s.includes("truncated at max_tokens")) return "模型输出过长被截断（已自动扩容，请查看右侧日志）";
  if (s.includes("Malformed JSON") || s.includes("Could not locate JSON")) return "模型返回 JSON 格式异常（完整原文见右侧日志）";
  if (s.includes("unreachable") || s.includes("Connection refused") || s.includes("ConnectError")) return "后端服务未连接或正在切换模型，点击顶部状态灯重测";
  if (s.includes("HTTP 409")) return "已有任务正在运行，请等待完成或先取消";
  if (s.includes("not installed")) return "ComfyUI 缺少必需模型权重，请检查设置";
  return s.length > 96 ? `${s.slice(0, 96)}…` : s;
}

function setMessage(text, detail = "", isError = false) {
  const raw = String(text || "");
  const display = isError ? formatFriendlyError(raw) : raw;
  $("job-message").textContent = display;
  $("job-message").title = raw;
  $("job-message").style.color = isError ? "var(--err)" : "";
  $("job-detail").textContent = detail;
}

function appendHarnessLog(line, addTimestamp = true) {
  if (!line) return;
  let entry = String(line);
  if (addTimestamp && !/^\[\d{2}:\d{2}:\d{2}\]/.test(entry)) {
    const now = new Date();
    const hh = String(now.getHours()).padStart(2, "0");
    const mm = String(now.getMinutes()).padStart(2, "0");
    const ss = String(now.getSeconds()).padStart(2, "0");
    entry = `[${hh}:${mm}:${ss}] ${entry}`;
  }
  state.harnessLines.push(entry);
  if (state.harnessLines.length > 80) {
    state.harnessLines = state.harnessLines.slice(-80);
  }
  const el = $("harness-log");
  el.textContent = state.harnessLines.join("\n");
  el.scrollTop = el.scrollHeight;
}

function scheduleHealthRefresh() {
  if (state.healthDebounce) clearTimeout(state.healthDebounce);
  state.healthDebounce = setTimeout(() => {
    refreshHealth();
  }, 600);
}

function readJsonStorage(storage, key) {
  try {
    const raw = storage.getItem(key);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function writeJsonStorage(storage, key, value) {
  try {
    storage.setItem(key, JSON.stringify(value));
  } catch {
    // Ignore storage quota/privacy errors
  }
}

function readUiPrefs() {
  const data = readJsonStorage(localStorage, UI_PREFS_KEY);
  return data && typeof data === "object" ? data : {};
}

function saveUiPrefs(patch) {
  const next = { ...readUiPrefs(), ...patch };
  writeJsonStorage(localStorage, UI_PREFS_KEY, next);
  return next;
}

function projectUiStateKey(projectId) {
  return `mrs_proj_state_${projectId}`;
}

function readProjectUiState(projectId) {
  if (!projectId) return {};
  const data = readJsonStorage(localStorage, projectUiStateKey(projectId));
  return data && typeof data === "object" ? data : {};
}

function saveProjectUiState() {
  const pid = state.project?.project_id;
  if (!pid) return;
  writeJsonStorage(localStorage, projectUiStateKey(pid), {
    activeIndex: state.activeIndex,
    selected: Array.from(state.selected).sort((a, b) => a - b),
    rangeInput: $("range-input")?.value || "",
  });
}

function syncUiPrefsToServer(patch) {
  if (!patch || typeof patch !== "object") return;
  state.configSyncPatch = { ...state.configSyncPatch, ...patch };
  if (state.configSyncTimer) clearTimeout(state.configSyncTimer);
  state.configSyncTimer = setTimeout(async () => {
    const payload = { ...state.configSyncPatch };
    state.configSyncPatch = {};
    try {
      await api("/api/config", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    } catch {
      // Ignore transient offline errors; localStorage remains active.
    }
  }, 350);
}

function scheduleProjectSettingsSave() {
  if (!state.project) return;
  if (state.projectSaveTimer) clearTimeout(state.projectSaveTimer);
  state.projectSaveTimer = setTimeout(() => {
    saveProjectSettings().catch(() => {});
  }, 400);
}

function getOpenPanelIds() {
  return Array.from(document.querySelectorAll(".panel-disclosure[id]"))
    .filter((el) => el.open)
    .map((el) => el.id);
}

function applyOpenPanelIds(ids) {
  if (!Array.isArray(ids)) return;
  const openSet = new Set(ids.map(String));
  document.querySelectorAll(".panel-disclosure[id]").forEach((el) => {
    el.open = openSet.has(el.id);
  });
}

function setViewMode(mode, { persist = true } = {}) {
  const next = VALID_VIEW_MODES.has(mode) ? mode : "side";
  state.viewMode = next;
  const radio = document.querySelector(`input[name="view-mode"][value="${next}"]`);
  if (radio) radio.checked = true;
  const wrap = $("canvas-wrap");
  if (wrap) wrap.dataset.mode = next;
  renderStage();
  if (persist) {
    saveUiPrefs({ viewMode: next });
    syncUiPrefsToServer({ default_view_mode: next });
  }
}

function setOutputLayer(layer, { persist = true } = {}) {
  const next = VALID_OUTPUT_LAYERS.has(layer) ? layer : "final";
  state.outputLayer = next;
  const radio = document.querySelector(`input[name="output-layer"][value="${next}"]`);
  if (radio) radio.checked = true;
  renderStage();
  updateCandidateEntryPoints(state.project?.pages[state.activeIndex]);
  if (persist) {
    saveUiPrefs({ outputLayer: next });
    syncUiPrefsToServer({ default_output_layer: next });
  }
}

function setSplitPos(pos, { persist = true } = {}) {
  const parsed = Number(pos);
  const clamped = Number.isFinite(parsed) ? Math.max(0, Math.min(100, Math.round(parsed))) : 50;
  state.splitPos = clamped;
  const slider = $("split-slider");
  if (slider) slider.value = String(clamped);
  const splitEl = $("compare-split");
  if (splitEl) splitEl.style.setProperty("--split-pos", `${clamped}%`);
  if (persist) {
    saveUiPrefs({ splitPos: clamped });
    syncUiPrefsToServer({ default_split_pos: clamped });
  }
}

function applyLocalUiPrefs() {
  const prefs = readUiPrefs();
  setViewMode(prefs.viewMode || "side", { persist: false });
  setOutputLayer(prefs.outputLayer || "final", { persist: false });
  setSplitPos(prefs.splitPos ?? 50, { persist: false });
  if (typeof prefs.candidateShowRef === "boolean") {
    state.candidateShowRef = prefs.candidateShowRef;
    const refCb = $("candidate-show-ref");
    if (refCb) refCb.checked = prefs.candidateShowRef;
  }
  if (Array.isArray(prefs.openPanels)) applyOpenPanelIds(prefs.openPanels);
  if (typeof prefs.agentGoal === "string") $("agent-goal").value = prefs.agentGoal;
  if (typeof prefs.understandRange === "string") $("understand-range").value = prefs.understandRange;
}

function applyServerDefaultPrefsIfNeeded() {
  const c = state.config;
  if (!c) return;
  const prefs = readUiPrefs();
  if (!prefs.viewMode) setViewMode(c.default_view_mode || "side", { persist: false });
  if (!prefs.outputLayer) setOutputLayer(c.default_output_layer || "final", { persist: false });
  if (prefs.splitPos === undefined && Number.isFinite(Number(c.default_split_pos))) {
    setSplitPos(c.default_split_pos, { persist: false });
  }
  if (!Array.isArray(prefs.openPanels) && Array.isArray(c.ui_open_panels)) {
    applyOpenPanelIds(c.ui_open_panels);
  }
  if (prefs.agentGoal === undefined && typeof c.default_agent_goal === "string" && c.default_agent_goal) {
    $("agent-goal").value = c.default_agent_goal;
  }
  if (!state.project) {
    const styleVal = prefs.stylePreset || c.default_style_preset;
    if (styleVal && state.styles.some((s) => s.id === styleVal)) {
      $("style-select").value = styleVal;
      updateStyleDescription();
    }
    const langVal = prefs.targetLanguage || c.default_target_language;
    if (langVal && state.languages.some((l) => l.code === langVal)) {
      $("target-language").value = langVal;
    }
    const textModeVal = prefs.textMode || c.default_text_mode;
    const modeInput = textModeVal ? document.querySelector(`input[name="text-mode"][value="${textModeVal}"]`) : null;
    if (modeInput) modeInput.checked = true;
    const customStyleVal = prefs.customStyle ?? c.default_custom_style;
    if (typeof customStyleVal === "string") $("custom-style").value = customStyleVal;
    const castingVal = prefs.castingNote ?? c.default_casting_note;
    if (typeof castingVal === "string") $("casting-note").value = castingVal;
    const anchorVal = prefs.useSceneAnchor ?? c.default_use_scene_anchor_ref;
    if (typeof anchorVal === "boolean") $("use-scene-anchor").checked = anchorVal;
  }
}

function restoreProjectUiState(project) {
  if (!project || !(project.pages || []).length) {
    state.loadedProjectId = null;
    state.activeIndex = 0;
    state.selected = new Set();
    return;
  }
  if (state.loadedProjectId === project.project_id) return;
  state.loadedProjectId = project.project_id;
  const saved = readProjectUiState(project.project_id);
  const total = project.pages.length;
  state.activeIndex = pickInitialPageIndex(project);
  if (Array.isArray(saved.selected)) {
    state.selected = new Set(
      saved.selected.filter((n) => Number.isInteger(n) && n >= 0 && n < total)
    );
  } else {
    state.selected = new Set();
  }
  if (typeof saved.rangeInput === "string") {
    $("range-input").value = saved.rangeInput;
  } else {
    $("range-input").value = "";
  }
}

function pickInitialPageIndex(project) {
  if (!project || !(project.pages || []).length) return 0;
  const savedProj = readProjectUiState(project.project_id);
  if (Number.isInteger(savedProj.activeIndex) && savedProj.activeIndex >= 0 && savedProj.activeIndex < project.pages.length) {
    return savedProj.activeIndex;
  }
  try {
    const saved = sessionStorage.getItem(`mrs_active_${project.project_id}`);
    if (saved !== null) {
      const n = parseInt(saved, 10);
      if (!Number.isNaN(n) && n >= 0 && n < project.pages.length) return n;
    }
  } catch {
    // Ignore storage errors
  }
  const storyIdx = project.pages.findIndex((pg) => pg.page_role === "story");
  return storyIdx >= 0 ? storyIdx : 0;
}

function populateDatalist(id, items) {
  const list = $(id);
  list.replaceChildren();
  for (const item of items || []) {
    const opt = document.createElement("option");
    opt.value = item;
    list.appendChild(opt);
  }
}

async function refreshHealth() {
  try {
    const data = await api("/api/health");
    const q = data.gpu_queue;
    const queueHint = q
      ? `\nGPU 租约活跃: ${(q.active || []).join(", ") || "空闲"}${q.queue?.length ? ` · 排队: ${q.queue.join(", ")}` : ""}`
      : "";

    const llmEl = $("status-llm");
    llmEl.style.cursor = "pointer";
    if (data.llm.ok) {
      const uncensoredTag = data.llm.is_uncensored ? " (无审查)" : " (审查版!)";
      llmEl.dataset.state = data.llm.is_uncensored ? "ok" : "warn";
      llmEl.textContent = `VLM ${data.llm.active_model}${uncensoredTag}`;
      llmEl.title = `已连接: ${data.llm.base_url}\n模型: ${data.llm.active_model}${uncensoredTag}${queueHint}\n点击重新检测`;
      populateDatalist("llm-model-list", data.llm.models);
    } else {
      llmEl.dataset.state = "error";
      llmEl.textContent = "VLM 未连接";
      llmEl.title = `VLM 未连接 (${data.llm.base_url || "自动探测"}): ${data.llm.error || "无响应"}${queueHint}\n点击重新检测`;
    }

    const comfyEl = $("status-comfy");
    comfyEl.style.cursor = "pointer";
    if (data.comfy.ok) {
      comfyEl.dataset.state = data.comfy.model_error ? "error" : "ok";
      comfyEl.textContent = data.comfy.model_error
        ? "ComfyUI 缺少模型"
        : `ComfyUI v${data.comfy.version}`;
      comfyEl.title = data.comfy.model_error
        ? `ComfyUI (${data.comfy.url}) 缺少模型: ${data.comfy.model_error}\n点击重新检测`
        : `已连接: ${data.comfy.url}\n版本: v${data.comfy.version}${queueHint}\n点击重新检测`;
      populateDatalist("unet-list", data.comfy.unets);
      populateDatalist("clip-list", data.comfy.clips);
      populateDatalist("vae-list", data.comfy.vaes);
      populateDatalist("lora-list", data.comfy.loras);
    } else {
      comfyEl.dataset.state = "error";
      comfyEl.textContent = "ComfyUI 未连接";
      comfyEl.title = `ComfyUI 未连接 (${data.comfy.url || "自动探测"}): ${data.comfy.error || "无响应"}${queueHint}\n点击重新检测`;
    }
  } catch (err) {
    setMessage(`服务检测失败: ${err.message}`, "", true);
  }
}

async function loadStylesAndLanguages() {
  const [stData, lgData] = await Promise.all([api("/api/styles"), api("/api/languages")]);
  state.styles = stData.styles || [];
  const styleSelect = $("style-select");
  styleSelect.replaceChildren();
  for (const s of state.styles) {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = `${s.name_zh} / ${s.name_en}`;
    styleSelect.appendChild(opt);
  }
  updateStyleDescription();

  state.languages = lgData.languages || [];
  const langSelect = $("target-language");
  langSelect.replaceChildren();
  for (const lg of state.languages) {
    const opt = document.createElement("option");
    opt.value = lg.code;
    opt.textContent = lg.label;
    langSelect.appendChild(opt);
  }
  langSelect.value = "zh-CN";
}

function updateStyleDescription() {
  const id = $("style-select").value;
  const preset = state.styles.find((s) => s.id === id);
  $("style-desc").textContent = preset ? preset.description : "";
}

async function loadConfig() {
  state.config = await api("/api/config");
  const c = state.config;
  $("cfg-llm-url").value = c.llm_base_url || "";
  $("cfg-llm-model").value = c.llm_model || "";
  $("cfg-llm-side").value = c.llm_max_image_side || 1024;
  $("cfg-comfy-url").value = c.comfy_url || "";
  $("cfg-preset").value = c.workflow_preset || "noctq_v4_hq";
  $("cfg-custom-wf").value = c.custom_workflow_path || "";
  $("cfg-unet").value = c.unet_name || "";
  $("cfg-clip").value = c.clip_name || "";
  $("cfg-vae").value = c.vae_name || "";
  $("cfg-lora").value = c.lora_name || "";
  $("cfg-res").value = c.resolution || 1024;
  $("cfg-steps").value = c.steps || 20;
  $("cfg-cfg").value = Number.isFinite(Number(c.cfg)) ? c.cfg : 2.0;
  $("cfg-panel-by-panel").checked = c.panel_by_panel !== false;
  $("cfg-routing-mode").value = c.routing_mode || "auto";
  $("cfg-cloud-llm-url").value = c.cloud_llm_base_url || "";
  $("cfg-cloud-llm-model").value = c.cloud_llm_model || "";
  $("cfg-font-path").value = c.font_path || "";
  $("cfg-output").value = c.output_root || "";
}

function parseRangeSpec(spec, total) {
  const cleaned = spec.trim();
  if (!cleaned || cleaned.toLowerCase() === "all") {
    return Array.from({ length: total }, (_, i) => i);
  }
  if (cleaned.toLowerCase() === "none") return [];
  const out = new Set();
  for (const part of cleaned.split(",")) {
    const tok = part.trim();
    if (!tok) continue;
    if (tok.includes("-")) {
      let [a, b] = tok.split("-", 2).map((s) => parseInt(s.trim(), 10));
      if (Number.isNaN(a) || Number.isNaN(b)) continue;
      if (a > b) [a, b] = [b, a];
      for (let p = a; p <= b; p++) {
        if (p >= 1 && p <= total) out.add(p - 1);
      }
    } else {
      const p = parseInt(tok, 10);
      if (!Number.isNaN(p) && p >= 1 && p <= total) out.add(p - 1);
    }
  }
  return Array.from(out).sort((a, b) => a - b);
}

function renderBookMemory(bm) {
  const box = $("memory-preview");
  box.replaceChildren();
  if (!bm || (!(bm.chapters || []).length && !(bm.glossary || []).length && !(bm.scenes || []).length)) {
    box.textContent = "尚未执行全片理解扫描。";
    return;
  }

  const addBlock = (heading, lines) => {
    if (!lines.length) return;
    const block = document.createElement("div");
    block.className = "mem-block";
    const h = document.createElement("div");
    h.className = "mem-heading";
    h.textContent = heading;
    block.appendChild(h);
    for (const ln of lines) {
      const d = document.createElement("div");
      d.className = "mem-line";
      d.textContent = ln;
      block.appendChild(d);
    }
    box.appendChild(block);
  };

  const rating = bm.content_rating && bm.content_rating !== "unknown" ? bm.content_rating : "unknown";
  const routeLabel = (rating === "adult_r18" || rating === "mature_ecchi")
    ? "本地无审查栈"
    : ((state.config?.routing_mode === "local_only" || !state.config?.cloud_llm_base_url) ? "本地栈" : "云端官方 API");
  addBlock(`分级与路由`, [
    `content_rating: ${rating} → ${routeLabel}`,
    `彩页参考: ${(bm.color_reference_pages || []).length} 张`,
  ]);
  addBlock(
    `篇章 (${(bm.chapters || []).length})`,
    (bm.chapters || []).map((c) => `[${c.chapter_id}] ${c.title} (P${c.start_page + 1}-${c.end_page + 1})`)
  );
  addBlock(
    `场景 (${(bm.scenes || []).length})`,
    (bm.scenes || []).map((s) => `[${s.scene_id}] ${s.indoor_or_outdoor} · ${s.location} (P${s.start_page + 1}-${s.end_page + 1})`)
  );
  addBlock(
    `角色 (${(bm.characters || []).length})`,
    (bm.characters || []).map((c) => {
      const wCount = Object.keys(c.wardrobe_by_scene || {}).length;
      const age = c.age_and_life_stage ? ` · ${c.age_and_life_stage}` : "";
      const pal = Object.entries(c.canonical_palette || {}).map(([k, v]) => `${k}=${v}`).join(", ");
      return `${c.canonical_name} [${(c.chapter_ids || []).join(",")}]${age} · ${wCount} 套场景服装${pal ? ` · 官方配色: ${pal}` : ""}`;
    })
  );
  addBlock(
    `术语表 (${(bm.glossary || []).length})`,
    (bm.glossary || []).slice(0, 12).map((g) => {
      const tr = Object.entries(g.translations || {}).map(([k, v]) => `${k}:${v}`).join(" / ");
      return `${g.source_term} → ${tr}`;
    })
  );
}

const VERIFY_BADGES = {
  verified: { text: "✅ 已验收", cls: "verify-verified" },
  failed: { text: "❌ 审片未过", cls: "verify-failed" },
  needs_review: { text: "⚠️ 待复核", cls: "verify-review" },
};

const LIFE_STAGE_OPTIONS = [
  ["unknown", "未知"],
  ["child", "儿童"],
  ["high_school_student", "高中生 (16-17)"],
  ["young_adult", "青年 (18-24)"],
  ["adult", "成年"],
  ["middle_aged", "中年"],
  ["elderly", "老年"],
];

function renderProject() {
  const p = state.project;
  const hasProj = Boolean(p && p.pages && p.pages.length);

  for (const id of [
    "btn-plan-book",
    "btn-auto",
    "btn-analyze",
    "btn-render",
    "btn-translate",
    "btn-understand",
    "btn-run-agent",
    "btn-retypeset-current",
    "btn-rerender-current",
    "btn-roll-candidates",
    "btn-run-qa",
    "btn-cast-review",
    "btn-auto-resolve-cast",
    "btn-toggle-lock",
    "btn-save-prompt",
    "btn-open-output",
  ]) {
    $(id).disabled = !hasProj;
  }

  const castBtn = $("btn-cast-review");
  if (castBtn) {
    const conflicts = (p?.book_memory?.characters || []).filter((c) => c.gender_status === "conflict").length;
    castBtn.textContent = conflicts > 0 ? `高级角色检查 (${conflicts} 冲突)` : "高级角色检查";
    castBtn.dataset.hasConflict = conflicts > 0 ? "true" : "false";
  }
  const autoCastBtn = $("btn-auto-resolve-cast");
  if (autoCastBtn) {
    const conflicts = (p?.book_memory?.characters || []).filter((c) => c.gender_status === "conflict").length;
    autoCastBtn.textContent = conflicts > 0 ? `Agent 消解冲突 (${conflicts})` : "Agent 复核冲突";
  }

  if (!hasProj) {
    $("page-count").textContent = "0 页";
    $("btn-export-cbz").disabled = true;
    renderDirectorReadiness();
    return;
  }

  $("folder-path").value = p.source_dir || "";
  $("style-select").value = p.style_preset || "cinematic_live_action";
  updateStyleDescription();
  $("custom-style").value = p.custom_style || "";
  $("casting-note").value = p.casting_note || "";
  $("target-language").value = p.target_language || "zh-CN";
  $("manual-notes").value = p.book_memory?.manual_notes || "";
  $("use-scene-anchor").checked = Boolean(p.use_scene_anchor_ref);

  const modeInput = document.querySelector(`input[name="text-mode"][value="${p.text_mode}"]`);
  if (modeInput) modeInput.checked = true;

  const refImg = $("ref-preview");
  if (p.reference_image_url) {
    refImg.src = p.reference_image_url;
    refImg.hidden = false;
    $("btn-clear-ref").hidden = false;
  } else {
    refImg.hidden = true;
    $("btn-clear-ref").hidden = true;
  }

  const doneCount = p.pages.filter((pg) => Boolean(pg.output_url || pg.clean_output_url)).length;
  $("btn-export-cbz").disabled = doneCount === 0;
  $("page-count").textContent = `${p.pages.length} 页 · ${doneCount} 完成`;

  renderBookMemory(p.book_memory);
  renderPageList();
  selectActivePage(Math.min(state.activeIndex, p.pages.length - 1));
}

function renderDirectorReadiness() {
  const el = $("director-readiness");
  if (!el) return;
  const p = state.project;
  if (!p || !p.pages || !p.pages.length) {
    el.dataset.state = "pending";
    el.textContent = "未打开项目";
    return;
  }
  const total = p.pages.length;
  const scanned = (p.book_memory?.scanned_pages || []).length;
  const bmComplete = Boolean(p.book_memory?.understanding_complete);
  const planned = p.pages.filter((pg) => Boolean(pg.edit_prompt && pg.edit_prompt.trim())).length;
  const done = p.pages.filter((pg) => Boolean(pg.output_url || pg.clean_output_url)).length;

  let bookLabel = "未完成";
  if (bmComplete) {
    el.dataset.state = planned === total ? "ready" : "partial";
    bookLabel = `${scanned}/${total} ✅`;
  } else if (scanned > 0) {
    el.dataset.state = "partial";
    bookLabel = `未完成 (${scanned}/${total}，首次转换将自动补齐)`;
  } else {
    el.dataset.state = "pending";
    bookLabel = `尚未开始 (0/${total})`;
  }

  const pg = p.pages[state.activeIndex];
  let pageLine = "当前页：未选中";
  if (pg) {
    const hasPlan = Boolean(pg.edit_prompt && pg.edit_prompt.trim());
    const hasOut = Boolean(pg.output_url || pg.clean_output_url);
    const panelsPlanned = (pg.panel_breakdown || []).length;
    const panelsApproved = Number(pg.approved_panel_count || 0);
    const panelsRendered = Number(pg.rendered_panel_count || 0);
    const panelStat = panelsApproved >= 2 || panelsRendered > 0
      ? `分格 ${panelsRendered}/${panelsApproved || panelsPlanned}`
      : (panelsPlanned ? `计划 ${panelsPlanned} 格（整页）` : "单格/整页");
    const textStat = pg.text_complete === false ? " · 文字待补" : (pg.text_preserved_count > 0 ? ` · 文字 ${pg.text_preserved_count}` : "");
    const verMap = { verified: "已验收", failed: "审片未过", needs_review: "待复核", unverified: "未签章" };
    const verStat = verMap[pg.verification_status] || "未签章";
    const planText = hasPlan ? `方案就绪（${panelStat}）` : "尚未规划分镜";
    const outText = hasOut ? `已出图 · ${verStat}${textStat}` : "待出图";
    const candCount = (pg.candidates || []).length;
    const candText = candCount > 0 ? ` · 抽卡 ${candCount} 张` : "";
    pageLine = `当前页 ${pg.filename}：${planText} · ${outText}${candText}`;
  }

  el.replaceChildren();
  const l1 = document.createElement("span");
  l1.className = "director-readiness-line";
  l1.textContent = `全书理解：${bookLabel} · 已规划 ${planned}/${total} · 已出图 ${done}/${total}`;
  const l2 = document.createElement("span");
  l2.className = "director-readiness-line";
  l2.textContent = pageLine;
  el.append(l1, l2);
}

async function togglePageLock(pageIndex) {
  if (!state.project) return;
  const pg = state.project.pages[pageIndex];
  if (!pg) return;
  try {
    const res = await api(`/api/project/pages/${pageIndex}/lock`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ locked: !pg.locked }),
    });
    state.project.pages[pageIndex] = res.page;
    updatePageListItem(res.page);
    if (pageIndex === state.activeIndex) {
      selectActivePage(state.activeIndex);
    } else if ($("candidate-dialog")?.open && state.candidateDialogPageIndex === pageIndex) {
      renderCandidateDialog();
    }
    setMessage(res.page.locked ? `已锁定 ${res.page.filename} 🔒（批量任务将跳过）` : `已解锁 ${res.page.filename}`);
  } catch (err) {
    setMessage(`锁定操作失败：${err.message}`, "", true);
  }
}

function renderPageList() {
  const list = $("page-list");
  list.replaceChildren();
  const pages = state.project?.pages || [];
  if (!pages.length) return;

  for (const pg of pages) {
    const li = document.createElement("li");
    li.className = "page-item";
    li.setAttribute("role", "option");
    li.setAttribute("aria-selected", pg.index === state.activeIndex ? "true" : "false");
    li.dataset.index = String(pg.index);
    li.dataset.locked = pg.locked ? "true" : "false";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.selected.has(pg.index);
    cb.setAttribute("aria-label", `选择第 ${pg.index + 1} 页`);
    cb.addEventListener("click", (e) => {
      e.stopPropagation();
      if (cb.checked) state.selected.add(pg.index);
      else state.selected.delete(pg.index);
      saveProjectUiState();
    });

    const img = document.createElement("img");
    img.className = "page-thumb";
    img.loading = "lazy";
    img.width = 44;
    img.height = 59;
    img.src = pg.thumb_url;
    img.alt = pg.filename;

    const info = document.createElement("div");
    info.className = "page-info";

    const name = document.createElement("div");
    name.className = "page-name";
    name.textContent = `${pg.index + 1}. ${pg.filename}`;

    const stateRow = document.createElement("div");
    stateRow.className = "page-state-row";

    const st = document.createElement("div");
    st.className = "page-state";
    st.dataset.status = pg.status;
    const roleTag = pg.page_role && pg.page_role !== "story" ? ` · ${pg.page_role}` : "";
    st.textContent = `${STATUS_LABELS[pg.status] || pg.status}${roleTag}`;
    stateRow.appendChild(st);

    const vInfo = VERIFY_BADGES[pg.verification_status];
    if (vInfo) {
      const vBadge = document.createElement("span");
      vBadge.className = `page-verify-badge ${vInfo.cls}`;
      vBadge.textContent = vInfo.text;
      stateRow.appendChild(vBadge);
    }

    const metaRow = document.createElement("div");
    metaRow.className = "page-meta-row";

    const candCount = (pg.candidates || []).length;
    const candBadge = document.createElement("button");
    candBadge.type = "button";
    candBadge.className = "page-cand-badge tabular";
    candBadge.dataset.hasCands = candCount > 0 ? "true" : "false";
    candBadge.disabled = candCount === 0;
    candBadge.title = candCount > 0 ? "点击全屏打开该页抽卡画廊" : "该页暂无抽卡记录";
    candBadge.textContent = `抽卡 ${candCount} 张`;
    candBadge.addEventListener("click", (e) => {
      e.stopPropagation();
      if ((state.project?.pages[pg.index]?.candidates || []).length > 0) {
        openCandidateDialog(pg.index);
      }
    });

    const lockBadge = document.createElement("button");
    lockBadge.type = "button";
    lockBadge.className = "page-lock-badge";
    lockBadge.dataset.locked = pg.locked ? "true" : "false";
    lockBadge.title = pg.locked ? "已锁定，点击解锁" : "未锁定，点击锁定";
    lockBadge.textContent = pg.locked ? "🔒 已锁" : "未锁";
    lockBadge.addEventListener("click", (e) => {
      e.stopPropagation();
      togglePageLock(pg.index);
    });

    metaRow.append(candBadge, lockBadge);
    info.append(name, stateRow, metaRow);
    li.append(cb, img, info);
    li.addEventListener("click", () => selectActivePage(pg.index));
    list.appendChild(li);
  }
}

function updatePageListItem(pg) {
  const el = document.querySelector(`.page-item[data-index="${pg.index}"]`);
  if (!el) return;
  el.dataset.locked = pg.locked ? "true" : "false";
  const nm = el.querySelector(".page-name");
  if (nm) nm.textContent = `${pg.index + 1}. ${pg.filename}`;
  const st = el.querySelector(".page-state");
  if (st) {
    st.dataset.status = pg.status;
    const roleTag = pg.page_role && pg.page_role !== "story" ? ` · ${pg.page_role}` : "";
    st.textContent = `${STATUS_LABELS[pg.status] || pg.status}${roleTag}`;
  }
  const stateRow = el.querySelector(".page-state-row");
  if (stateRow) {
    const vInfo = VERIFY_BADGES[pg.verification_status];
    let vBadge = stateRow.querySelector(".page-verify-badge");
    if (vInfo) {
      if (!vBadge) {
        vBadge = document.createElement("span");
        stateRow.appendChild(vBadge);
      }
      vBadge.className = `page-verify-badge ${vInfo.cls}`;
      vBadge.textContent = vInfo.text;
    } else if (vBadge) {
      vBadge.remove();
    }
  }
  const candBadge = el.querySelector(".page-cand-badge");
  if (candBadge) {
    const candCount = (pg.candidates || []).length;
    candBadge.dataset.hasCands = candCount > 0 ? "true" : "false";
    candBadge.disabled = candCount === 0;
    candBadge.title = candCount > 0 ? "点击全屏打开该页抽卡画廊" : "该页暂无抽卡记录";
    candBadge.textContent = `抽卡 ${candCount} 张`;
  }
  const lockBadge = el.querySelector(".page-lock-badge");
  if (lockBadge) {
    lockBadge.dataset.locked = pg.locked ? "true" : "false";
    lockBadge.title = pg.locked ? "已锁定，点击解锁" : "未锁定，点击锁定";
    lockBadge.textContent = pg.locked ? "🔒 已锁" : "未锁";
  }
}

function renderBubbleEditor(pg) {
  const box = $("bubble-editor");
  box.replaceChildren();
  const lang = state.project?.target_language || "zh-CN";
  const bubbles = pg.bubbles || [];
  $("btn-save-bubbles-retypeset").disabled = !bubbles.length;
  if (!bubbles.length) {
    const empty = document.createElement("div");
    empty.className = "muted small";
    empty.textContent = "本页尚未提取对白气泡。";
    box.appendChild(empty);
    return;
  }

  for (const b of bubbles) {
    const card = document.createElement("div");
    card.className = "bubble-card";
    card.dataset.bubbleId = b.id;

    const head = document.createElement("div");
    head.className = "bubble-head";
    const label = document.createElement("span");
    label.textContent = `${b.id} · ${b.bubble_type} · ${b.orientation}`;
    const toggle = document.createElement("input");
    toggle.type = "checkbox";
    toggle.checked = b.render !== false;
    toggle.title = "是否绘制此气泡";
    toggle.className = "bubble-render-flag";
    head.append(label, toggle);

    const src = document.createElement("div");
    src.className = "bubble-src";
    src.textContent = b.source_text;

    const input = document.createElement("textarea");
    input.rows = 2;
    input.className = "bubble-tr-input";
    input.value = lang === "keep_original" ? b.source_text : (b.translations?.[lang] || "");
    input.placeholder = `输入 ${lang} 译文…`;

    card.append(head, src, input);
    box.appendChild(card);
  }
}

function selectActivePage(index) {
  const p = state.project;
  if (!p || !p.pages[index]) return;
  state.activeIndex = index;
  saveProjectUiState();
  const pg = p.pages[index];

  document.querySelectorAll(".page-item").forEach((el) => {
    el.setAttribute("aria-selected", Number(el.dataset.index) === index ? "true" : "false");
  });

  $("stage-title").textContent = pg.filename;
  const langLabel = p.target_language || "zh-CN";
  const avail = (pg.available_langs || []).join(", ");
  const vInfo = VERIFY_BADGES[pg.verification_status];
  $("stage-subtitle").textContent = `${index + 1}/${p.pages.length} · ${pg.width}×${pg.height} · ${langLabel}${avail ? ` [${avail}]` : ""}${vInfo ? ` · ${vInfo.text}` : ""}`;

  const badges = $("page-badges");
  badges.replaceChildren();
  if (vInfo) {
    const bv = document.createElement("span");
    bv.className = `badge ${vInfo.cls}`;
    bv.textContent = vInfo.text;
    badges.appendChild(bv);
  }
  if (pg.page_role) {
    const b1 = document.createElement("span");
    b1.className = "badge";
    b1.textContent = pg.page_role;
    badges.appendChild(b1);
  }
  if (pg.scene_id) {
    const b2 = document.createElement("span");
    b2.className = "badge";
    b2.textContent = pg.scene_id;
    badges.appendChild(b2);
  }
  if (pg.elapsed_typeset_s) {
    const b3 = document.createElement("span");
    b3.className = "badge tabular";
    b3.textContent = `重排 ${pg.elapsed_typeset_s}s`;
    badges.appendChild(b3);
  }

  $("page-summary").textContent = pg.error
    ? `错误：${pg.error}`
    : pg.scene_summary || "尚未规划本页分镜。";

  const pb = $("panel-breakdown");
  pb.replaceChildren();
  for (const panel of pg.panel_breakdown || []) {
    const div = document.createElement("div");
    div.className = "panel-card";
    const grp = panel.scene_group ? ` · ${panel.scene_group}` : "";
    const tr = panel.transition_from_prev && panel.transition_from_prev !== "start" ? ` · ${panel.transition_from_prev}` : "";
    div.textContent = `格 ${panel.panel_index} [${panel.indoor_or_outdoor}${grp}${tr}] ${panel.location} · ${(panel.characters_and_outfits || []).join("; ")}`;
    pb.appendChild(div);
  }

  renderBubbleEditor(pg);
  $("page-prompt").value = pg.edit_prompt || "";
  $("page-neg").value = pg.negative_prompt || "";
  $("page-seed").value = pg.seed != null ? String(pg.seed) : "";

  $("layer-toggle").hidden = !pg.clean_output_url;
  const lockBtn = $("btn-toggle-lock");
  if (lockBtn) {
    lockBtn.disabled = false;
    lockBtn.textContent = pg.locked ? "🔓 已锁定" : "🔒 锁定当前页";
    lockBtn.dataset.locked = pg.locked ? "true" : "false";
  }
  const rollBtn = $("btn-roll-candidates");
  if (rollBtn) {
    const candCount = (pg.candidates || []).length;
    rollBtn.disabled = Boolean(pg.locked);
    rollBtn.textContent = candCount > 0 ? `再抽 4 张候选（当前 ${candCount} 张）` : "抽 4 张候选";
  }
  updateCandidateEntryPoints(pg);
  renderDirectorReadiness();
  renderStage();
}

async function selectCandidate(pageIndex, candIndex, lockAfter, { closeDialog = false } = {}) {
  const verb = lockAfter ? "锁定" : "切换";
  try {
    const res = await api(`/api/project/pages/${pageIndex}/candidates/${candIndex}/select`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ lock: Boolean(lockAfter) }),
    });
    state.project.pages[pageIndex] = res.page;
    updatePageListItem(res.page);
    selectActivePage(pageIndex);
    const cand = (res.page.candidates || []).find((x) => x.index === candIndex);
    const label = cand?.label || `#${candIndex + 1}`;
    if (lockAfter) {
      setMessage(`已选用候选 ${label} 并锁定 ${res.page.filename} 🔒`);
    } else {
      setMessage(`已切换到候选 ${label} (seed=${cand?.seed ?? ""})`);
    }
    if (closeDialog) {
      const dlg = $("candidate-dialog");
      if (dlg?.open) dlg.close();
    }
  } catch (err) {
    setMessage(`${verb}候选失败：${err.message}`, "", true);
  }
}

function updateCandidateEntryPoints(pg) {
  const openBtn = $("btn-open-candidates");
  const curCount = (pg?.candidates || []).length;
  if (openBtn) {
    if (curCount === 0) {
      openBtn.hidden = true;
      openBtn.dataset.hasCurrent = "false";
    } else {
      openBtn.hidden = false;
      openBtn.textContent = `🎴 抽卡画廊 (${curCount} 张)`;
      openBtn.dataset.hasCurrent = "true";
    }
  }
  const dlg = $("candidate-dialog");
  if (dlg?.open) {
    renderCandidateDialog();
  }
}

function openCandidateDialog(pageIndex = null) {
  const allPages = state.project?.pages || [];
  const targetIdx = Number.isInteger(pageIndex) ? pageIndex : state.activeIndex;
  const targetPage = allPages[targetIdx];
  if (!targetPage || !(targetPage.candidates || []).length) {
    setMessage("当前页暂无抽卡记录");
    return;
  }
  state.candidateDialogPageIndex = targetIdx;
  state.candidateZoomIndex = null;
  if (targetIdx !== state.activeIndex) {
    selectActivePage(targetIdx);
  }
  renderCandidateDialog();
  const dlg = $("candidate-dialog");
  if (dlg && !dlg.open) dlg.showModal();
}

function renderCandidateDialog() {
  const dlg = $("candidate-dialog");
  const content = $("candidate-dialog-content");
  if (!dlg || !content) return;

  const allPages = state.project?.pages || [];
  const pg = allPages[state.candidateDialogPageIndex ?? state.activeIndex];
  content.replaceChildren();

  if (!pg || !(pg.candidates || []).length) {
    if (dlg.open) dlg.close();
    return;
  }
  const cands = pg.candidates || [];

  $("candidate-dialog-title").textContent = `抽卡画廊 · ${pg.filename}`;
  $("candidate-dialog-subtitle").textContent = `共 ${cands.length} 张 · 第 ${pg.index + 1}/${allPages.length} 页${pg.locked ? " · 已锁定" : ""}`;

  const refCb = $("candidate-show-ref");
  if (refCb) refCb.checked = Boolean(state.candidateShowRef);

  const layerBtn = $("btn-candidate-layer");
  if (layerBtn) {
    layerBtn.hidden = !pg.clean_output_url;
    layerBtn.textContent = state.outputLayer === "clean" ? "当前：无字底图" : "当前：最终成图";
  }

  const rerollBtn = $("btn-candidate-reroll");
  if (rerollBtn) {
    rerollBtn.disabled = Boolean(pg.locked);
    rerollBtn.textContent = pg.locked ? "已锁定" : "再抽 4 张";
  }

  const candUrl = (c) => (state.outputLayer === "clean" && c.clean_url ? c.clean_url : (c.url || c.clean_url));

  if (state.candidateZoomIndex !== null) {
    const pos = cands.findIndex((x) => x.index === state.candidateZoomIndex);
    if (pos < 0) {
      state.candidateZoomIndex = null;
    } else {
      const c = cands[pos];
      const isSelected = pg.selected_candidate === c.index;
      const zoomWrap = document.createElement("div");
      zoomWrap.className = "candidate-zoom-layout";

      const bar = document.createElement("div");
      bar.className = "candidate-zoom-bar";

      const nav = document.createElement("div");
      nav.className = "candidate-zoom-nav";
      const backBtn = document.createElement("button");
      backBtn.type = "button";
      backBtn.className = "btn-secondary";
      backBtn.textContent = "← 返回画廊";
      backBtn.addEventListener("click", () => {
        state.candidateZoomIndex = null;
        renderCandidateDialog();
      });
      const prevBtn = document.createElement("button");
      prevBtn.type = "button";
      prevBtn.className = "btn-secondary";
      prevBtn.textContent = "上一张";
      prevBtn.disabled = cands.length <= 1;
      prevBtn.addEventListener("click", () => {
        state.candidateZoomIndex = cands[(pos - 1 + cands.length) % cands.length].index;
        renderCandidateDialog();
      });
      const nextBtn = document.createElement("button");
      nextBtn.type = "button";
      nextBtn.className = "btn-secondary";
      nextBtn.textContent = "下一张";
      nextBtn.disabled = cands.length <= 1;
      nextBtn.addEventListener("click", () => {
        state.candidateZoomIndex = cands[(pos + 1) % cands.length].index;
        renderCandidateDialog();
      });
      const info = document.createElement("span");
      info.className = "tabular small";
      const label = c.label || `#${c.index + 1}`;
      const timeStr = c.elapsed_s ? ` · ${c.elapsed_s}s` : "";
      info.textContent = `${label} · seed=${c.seed}${timeStr}${isSelected ? "（当前使用）" : ""}`;
      nav.append(backBtn, prevBtn, nextBtn, info);

      const act = document.createElement("div");
      act.className = "candidate-zoom-actions";
      const pickBtn = document.createElement("button");
      pickBtn.type = "button";
      pickBtn.className = isSelected ? "btn-secondary" : "btn-primary";
      pickBtn.textContent = isSelected ? "保持并关闭" : "选用并关闭";
      pickBtn.addEventListener("click", () => {
        if (isSelected) dlg.close();
        else selectCandidate(pg.index, c.index, false, { closeDialog: true });
      });
      const lockBtn = document.createElement("button");
      lockBtn.type = "button";
      lockBtn.className = "btn-secondary";
      lockBtn.textContent = "选用并锁定 🔒";
      lockBtn.addEventListener("click", () => {
        selectCandidate(pg.index, c.index, true, { closeDialog: true });
      });
      act.append(pickBtn, lockBtn);
      bar.append(nav, act);

      const compare = document.createElement("div");
      compare.className = "candidate-zoom-compare";

      const origFig = document.createElement("figure");
      origFig.className = "candidate-zoom-figure";
      const origImg = document.createElement("img");
      origImg.src = pg.source_url;
      origImg.alt = `原图 ${pg.filename}`;
      const origCap = document.createElement("figcaption");
      origCap.textContent = `原图 · ${pg.filename}`;
      origFig.append(origImg, origCap);

      const candFig = document.createElement("figure");
      candFig.className = "candidate-zoom-figure";
      const candImg = document.createElement("img");
      candImg.src = candUrl(c);
      candImg.alt = `候选 ${label}`;
      candImg.title = "点击返回画廊";
      candImg.style.cursor = "zoom-out";
      candImg.addEventListener("click", () => {
        state.candidateZoomIndex = null;
        renderCandidateDialog();
      });
      const candCap = document.createElement("figcaption");
      candCap.textContent = `候选 ${label} · seed=${c.seed}${isSelected ? " · 当前使用" : ""}`;
      candFig.append(candImg, candCap);

      compare.append(origFig, candFig);
      zoomWrap.append(bar, compare);
      content.appendChild(zoomWrap);
      return;
    }
  }

  const layout = document.createElement("div");
  layout.className = "candidate-gallery-layout";
  layout.dataset.showRef = state.candidateShowRef ? "true" : "false";

  if (state.candidateShowRef) {
    const refFig = document.createElement("figure");
    refFig.className = "candidate-ref-pane";
    const refImg = document.createElement("img");
    refImg.src = pg.source_url;
    refImg.alt = `原图 ${pg.filename}`;
    const refCap = document.createElement("figcaption");
    refCap.textContent = `原图 · ${pg.filename}`;
    refFig.append(refImg, refCap);
    layout.appendChild(refFig);
  }

  const grid = document.createElement("div");
  grid.className = "candidate-gallery-grid";
  for (const c of cands) {
    const isSelected = pg.selected_candidate === c.index;
    const label = c.label || `#${c.index + 1}`;
    const card = document.createElement("article");
    card.className = "candidate-gallery-card";
    if (isSelected) card.dataset.selected = "true";

    const img = document.createElement("img");
    img.src = candUrl(c);
    img.alt = `候选 ${label}`;
    img.title = "点击放大并与原图并排对比";
    img.loading = "lazy";
    img.addEventListener("click", () => {
      state.candidateZoomIndex = c.index;
      renderCandidateDialog();
    });

    const head = document.createElement("div");
    head.className = "candidate-meta";
    const leftMeta = document.createElement("div");
    leftMeta.className = "candidate-meta-left";
    const lbl = document.createElement("span");
    lbl.className = "tabular small candidate-label";
    lbl.textContent = label;
    leftMeta.appendChild(lbl);
    if (isSelected) {
      const activeTag = document.createElement("span");
      activeTag.className = "candidate-active-tag";
      activeTag.textContent = "当前使用";
      leftMeta.appendChild(activeTag);
    }
    const zoomBtn = document.createElement("button");
    zoomBtn.type = "button";
    zoomBtn.className = "btn-text candidate-zoom-btn";
    zoomBtn.textContent = "放大对比";
    zoomBtn.addEventListener("click", () => {
      state.candidateZoomIndex = c.index;
      renderCandidateDialog();
    });
    head.append(leftMeta, zoomBtn);

    const seedLine = document.createElement("div");
    seedLine.className = "candidate-seed muted tabular";
    const timeStr = c.elapsed_s ? ` · ${c.elapsed_s}s` : "";
    seedLine.textContent = `seed=${c.seed}${timeStr}`;

    const actions = document.createElement("div");
    actions.className = "candidate-gallery-actions";

    const adoptBtn = document.createElement("button");
    adoptBtn.type = "button";
    adoptBtn.className = isSelected ? "btn-secondary candidate-lock-btn" : "btn-primary candidate-lock-btn";
    adoptBtn.textContent = isSelected ? "保持并关闭" : "选用并关闭";
    adoptBtn.addEventListener("click", () => {
      if (isSelected) dlg.close();
      else selectCandidate(pg.index, c.index, false, { closeDialog: true });
    });

    const lockAdopt = document.createElement("button");
    lockAdopt.type = "button";
    lockAdopt.className = "btn-secondary candidate-lock-btn";
    lockAdopt.textContent = "选用并锁定 🔒";
    lockAdopt.addEventListener("click", () => {
      selectCandidate(pg.index, c.index, true, { closeDialog: true });
    });

    actions.append(adoptBtn, lockAdopt);
    card.append(img, head, seedLine, actions);
    grid.appendChild(card);
  }

  layout.appendChild(grid);
  content.appendChild(layout);
}

function activeOutputUrl(pg) {
  if (!pg) return "";
  if (state.outputLayer === "clean" && pg.clean_output_url) {
    return pg.clean_output_url;
  }
  return pg.output_url || pg.clean_output_url || "";
}

function renderStage() {
  const p = state.project;
  const pg = p?.pages[state.activeIndex];
  $("empty-stage").hidden = Boolean(pg);
  $("compare-split").hidden = true;
  $("compare-side").hidden = true;
  $("compare-single").hidden = true;
  if (!pg) return;

  const outUrl = activeOutputUrl(pg);
  const hasOut = Boolean(outUrl);
  if (state.viewMode === "split" && hasOut) {
    $("compare-split").hidden = false;
    $("img-split-before").src = pg.source_url;
    $("img-split-after").src = outUrl;
  } else if (state.viewMode === "side" && hasOut) {
    $("compare-side").hidden = false;
    $("img-side-before").src = pg.source_url;
    $("img-side-after").src = outUrl;
  } else {
    $("compare-single").hidden = false;
    $("img-single").src = state.viewMode === "restyled" && hasOut ? outUrl : pg.source_url;
  }
}

let _settingsReqSeq = 0;

async function saveProjectSettings() {
  if (!state.project) return;
  const targetPid = state.project.project_id;
  const reqSeq = ++_settingsReqSeq;
  const textMode = document.querySelector('input[name="text-mode"]:checked')?.value || "translate_retypeset";
  const data = await api("/api/project/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      style_preset: $("style-select").value,
      custom_style: $("custom-style").value,
      casting_note: $("casting-note").value,
      target_language: $("target-language").value,
      text_mode: textMode,
      manual_notes: $("manual-notes").value,
      use_scene_anchor_ref: $("use-scene-anchor").checked,
    }),
  });
  // Ignore stale/out-of-order responses or responses after switching projects.
  if (reqSeq !== _settingsReqSeq) return;
  if (!state.project || state.project.project_id !== targetPid) return;
  state.project = data.project;
}

function getSelectedIndices() {
  if (state.selected.size > 0) {
    return Array.from(state.selected).sort((a, b) => a - b);
  }
  return state.project ? [state.activeIndex] : [];
}

async function triggerJob(endpoint, bodyObj = {}) {
  try {
    await saveProjectSettings();
    $("job-progress").hidden = false;
    $("job-progress").removeAttribute("value");
    $("btn-cancel-job").hidden = false;
    await api(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(bodyObj),
    });
  } catch (err) {
    $("job-progress").hidden = true;
    $("btn-cancel-job").hidden = true;
    setMessage(err.message, "", true);
  }
}

function connectEvents() {
  if (state.eventSource) state.eventSource.close();
  const es = new EventSource("/api/events");
  state.eventSource = es;
  es.onerror = () => {
    setMessage("服务连接中断，正在自动重连...", "", true);
  };
  es.onmessage = async (msg) => {
    let evt;
    try {
      evt = JSON.parse(msg.data);
    } catch {
      return;
    }

    if (evt.type === "hello") {
      if (Array.isArray(evt.recent_logs) && evt.recent_logs.length) {
        state.harnessLines = evt.recent_logs.slice(-80);
        const el = $("harness-log");
        el.textContent = state.harnessLines.join("\n");
        el.scrollTop = el.scrollHeight;
      }
      const j = evt.job;
      if (j) {
        $("job-progress").hidden = !j.running;
        $("btn-cancel-job").hidden = !j.running;
        if (j.running) {
          if (j.total) {
            $("job-progress").max = j.total;
            $("job-progress").value = j.current || 0;
          } else {
            $("job-progress").removeAttribute("value");
          }
        }
        const detail = j.max_step
          ? `采样步数 ${j.step || 0}/${j.max_step}`
          : (j.total ? `${j.current || 0}/${j.total}` : "");
        setMessage(j.error || j.message || "就绪", detail, Boolean(j.error));
      }
      scheduleHealthRefresh();
    } else if (evt.type === "project_opened") {
      const fresh = await api("/api/project");
      if (fresh.project) {
        state.project = fresh.project;
        restoreProjectUiState(state.project);
        renderProject();
      }
    } else if (evt.type === "job_started") {
      $("job-progress").hidden = false;
      $("btn-cancel-job").hidden = false;
      appendHarnessLog(`任务启动：${evt.kind || ""}`);
      setMessage("任务执行中...");
      scheduleHealthRefresh();
    } else if (evt.type === "stage" || evt.type === "page_skipped") {
      if (evt.message) appendHarnessLog(evt.message);
      setMessage(evt.message || "处理中...", evt.total ? `${evt.current || 0}/${evt.total}` : "");
      if (evt.stage === "vram_handoff" || evt.stage === "understand" || evt.stage === "render") {
        scheduleHealthRefresh();
      }
    } else if (evt.type === "memory_ready") {
      if (state.project && evt.book_memory) {
        state.project.book_memory = evt.book_memory;
        renderBookMemory(evt.book_memory);
      }
      if (evt.message) appendHarnessLog(evt.message);
      setMessage(evt.message || "全片理解已完成");
    } else if (
      evt.type === "harness_turn" ||
      evt.type === "harness_tool_call" ||
      evt.type === "harness_tool_result" ||
      evt.type === "harness_compacted" ||
      evt.type === "harness_done"
    ) {
      if (evt.message) {
        appendHarnessLog(evt.message);
        setMessage(evt.message);
      }
    } else if (evt.type === "candidate_update") {
      if (evt.message) appendHarnessLog(evt.message);
      const pg = state.project?.pages[evt.index];
      if (pg) {
        const ts = Date.now();
        pg.candidates = (evt.candidates || []).map((c) => ({
          ...c,
          url: `/api/images/candidate/${evt.index}/${c.index}?layer=final&t=${ts}`,
          clean_url: `/api/images/candidate/${evt.index}/${c.index}?layer=clean&t=${ts}`,
        }));
        if (evt.selected_candidate !== undefined) pg.selected_candidate = evt.selected_candidate;
        updatePageListItem(pg);
        if (evt.index === state.activeIndex) {
          selectActivePage(evt.index);
        } else {
          updateCandidateEntryPoints(state.project?.pages[state.activeIndex]);
          renderDirectorReadiness();
        }
      }
      const prog = $("job-progress");
      if (evt.total) {
        prog.max = evt.total;
        prog.value = evt.current || 0;
      }
      setMessage(evt.message || "", evt.total ? `${evt.current || 0}/${evt.total}` : "");
    } else if (evt.type === "page_update") {
      if (evt.message) appendHarnessLog(evt.message);
      const pg = state.project?.pages[evt.index];
      if (pg) {
        pg.status = evt.status || pg.status;
        if (evt.page_role !== undefined) pg.page_role = evt.page_role;
        if (evt.scene_id !== undefined) pg.scene_id = evt.scene_id;
        if (evt.scene_summary !== undefined) pg.scene_summary = evt.scene_summary;
        if (evt.panel_breakdown !== undefined) pg.panel_breakdown = evt.panel_breakdown;
        if (evt.bubbles !== undefined) pg.bubbles = evt.bubbles;
        if (evt.edit_prompt !== undefined) pg.edit_prompt = evt.edit_prompt;
        if (evt.negative_prompt !== undefined) pg.negative_prompt = evt.negative_prompt;
        if (evt.seed !== undefined) pg.seed = evt.seed;
        if (evt.error !== undefined) pg.error = evt.error;
        if (evt.elapsed_typeset_s !== undefined) pg.elapsed_typeset_s = evt.elapsed_typeset_s;
        if (evt.output_ready) {
          const lang = state.project.target_language || "zh-CN";
          const ts = Date.now();
          pg.output_url = `/api/images/output/${evt.index}?lang=${encodeURIComponent(lang)}&layer=final&t=${ts}`;
          pg.clean_output_url = `/api/images/output/${evt.index}?layer=clean&t=${ts}`;
        }
        updatePageListItem(pg);
        if (evt.index === state.activeIndex) selectActivePage(evt.index);
        const doneCount = state.project.pages.filter((x) => Boolean(x.output_url || x.clean_output_url)).length;
        $("page-count").textContent = `${state.project.pages.length} 页 · ${doneCount} 完成`;
        $("btn-export-cbz").disabled = doneCount === 0;
      }
      const prog = $("job-progress");
      if (evt.total) {
        prog.max = evt.total;
        prog.value = evt.current || 0;
      }
      setMessage(evt.message || "", evt.total ? `${evt.current || 0}/${evt.total}` : "", evt.status === "error");
    } else if (evt.type === "comfy_progress" && evt.event === "step") {
      $("job-detail").textContent = evt.max ? `采样步数 ${evt.value}/${evt.max}` : "";
    } else if (evt.type === "job_done") {
      $("job-progress").hidden = true;
      $("btn-cancel-job").hidden = true;
      if (evt.error) appendHarnessLog(`ERROR: ${evt.error}`);
      else if (evt.message) appendHarnessLog(evt.message);
      setMessage(evt.error ? evt.error : (evt.message || "完成"), "", Boolean(evt.error));
      scheduleHealthRefresh();
      if (state.project) {
        const fresh = await api("/api/project");
        if (fresh.project) {
          state.project = fresh.project;
          renderProject();
        }
      }
    }
  };
}

function wireEvents() {
  $("open-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const path = $("folder-path").value.trim();
    if (!path) return;
    try {
      setMessage("正在扫描漫画文件...");
      const data = await api("/api/projects/open", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path }),
      });
      state.project = data.project;
      restoreProjectUiState(state.project);
      renderProject();
      setMessage(`已打开：${state.project.name}`, `${state.project.pages.length} 页`);
    } catch (err) {
      setMessage(`打开失败：${err.message}`, "", true);
    }
  });

  $("upload-input").addEventListener("change", async (e) => {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;
    const fd = new FormData();
    for (const f of files) fd.append("files", f);
    try {
      setMessage(`正在上传 ${files.length} 个文件...`);
      const data = await api("/api/projects/upload", { method: "POST", body: fd });
      state.project = data.project;
      restoreProjectUiState(state.project);
      renderProject();
      setMessage(`已上传并打开：${state.project.name}`);
    } catch (err) {
      setMessage(`上传失败：${err.message}`, "", true);
    } finally {
      e.target.value = "";
    }
  });

  $("range-input").addEventListener("input", () => saveProjectUiState());
  $("range-input").addEventListener("change", () => saveProjectUiState());
  $("btn-select-range").addEventListener("click", () => {
    if (!state.project) return;
    const indices = parseRangeSpec($("range-input").value, state.project.pages.length);
    state.selected = new Set(indices);
    saveProjectUiState();
    renderPageList();
    setMessage(`已选中 ${indices.length} 页`);
  });
  $("btn-select-all").addEventListener("click", () => {
    if (!state.project) return;
    state.selected = new Set(state.project.pages.map((p) => p.index));
    saveProjectUiState();
    renderPageList();
  });
  $("btn-select-none").addEventListener("click", () => {
    state.selected.clear();
    saveProjectUiState();
    renderPageList();
  });

  document.querySelectorAll('input[name="view-mode"]').forEach((radio) => {
    radio.addEventListener("change", () => {
      if (radio.checked) setViewMode(radio.value, { persist: true });
    });
  });

  document.querySelectorAll('input[name="output-layer"]').forEach((radio) => {
    radio.addEventListener("change", () => {
      if (radio.checked) setOutputLayer(radio.value, { persist: true });
    });
  });

  $("split-slider").addEventListener("input", (e) => {
    setSplitPos(e.target.value, { persist: true });
  });

  document.querySelectorAll(".panel-disclosure[id]").forEach((el) => {
    el.addEventListener("toggle", () => {
      const openPanels = getOpenPanelIds();
      saveUiPrefs({ openPanels });
      syncUiPrefsToServer({ ui_open_panels: openPanels });
    });
  });

  $("agent-goal").addEventListener("input", () => {
    const val = $("agent-goal").value;
    saveUiPrefs({ agentGoal: val });
    syncUiPrefsToServer({ default_agent_goal: val });
  });
  $("understand-range").addEventListener("input", () => {
    saveUiPrefs({ understandRange: $("understand-range").value });
  });

  $("style-select").addEventListener("change", () => {
    updateStyleDescription();
    saveUiPrefs({ stylePreset: $("style-select").value });
    saveProjectSettings().catch(() => {});
  });
  $("target-language").addEventListener("change", async () => {
    saveUiPrefs({ targetLanguage: $("target-language").value });
    try {
      await saveProjectSettings();
      renderProject();
      setMessage(`已切换目标语言：${$("target-language").value}`);
    } catch (err) {
      setMessage(`切换语言失败：${err.message}`, "", true);
    }
  });
  const onCustomStyle = () => {
    saveUiPrefs({ customStyle: $("custom-style").value });
    scheduleProjectSettingsSave();
  };
  $("custom-style").addEventListener("input", onCustomStyle);
  $("custom-style").addEventListener("change", () => {
    saveUiPrefs({ customStyle: $("custom-style").value });
    saveProjectSettings().catch(() => {});
  });
  const onCastingNote = () => {
    saveUiPrefs({ castingNote: $("casting-note").value });
    scheduleProjectSettingsSave();
  };
  $("casting-note").addEventListener("input", onCastingNote);
  $("casting-note").addEventListener("change", () => {
    saveUiPrefs({ castingNote: $("casting-note").value });
    saveProjectSettings().catch(() => {});
  });
  $("manual-notes").addEventListener("input", () => scheduleProjectSettingsSave());
  $("manual-notes").addEventListener("change", () => saveProjectSettings().catch(() => {}));
  $("use-scene-anchor").addEventListener("change", () => {
    saveUiPrefs({ useSceneAnchor: $("use-scene-anchor").checked });
    saveProjectSettings().catch(() => {});
  });
  document.querySelectorAll('input[name="text-mode"]').forEach((r) => {
    r.addEventListener("change", () => {
      if (!r.checked) return;
      saveUiPrefs({ textMode: r.value });
      saveProjectSettings().then(renderProject).catch(() => {});
    });
  });

  $("ref-upload").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file || !state.project) return;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const data = await api("/api/project/reference-image", { method: "POST", body: fd });
      state.project = data.project;
      renderProject();
      setMessage("已上传参考图");
    } catch (err) {
      setMessage(`参考图上传失败：${err.message}`, "", true);
    } finally {
      e.target.value = "";
    }
  });

  $("btn-clear-ref").addEventListener("click", async () => {
    if (!state.project) return;
    const data = await api("/api/project/reference-image", { method: "DELETE" });
    state.project = data.project;
    renderProject();
  });

  $("btn-plan-book").addEventListener("click", () => {
    if (!state.project) return;
    const indices = state.selected.size > 1 ? Array.from(state.selected).sort((a, b) => a - b) : [];
    triggerJob("/api/jobs/plan-book", { page_indices: indices, force: false });
  });

  $("btn-run-agent").addEventListener("click", () => {
    state.harnessLines = [];
    const goal =
      $("agent-goal").value.trim() ||
      "理解上下文，重制选中页并输出清晰重排结果，最后调用 inspect_page_image 视觉自检。";
    triggerJob("/api/jobs/agent", {
      goal,
      page_indices: getSelectedIndices(),
      max_turns: 18,
    });
  });

  $("btn-understand").addEventListener("click", () => {
    if (!state.project) return;
    const rawRange = $("understand-range").value.trim();
    const rangeIndices = (!rawRange || rawRange.toLowerCase() === "all")
      ? []
      : parseRangeSpec(rawRange, state.project.pages.length);
    triggerJob("/api/jobs/understand", { page_indices: rangeIndices, force: false });
  });

  $("btn-auto").addEventListener("click", () =>
    triggerJob("/api/jobs/auto", {
      page_indices: getSelectedIndices(),
      auto_understand: true,
      verify_qa: true,
    })
  );
  $("btn-analyze").addEventListener("click", () =>
    triggerJob("/api/jobs/analyze", { page_indices: getSelectedIndices(), auto_understand: false, force: true })
  );
  $("btn-translate").addEventListener("click", () =>
    triggerJob("/api/jobs/translate", {
      page_indices: getSelectedIndices(),
      target_language: $("target-language").value,
      force: false,
    })
  );
  $("btn-render").addEventListener("click", () =>
    triggerJob("/api/jobs/render", { page_indices: getSelectedIndices(), force: false })
  );
  $("btn-toggle-lock").addEventListener("click", () => togglePageLock(state.activeIndex));

  $("btn-roll-candidates").addEventListener("click", () => {
    if (!state.project) return;
    triggerJob("/api/jobs/candidates", { page_index: state.activeIndex, count: 4 });
  });

  $("btn-open-candidates").addEventListener("click", () => openCandidateDialog());
  $("btn-close-candidates").addEventListener("click", () => $("candidate-dialog").close());
  $("candidate-dialog").addEventListener("close", () => {
    state.candidateZoomIndex = null;
    $("candidate-dialog").returnValue = "";
  });
  $("candidate-show-ref").addEventListener("change", (e) => {
    state.candidateShowRef = Boolean(e.target.checked);
    saveUiPrefs({ candidateShowRef: state.candidateShowRef });
    renderCandidateDialog();
  });
  $("btn-candidate-layer").addEventListener("click", () => {
    setOutputLayer(state.outputLayer === "clean" ? "final" : "clean", { persist: true });
  });
  $("btn-candidate-reroll").addEventListener("click", () => {
    if (!state.project) return;
    const targetIdx = state.candidateDialogPageIndex ?? state.activeIndex;
    triggerJob("/api/jobs/candidates", { page_index: targetIdx, count: 4 });
  });

  $("btn-run-qa").addEventListener("click", () => {
    if (!state.project) return;
    const sel = getSelectedIndices();
    const targets = sel.length ? sel : [state.activeIndex];
    triggerJob("/api/jobs/qa", { page_indices: targets, max_reroll_candidates: 3 });
  });

  let castCache = { chapters: [], characters: [], conflict_count: 0 };

  function openCastZoom(imgUrl, captionText) {
    $("cast-zoom-img").src = imgUrl;
    $("cast-zoom-caption").textContent = captionText;
    $("cast-zoom-overlay").hidden = false;
  }

  function closeCastZoom() {
    $("cast-zoom-overlay").hidden = true;
    $("cast-zoom-img").removeAttribute("src");
  }

  function renderCastDialog() {
    const list = $("cast-list");
    if (!list) return;
    list.replaceChildren();
    const chFilter = $("cast-chapter-filter").value;
    const hideExtras = $("cast-hide-extras").checked;
    const onlyIssues = $("cast-conflict-only").checked;
    const filtered = (castCache.characters || []).filter((c) => {
      if (chFilter && !(c.chapter_ids || []).includes(chFilter)) return false;
      if (hideExtras && c.is_minor_extra && c.gender_status !== "conflict" && !c.is_locked_override) return false;
      if (onlyIssues && c.is_locked_override && c.gender_status !== "conflict") return false;
      return true;
    });
    const extrasHiddenCount = (castCache.characters || []).filter((c) => c.is_minor_extra).length;
    $("cast-summary").textContent =
      `显示 ${filtered.length}/${(castCache.characters || []).length} 位 · 冲突 ${castCache.conflict_count || 0}` +
      (hideExtras && extrasHiddenCount ? `（已隐藏 ${extrasHiddenCount} 个背景龙套）` : "");
    if (!filtered.length) {
      const empty = document.createElement("div");
      empty.className = "muted small";
      empty.textContent = "当前筛选条件下暂无角色。";
      list.appendChild(empty);
      return;
    }

    for (const ch of filtered) {
      const card = document.createElement("article");
      card.className = "cast-card";
      card.dataset.conflict = ch.gender_status === "conflict" ? "true" : "false";

      const head = document.createElement("div");
      head.className = "cast-card-head";
      const title = document.createElement("strong");
      title.textContent = `${ch.canonical_name} (${ch.char_id})`;
      const tags = document.createElement("div");
      tags.className = "cast-tags";
      if ((ch.chapter_titles || []).length) {
        const tCh = document.createElement("span");
        tCh.className = "badge";
        tCh.textContent = ch.chapter_titles.join(" / ");
        tags.appendChild(tCh);
      }
      if (ch.gender_status === "conflict") {
        const tc = document.createElement("span");
        tc.className = "badge verify-failed";
        tc.textContent = "性别冲突";
        tags.appendChild(tc);
      }
      if (ch.is_locked_override) {
        const tl = document.createElement("span");
        tl.className = "badge verify-verified";
        tl.textContent = "🔒 已锁定";
        tags.appendChild(tl);
      }
      head.append(title, tags);
      card.appendChild(head);

      if ((ch.evidence_quotes || []).length) {
        const ev = document.createElement("div");
        ev.className = "cast-evidence small muted";
        ev.textContent = `原文证据：${ch.evidence_quotes.slice(0, 3).join(" / ")}`;
        card.appendChild(ev);
      }

      const refs = Array.isArray(ch.sample_refs) ? ch.sample_refs : [];
      if (refs.length) {
        const thumbs = document.createElement("div");
        thumbs.className = "cast-thumbs";
        for (const ref of refs.slice(0, 4)) {
          const wrap = document.createElement("div");
          wrap.className = "cast-ref-item";

          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "cast-thumb-btn";
          btn.title = "点击放大查看原图";
          const im = document.createElement("img");
          im.src = ref.thumb_url || `/api/images/source/${ref.page_index}?thumb=1`;
          im.alt = ref.label || `第 ${ref.page_index + 1} 页`;
          im.loading = "lazy";
          const cap = document.createElement("span");
          cap.className = "cast-ref-label";
          cap.dataset.solo = ref.is_solo ? "true" : "false";
          cap.textContent = ref.label || `P${ref.page_index + 1}`;
          btn.append(im, cap);
          btn.addEventListener("click", () => {
            openCastZoom(
              ref.full_url || `/api/images/source/${ref.page_index}`,
              `${ch.canonical_name} — ${ref.label || `P${ref.page_index + 1}`}`
            );
          });

          const jumpBtn = document.createElement("button");
          jumpBtn.type = "button";
          jumpBtn.className = "btn-secondary cast-ref-jump";
          jumpBtn.textContent = `跳到 P${ref.page_index + 1}`;
          jumpBtn.addEventListener("click", () => {
            closeCastZoom();
            $("cast-dialog").close();
            selectActivePage(ref.page_index);
          });

          wrap.append(btn, jumpBtn);
          thumbs.appendChild(wrap);
        }
        card.appendChild(thumbs);
      } else {
        const noRef = document.createElement("div");
        noRef.className = "cast-empty-refs";
        noRef.textContent = "暂无独立正文出场格（未用封面或其他角色页冒充）";
        card.appendChild(noRef);
      }

      const editorGrid = document.createElement("div");
      editorGrid.className = "cast-editor-grid";

      const controlsRow = document.createElement("div");
      controlsRow.className = "cast-controls-row";

      const genderSel = document.createElement("select");
      genderSel.setAttribute("aria-label", `${ch.canonical_name} 性别`);
      const gCur = String(ch.gender_and_pronouns || "").toLowerCase();
      for (const [val, lbl] of [
        ["female (she/her)", "女 (female / she)"],
        ["male (he/him)", "男 (male / he)"],
        ["futa/intersex (she/her)", "扶他/双性 (按原文设定)"],
        ["unknown", "未知"],
      ]) {
        const opt = document.createElement("option");
        opt.value = val;
        opt.textContent = lbl;
        if (val.startsWith("futa") && /futa|intersex|双性|扶他/.test(gCur)) opt.selected = true;
        else if (val.startsWith("female") && /\bfemale\b|女/.test(gCur) && !/futa|intersex|双性|扶他/.test(gCur)) opt.selected = true;
        else if (val.startsWith("male") && /\bmale\b|男/.test(gCur) && !/\bfemale\b|futa|intersex/.test(gCur)) opt.selected = true;
        else if (val === "unknown" && !/\b(?:fe)?male\b|futa|intersex|男女/.test(gCur)) opt.selected = true;
        genderSel.appendChild(opt);
      }

      const stageSel = document.createElement("select");
      stageSel.setAttribute("aria-label", `${ch.canonical_name} 年龄段`);
      for (const [val, lbl] of LIFE_STAGE_OPTIONS) {
        const opt = document.createElement("option");
        opt.value = val;
        opt.textContent = lbl;
        if ((ch.life_stage || "unknown") === val) opt.selected = true;
        stageSel.appendChild(opt);
      }

      const saveBtn = document.createElement("button");
      saveBtn.type = "button";
      saveBtn.className = "btn-secondary";
      saveBtn.textContent = "手动覆写并锁定 🔒";
      saveBtn.addEventListener("click", async () => {
        saveBtn.disabled = true;
        try {
          const res = await api(`/api/project/characters/${encodeURIComponent(ch.char_id)}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              fields: {
                gender_and_pronouns: genderSel.value,
                gender_status: genderSel.value === "unknown" ? "unknown" : "confirmed",
                life_stage: stageSel.value,
                appearance: appInput.value.trim(),
              },
              reason: "高级检查器人工锁定",
              locked: true,
            }),
          });
          state.project = res.project;
          renderProject();
          castCache = await api("/api/project/cast");
          renderCastDialog();
          setMessage(`已锁定角色档案：${ch.canonical_name} 🔒`);
        } catch (err) {
          setMessage(`保存角色档案失败：${err.message}`, "", true);
        } finally {
          saveBtn.disabled = false;
        }
      });

      controlsRow.append(genderSel, stageSel, saveBtn);

      const appLabel = document.createElement("label");
      appLabel.className = "cast-appearance-label";
      const appTitle = document.createElement("span");
      appTitle.className = "field-label";
      appTitle.textContent = "固有外貌特征（仅发型/五官/体型，勿写单页服装或场景）";
      const appInput = document.createElement("textarea");
      appInput.rows = 2;
      appInput.value = ch.appearance || "";
      appInput.placeholder = "例如：短黑发、棕眸、运动型高挑身材";
      appInput.className = "cast-appearance-input";
      appLabel.append(appTitle, appInput);

      editorGrid.append(controlsRow, appLabel);
      card.appendChild(editorGrid);
      list.appendChild(card);
    }
  }

  async function triggerResolveCast() {
    if (!state.project) return;
    await triggerJob("/api/jobs/resolve-cast", { char_ids: [] });
    if ($("cast-dialog").open) {
      $("cast-dialog").close();
    }
    setMessage("已启动 Agent 自动核验并消解角色冲突（完成后请查看日志或重新打开检查器）...");
  }

  $("btn-auto-resolve-cast").addEventListener("click", triggerResolveCast);
  $("btn-dialog-resolve-cast").addEventListener("click", triggerResolveCast);
  $("btn-close-cast-zoom").addEventListener("click", closeCastZoom);
  $("cast-zoom-overlay").addEventListener("click", (e) => {
    if (e.target === $("cast-zoom-overlay")) closeCastZoom();
  });

  $("btn-cast-review").addEventListener("click", async () => {
    if (!state.project) return;
    try {
      castCache = await api("/api/project/cast");
      const sel = $("cast-chapter-filter");
      sel.replaceChildren();
      const allOpt = document.createElement("option");
      allOpt.value = "";
      allOpt.textContent = "全部篇章";
      sel.appendChild(allOpt);
      for (const ch of castCache.chapters || []) {
        const opt = document.createElement("option");
        opt.value = ch.chapter_id;
        opt.textContent = `${ch.chapter_id} · ${ch.title}`;
        sel.appendChild(opt);
      }
      renderCastDialog();
      $("cast-dialog").showModal();
    } catch (err) {
      setMessage(`加载角色档案失败：${err.message}`, "", true);
    }
  });
  $("cast-dialog").addEventListener("cancel", (e) => {
    if (!$("cast-zoom-overlay").hidden) {
      e.preventDefault();
      closeCastZoom();
    }
  });
  $("btn-close-cast").addEventListener("click", () => {
    closeCastZoom();
    $("cast-dialog").close();
  });
  $("cast-chapter-filter").addEventListener("change", renderCastDialog);
  $("cast-hide-extras").addEventListener("change", renderCastDialog);
  $("cast-conflict-only").addEventListener("change", renderCastDialog);

  $("btn-rerender-current").addEventListener("click", () => {
    if (!state.project) return;
    const pg = state.project.pages[state.activeIndex];
    if (pg && pg.edit_prompt && pg.edit_prompt.trim()) {
      triggerJob("/api/jobs/render", { page_indices: [state.activeIndex], force: true });
    } else {
      triggerJob("/api/jobs/auto", {
        page_indices: [state.activeIndex],
        auto_understand: true,
        force: true,
      });
    }
  });

  $("btn-retypeset-current").addEventListener("click", async () => {
    if (!state.project) return;
    const targetPid = state.project.project_id;
    const targetIdx = state.activeIndex;
    try {
      await saveProjectSettings();
      const lang = $("target-language").value;
      const res = await api(`/api/project/pages/${targetIdx}/retypeset`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_language: lang }),
      });
      if (!state.project || state.project.project_id !== targetPid) return;
      state.project.pages[targetIdx] = res.page;
      if (state.activeIndex === targetIdx) {
        setOutputLayer("final", { persist: true });
        selectActivePage(targetIdx);
      } else {
        updatePageListItem(res.page);
      }
      setMessage(`已无 GPU 即时重排 (${lang})`, `${res.elapsed_typeset_s}s`);
    } catch (err) {
      setMessage(`即时重排失败：${err.message}`, "", true);
    }
  });

  $("btn-save-bubbles-retypeset").addEventListener("click", async () => {
    if (!state.project) return;
    const targetPid = state.project.project_id;
    const targetIdx = state.activeIndex;
    const pg = state.project.pages[targetIdx];
    const lang = $("target-language").value;
    const updated = (pg.bubbles || []).map((b) => ({
      ...b,
      translations: { ...(b.translations || {}) },
    }));
    const byId = new Map(updated.map((b) => [b.id, b]));
    for (const card of document.querySelectorAll("#bubble-editor .bubble-card")) {
      const b = byId.get(card.dataset.bubbleId);
      if (!b) continue;
      const input = card.querySelector(".bubble-tr-input");
      const flag = card.querySelector(".bubble-render-flag");
      if (flag) b.render = flag.checked;
      if (input) {
        const prevVal = lang === "keep_original" ? (b.source_text || "") : ((b.translations && b.translations[lang]) || "");
        if (input.value !== prevVal) b.user_edited = true;
        if (lang === "keep_original") b.source_text = input.value;
        else b.translations[lang] = input.value;
      }
    }
    try {
      await api(`/api/project/pages/${targetIdx}/bubbles`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ bubbles: updated }),
      });
      const res = await api(`/api/project/pages/${targetIdx}/retypeset`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_language: lang }),
      });
      if (!state.project || state.project.project_id !== targetPid) return;
      state.project.pages[targetIdx] = res.page;
      if (state.activeIndex === targetIdx) {
        setOutputLayer("final", { persist: true });
        selectActivePage(targetIdx);
      } else {
        updatePageListItem(res.page);
      }
      setMessage(`已保存译文并即时重排 (${lang})`, `${res.elapsed_typeset_s}s`);
    } catch (err) {
      setMessage(`保存重排失败：${err.message}`, "", true);
    }
  });

  $("btn-cancel-job").addEventListener("click", async () => {
    await api("/api/jobs/cancel", { method: "POST" });
    setMessage("正在取消任务...");
  });

  $("btn-save-prompt").addEventListener("click", async () => {
    if (!state.project) return;
    const targetPid = state.project.project_id;
    const targetIdx = state.activeIndex;
    const seedVal = $("page-seed").value.trim();
    try {
      const data = await api(`/api/project/pages/${targetIdx}/prompt`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          edit_prompt: $("page-prompt").value,
          negative_prompt: $("page-neg").value,
          seed: seedVal ? parseInt(seedVal, 10) : null,
        }),
      });
      if (!state.project || state.project.project_id !== targetPid) return;
      state.project.pages[targetIdx] = data.page;
      updatePageListItem(data.page);
      setMessage("已保存当前页提示词");
    } catch (err) {
      setMessage(`保存失败：${err.message}`, "", true);
    }
  });

  $("btn-export-cbz").addEventListener("click", () => {
    const mode = document.querySelector('input[name="text-mode"]:checked')?.value;
    const lang = mode === "clean_textless" ? "clean" : $("target-language").value;
    window.location.href = `/api/project/export-cbz?lang=${encodeURIComponent(lang)}`;
  });

  $("btn-open-output").addEventListener("click", async () => {
    try {
      await api("/api/system/open-output", { method: "POST" });
    } catch (err) {
      setMessage(`无法打开输出目录：${err.message}`, "", true);
    }
  });

  $("btn-settings").addEventListener("click", () => {
    if (!("commandForElement" in HTMLButtonElement.prototype)) {
      $("settings-dialog").showModal();
    }
    loadConfig().catch(() => {});
  });

  $("btn-test-conn").addEventListener("click", () => refreshHealth());
  $("status-llm").addEventListener("click", () => refreshHealth());
  $("status-comfy").addEventListener("click", () => refreshHealth());

  $("settings-dialog").addEventListener("close", async () => {
    const dialog = $("settings-dialog");
    const ret = dialog.returnValue;
    dialog.returnValue = "";
    if (ret !== "save") return;
    try {
      await api("/api/config", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          llm_base_url: $("cfg-llm-url").value.trim(),
          llm_model: $("cfg-llm-model").value.trim(),
          llm_max_image_side: parseInt($("cfg-llm-side").value, 10) || 1024,
          comfy_url: $("cfg-comfy-url").value.trim(),
          workflow_preset: $("cfg-preset").value,
          custom_workflow_path: $("cfg-custom-wf").value.trim(),
          unet_name: $("cfg-unet").value.trim(),
          clip_name: $("cfg-clip").value.trim(),
          vae_name: $("cfg-vae").value.trim(),
          lora_name: $("cfg-lora").value.trim(),
          resolution: parseInt($("cfg-res").value, 10) || 1024,
          steps: parseInt($("cfg-steps").value, 10) || 20,
          cfg: Number.isFinite(parseFloat($("cfg-cfg").value)) ? parseFloat($("cfg-cfg").value) : 2.0,
          panel_by_panel: $("cfg-panel-by-panel").checked,
          routing_mode: $("cfg-routing-mode").value,
          cloud_llm_base_url: $("cfg-cloud-llm-url").value.trim(),
          cloud_llm_model: $("cfg-cloud-llm-model").value.trim(),
          font_path: $("cfg-font-path").value.trim(),
          output_root: $("cfg-output").value.trim(),
        }),
      });
      setMessage("设置已保存");
      await refreshHealth();
    } catch (err) {
      setMessage(`保存设置失败：${err.message}`, "", true);
    }
  });

  document.addEventListener("keydown", (e) => {
    if (!state.project) return;
    const candDlg = $("candidate-dialog");
    if (candDlg?.open) {
      if (state.candidateZoomIndex !== null && (e.key === "ArrowLeft" || e.key === "ArrowRight")) {
        const pg = state.project.pages[state.candidateDialogPageIndex ?? state.activeIndex];
        const cands = pg?.candidates || [];
        const pos = cands.findIndex((x) => x.index === state.candidateZoomIndex);
        if (pos >= 0 && cands.length > 1) {
          e.preventDefault();
          const delta = e.key === "ArrowRight" ? 1 : -1;
          state.candidateZoomIndex = cands[(pos + delta + cands.length) % cands.length].index;
          renderCandidateDialog();
        }
      }
      return;
    }
    if (document.querySelector("dialog[open]")) return;
    const tag = e.target.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (e.key === "ArrowDown" || e.key === "j") {
      e.preventDefault();
      selectActivePage(Math.min(state.project.pages.length - 1, state.activeIndex + 1));
    } else if (e.key === "ArrowUp" || e.key === "k") {
      e.preventDefault();
      selectActivePage(Math.max(0, state.activeIndex - 1));
    }
  });
}

async function init() {
  setupDialogLightDismissFallback();
  applyLocalUiPrefs();
  wireEvents();
  connectEvents();
  await Promise.all([loadStylesAndLanguages(), loadConfig(), refreshHealth()]);
  applyServerDefaultPrefsIfNeeded();
  const existing = await api("/api/project");
  if (existing.project) {
    state.project = existing.project;
    restoreProjectUiState(existing.project);
    renderProject();
  }
  if (!state.healthTimer) {
    state.healthTimer = setInterval(() => {
      if (!document.hidden) refreshHealth();
    }, 10000);
  }
}

init();
