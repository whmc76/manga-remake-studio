const state = {
  styles: [],
  languages: [],
  config: null,
  project: null,
  activeIndex: 0,
  selected: new Set(),
  viewMode: "split",
  outputLayer: "final",
  eventSource: null,
  harnessLines: [],
  healthTimer: null,
  healthDebounce: null,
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

function pickInitialPageIndex(project) {
  if (!project || !(project.pages || []).length) return 0;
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
    "btn-toggle-lock",
    "btn-save-prompt",
    "btn-open-output",
  ]) {
    $(id).disabled = !hasProj;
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
    const panelsCount = (pg.panel_breakdown || []).length;
    const planText = hasPlan
      ? `导演方案已就绪${panelsCount ? `（${panelsCount} 格）` : ""}`
      : "尚未规划分镜";
    const outText = hasOut ? "已出图" : "待出图";
    pageLine = `当前页 ${pg.filename}：${planText} · ${outText}`;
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

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.selected.has(pg.index);
    cb.setAttribute("aria-label", `选择第 ${pg.index + 1} 页`);
    cb.addEventListener("click", (e) => {
      e.stopPropagation();
      if (cb.checked) state.selected.add(pg.index);
      else state.selected.delete(pg.index);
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
    name.textContent = `${pg.locked ? "🔒 " : ""}${pg.index + 1}. ${pg.filename}`;

    const st = document.createElement("div");
    st.className = "page-state";
    st.dataset.status = pg.status;
    const roleTag = pg.page_role && pg.page_role !== "story" ? ` · ${pg.page_role}` : "";
    st.textContent = `${STATUS_LABELS[pg.status] || pg.status}${roleTag}`;

    info.append(name, st);
    li.append(cb, img, info);
    li.addEventListener("click", () => selectActivePage(pg.index));
    list.appendChild(li);
  }
}

function updatePageListItem(pg) {
  const el = document.querySelector(`.page-item[data-index="${pg.index}"]`);
  if (!el) return;
  const nm = el.querySelector(".page-name");
  if (nm) nm.textContent = `${pg.locked ? "🔒 " : ""}${pg.index + 1}. ${pg.filename}`;
  const st = el.querySelector(".page-state");
  if (st) {
    st.dataset.status = pg.status;
    const roleTag = pg.page_role && pg.page_role !== "story" ? ` · ${pg.page_role}` : "";
    st.textContent = `${STATUS_LABELS[pg.status] || pg.status}${roleTag}`;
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
  try {
    sessionStorage.setItem(`mrs_active_${p.project_id}`, String(index));
  } catch {
    // Ignore storage errors
  }
  const pg = p.pages[index];

  document.querySelectorAll(".page-item").forEach((el) => {
    el.setAttribute("aria-selected", Number(el.dataset.index) === index ? "true" : "false");
  });

  $("stage-title").textContent = pg.filename;
  const langLabel = p.target_language || "zh-CN";
  const avail = (pg.available_langs || []).join(", ");
  $("stage-subtitle").textContent = `${index + 1}/${p.pages.length} · ${pg.width}×${pg.height} · ${langLabel}${avail ? ` [${avail}]` : ""}`;

  const badges = $("page-badges");
  badges.replaceChildren();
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
  if (rollBtn) rollBtn.disabled = Boolean(pg.locked);
  renderCandidateStrip(pg);
  renderDirectorReadiness();
  renderStage();
}

function renderCandidateStrip(pg) {
  const strip = $("candidate-strip");
  if (!strip) return;
  strip.replaceChildren();
  const cands = pg?.candidates || [];
  strip.hidden = !cands.length;
  if (!cands.length) return;

  const title = document.createElement("div");
  title.className = "candidate-strip-title muted small";
  title.textContent = `候选图（${cands.length} 张 · 点击即刻切换，点“选用并锁”定稿防覆盖）`;
  strip.appendChild(title);

  const row = document.createElement("div");
  row.className = "candidate-row";
  for (const c of cands) {
    const card = document.createElement("div");
    card.className = "candidate-card";
    if (pg.selected_candidate === c.index) card.dataset.selected = "true";

    const img = document.createElement("img");
    img.src = state.outputLayer === "clean" && c.clean_url ? c.clean_url : (c.url || c.clean_url);
    img.alt = `候选 ${c.index + 1}`;
    img.loading = "lazy";
    img.addEventListener("click", async () => {
      try {
        const res = await api(`/api/project/pages/${pg.index}/candidates/${c.index}/select`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ lock: false }),
        });
        state.project.pages[pg.index] = res.page;
        updatePageListItem(res.page);
        selectActivePage(pg.index);
        setMessage(`已切换到候选 #${c.index + 1} (seed=${c.seed})`);
      } catch (err) {
        setMessage(`切换候选失败：${err.message}`, "", true);
      }
    });

    const meta = document.createElement("div");
    meta.className = "candidate-meta";
    const lbl = document.createElement("span");
    lbl.className = "tabular small";
    lbl.textContent = `#${c.index + 1} · ${c.seed}`;

    const lockAdopt = document.createElement("button");
    lockAdopt.type = "button";
    lockAdopt.className = "btn-secondary candidate-lock-btn";
    lockAdopt.textContent = "选用并锁";
    lockAdopt.addEventListener("click", async (e) => {
      e.stopPropagation();
      try {
        const res = await api(`/api/project/pages/${pg.index}/candidates/${c.index}/select`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ lock: true }),
        });
        state.project.pages[pg.index] = res.page;
        updatePageListItem(res.page);
        selectActivePage(pg.index);
        setMessage(`已选用候选 #${c.index + 1} 并锁定 ${res.page.filename} 🔒`);
      } catch (err) {
        setMessage(`锁定候选失败：${err.message}`, "", true);
      }
    });

    meta.append(lbl, lockAdopt);
    card.append(img, meta);
    row.appendChild(card);
  }
  strip.appendChild(row);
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

async function saveProjectSettings() {
  if (!state.project) return;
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
        state.activeIndex = pickInitialPageIndex(state.project);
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
        if (evt.index === state.activeIndex) renderCandidateStrip(pg);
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
      state.activeIndex = 0;
      state.selected = new Set([0]);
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
      state.activeIndex = 0;
      state.selected = new Set([0]);
      renderProject();
      setMessage(`已上传并打开：${state.project.name}`);
    } catch (err) {
      setMessage(`上传失败：${err.message}`, "", true);
    } finally {
      e.target.value = "";
    }
  });

  $("btn-select-range").addEventListener("click", () => {
    if (!state.project) return;
    const indices = parseRangeSpec($("range-input").value, state.project.pages.length);
    state.selected = new Set(indices);
    renderPageList();
    setMessage(`已选中 ${indices.length} 页`);
  });
  $("btn-select-all").addEventListener("click", () => {
    if (!state.project) return;
    state.selected = new Set(state.project.pages.map((p) => p.index));
    renderPageList();
  });
  $("btn-select-none").addEventListener("click", () => {
    state.selected.clear();
    renderPageList();
  });

  document.querySelectorAll('input[name="view-mode"]').forEach((radio) => {
    radio.addEventListener("change", () => {
      state.viewMode = radio.value;
      $("canvas-wrap").dataset.mode = state.viewMode;
      renderStage();
    });
  });

  document.querySelectorAll('input[name="output-layer"]').forEach((radio) => {
    radio.addEventListener("change", () => {
      state.outputLayer = radio.value;
      renderStage();
    });
  });

  $("split-slider").addEventListener("input", (e) => {
    $("compare-split").style.setProperty("--split-pos", `${e.target.value}%`);
  });

  $("style-select").addEventListener("change", () => {
    updateStyleDescription();
    saveProjectSettings().catch(() => {});
  });
  $("target-language").addEventListener("change", async () => {
    try {
      await saveProjectSettings();
      renderProject();
      setMessage(`已切换目标语言：${$("target-language").value}`);
    } catch (err) {
      setMessage(`切换语言失败：${err.message}`, "", true);
    }
  });
  $("custom-style").addEventListener("change", () => saveProjectSettings().catch(() => {}));
  $("casting-note").addEventListener("change", () => saveProjectSettings().catch(() => {}));
  $("manual-notes").addEventListener("change", () => saveProjectSettings().catch(() => {}));
  $("use-scene-anchor").addEventListener("change", () => saveProjectSettings().catch(() => {}));
  document.querySelectorAll('input[name="text-mode"]').forEach((r) => {
    r.addEventListener("change", () => saveProjectSettings().then(renderProject).catch(() => {}));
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
    triggerJob("/api/jobs/auto", { page_indices: getSelectedIndices(), auto_understand: true })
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
  $("btn-toggle-lock").addEventListener("click", async () => {
    if (!state.project) return;
    const pg = state.project.pages[state.activeIndex];
    if (!pg) return;
    try {
      const res = await api(`/api/project/pages/${state.activeIndex}/lock`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ locked: !pg.locked }),
      });
      state.project.pages[state.activeIndex] = res.page;
      updatePageListItem(res.page);
      selectActivePage(state.activeIndex);
      setMessage(res.page.locked ? `已锁定 ${res.page.filename} 🔒（批量任务将跳过）` : `已解锁 ${res.page.filename}`);
    } catch (err) {
      setMessage(`锁定操作失败：${err.message}`, "", true);
    }
  });

  $("btn-roll-candidates").addEventListener("click", () => {
    if (!state.project) return;
    triggerJob("/api/jobs/candidates", { page_index: state.activeIndex, count: 4 });
  });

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
    try {
      await saveProjectSettings();
      const lang = $("target-language").value;
      const res = await api(`/api/project/pages/${state.activeIndex}/retypeset`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_language: lang }),
      });
      state.project.pages[state.activeIndex] = res.page;
      state.outputLayer = "final";
      selectActivePage(state.activeIndex);
      setMessage(`已无 GPU 即时重排 (${lang})`, `${res.elapsed_typeset_s}s`);
    } catch (err) {
      setMessage(`即时重排失败：${err.message}`, "", true);
    }
  });

  $("btn-save-bubbles-retypeset").addEventListener("click", async () => {
    if (!state.project) return;
    const pg = state.project.pages[state.activeIndex];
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
        if (lang === "keep_original") b.source_text = input.value;
        else b.translations[lang] = input.value;
      }
    }
    try {
      await api(`/api/project/pages/${state.activeIndex}/bubbles`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ bubbles: updated }),
      });
      const res = await api(`/api/project/pages/${state.activeIndex}/retypeset`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_language: lang }),
      });
      state.project.pages[state.activeIndex] = res.page;
      state.outputLayer = "final";
      selectActivePage(state.activeIndex);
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
    const seedVal = $("page-seed").value.trim();
    try {
      const data = await api(`/api/project/pages/${state.activeIndex}/prompt`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          edit_prompt: $("page-prompt").value,
          negative_prompt: $("page-neg").value,
          seed: seedVal ? parseInt(seedVal, 10) : null,
        }),
      });
      state.project.pages[state.activeIndex] = data.page;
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
  wireEvents();
  connectEvents();
  await Promise.all([loadStylesAndLanguages(), loadConfig(), refreshHealth()]);
  const existing = await api("/api/project");
  if (existing.project) {
    state.project = existing.project;
    state.activeIndex = pickInitialPageIndex(existing.project);
    renderProject();
  }
  if (!state.healthTimer) {
    state.healthTimer = setInterval(() => {
      if (!document.hidden) refreshHealth();
    }, 10000);
  }
}

init();
